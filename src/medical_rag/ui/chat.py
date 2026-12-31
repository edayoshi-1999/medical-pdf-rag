"""質問入力、会話履歴、回答とSourceのUI部品。

質問ボタンが押されたときだけRetrievalとGenerationを実行し、取得した
RetrievedChunkを回答とは別にSourceとして表示する。検索・回答生成の中身は
Application層へ委譲する。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import streamlit as st
from openai import OpenAI

from medical_rag.application.generation import generate_answer
from medical_rag.application.retrieval import SearchResult, retrieve, retrieve_with_figures
from medical_rag.config import ConfigurationError, figure_search_enabled, load_settings
from medical_rag.external.embeddings import EmbeddingError
from medical_rag.external.openai_generation import GenerationError
from medical_rag.models import ChatTurn, FigureSource, RetrievedChunk
from medical_rag.storage.vector_store import VectorStoreError, connect_database
from medical_rag.ui.feedback import show_safe_error
from medical_rag.ui.history import history_enabled, queue_turn, render_save_retry
from medical_rag.ui.state import FIGURE_SEARCH_WARNING_KEY, QUESTION_INPUT_KEY, append_chat_turn


def render_indexing_status() -> None:
    """検索対象Document数と、全Document検索であることを表示する。"""

    count = len(st.session_state.indexed_documents)
    if count == 0:
        st.info("まずサイドバーからPDFをIndexingしてください。")
    else:
        st.info(f"現在、{count}件のDocumentを検索対象にしています（全Document検索）。")


def render_question_area(*, history_available: bool = True) -> None:
    """質問欄を表示し、履歴が利用可能な状態で押されたAskだけを処理する。"""

    if st.session_state.pop(FIGURE_SEARCH_WARNING_KEY, False):
        st.warning("関連Figureを取得できませんでした。本文による回答を表示しています。")
    if render_save_retry():
        return
    question = st.text_input("質問", key=QUESTION_INPUT_KEY, disabled=not history_available)
    asked = st.button("Ask", key="ask_button", type="primary", disabled=not history_available)
    # 押下と同じ再実行で読み込み障害が発生した場合も、検索や保存を開始しない。
    if history_available and asked:
        handle_question(question)


def handle_question(question: str) -> None:
    """質問をRetrieval・Generationへ渡し、成功した会話ターンを保存する。"""

    if not question.strip():
        st.warning("質問を入力してください。")
        return
    if not st.session_state.indexed_documents:
        st.warning("先に少なくとも1つのPDFをIndexingするか、一覧を更新してください。")
        return

    try:
        settings = load_settings()
        client = OpenAI()
        search = retrieve_with_figures if figure_search_enabled() else retrieve
        with st.spinner("関連資料を検索し、回答を生成しています..."):
            with connect_database(settings.database_url) as connection:
                results = search(
                    question,
                    connection=connection,
                    client=client,
                    model=settings.openai_embedding_model,
                    top_k=5,
                    expected_dimensions=settings.embedding_dimensions,
                )
                # 本文ChunkだけをGenerationへ渡し、Figureは取得結果を表示する。
                result = results if isinstance(results, SearchResult) else SearchResult(results, [])
                answer_result = generate_answer(
                    question,
                    result.chunks,
                    client=client,
                    model=settings.openai_chat_model,
                )
        if history_enabled():
            sources = [
                replace(source, content=source_excerpt(source.content))
                for source in answer_result.sources
            ]
            queue_turn(ChatTurn(question, answer_result.answer, sources, result.figures))
        else:
            append_chat_turn(question, answer_result, figures=result.figures)
        if result.figure_search_failed:
            st.session_state[FIGURE_SEARCH_WARNING_KEY] = True
        # 会話履歴はこの関数より前に描画済みであるため、追加したターンを
        # 画面へ反映するためにスクリプト全体を再実行する。
        st.rerun()
    except ConfigurationError:
        show_safe_error("設定が不足しているため、質問できません。")
    except EmbeddingError:
        show_safe_error("質問のEmbedding処理に失敗しました。")
    except VectorStoreError:
        show_safe_error("関連Chunkの検索に失敗しました。")
    except GenerationError:
        show_safe_error("回答生成に失敗しました。")
    except Exception:
        show_safe_error("質問処理中にエラーが発生しました。")


def render_conversation(
    turns: list[ChatTurn] | None = None, *, show_empty: bool = True
) -> None:
    """選択したDB履歴、またはセッション中の会話を描画する。"""

    if turns is None:
        turns = st.session_state.messages
    if not turns:
        if show_empty:
            st.caption("まだ質問されていません。")
        return

    st.header("会話履歴")
    # 見出しと最初の質問を視覚的に分け、履歴の開始位置を明確にする。
    st.divider()
    for turn in turns:
        st.markdown("### 質問")
        st.write(turn.question)
        st.markdown("### 回答")
        st.write(turn.answer)
        render_sources(turn.sources)
        render_figures(turn.figures)
        # 質問・回答・Sourceの1セットごとの境界を、次の会話と視覚的に分ける。
        st.divider()


def render_sources(sources: Sequence[RetrievedChunk]) -> None:
    """RetrievedChunkをSourceの正本としてfilename・page・抜粋を表示する。"""

    st.markdown("**Sources**")
    if not sources:
        st.caption("参照Sourceはありません。")
        return

    for source_number, source in enumerate(sources, start=1):
        label = (
            f"[S{source_number}] {source.filename} / p.{source.page_number} "
            f"/ distance={source.distance:.4f}"
        )
        with st.expander(label):
            st.caption(f"chunk_index={source.chunk_index} / token_count={source.token_count}")
            st.write(source_excerpt(source.content))


def source_excerpt(content: str, max_characters: int = 500) -> str:
    """Source表示用に本文を最大文字数で切り詰める。"""

    normalized = content.strip()
    if len(normalized) <= max_characters:
        return normalized
    return f"{normalized[:max_characters]}..."


def render_figures(figures: Sequence[FigureSource]) -> None:
    """回答とは別に、PDF由来の画像候補と保存時の出典を表示する。"""

    if not figures:
        return
    st.markdown("**関連Figure候補**")
    st.caption("回答の根拠は本文のみです。候補には質問と無関係な図が含まれることがあります。")
    for figure in figures:
        st.text(f"{figure.filename} / p.{figure.page_number} / {figure.label}")
        if figure.image_bytes is None:
            st.caption("元の図は現在参照できません。")
        else:
            st.image(figure.image_bytes)
        st.text(figure.caption)
