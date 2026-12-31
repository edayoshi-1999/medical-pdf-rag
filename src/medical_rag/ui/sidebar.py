"""PDF Upload・Indexing・登録済みDocument一覧のUI部品。

このモジュールはSidebarの表示と、ボタン操作をApplication層へつなぐ役割を持つ。
PDFの抽出・Chunking・Embedding・SQLの実装そのものは、それぞれの既存モジュールへ
委譲し、UI部品へ複製しない。
"""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st
from openai import OpenAI

from medical_rag.application.indexing import IndexingError, index_pdf
from medical_rag.config import ConfigurationError, figure_search_enabled, load_settings
from medical_rag.external.embeddings import EmbeddingError
from medical_rag.models import DocumentSummary
from medical_rag.processing.pdf_loader import PDFCopyRestrictedError, PDFLoadError
from medical_rag.storage.vector_store import (
    VectorStoreError,
    connect_database,
    list_documents,
)
from medical_rag.ui.feedback import show_safe_error


FIGURE_EXCLUSION_LABELS = {
    "small_image": "小さい画像",
    "nested_image": "入れ子構造の画像",
    "adjacent_panels": "個別画像に分かれた複数パネル候補",
    "missing_caption": "対応するキャプションなし",
    "ambiguous_caption": "キャプションの対応が曖昧",
    "intervening_text": "図とキャプションの間に別の文章あり",
    "image_size": "画像サイズ上限",
    "document_size": "PDFごとの画像容量上限",
}


def render_indexing_sidebar() -> None:
    """PDF Upload、Indexing、登録済みPDF一覧をSidebarへ描画する。"""

    with st.sidebar:
        load_documents_on_first_render()
        st.header("PDF Indexing")
        uploaded_file = st.file_uploader(
            "PDFを選択してください",
            type=["pdf"],
            accept_multiple_files=False,
            key="pdf_uploader",
        )
        if uploaded_file is not None:
            st.caption(f"選択中: {uploaded_file.name}")

        if st.button("Indexingする", key="index_button", type="primary"):
            handle_indexing(uploaded_file)

        if st.button("登録済みPDF一覧を更新", key="refresh_documents_button"):
            handle_document_list_refresh()

        st.subheader("Indexing済みファイル")
        render_document_list(st.session_state.indexed_documents)


def load_documents_on_first_render() -> None:
    """新しい画面セッションの初回表示時だけ、DBからDocument一覧を取得する。

    Streamlitは操作のたびにスクリプトを再実行するため、毎回DBへ接続すると不要な
    読み込みが発生する。成功した初回読み込みだけをsession_stateへ記録し、DB障害時は
    画面を起動できる状態に保ったうえで、次の再実行または更新ボタンから再試行できるようにする。
    """

    if st.session_state.documents_loaded:
        return

    try:
        settings = load_settings()
        with connect_database(settings.database_url) as connection:
            st.session_state.indexed_documents = list_documents(connection)
    except ConfigurationError:
        show_safe_error("設定が不足しているため、登録済みPDF一覧を取得できません。")
    except VectorStoreError:
        show_safe_error("データベースから登録済みPDF一覧を取得できませんでした。")
    except Exception:
        show_safe_error("登録済みPDF一覧の初期読み込みに失敗しました。")
    else:
        # 成功した場合だけ完了と記録する。失敗時はFalseのままなので、次の
        # Streamlit再実行で再試行できる。DB障害から復旧した場合にも有効。
        st.session_state.documents_loaded = True


def handle_indexing(uploaded_file: object | None) -> None:
    """Upload済みPDFをIndexingし、成功したらDocument一覧を更新する。"""

    if uploaded_file is None:
        st.warning("先にPDFを選択してください。")
        return

    try:
        # UploadedFileのbytesを、既存のpath入力Loaderへ渡す処理はApplication層に任せる。
        filename = str(uploaded_file.name)
        pdf_bytes = uploaded_file.getvalue()
        settings = load_settings()
        client = OpenAI()
        include_figures = figure_search_enabled()
        with st.spinner("PDFを読み込み、EmbeddingしてDBへ保存しています..."):
            with connect_database(settings.database_url) as connection:
                result = index_pdf(
                    filename,
                    pdf_bytes,
                    connection=connection,
                    client=client,
                    embedding_model=settings.openai_embedding_model,
                    expected_dimensions=settings.embedding_dimensions,
                    include_figures=include_figures,
                )
                # 成功直後に同じDB接続で一覧を取得し、画面表示を最新状態にする。
                documents = list_documents(connection)
        st.session_state.indexed_documents = documents
        st.session_state.documents_loaded = True
        st.session_state.last_indexed_document_id = result.document_id
        if result.reused:
            st.info("このPDFは既にIndexing済みです。既存Documentを再利用しました。")
        else:
            st.success(
                f"Indexingが完了しました。{result.filename}を{result.chunk_count} Chunk登録しました。"
            )
        if result.unverified_pages:
            numbers = "、".join(map(str, result.unverified_pages))
            st.warning(
                f"PDFの{numbers}ページは片方の抽出器だけで登録しました。"
                "本文の欠落がないか原本と照合してください。"
            )
        if result.figure_count is not None:
            st.info(f"Figureを{result.figure_count}件登録しました。対象外の画像は{result.excluded_image_count}件です。")
            for reason, count in result.figure_exclusion_reasons.items():
                st.caption(f"{FIGURE_EXCLUSION_LABELS[reason]}: {count}件")
            if result.figure_count == 0 and not result.excluded_image_count:
                st.caption("埋め込み画像は見つかりませんでした。")
    except ConfigurationError:
        show_safe_error("設定が不足しているため、Indexingできません。")
    except PDFCopyRestrictedError:
        show_safe_error("コピー権限がないか確認できないため、PDFの登録を中止しました。")
    except (IndexingError, PDFLoadError):
        show_safe_error("PDFの読み取りまたは登録に失敗しました。同じPDFで再試行できます。")
    except EmbeddingError:
        show_safe_error("Embedding処理に失敗しました。")
    except VectorStoreError:
        show_safe_error("データベース処理に失敗しました。")
    except Exception:
        show_safe_error("予期しないエラーが発生しました。")


def handle_document_list_refresh() -> None:
    """DBから登録済みDocument一覧を取得してsession_stateを更新する。"""

    try:
        settings = load_settings()
        with st.spinner("登録済みPDF一覧を読み込んでいます..."):
            with connect_database(settings.database_url) as connection:
                st.session_state.indexed_documents = list_documents(connection)
        st.session_state.documents_loaded = True
        st.success("登録済みPDF一覧を更新しました。")
    except ConfigurationError:
        show_safe_error("設定が不足しているため、一覧を取得できません。")
    except VectorStoreError:
        show_safe_error("データベースからPDF一覧を取得できませんでした。")
    except Exception:
        show_safe_error("PDF一覧の取得中にエラーが発生しました。")


def render_document_list(documents: Sequence[DocumentSummary]) -> None:
    """登録済みPDFのfilename・登録日時・Chunk数を表示する。"""

    if not documents:
        st.caption("一覧が空です。「登録済みPDF一覧を更新」を押してください。")
        return

    for document in documents:
        st.markdown(f"**{document.filename}**")
        st.caption(
            f"document_id={document.document_id} / "
            f"Chunk={document.chunk_count} / 登録日時={document.created_at}"
        )
