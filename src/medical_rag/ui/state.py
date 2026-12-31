"""Streamlitセッション状態を初期化・更新するUI補助モジュール。

Streamlitは操作のたびにスクリプトを再実行するため、画面へ再表示したい会話や
Document一覧を`st.session_state`へ保持する。OpenAI ClientやDB接続のような外部
リソースはここへ保存せず、各操作の中で必要な期間だけ作成する。
"""

import streamlit as st

from medical_rag.models import AnswerResult, ChatTurn, FigureSource


SELECTION_KEY = "history_conversation"
ACTIVE_KEY = "history_active_conversation"
NEXT_SELECTION_KEY = "history_next_conversation"
PENDING_KEY = "history_pending_turn"
LOADED_KEY = "history_loaded_conversation"
QUESTION_INPUT_KEY = "question_input"
FIGURE_SEARCH_WARNING_KEY = "figure_search_warning"


def initialize_session_state() -> None:
    """この画面セッションで使う状態を、未初期化の場合だけ作成する。"""

    if "indexed_documents" not in st.session_state:
        st.session_state.indexed_documents = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_indexed_document_id" not in st.session_state:
        st.session_state.last_indexed_document_id = None
    if "documents_loaded" not in st.session_state:
        # 初回表示時のDB読み込みをセッション内で一度だけ行うためのフラグ。
        st.session_state.documents_loaded = False


def append_chat_turn(
    question: str, answer_result: AnswerResult, *, figures: list[FigureSource] | None = None,
) -> None:
    """回答とRetrievedChunk由来のSourceを、現在のセッションへ追加する。"""

    st.session_state.messages.append(
        ChatTurn(
            question=question,
            answer=answer_result.answer,
            sources=answer_result.sources,
            figures=figures or [],
        )
    )


def clear_chat_session() -> None:
    """ログアウト時に会話の表示状態と未保存の入力をセッションから取り除く。"""

    for key in (
        "messages", QUESTION_INPUT_KEY, SELECTION_KEY, ACTIVE_KEY,
        NEXT_SELECTION_KEY, PENDING_KEY, LOADED_KEY, FIGURE_SEARCH_WARNING_KEY,
    ):
        st.session_state.pop(key, None)
