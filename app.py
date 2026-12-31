"""医学PDF RAGのStreamlit画面を組み立てるエントリーポイント。

このファイルは、ページ設定とUI部品の配置だけを担当する。Sidebar、質問画面、
会話表示、session_state、通知の詳細は`medical_rag.ui`へ分け、Indexing・Retrieval・
Generationの本体は`application`層へ残している。これにより、画面の変更とRAGの
中核処理の変更を切り分けやすくする。
"""

from __future__ import annotations

import streamlit as st

from medical_rag.ui.authentication import render_access_gate
from medical_rag.ui.chat import (
    render_conversation,
    render_indexing_status,
    render_question_area,
)
from medical_rag.ui.history import render_history_sidebar
from medical_rag.ui.sidebar import render_indexing_sidebar
from medical_rag.ui.state import initialize_session_state


def main() -> None:
    """画面を描画し、Indexingと質問の操作を受け付ける。"""

    st.set_page_config(page_title="Medical PDF RAG", page_icon="📚", layout="wide")

    # Document一覧をDBから取得するUIより前にゲートを通し、未認証の処理を止める。
    if not render_access_gate():
        return

    initialize_session_state()

    st.title("医学PDF RAG")
    st.caption("学習用・技術検証用アプリです。診断や治療判断には使用しないでください。")

    render_indexing_sidebar()
    turns, history_available = render_history_sidebar()
    st.header("PDFについて質問する")
    render_indexing_status()
    # 会話を時系列順に上から読み、履歴の直後で次の質問を入力できる配置にする。
    render_conversation(turns, show_empty=history_available)
    render_question_area(history_available=history_available)


if __name__ == "__main__":
    main()
