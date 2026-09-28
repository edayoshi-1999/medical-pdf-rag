"""Streamlit画面へ通知を表示する補助モジュール。"""

import logging

import streamlit as st


logger = logging.getLogger(__name__)


def show_safe_error(message: str) -> None:
    """詳細な例外はログへ残し、画面には安全な概要だけ表示する。

    APIキーやDB接続URLなどが例外メッセージへ含まれる可能性を考慮し、利用者向け
    表示には例外本文をそのまま出さない。開発者向けのcauseはログで確認する。
    """

    logger.exception("Streamlit operation failed: %s", message) # 開発者向けログ
    st.error(message) # 利用者向け画面表示
