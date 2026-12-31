"""Streamlit画面へ通知を表示する補助モジュール。"""

import logging
import sys

import streamlit as st


logger = logging.getLogger(__name__)


def show_safe_error(message: str) -> None:
    """例外本文に含まれ得る接続情報やPDFの内容をログと画面から除く。"""

    error = sys.exception()
    logger.error("Streamlit operation failed (%s): %s", type(error).__name__, message)
    st.error(message)
