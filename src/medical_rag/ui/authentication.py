"""短期デモ用の共通パスワードゲートを描画するUIモジュール。

パスワード入力と認証済み状態だけを管理し、RAG処理やDB接続には触れない。
入力値は送信時のコールバックで照合した直後にWidget状態から消し、認証済みかどうか
だけをStreamlit Session Stateへ残す。これは個人を識別する本格的な認証ではなく、
面接デモ中の利用を一時的に制限するための簡易ゲートである。
"""

from __future__ import annotations

import hmac
import os

import streamlit as st
from dotenv import load_dotenv

from medical_rag.ui.state import PENDING_KEY, clear_chat_session


ACCESS_PASSWORD_ENV = "APP_ACCESS_PASSWORD"
AUTHENTICATED_STATE_KEY = "access_authenticated"
PASSWORD_INPUT_STATE_KEY = "access_password_input"
AUTH_ERROR_STATE_KEY = "access_auth_error"
LOGOUT_BUTTON_KEY = "access_logout_button"
ACCESS_FORM_KEY = "access_password_form"


def render_access_gate() -> bool:
    """認証画面を表示し、現在のセッションが利用を許可されるか返す。

    Returns:
        正しいパスワードを確認済みならTrue。それ以外はFalse。

    Note:
        この関数がFalseを返したとき、呼び出し元はRAG画面・DB・外部API処理へ
        進んではいけない。環境変数が未設定の場合も必ずFalseとなる。
    """

    expected_password = get_configured_access_password()
    if expected_password is None:
        st.title("デモアクセス")
        st.error(
            f"アクセス用パスワードが設定されていません。"
            f"{ACCESS_PASSWORD_ENV}を設定してください。"
        )
        return False

    if st.session_state.get(AUTHENTICATED_STATE_KEY, False):
        with st.sidebar:
            st.caption("デモアクセス認証済み")
            if st.session_state.get(PENDING_KEY) is not None:
                st.caption("ログアウトすると未保存の会話は破棄されます。")
            st.button("ログアウト", key=LOGOUT_BUTTON_KEY, on_click=_logout)
        return True

    st.title("デモアクセス")
    st.caption("面接デモ用の共通パスワードを入力してください。")
    with st.form(ACCESS_FORM_KEY):
        st.text_input(
            "共通パスワード",
            type="password",
            key=PASSWORD_INPUT_STATE_KEY,
        )
        st.form_submit_button("続ける", on_click=_check_submitted_password)

    error_message = st.session_state.get(AUTH_ERROR_STATE_KEY)
    if error_message:
        st.error(error_message)
    return False


def get_configured_access_password() -> str | None:
    """`.env`または実行環境から正解のパスワードを取得する。

    RailwayやDocker Composeでは環境変数から取得し、ローカル開発では既存の
    `.env`を読み込む。空値・空白だけの設定は未設定として扱い、認証を素通りさせない。
    """

    load_dotenv()
    password = os.getenv(ACCESS_PASSWORD_ENV)
    if password is None or not password.strip():
        return None
    return password


def _check_submitted_password() -> None:
    """フォーム送信時に照合し、パスワード入力値をすぐに消去する。"""

    submitted_password = st.session_state.get(PASSWORD_INPUT_STATE_KEY, "")
    expected_password = get_configured_access_password()

    if expected_password is None:
        st.session_state[AUTHENTICATED_STATE_KEY] = False
        st.session_state[AUTH_ERROR_STATE_KEY] = (
            f"アクセス用パスワードが設定されていません。"
            f"{ACCESS_PASSWORD_ENV}を設定してください。"
        )
    # compare_digestへUTF-8 bytesを渡し、日本語など非ASCII文字を含む入力にも対応する。
    elif isinstance(submitted_password, str) and hmac.compare_digest(
        submitted_password.encode("utf-8"), expected_password.encode("utf-8")
    ):
        st.session_state[AUTHENTICATED_STATE_KEY] = True
        st.session_state.pop(AUTH_ERROR_STATE_KEY, None)
    else:
        st.session_state[AUTHENTICATED_STATE_KEY] = False
        st.session_state[AUTH_ERROR_STATE_KEY] = "パスワードが一致しません。"

    # コールバックはWidget描画前に呼ばれるため、入力値を安全に空へ戻せる。
    st.session_state[PASSWORD_INPUT_STATE_KEY] = ""


def _logout() -> None:
    """会話のセッション状態を破棄し、認証画面に戻す。"""

    clear_chat_session()
    st.session_state[AUTHENTICATED_STATE_KEY] = False
    st.session_state.pop(AUTH_ERROR_STATE_KEY, None)
    st.session_state[PASSWORD_INPUT_STATE_KEY] = ""
