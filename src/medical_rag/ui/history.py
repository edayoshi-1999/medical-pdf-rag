"""会話一覧の操作と、生成済みターンの保存・再試行を担当する。"""

import os
from collections import Counter
from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg
import streamlit as st

from medical_rag.config import ConfigurationError, load_database_url
from medical_rag.models import ChatTurn
from medical_rag.storage.conversation_store import (
    list_conversations,
    load_conversation,
    save_turn,
)


SELECTION_KEY = "history_conversation"
ACTIVE_KEY = "history_active_conversation"
NEXT_SELECTION_KEY = "history_next_conversation"
PENDING_KEY = "history_pending_turn"


@dataclass(frozen=True)
class PendingTurn:
    """再試行でも同じIDを使えるよう、生成した内容と保存先を保持する。"""

    conversation_id: UUID
    turn_id: UUID
    turn: ChatTurn


def history_enabled() -> bool:
    """明示的に設定した環境だけでDB履歴を有効にする。"""

    return os.getenv("APP_CHAT_HISTORY_ENABLED") == "1"


def render_history_sidebar() -> list[ChatTurn] | None:
    """選択された会話を復元する。機能が無効ならセッション表示へ委ねる。"""

    if not history_enabled():
        return None

    pending = st.session_state.get(PENDING_KEY)
    turns: dict[UUID, ChatTurn] = {}
    with st.sidebar:
        st.subheader("保存済みの会話")
        try:
            with psycopg.connect(load_database_url()) as connection:
                conversations = list_conversations(connection)
                next_selection = st.session_state.get(NEXT_SELECTION_KEY)
                if next_selection in conversations:
                    st.session_state[SELECTION_KEY] = next_selection
                    del st.session_state[NEXT_SELECTION_KEY]
                elif SELECTION_KEY not in st.session_state:
                    # 一時的なDB障害でウィジェットが消えても、表示中の会話を復元する。
                    active = st.session_state.get(ACTIVE_KEY)
                    if active in conversations:
                        st.session_state[SELECTION_KEY] = active
                # Streamlitは表示ラベルで選択肢を照合するため、同じ表題を区別する。
                prefixes = Counter(item.hex[:8] for item in conversations)
                labels = {}
                for item, title in conversations.items():
                    prefix = item.hex[:8]
                    if prefixes[prefix] > 1:
                        prefix = item.hex
                    labels[item] = f"[{prefix}] {title}"
                selected = st.selectbox(
                    "会話を選択",
                    options=[None, *conversations],
                    format_func=lambda item: labels.get(item, "新しい会話"),
                    key=SELECTION_KEY,
                    disabled=pending is not None,
                )
                st.session_state[ACTIVE_KEY] = selected
                if selected is not None:
                    turns = load_conversation(connection, selected)
        except (ConfigurationError, psycopg.Error):
            st.error("会話履歴を読み込めませんでした。")

    if pending is not None and pending.turn_id not in turns:
        turns[pending.turn_id] = pending.turn
    return list(turns.values())


def queue_turn(turn: ChatTurn) -> None:
    """生成済みターンに保存先とIDを割り当て、最初の保存を試みる。"""

    conversation_id = st.session_state.get(ACTIVE_KEY) or uuid4()
    st.session_state[PENDING_KEY] = PendingTurn(conversation_id, uuid4(), turn)
    save_pending_turn()


def save_pending_turn() -> None:
    """保留中のターンだけを保存し、成功したらその会話を開く。"""

    pending = st.session_state[PENDING_KEY]
    try:
        with psycopg.connect(load_database_url()) as connection:
            save_turn(connection, pending.conversation_id, pending.turn_id, pending.turn)
    except (ConfigurationError, psycopg.Error):
        # 質問・接続情報を含み得るDB例外の代わりに、画面には固定文言を出す。
        return

    st.session_state[NEXT_SELECTION_KEY] = pending.conversation_id
    del st.session_state[PENDING_KEY]


def render_save_retry() -> bool:
    """未保存のターンがあれば再試行を受け付け、その間は次の質問を保留する。"""

    if not history_enabled() or st.session_state.get(PENDING_KEY) is None:
        return False

    st.warning("この回答はまだ保存できていません。")
    if st.button("会話の保存を再試行", key="history_save_retry"):
        save_pending_turn()
        st.rerun()
    return True
