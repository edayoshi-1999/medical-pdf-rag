"""会話一覧の操作と、生成済みターンの保存・再試行を担当する。"""

import os
from collections import Counter
from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg
import streamlit as st

from medical_rag.config import ConfigurationError, figure_search_enabled, load_database_url
from medical_rag.models import ChatTurn
from medical_rag.storage.conversation_store import (
    list_conversations,
    load_conversation,
    save_turn,
)
from medical_rag.ui.state import (
    ACTIVE_KEY, LOADED_KEY, NEXT_SELECTION_KEY, PENDING_KEY, SELECTION_KEY,
)


@dataclass(frozen=True)
class LoadedConversation:
    """DBから取得済みの会話をID付きで保持し、読み込み障害時の表示に使う。"""

    conversation_id: UUID | None
    turns: dict[UUID, ChatTurn]


@dataclass(frozen=True)
class PendingTurn:
    """再試行でも同じIDを使えるよう、生成した内容と保存先を保持する。"""

    conversation_id: UUID
    turn_id: UUID
    turn: ChatTurn


def history_enabled() -> bool:
    """明示的に設定した環境だけでDB履歴を有効にする。"""

    return os.getenv("APP_CHAT_HISTORY_ENABLED") == "1"


def render_history_sidebar() -> tuple[list[ChatTurn] | None, bool]:
    """表示するターンと、新しい質問を受け付けられるかを返す。"""

    if not history_enabled():
        return None, True

    pending = st.session_state.get(PENDING_KEY)
    selected = st.session_state.get(SELECTION_KEY, st.session_state.get(ACTIVE_KEY))
    next_selection = st.session_state.get(NEXT_SELECTION_KEY)
    turns: dict[UUID, ChatTurn] = {}
    history_available = False
    with st.sidebar:
        st.subheader("保存済みの会話")
        try:
            with psycopg.connect(load_database_url()) as connection:
                conversations = list_conversations(connection)
                if next_selection in conversations:
                    st.session_state[SELECTION_KEY] = next_selection
                elif SELECTION_KEY not in st.session_state and selected in conversations:
                    # 一時的なDB障害でウィジェットが消えても、選択していた会話へ戻す。
                    st.session_state[SELECTION_KEY] = selected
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
                if selected is not None:
                    if figure_search_enabled():
                        turns = load_conversation(connection, selected, include_figures=True)
                    else:
                        turns = load_conversation(connection, selected)
        except (ConfigurationError, psycopg.Error):
            st.error("会話履歴を読み込めませんでした。再読み込みするまで新しい質問は送信できません。")
            st.button("会話履歴を再読み込み", key="history_reload")
            cached = st.session_state.get(LOADED_KEY)
            if cached is not None and cached.conversation_id == (next_selection or selected):
                turns = cached.turns
        else:
            history_available = True
            st.session_state[LOADED_KEY] = LoadedConversation(selected, turns)
            st.session_state.pop(NEXT_SELECTION_KEY, None)

    st.session_state[ACTIVE_KEY] = selected
    visible_turns = list(turns.values())
    if pending is not None and pending.turn_id not in turns:
        visible_turns.append(pending.turn)
    return visible_turns, history_available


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

    # 保存直後に読み込みが失敗しても、確定した回答まで同じ会話として表示する。
    cached = st.session_state.get(LOADED_KEY)
    turns = cached.turns.copy() if cached and cached.conversation_id == pending.conversation_id else {}
    turns.setdefault(pending.turn_id, pending.turn)
    st.session_state[LOADED_KEY] = LoadedConversation(pending.conversation_id, turns)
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
