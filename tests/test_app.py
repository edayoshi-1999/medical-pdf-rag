"""Streamlit AppTestによるアプリ画面のスモークテスト。

共通パスワードを通過した後に従来のRAG UIが表示されることと、Indexing前の質問を
画面で拒否することを確認する。DB・OpenAIの実通信は行わない。
"""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
from streamlit.testing.v1 import AppTest

from medical_rag.models import AnswerResult, ChatTurn, DocumentSummary, RetrievedChunk
from medical_rag.ui.authentication import PASSWORD_INPUT_STATE_KEY
import medical_rag.ui.chat as chat
import medical_rag.ui.history as history
import medical_rag.ui.sidebar as sidebar


APP_PATH = Path(__file__).parents[1] / "app.py"
TEST_PASSWORD = "local-test-passphrase-only"


def _open_authenticated_app(monkeypatch) -> AppTest:
    """テスト用パスワードを設定し、RAG画面まで進んだAppTestを返す。"""

    monkeypatch.setenv("APP_ACCESS_PASSWORD", TEST_PASSWORD)
    # DB初回一覧取得はこの画面スモークテストの対象外なので、外部接続を避ける。
    monkeypatch.setattr(sidebar, "load_documents_on_first_render", lambda: None)
    app = AppTest.from_file(APP_PATH).run()
    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value(TEST_PASSWORD)
    app.button[0].click().run()
    return app


def test_app_renders_rag_widgets_after_correct_access_password(monkeypatch) -> None:
    """正しい共通パスワードを入力すると、従来のRAG画面へ進めることを確認する。"""

    # Arrange / Act: テスト用の認証情報でゲートを通過する。
    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "0")
    app = _open_authenticated_app(monkeypatch)

    # Assert: Upload、質問、Indexing、Askが表示され、アプリ例外がない。
    assert not app.exception
    assert len(app.file_uploader) == 1
    assert app.text_input(key="question_input").label == "質問"
    assert app.button(key="index_button").label == "Indexingする"
    assert app.button(key="ask_button").label == "Ask"
    assert app.session_state[PASSWORD_INPUT_STATE_KEY] == ""


def test_app_does_not_call_rag_before_document_is_indexed(monkeypatch) -> None:
    """認証後でもIndexing前のAskは拒否し、RAG処理へ進まないことを確認する。"""

    # Arrange: 認証済みのアプリを作り、質問だけを入力する。
    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "0")
    app = _open_authenticated_app(monkeypatch)
    app.text_input(key="question_input").input("資料について教えて")

    # Act: Indexing済みDocumentがない状態でAskを押す。
    app.button(key="ask_button").click().run()

    # Assert: 利用者へIndexingを促し、RAGの処理は呼び出されない。
    assert not app.exception
    assert any("先に" in warning.value for warning in app.warning)


def test_history_retries_without_generation_and_restores_in_new_session(monkeypatch) -> None:
    """生成済み回答を保存だけ再試行し、新しい画面セッションで出典まで復元する。"""

    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "1")
    # 本文検索だけをスタブ化するため、開発環境のFigure設定から分離する。
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "0")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(
        history, "psycopg",
        SimpleNamespace(connect=lambda _url: nullcontext(object()), Error=psycopg.Error),
    )
    monkeypatch.setattr(chat, "connect_database", lambda _url: nullcontext(object()))
    monkeypatch.setattr(chat, "OpenAI", lambda: object())
    monkeypatch.setattr(chat, "load_settings", lambda: SimpleNamespace(
        database_url="postgresql://test",
        openai_embedding_model="test-embedding",
        openai_chat_model="test-chat",
        embedding_dimensions=3,
    ))
    source = RetrievedChunk(1, "sample.pdf", 2, 0, "本文" * 300, 200, 0.14)
    retrieve = Mock(return_value=[source])
    generate = Mock(return_value=AnswerResult("保存する回答", [source], None, None))
    monkeypatch.setattr(chat, "retrieve", retrieve)
    monkeypatch.setattr(chat, "generate_answer", generate)
    saved = {}
    attempts = []

    def save(_connection, conversation_id, turn_id, turn):
        attempts.append((conversation_id, turn_id))
        if len(attempts) == 1:
            raise psycopg.OperationalError("接続が中断された")
        saved.setdefault(conversation_id, {})[turn_id] = turn

    monkeypatch.setattr(history, "save_turn", save)
    def list_saved(_connection):
        return {conversation_id: "最初の質問" for conversation_id in saved}

    list_conversations = Mock(side_effect=list_saved)
    monkeypatch.setattr(history, "list_conversations", list_conversations)
    monkeypatch.setattr(
        history, "load_conversation",
        lambda _connection, conversation_id: saved[conversation_id],
    )

    app = _open_authenticated_app(monkeypatch)
    app.session_state["indexed_documents"] = [DocumentSummary(1, "sample.pdf", "", 1)]
    app.text_input(key="question_input").input("最初の質問")
    app.button(key="ask_button").click().run()

    assert not app.exception
    assert any("保存する回答" in item.value for item in app.markdown)
    assert any("まだ保存できていません" in item.value for item in app.warning)
    assert any("未保存の会話は破棄" in item.value for item in app.caption)

    # 読み込みが失敗しても、保存先が決まっている未保存ターンは再試行できる。
    list_conversations.side_effect = psycopg.OperationalError
    app.button(key="history_save_retry").click().run()
    assert not app.exception
    assert attempts[0] == attempts[1]
    assert not app.warning
    assert any("保存する回答" in item.value for item in app.markdown)
    assert app.button(key="ask_button").disabled

    list_conversations.side_effect = list_saved
    app.button(key="history_reload").click().run()
    assert app.selectbox(key=history.SELECTION_KEY).value == attempts[0][0]

    # 同じ表題の別会話があっても選択肢が混同されない。
    saved[uuid4()] = {uuid4(): ChatTurn("最初の質問", "別の回答", [])}
    reopened = _open_authenticated_app(monkeypatch)
    selector = reopened.selectbox(key=history.SELECTION_KEY)
    assert len(set(selector.options)) == 3
    selector.select(attempts[0][0]).run()
    assert not reopened.exception
    assert any("保存する回答" in item.value for item in reopened.markdown)
    assert any("sample.pdf / p.2" in item.label for item in reopened.expander)
    assert len(next(iter(saved[attempts[0][0]].values())).sources[0].content) == 503
    assert retrieve.call_count == generate.call_count == 1


def test_history_read_failure_keeps_matching_cache_and_blocks_questions(monkeypatch) -> None:
    """DB障害中は同じ会話だけをキャッシュで表示し、送信を止めて復旧後に再開する。"""

    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "1")
    # 本文検索だけをスタブ化するため、開発環境のFigure設定から分離する。
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "0")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    monkeypatch.setattr(
        history, "psycopg",
        SimpleNamespace(connect=lambda _url: nullcontext(object()), Error=psycopg.Error),
    )
    first_id, second_id = uuid4(), uuid4()
    conversations = {first_id: "会話A", second_id: "会話B"}
    answers = {
        first_id: {uuid4(): ChatTurn("質問A", "保存済みの回答A", [])},
        second_id: {uuid4(): ChatTurn("質問B", "保存済みの回答B", [])},
    }
    list_history = Mock(return_value=conversations)
    load_history = Mock(side_effect=lambda _connection, item: answers[item])
    ask = Mock()
    monkeypatch.setattr(history, "list_conversations", list_history)
    monkeypatch.setattr(history, "load_conversation", load_history)
    monkeypatch.setattr(chat, "handle_question", ask)

    app = _open_authenticated_app(monkeypatch)
    app.selectbox(key=history.SELECTION_KEY).select(first_id).run()
    assert any("保存済みの回答A" in item.value for item in app.markdown)

    # Askのイベントを受け取った再実行で接続が切れても、検索や保存を開始しない。
    app.text_input(key="question_input").input("次の質問")
    list_history.side_effect = psycopg.OperationalError
    app.button(key="ask_button").click().run()
    assert not app.exception
    assert any("会話履歴を読み込めませんでした" in item.value for item in app.error)
    assert any("保存済みの回答A" in item.value for item in app.markdown)
    assert app.button(key="ask_button").disabled
    ask.assert_not_called()

    list_history.side_effect = None
    app.button(key="history_reload").click().run()
    assert app.selectbox(key=history.SELECTION_KEY).value == first_id
    assert not app.button(key="ask_button").disabled

    # 別の会話へ切り替える際、前の会話のキャッシュを新しい会話の内容として出さない。
    load_history.side_effect = psycopg.OperationalError
    app.selectbox(key=history.SELECTION_KEY).select(second_id).run()
    assert not app.exception
    assert not any("保存済みの回答A" in item.value for item in app.markdown)
    assert not any("まだ質問されていません" in item.value for item in app.caption)
    assert app.button(key="ask_button").disabled

    load_history.side_effect = lambda _connection, item: answers[item]
    app.button(key="history_reload").click().run()
    assert app.selectbox(key=history.SELECTION_KEY).value == second_id
    assert any("保存済みの回答B" in item.value for item in app.markdown)
    app.text_input(key="question_input").input("復旧後の質問")
    app.button(key="ask_button").click().run()
    ask.assert_called_once_with("復旧後の質問")


def test_figure_candidates_explain_their_role_and_relevance(monkeypatch):
    """回答と一緒に表示する関連候補の用途と、無関係な図が出る可能性を明記する。"""

    from medical_rag.models import FigureSource

    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "0")
    app = _open_authenticated_app(monkeypatch)
    figure = FigureSource(None, "sample.pdf", 1, "図1", "図1 説明", 0.8)
    app.session_state["messages"] = [ChatTurn("質問", "回答", [], [figure])]

    app.run()

    assert not app.exception
    assert any("回答の根拠は本文のみ" in item.value and "無関係" in item.value for item in app.caption)
    assert any(item.value == figure.caption for item in app.text)
