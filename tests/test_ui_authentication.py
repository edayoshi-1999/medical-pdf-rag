"""共通パスワードゲートの画面状態と副作用境界を確認するテスト。

Streamlit AppTestで未設定・誤入力・正入力・ログアウトを再現する。外部サービスは
呼ばず、未認証のままDB一覧などのRAG UIへ進まないことも確認する。
"""

from pathlib import Path
from uuid import uuid4

from streamlit.testing.v1 import AppTest

from medical_rag.models import ChatTurn
import medical_rag.ui.chat as chat
import medical_rag.ui.sidebar as sidebar
from medical_rag.ui.history import LoadedConversation, PendingTurn
from medical_rag.ui.state import (
    ACTIVE_KEY, LOADED_KEY, NEXT_SELECTION_KEY, PENDING_KEY, QUESTION_INPUT_KEY, SELECTION_KEY,
)
from medical_rag.ui.authentication import (
    AUTHENTICATED_STATE_KEY,
    LOGOUT_BUTTON_KEY,
    PASSWORD_INPUT_STATE_KEY,
)


APP_PATH = Path(__file__).parents[1] / "app.py"
TEST_PASSWORD = "local-test-passphrase-only"


def test_missing_password_fails_closed_before_rag_ui(monkeypatch) -> None:
    """設定値が空ならゲートを通さず、RAG UIやそのDB処理を呼ばない。"""

    # Arrange: Secret未設定を再現し、RAG UIが呼ばれたらテストを失敗させる。
    monkeypatch.setenv("APP_ACCESS_PASSWORD", "")

    def unexpected_rag_ui() -> None:
        raise AssertionError("未認証時にRAG UIが呼ばれた")

    monkeypatch.setattr(sidebar, "render_indexing_sidebar", unexpected_rag_ui)
    monkeypatch.setattr(chat, "render_question_area", unexpected_rag_ui)

    # Act: 起動する。`.env`を含め設定が空ならfail closedになる。
    app = AppTest.from_file(APP_PATH).run()

    # Assert: 設定エラーだけを出し、パスワード入力やRAG UIは表示しない。
    assert not app.exception
    assert any("APP_ACCESS_PASSWORD" in error.value for error in app.error)
    assert len(app.text_input) == 0
    assert len(app.file_uploader) == 0
    assert len(app.button) == 0


def test_wrong_password_is_rejected_and_input_is_cleared(monkeypatch) -> None:
    """誤った入力では拒否し、送信後に入力値をWidget状態から消去する。"""

    # Arrange: 有効な正解を設定し、ゲート画面を開く。
    monkeypatch.setenv("APP_ACCESS_PASSWORD", TEST_PASSWORD)
    app = AppTest.from_file(APP_PATH).run()
    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value("incorrect-passphrase")

    # Act: フォームを送信する。
    app.button[0].click().run()

    # Assert: エラーだけ表示し、RAG UIへ進まず、入力値も残らない。
    assert not app.exception
    assert any("一致しません" in error.value for error in app.error)
    assert len(app.file_uploader) == 0
    assert app.text_input(key=PASSWORD_INPUT_STATE_KEY).value == ""
    assert app.session_state[AUTHENTICATED_STATE_KEY] is False


def test_correct_password_opens_rag_ui_and_logout_closes_it(monkeypatch) -> None:
    """ログアウトするとゲートへ戻り、セッションの会話と未保存状態を破棄する。"""

    # Arrange: 有効な正解を設定し、未認証画面を表示する。
    monkeypatch.setenv("APP_ACCESS_PASSWORD", TEST_PASSWORD)
    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "0")
    # このテストは認証状態遷移だけを対象にし、DBの初回読み込みは実行しない。
    monkeypatch.setattr(sidebar, "load_documents_on_first_render", lambda: None)
    app = AppTest.from_file(APP_PATH).run()
    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value(TEST_PASSWORD)

    # Act 1: 正しい値を送信する。
    app.button[0].click().run()

    # Assert 1: RAG UIが表示され、パスワード文字列はWidget stateに残らない。
    assert not app.exception
    assert app.session_state[AUTHENTICATED_STATE_KEY] is True
    assert app.session_state[PASSWORD_INPUT_STATE_KEY] == ""
    assert len(app.file_uploader) == 1
    assert app.button(key="ask_button").label == "Ask"

    conversation_id, turn_id = uuid4(), uuid4()
    turn = ChatTurn("表示済みの質問", "表示済みの回答", [])
    chat_state = {
        "messages": [turn],
        SELECTION_KEY: conversation_id,
        ACTIVE_KEY: conversation_id,
        NEXT_SELECTION_KEY: conversation_id,
        PENDING_KEY: PendingTurn(conversation_id, turn_id, turn),
        LOADED_KEY: LoadedConversation(conversation_id, {turn_id: turn}),
    }
    for key, value in chat_state.items():
        app.session_state[key] = value
    app.text_input(key=QUESTION_INPUT_KEY).input("入力途中の質問")

    # Act 2: Sidebarのログアウトを押す。
    app.sidebar.button(key=LOGOUT_BUTTON_KEY).click().run()

    # Assert 2: 認証済み状態が解除され、RAG UIではなくゲートが表示される。
    assert not app.exception
    assert app.session_state[AUTHENTICATED_STATE_KEY] is False
    assert len(app.file_uploader) == 0
    assert app.text_input(key=PASSWORD_INPUT_STATE_KEY).label == "共通パスワード"
    assert all(key not in app.session_state for key in (*chat_state, QUESTION_INPUT_KEY))

    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value(TEST_PASSWORD)
    app.button[0].click().run()
    assert not app.exception
    assert app.text_input(key=QUESTION_INPUT_KEY).value == ""
    assert any("まだ質問されていません" in item.value for item in app.caption)


def test_password_with_non_ascii_characters_is_supported(monkeypatch) -> None:
    """UTF-8 bytesで照合し、日本語などを含む設定値でも例外にならないことを確認する。"""

    # Arrange: ASCII以外の文字を含むテスト専用パスワードを設定する。
    password = "面接デモ用-passphrase"
    monkeypatch.setenv("APP_ACCESS_PASSWORD", password)
    monkeypatch.setattr(sidebar, "load_documents_on_first_render", lambda: None)
    app = AppTest.from_file(APP_PATH).run()
    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value(password)

    # Act: Unicode文字を含む値でゲートを通過する。
    app.button[0].click().run()

    # Assert: 文字列比較の例外を起こさず、入力欄を消してRAG画面へ進む。
    assert not app.exception
    assert app.session_state[AUTHENTICATED_STATE_KEY] is True
    assert app.session_state[PASSWORD_INPUT_STATE_KEY] == ""
    assert len(app.file_uploader) == 1
