"""Streamlit AppTestによるアプリ画面のスモークテスト。

共通パスワードを通過した後に従来のRAG UIが表示されることと、Indexing前の質問を
画面で拒否することを確認する。DB・OpenAIの実通信は行わない。
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from medical_rag.ui.authentication import PASSWORD_INPUT_STATE_KEY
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
    app = _open_authenticated_app(monkeypatch)
    app.text_input(key="question_input").input("資料について教えて")

    # Act: Indexing済みDocumentがない状態でAskを押す。
    app.button(key="ask_button").click().run()

    # Assert: 利用者へIndexingを促し、RAGの処理は呼び出されない。
    assert not app.exception
    assert any("先に" in warning.value for warning in app.warning)
