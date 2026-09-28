"""Streamlit AppTestによるUIの最小スモークテスト。

通常のpytestでOpenAIやPostgreSQLを呼ばず、初期画面と入力ガードを確認する。
実際のDB・APIをつなぐ通し確認は手動Integrationとして別途行う。
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "app.py"


def test_app_renders_initial_widgets_without_external_services() -> None:
    """外部サービスへ接続せず、初期画面の主要ウィジェットが表示されることを確認する。"""

    # Arrange / Act: app.pyをAppTestで実行する。初期表示ではDB処理を実行しない設計。
    app = AppTest.from_file(APP_PATH).run()

    # Assert: PDF Upload、質問入力、Indexing、Askが存在し、未処理例外がない。
    assert not app.exception
    assert len(app.file_uploader) == 1
    assert app.text_input(key="question_input").label == "質問"
    assert app.button(key="index_button").label == "Indexingする"
    assert app.button(key="ask_button").label == "Ask"


def test_app_does_not_call_rag_before_document_is_indexed() -> None:
    """Indexing前のAskを画面で拒否し、外部APIやDB処理へ進まないことを確認する。"""

    # Arrange: 初期状態のStreamlitアプリを起動し、質問だけ入力する。
    app = AppTest.from_file(APP_PATH).run()
    app.text_input(key="question_input").input("資料について教えて")

    # Act: Indexing済みDocumentがない状態でAskを押す。
    app.button(key="ask_button").click().run()

    # Assert: 利用者へIndexingを促し、アプリ例外を発生させない。
    assert not app.exception
    assert any("先に" in warning.value for warning in app.warning)
