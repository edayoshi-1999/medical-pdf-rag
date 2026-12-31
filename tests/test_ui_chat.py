"""質問画面の表示補助に関するUnit Test。

外部APIやPostgreSQLには接続せず、Source本文を画面に表示する前の抜粋処理が
利用者にとって安全で読みやすい結果を返すことを確認する。
"""

from contextlib import nullcontext
from types import SimpleNamespace

import medical_rag.ui.chat as chat
from medical_rag.models import AnswerResult
from medical_rag.ui.chat import source_excerpt


def test_source_excerpt_strips_outer_whitespace() -> None:
    """Source本文の前後空白を取り除き、不要な余白を表示しないことを確認する。"""

    # Arrange: PDF抽出結果に表示上不要な前後の改行・空白がある本文を用意する。
    content = "\n  角化真珠の説明  \n"

    # Act: Source表示用の抜粋へ変換する。
    result = source_excerpt(content)

    # Assert: 本文の意味は保ちつつ、前後の空白だけが除去される。
    assert result == "角化真珠の説明"


def test_source_excerpt_truncates_long_content_with_marker() -> None:
    """長いSource本文を指定文字数で切り詰め、続きがあることを表示する。"""

    # Arrange: 表示上限を超える本文を用意する。
    content = "A" * 11

    # Act: 最大10文字のSource抜粋を作る。
    result = source_excerpt(content, max_characters=10)

    # Assert: 上限文字数と省略記号により、表示量を制御できている。
    assert result == "A" * 10 + "..."


def test_source_excerpt_keeps_short_content_unchanged() -> None:
    """上限以内のSource本文は、内容を省略せず表示することを確認する。"""

    # Arrange: 最大文字数以内の本文を用意する。
    content = "短い本文"

    # Act: Source表示用の抜粋へ変換する。
    result = source_excerpt(content, max_characters=10)

    # Assert: 不要な省略記号を付けず、本文をそのまま返す。
    assert result == content


def test_handle_question_reruns_after_adding_successful_turn(monkeypatch) -> None:
    """成功した回答を会話へ追加した後、画面再描画を要求することを確認する。

    ``render_conversation``は質問入力より先に実行されるため、再実行しないと
    追加直後の会話がその画面更新へ反映されない。この回帰を外部APIなしで検証する。
    """

    # Arrange: 外部API・DBとStreamlitの表示処理をfakeへ置き換える。
    # 本文検索だけをスタブ化するため、開発環境のFigure設定から分離する。
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "0")
    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "0")
    fake_state = SimpleNamespace(indexed_documents=[object()], messages=[])
    rerun_called = False

    def fake_rerun() -> None:
        nonlocal rerun_called
        rerun_called = True

    monkeypatch.setattr(chat.st, "session_state", fake_state)
    monkeypatch.setattr(chat.st, "spinner", lambda _message: nullcontext())
    monkeypatch.setattr(chat.st, "rerun", fake_rerun)
    monkeypatch.setattr(chat, "load_settings", lambda: SimpleNamespace(
        database_url="postgresql://test",
        openai_embedding_model="test-embedding",
        openai_chat_model="test-chat",
        embedding_dimensions=3,
    ))
    monkeypatch.setattr(chat, "OpenAI", lambda: object())
    monkeypatch.setattr(chat, "connect_database", lambda _url: nullcontext(object()))
    monkeypatch.setattr(chat, "retrieve", lambda *_args, **_kwargs: [])
    expected = AnswerResult(
        answer="資料中に十分な情報がありません。",
        sources=[],
        model=None,
        response_id=None,
    )
    monkeypatch.setattr(chat, "generate_answer", lambda *_args, **_kwargs: expected)

    # Act: Indexing済みDocumentがある状態で質問処理を成功させる。
    chat.handle_question("質問")

    # Assert: 会話追加と、追加内容を表示するための再実行要求が行われる。
    assert len(fake_state.messages) == 1
    assert fake_state.messages[0].answer == expected.answer
    assert rerun_called is True


def test_operation_error_log_omits_database_exception_details(monkeypatch, caplog):
    """画像保存のDBエラーに行データや接続情報が含まれてもログへ漏れない。"""

    from medical_rag.ui import feedback

    notices = []
    monkeypatch.setattr(feedback.st, "error", notices.append)
    try:
        raise RuntimeError("画像の行データを表すテスト文字列")
    except RuntimeError:
        feedback.show_safe_error("保存に失敗しました。")
    assert notices == ["保存に失敗しました。"]
    assert "RuntimeError" in caplog.text
    assert "画像の行データを表すテスト文字列" not in caplog.text
