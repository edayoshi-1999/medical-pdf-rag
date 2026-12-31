"""SidebarのDocument一覧読み込みに関するUnit Test。

DBへ実接続せず、初回表示時の自動読み込みと、同じセッションで不要な再読み込みを
行わない振る舞いを確認する。
"""

from contextlib import nullcontext
from types import SimpleNamespace

import medical_rag.ui.sidebar as sidebar


def test_load_documents_on_first_render_loads_once_per_session(monkeypatch) -> None:
    """初回だけDBから一覧を取得し、2回目の画面再実行では再取得しないことを確認する。"""

    # Arrange: DB一覧取得を呼び出し回数付きのfakeへ置き換える。
    fake_state = SimpleNamespace(indexed_documents=[], documents_loaded=False)
    documents = [SimpleNamespace(filename="pathology.pdf")]
    list_documents_calls = 0

    def fake_list_documents(_connection):
        nonlocal list_documents_calls
        list_documents_calls += 1
        return documents

    monkeypatch.setattr(sidebar.st, "session_state", fake_state)
    monkeypatch.setattr(
        sidebar,
        "load_settings",
        lambda: SimpleNamespace(database_url="postgresql://test"),
    )
    monkeypatch.setattr(sidebar, "connect_database", lambda _url: nullcontext(object()))
    monkeypatch.setattr(sidebar, "list_documents", fake_list_documents)

    # Act: 初回表示と、同じセッションでの再表示を行う。
    sidebar.load_documents_on_first_render()
    sidebar.load_documents_on_first_render()

    # Assert: 一覧は初回に読み込まれ、DB問い合わせは1回だけである。
    assert fake_state.indexed_documents == documents
    assert fake_state.documents_loaded is True
    assert list_documents_calls == 1


def test_load_documents_retries_after_initial_failure(monkeypatch) -> None:
    """初回のDB取得に失敗した場合、次の再実行で再試行できることを確認する。"""

    # Arrange: 1回目だけDB取得に失敗し、2回目は一覧を返すfakeを用意する。
    fake_state = SimpleNamespace(indexed_documents=[], documents_loaded=False)
    documents = [SimpleNamespace(filename="respiratory.pdf")]
    attempts = 0

    def fake_list_documents(_connection):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary database failure")
        return documents

    monkeypatch.setattr(sidebar.st, "session_state", fake_state)
    monkeypatch.setattr(sidebar.st, "error", lambda _message: None)
    monkeypatch.setattr(
        sidebar,
        "load_settings",
        lambda: SimpleNamespace(database_url="postgresql://test"),
    )
    monkeypatch.setattr(sidebar, "connect_database", lambda _url: nullcontext(object()))
    monkeypatch.setattr(sidebar, "list_documents", fake_list_documents)

    # Act: 一度失敗した後、同じセッションで再び初回読み込み処理を行う。
    sidebar.load_documents_on_first_render()
    sidebar.load_documents_on_first_render()

    # Assert: 失敗時に完了扱いせず、2回目の試行で一覧を取得できる。
    assert fake_state.indexed_documents == documents
    assert fake_state.documents_loaded is True
    assert attempts == 2


def test_upload_warns_only_for_uncompared_pages(monkeypatch):
    """抽出器間の比較に失敗したページを利用者が原本で照合できる。"""
    from medical_rag.models import IndexingResult

    warnings = []
    settings = SimpleNamespace(
        database_url="unused", openai_embedding_model="offline", embedding_dimensions=1536,
    )
    monkeypatch.setattr(sidebar, "load_settings", lambda: settings)
    monkeypatch.setattr(sidebar, "OpenAI", object)
    monkeypatch.setattr(sidebar, "connect_database", lambda _url: nullcontext(object()))
    monkeypatch.setattr(sidebar, "list_documents", lambda _: [])
    monkeypatch.setattr(sidebar.st, "spinner", lambda _: nullcontext())
    monkeypatch.setattr(sidebar.st, "session_state", SimpleNamespace())
    monkeypatch.setattr(sidebar.st, "warning", warnings.append)
    monkeypatch.setattr(sidebar.st, "success", lambda _: None)
    upload = SimpleNamespace(name="report.pdf", getvalue=lambda: b"offline")
    for numbers in [(), (2, 5)]:
        result = IndexingResult(1, "report.pdf", "hash", 3, False, unverified_pages=numbers)
        monkeypatch.setattr(sidebar, "index_pdf", lambda *_a, **_kw: result)
        sidebar.handle_indexing(upload)
    assert len(warnings) == 1
    assert "2、5" in warnings[0] and "原本" in warnings[0]
