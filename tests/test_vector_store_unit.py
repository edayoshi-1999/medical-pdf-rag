"""Document一覧取得のUnit Test。

PostgreSQLそのものではなくcursorの境界をfakeに置き換え、一覧へ必要なmetadataが
DocumentSummaryへ変換されることを確認する。実際のSQLやJOINの動作はIntegration Testで
確認する。
"""

from types import SimpleNamespace

from medical_rag.models import DocumentSummary
from medical_rag.storage.vector_store import list_documents


class FakeCursor:
    """Document一覧の行を固定値で返すcursor fake。"""

    def __init__(self, rows):
        self.rows = rows
        self.query: str | None = None

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        return False

    def execute(self, query: str):
        """SQLを記録して、このテスト専用の行を返す。"""

        self.query = query
        return SimpleNamespace(fetchall=lambda: self.rows)


class FakeConnection:
    """list_documentsが必要とするtransactionとcursorだけを持つDB fake。"""

    def __init__(self, rows):
        self.cursor_instance = FakeCursor(rows)

    def transaction(self):
        return self

    def cursor(self):
        return self.cursor_instance

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        return False


def test_list_documents_returns_summary_in_database_order() -> None:
    """DB行をfilename・登録日時・Chunk数を持つDocumentSummaryへ変換することを確認する。"""

    # Arrange: PostgreSQLが並び替え済みの行を返した状態を作る。
    connection = FakeConnection(
        [
            (2, "new.pdf", "2026-09-13 10:00:00+09:00", 4),
            (1, "old.pdf", "2026-09-12 10:00:00+09:00", 2),
        ]
    )

    # Act: 登録済みDocument一覧を取得する。
    documents = list_documents(connection)

    # Assert: 画面表示に必要な値が失われず、SQLも一覧取得用になっている。
    assert documents == [
        DocumentSummary(2, "new.pdf", "2026-09-13 10:00:00+09:00", 4),
        DocumentSummary(1, "old.pdf", "2026-09-12 10:00:00+09:00", 2),
    ]
    assert connection.cursor_instance.query is not None
    assert "LEFT JOIN chunks" in connection.cursor_instance.query
    assert "ORDER BY d.created_at DESC" in connection.cursor_instance.query
