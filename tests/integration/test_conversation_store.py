"""明示実行時にPostgreSQLで会話の保存・復元とロールバックを確認する。"""

import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
import pytest

from medical_rag.models import ChatTurn, RetrievedChunk
from medical_rag.storage.conversation_store import list_conversations, load_conversation, save_turn


pytestmark = pytest.mark.integration
MIGRATION = Path(__file__).parents[2] / "sql" / "002_conversation_history.sql"


@pytest.fixture
def history_database():
    """既存テーブルに触れないよう、テスト専用schemaを作って接続方法を返す。"""

    if os.getenv("RUN_DB_INTEGRATION") != "1":
        pytest.skip("RUN_DB_INTEGRATION=1 is required")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL is required")

    schema = f"history_test_{uuid4().hex}"
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with psycopg.connect(database_url, options=f"-c search_path={schema}",
                                 autocommit=True) as connection:
                migration = MIGRATION.read_text(encoding="utf-8")
                connection.execute(migration)
                # 既存環境でも同じSQLを再適用できることを確認する。
                connection.execute(migration)
            yield database_url, schema
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_conversation_restores_turns_and_ordered_sources_after_reconnect(history_database):
    """再接続後も会話単位で復元し、同じIDの再保存で最初の内容を維持する。"""

    database_url, schema = history_database
    first_id, second_id, turn_id, followup_id = (uuid4() for _ in range(4))
    source = RetrievedChunk(17, "a.pdf", 5, 2, "当時の抜粋", 40, 0.11)
    first = ChatTurn("最初の質問", "最初の回答", [
        source, replace(source, filename="b.pdf", page_number=2),
    ])
    conflicting = ChatTurn("異なる質問", "異なる回答", [])
    followup = ChatTurn("次の質問", "出典がない回答", [])
    other = ChatTurn("別の会話", "別の回答", [])

    with psycopg.connect(database_url, options=f"-c search_path={schema}") as connection:
        save_turn(connection, first_id, turn_id, first)
        save_turn(connection, first_id, turn_id, first)
        save_turn(connection, first_id, turn_id, conflicting)
        save_turn(connection, first_id, followup_id, followup)
        save_turn(connection, second_id, uuid4(), other)

    with psycopg.connect(database_url, options=f"-c search_path={schema}") as connection:
        assert list(list_conversations(connection).items()) == [
            (second_id, "別の会話"), (first_id, "最初の質問"),
        ]
        assert list(load_conversation(connection, first_id).items()) == [
            (turn_id, first), (followup_id, followup),
        ]


def test_source_failure_rolls_back_the_whole_turn(history_database):
    """出典の書き込みで制約違反になっても、会話や質問・回答が部分保存されない。"""

    database_url, schema = history_database
    conversation_id, turn_id = uuid4(), uuid4()
    source = RetrievedChunk(17, "a.pdf", 0, 0, "抜粋", 40, 0.11)
    invalid = ChatTurn("質問", "回答", [source])
    valid = replace(invalid, sources=[replace(source, page_number=1)])

    with psycopg.connect(database_url, options=f"-c search_path={schema}") as connection:
        with pytest.raises(psycopg.errors.CheckViolation):
            save_turn(connection, conversation_id, turn_id, invalid)
        assert list_conversations(connection) == {}
        save_turn(connection, conversation_id, turn_id, valid)
        assert load_conversation(connection, conversation_id) == {turn_id: valid}
