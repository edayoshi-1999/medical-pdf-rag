"""通常DBは識別にだけ使い、新しく準備した評価DBの登録用接続を検査する。"""

from contextlib import contextmanager
import os

import psycopg
from psycopg import sql
from pgvector.psycopg import register_vector

TABLES = ("documents", "chunks", "figures", "conversations", "messages", "message_sources")


def _identity(connection: psycopg.Connection) -> str:
    """接続表記に依存しないよう、接続したサーバーからクラスタIDとDB名を得る。"""
    with connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        cluster, name = connection.execute(
            "SELECT system_identifier, current_database() FROM pg_catalog.pg_control_system()"
        ).fetchone()
        if not cluster or not name:
            raise ValueError("DBを識別できません")
        return f"{cluster}/{name}"


def _check_empty(connection: psycopg.Connection) -> None:
    """同じ評価CLIの同時起動を防ぎ、履歴を含む残存行やテーブル欠落で止める。"""
    with connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        if not connection.execute("SELECT pg_try_advisory_lock(54005)").fetchone()[0]:
            raise ValueError("評価DBが使用中です")
        _check_tables(connection)


def _check_tables(connection: psycopg.Connection) -> None:
    """登録と同じ検索パスで、全対象の空状態を検査する。"""
    for name in TABLES:
        query = sql.SQL("SELECT EXISTS(SELECT FROM {})").format(sql.Identifier(name))
        if connection.execute(query).fetchone()[0]:
            raise ValueError("空の評価DBを用意してください")


@contextmanager
def evaluation_database(normal_url: str):
    """専用接続を識別・検査し、そのセッションを全問の終了まで占有する。"""
    url = os.environ["EVALUATION_DATABASE_URL"].strip()
    expected = os.environ["EVALUATION_DATABASE_ID"].strip()
    if not normal_url.strip() or not url or not expected:
        raise ValueError("接続先の設定が必要です")
    with psycopg.connect(normal_url, connect_timeout=5) as normal:
        original = _identity(normal)
    with psycopg.connect(url, connect_timeout=5) as connection:
        actual = _identity(connection)
        if actual != expected or actual.split("/")[0] == original.split("/")[0]:
            raise ValueError("評価専用クラスタを確認できません")
        with connection.transaction():
            connection.execute("SET search_path TO public, pg_temp")
        _check_empty(connection)
        register_vector(connection)
        connection.commit()
        yield connection
