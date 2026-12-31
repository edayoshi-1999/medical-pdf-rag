"""隔離した評価用pgvectorで、接続先確認とアプリの登録・検索経路を検証する。"""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from medical_rag.application import indexing, retrieval
from medical_rag.evaluation import database, japanese_baseline, runner
from medical_rag.evaluation import __main__ as cli
from medical_rag.evaluation import text_experiment
from medical_rag.evaluation.dataset import Dataset
from medical_rag.external.embeddings import EmbeddingError, EmbeddingResult
from medical_rag.models import Chunk
from medical_rag.processing.chunking import PositionedChunk

pytestmark = pytest.mark.integration


@pytest.fixture
def isolated():
    """評価用の使い捨てクラスタでだけ実行し、DB変更は各検査の最後に戻す。"""
    if os.getenv("RUN_EVALUATION_INTEGRATION") != "1":
        pytest.skip("専用の評価DBを明示したときだけ実行する")
    normal = os.environ["DATABASE_URL"]
    with database.evaluation_database(normal):
        pass
    return normal


def test_reject_alias_and_unknown_identity(isolated, monkeypatch):
    """接続オプションの違いで同一DB判定をすり抜けず、準備時のID不一致でも停止する。"""
    url = os.environ["EVALUATION_DATABASE_URL"]
    with pytest.raises(ValueError), database.evaluation_database(make_conninfo(url, application_name="alias")):
        pytest.fail("通常DBを使用")
    monkeypatch.setenv("EVALUATION_DATABASE_ID", "unknown/db")
    with pytest.raises(ValueError), database.evaluation_database(isolated):
        pytest.fail("異なる接続先を使用")


def test_cli_lock_rejects_second_connection_until_first_closes(
    isolated, monkeypatch, tmp_path, capsys,
):
    """読取トランザクション終了後も別接続を拒否し、切断後には再取得できる。"""
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluation", "--dataset", ".", "--pdf-dir", ".", "--real-api", "--output", str(output),
    ])
    monkeypatch.setattr(cli, "load_dataset", lambda *_: object())
    monkeypatch.setattr(cli, "load_settings", lambda: SimpleNamespace(database_url=isolated))
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "1")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(cli, "OpenAI", lambda: pytest.fail("ロック中にAPI利用へ進みました"))
    monkeypatch.setattr(cli, "run", lambda *a: pytest.fail("ロック中に登録へ進みました"))

    with database.evaluation_database(isolated) as first:
        first.execute("SELECT 1")
        first.commit()
        with pytest.raises(ValueError, match="評価DBが使用中"):
            with database.evaluation_database(isolated):
                pytest.fail("ロック中に接続が許可されました")
        assert cli.main() == 1
        assert "専用DBの識別と空状態の確認で中断" in capsys.readouterr().err
        assert not output.exists()

    with database.evaluation_database(isolated) as next_connection:
        assert next_connection.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.parametrize("table", database.TABLES)
def test_reject_residual_rows(isolated, table):
    """各テーブルに1行でもあれば止まり、元のデータを自動削除しない。"""
    with psycopg.connect(os.environ["EVALUATION_DATABASE_URL"]) as conn:
        with conn.transaction(force_rollback=True):
            conn.execute("SET LOCAL search_path TO pg_temp")
            for name in database.TABLES:
                conn.execute(sql.SQL("CREATE TEMP TABLE {} (i int)").format(sql.Identifier(name)))
            relation = sql.Identifier(table)
            conn.execute(sql.SQL("INSERT INTO {} VALUES (1)").format(relation))
            with pytest.raises(ValueError, match="空"):
                database._check_tables(conn)
            assert conn.execute(sql.SQL("SELECT i FROM {}").format(relation)).fetchone() == (1,)


def test_registration_and_report(isolated, monkeypatch, tmp_path):
    """疑似Embeddingで実際の登録・順位照合・保存を通し、同名PDFの資料を区別する。"""
    data = Path("samples/medical_rag_test_3pages.pdf").read_bytes()
    files = {"A": data, "B": data + b"\n"}
    hashes = {k: sha256(v).hexdigest() for k, v in files.items()}
    questions = json.loads(Path("evaluation/v1/questions.json").read_text())[:1]
    dataset = Dataset("test", "local", hashes, files, questions)
    monkeypatch.setattr(cli, "load_dataset", lambda *_: dataset)
    monkeypatch.setattr(cli, "OpenAI", lambda: nullcontext(object()))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "offline")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "offline")
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "1")

    def embed(texts, **kwargs):
        return EmbeddingResult([[1.0] + [0.0] * 1535] * len(texts), "offline", 0)

    monkeypatch.setattr(indexing, "embed_texts", embed)
    monkeypatch.setattr(retrieval, "embed_texts", embed)
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["evaluation", "--dataset", ".", "--pdf-dir", ".",
                                     "--real-api", "--output", str(report)])
    with database.evaluation_database(isolated) as conn:
        with conn.transaction(force_rollback=True):
            monkeypatch.setattr(cli, "evaluation_database", lambda _: nullcontext(conn))
            assert cli.main() == 0
            conn.execute("UPDATE documents SET filename='same.pdf'")
            docs, _, _, count = runner._inventory(conn, dataset)
            assert set(docs.values()) == {"A", "B"} and count > 0
    result = json.loads(report.read_text())
    assert result["comparable"] and result["summary"]["questions"] == 1
    assert "dummy" not in report.read_text()


@pytest.mark.parametrize("fail_second", [False, True])
def test_text_experiment_reindexes_and_rolls_back_each_setting(isolated, monkeypatch, tmp_path, fail_second):
    """異なる分割条件で同じ文書を新規登録でき、条件間と終了時に索引が混ざらない。"""
    pdf = Path("samples/medical_rag_test_3pages.pdf").read_bytes()
    dataset = Dataset("test", "local", {"A": sha256(pdf).hexdigest()}, {"A": pdf}, [{
        "id": "t01", "target": "text", "question": "短い質問", "match_policy": "any",
        "expected": [{"doc": "A", "page": 1, "reason": "人工PDFの1ページ目"}],
    }])
    monkeypatch.setattr(text_experiment, "SETTINGS", ((20, 0), (50, 10)))
    calls = []

    def embed(texts, **kwargs):
        calls.append(len(texts))
        if fail_second and len(calls) == 3:
            raise RuntimeError("2条件目のEmbedding障害")
        return EmbeddingResult([[1.0] + [0.0] * 1535 for _ in texts], "offline", 0)

    monkeypatch.setattr(text_experiment, "embed_texts", embed)
    settings = SimpleNamespace(openai_embedding_model="offline", embedding_dimensions=1536)
    path = tmp_path / "checkpoint.json"
    with database.evaluation_database(isolated) as connection:
        def run():
            return text_experiment.run(
                dataset, {}, connection, object(), settings, save=lambda result: cli.save_report(path, result),
            )

        if fail_second:
            with pytest.raises(RuntimeError, match="2条件目"):
                run()
        else:
            run()
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    report = json.loads(path.read_text())
    assert report["comparable"] is not fail_second
    assert report["planned_conditions"] == 2
    if fail_second:
        assert len(report["conditions"]) == 1
        assert report["conditions"][0]["chunk_size"] == 20
        return
    small, large = report["conditions"]
    assert small["chunk_count"] > large["chunk_count"]
    assert calls == [1, small["chunk_count"], large["chunk_count"]]
    assert all(c["summary"]["20"]["hit_rate"] == 1 for c in (small, large))


@pytest.mark.parametrize(
    ("failure", "stage", "embedding_calls"),
    [
        ("embedding", "Embeddingで中断", 2),
        ("registration", "VectorStoreError", 2),
        ("save", "結果保存で中断", 3),
    ],
)
def test_japanese_cli_rolls_back_failed_runs(
    isolated, monkeypatch, tmp_path, capsys, failure, stage, embedding_calls,
):
    """2本目以降の失敗で最初の登録も戻り、出力を残さず同じ評価DBを再利用できる。"""
    normal = make_conninfo(isolated, options="-c default_transaction_read_only=on")
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--pdf-dir", ".", "--real-api", "--output", str(output),
    ])
    monkeypatch.setattr(japanese_baseline, "load_dotenv", lambda: None)
    monkeypatch.setattr(japanese_baseline, "load_database_url", lambda: normal)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(japanese_baseline, "OpenAI", nullcontext)
    monkeypatch.setattr(japanese_baseline, "collect_provenance", lambda *_: {})

    docs = {doc: {"sha256": sha256(doc.encode()).hexdigest()} for doc in ("A", "B")}
    manifest = {"documents": docs, "questions_sha256": "fixture"}
    questions = [{
        "id": "j01", "question": "テスト", "category": "single",
        "expected": [{"any_of": [{"doc": "A", "page": 1}]}],
    }]
    audit = dict.fromkeys(("loader_version", "pypdf", "pdfium", "pdfium_engine", "pages"))
    chunks = {
        doc: [PositionedChunk(Chunk(page, i, "本文", 3), 0, 6) for i in range(3)]
        for doc, page in [("A", 1), ("B", 0 if failure == "registration" else 1)]
    }
    positions = {
        (doc, p.chunk.page_number, p.chunk.chunk_index): (0, 6)
        for doc, items in chunks.items() for p in items
    }
    facts = {"j01": [[(("A", 1), [(0, 6)])]]}
    monkeypatch.setattr(
        japanese_baseline, "prepare",
        lambda *_: (manifest, questions, audit, facts, chunks, positions),
    )
    calls = []

    def embed(texts, *, client, model, expected_dimensions):
        calls.append(len(texts))
        if failure == "embedding" and len(calls) == 2:
            raise EmbeddingError("2本目の障害")
        return EmbeddingResult([[1.0] + [0.0] * (expected_dimensions - 1)] * len(texts), model, 0)

    monkeypatch.setattr(japanese_baseline, "embed_texts", embed)
    if failure == "save":
        def fail_replace(path, target):
            assert target == output and path.stat().st_size > 0
            raise OSError("結果ファイルの置換に失敗")

        monkeypatch.setattr(Path, "replace", fail_replace)

    with psycopg.connect(normal) as connection:
        before = connection.execute("SELECT id, file_hash FROM documents ORDER BY id").fetchall()
    assert japanese_baseline.main() == 1
    assert stage in capsys.readouterr().err
    assert len(calls) == embedding_calls
    assert list(tmp_path.iterdir()) == []
    with database.evaluation_database(normal) as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
    with psycopg.connect(normal) as connection:
        assert connection.execute("SELECT id, file_hash FROM documents ORDER BY id").fetchall() == before


def test_japanese_cli_db_rejection_precedes_api(isolated, monkeypatch, tmp_path):
    """評価クラスタのIDが異なる場合は、予約した出力を消してAPIへ進まない。"""
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--pdf-dir", ".", "--real-api", "--output", str(output),
    ])
    monkeypatch.setattr(japanese_baseline, "load_dotenv", lambda: None)
    monkeypatch.setattr(japanese_baseline, "load_database_url", lambda: isolated)
    monkeypatch.setattr(japanese_baseline, "prepare", lambda *_: ())
    monkeypatch.setattr(japanese_baseline, "collect_provenance", lambda *_: {})
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("EVALUATION_DATABASE_ID", "invalid/db")
    monkeypatch.setattr(japanese_baseline, "OpenAI", lambda: pytest.fail("API接続"))
    assert japanese_baseline.main() == 1
    assert not output.exists()
