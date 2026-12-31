"""分離したPostgreSQLスキーマでFigure登録・検索・履歴の整合性を検証する。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from pgvector.psycopg import register_vector
import psycopg
from psycopg import sql
import pytest

from medical_rag.application import indexing, retrieval
from medical_rag.external.embeddings import EmbeddingResult
from medical_rag.models import ChatTurn, Figure, RetrievedChunk
from medical_rag.processing.figures import FigureExtraction
from medical_rag.storage.conversation_store import load_conversation, save_turn
from medical_rag.storage.figure_store import figures_indexed, search_similar_figures
from medical_rag.storage.vector_store import VectorStoreError


pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[2]
PDF_BYTES = (ROOT / "samples" / "medical_rag_test_3pages.pdf").read_bytes()
VECTOR_1 = [1.0, 0.0] + [0.0] * 1534
VECTOR_2 = [0.0, 1.0] + [0.0] * 1534
FIGURE = Figure(1, 1, "図1", b"synthetic image A", "図1 呼吸運動", "吸気")
TEXT_SOURCE = RetrievedChunk(17, "old.pdf", 1, 0, "旧履歴の抜粋", 5, 0.2)


@pytest.fixture
def figure_database():
    """テスト専用スキーマへ旧マイグレーションを適用し、再接続用の関数を返す。"""

    if os.getenv("RUN_DB_INTEGRATION") != "1" or not os.getenv("DATABASE_URL"):
        pytest.skip("RUN_DB_INTEGRATION=1 and DATABASE_URL are required")
    url = os.environ["DATABASE_URL"]
    schema = f"figure_test_{uuid4().hex}"

    def connect():
        connection = psycopg.connect(url, options=f"-c search_path={schema},public")
        register_vector(connection)
        connection.commit()
        return connection

    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with connect() as connection:
                for name in ("001_init.sql", "002_conversation_history.sql"):
                    connection.execute((ROOT / "sql" / name).read_text())
            yield connect
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def apply_figure_migration(connection):
    """既存データのあるスキーマに適用し、同じマイグレーションの再適用も確認する。"""

    migration = (ROOT / "sql" / "003_figures.sql").read_text()
    connection.execute(migration)
    connection.execute(migration)


def index(connection, *, include_figures):
    """人工PDFを既存のIndexing入口から登録する。"""

    return indexing.index_pdf(
        "synthetic.pdf", PDF_BYTES, connection=connection, client=object(),
        embedding_model="test", include_figures=include_figures,
    )


def test_figure_backfill_concurrent_upload_preserves_chunks_and_ids(figure_database, monkeypatch):
    """同じ既存PDFを並行処理しても図が一度だけ確定し、元のChunkと固定IDを保つ。"""

    vectors = lambda texts, **_: EmbeddingResult([VECTOR_1] * len(texts), "test", 0)
    monkeypatch.setattr(indexing, "embed_texts", vectors)
    with figure_database() as connection:
        original = index(connection, include_figures=False)
        chunk_ids = connection.execute("SELECT id FROM chunks ORDER BY id").fetchall()
        apply_figure_migration(connection)

    barrier = Barrier(2)

    def concurrent_embedding(texts, **kwargs):
        assert list(texts) == [FIGURE.search_text]
        barrier.wait(timeout=10)
        return vectors(texts, **kwargs)

    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([FIGURE], []))
    monkeypatch.setattr(indexing, "embed_texts", concurrent_embedding)

    def upload():
        with figure_database() as connection:
            return index(connection, include_figures=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        statuses = list(executor.map(lambda _: upload(), range(2)))
    assert [row.figure_count for row in statuses].count(1) == 1
    assert [row.figure_count for row in statuses].count(None) == 1
    assert all(row.document_id == original.document_id and row.reused for row in statuses)

    monkeypatch.setattr(indexing, "embed_texts", lambda *_a, **_k: pytest.fail("処理済みPDFのEmbedding"))
    with figure_database() as connection:
        before = search_similar_figures(connection, query_embedding=VECTOR_1)
        assert len(before) == 1 and before[0].figure_id is not None
        assert before[0].image_bytes == FIGURE.image_bytes
        assert index(connection, include_figures=True).figure_count is None
        assert search_similar_figures(connection, query_embedding=VECTOR_1) == before
        assert chunk_ids == connection.execute("SELECT id FROM chunks ORDER BY id").fetchall()


def test_figure_index_failure_rolls_back_new_document_and_can_retry_with_zero_figures(
    figure_database, monkeypatch,
):
    """Figure保存に失敗した新規PDFは部分登録されず、図0件の正常終了は再処理しない。"""

    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1] * len(texts), "test", 0,
    ))
    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction(
        [FIGURE, replace(FIGURE, label="重複した位置")], [],
    ))
    with figure_database() as connection:
        apply_figure_migration(connection)
        with pytest.raises(VectorStoreError):
            index(connection, include_figures=True)
        assert connection.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM figures").fetchone()[0] == 0
        monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([], []))
        done = index(connection, include_figures=True)
        assert done.figure_count == 0 and figures_indexed(connection, done.document_id)
        monkeypatch.setattr(indexing, "extract_figures", lambda _path: pytest.fail("0件の正常終了を再処理"))
        assert index(connection, include_figures=True).figure_count is None


def test_ranked_figures_restore_with_prior_history_and_source_deletion(figure_database, monkeypatch):
    """旧履歴・混在順・同一ターンの再試行・削除後のスナップショットを確認する。"""

    history_id, old_turn, mixed_turn = uuid4(), uuid4(), uuid4()
    old = ChatTurn("以前の質問", "以前の回答", [TEXT_SOURCE])
    second = replace(FIGURE, figure_index=2, label="図2", image_bytes=b"synthetic image B")
    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([FIGURE, second], []))
    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1, VECTOR_2] if list(texts) == [FIGURE.search_text, second.search_text]
        else [VECTOR_1] * len(texts), "test", 0,
    ))
    with figure_database() as connection:
        save_turn(connection, history_id, old_turn, old)
        apply_figure_migration(connection)
        result = index(connection, include_figures=True)
        assert result.figure_count == 2
        found = search_similar_figures(connection, query_embedding=VECTOR_2)
        assert [figure.label for figure in found] == ["図2", "図1"]
        assert found[0].distance < found[1].distance
        turn = ChatTurn("新しい質問", "回答", [TEXT_SOURCE], found)
        save_turn(connection, history_id, mixed_turn, turn)
        save_turn(connection, history_id, mixed_turn, replace(turn, figures=[]))
        positions = connection.execute(
            "SELECT source_kind, position FROM message_sources JOIN messages ON message_id = id "
            "WHERE turn_id = %s ORDER BY position", (mixed_turn,),
        ).fetchall()
        assert positions == [("text", 1), ("figure", 2), ("figure", 3)]

    with figure_database() as connection:
        assert load_conversation(connection, history_id, include_figures=True) == {
            old_turn: old, mixed_turn: turn,
        }
        connection.execute("DELETE FROM figures WHERE id = %s", (found[0].figure_id,))
        restored = load_conversation(connection, history_id, include_figures=True)[mixed_turn]
        assert restored.figures == [replace(found[0], figure_id=None, image_bytes=None), found[1]]
        assert restored.sources == [TEXT_SOURCE]


def test_figure_query_failure_rolls_back_without_breaking_text_history(figure_database, monkeypatch):
    """Figure表が読めないときも同じ接続で本文検索・ターン保存を続けられる。"""

    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1] * len(texts), "test", 0,
    ))
    monkeypatch.setattr(retrieval, "embed_texts", lambda *_a, **_k: EmbeddingResult(
        [VECTOR_1], "test", 0,
    ))
    with figure_database() as connection:
        index(connection, include_figures=False)
        with connection.transaction():
            result = retrieval.retrieve_with_figures(
                "本文は？", connection=connection, client=object(), model="test",
            )
            assert result.chunks and result.figure_search_failed and not result.figures
            conversation_id, turn_id = uuid4(), uuid4()
            turn = ChatTurn("本文は？", "本文で回答", result.chunks)
            save_turn(connection, conversation_id, turn_id, turn)
            assert load_conversation(connection, conversation_id)[turn_id] == turn


def test_concurrent_new_upload_reports_only_the_committed_chunks(figure_database, monkeypatch):
    """未登録の同じPDFを同時に送っても文書・Chunk・Figureの新規登録は一度になる。"""

    barrier = Barrier(2)
    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([FIGURE], []))

    def embed(texts, **_kwargs):
        if list(texts) != [FIGURE.search_text]:
            barrier.wait(timeout=10)
        return EmbeddingResult([VECTOR_1] * len(texts), "test", 0)

    monkeypatch.setattr(indexing, "embed_texts", embed)
    with figure_database() as connection:
        apply_figure_migration(connection)

    def upload():
        with figure_database() as connection:
            return index(connection, include_figures=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        statuses = list(executor.map(lambda _: upload(), range(2)))
    assert statuses[0].document_id == statuses[1].document_id
    new, reused = sorted(statuses, key=lambda row: row.reused)
    assert new.chunk_count > 0 and new.figure_count == 1
    assert reused.reused and reused.chunk_count == 0 and reused.figure_count is None
    with figure_database() as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == new.chunk_count
        assert connection.execute("SELECT count(*) FROM figures").fetchone()[0] == 1


def test_unavailable_images_keep_saved_sources_and_allow_next_turn(figure_database, monkeypatch):
    """Figure表の停止中にも本文・図の出典を復元でき、同じ接続で次の本文回答を保存できる。"""

    history_id, turn_id, next_id = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([FIGURE], []))
    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1] * len(texts), "test", 0,
    ))
    with figure_database() as connection:
        apply_figure_migration(connection)
        index(connection, include_figures=True)
        found = search_similar_figures(connection, query_embedding=VECTOR_1)
        saved = ChatTurn("質問", "保存済みの回答", [TEXT_SOURCE], found)
        save_turn(connection, history_id, turn_id, saved)
        connection.execute("ALTER TABLE figures RENAME TO unavailable_figures")

        restored = load_conversation(connection, history_id, include_figures=True)
        followup = ChatTurn("追加質問", "本文で回答", [TEXT_SOURCE])
        save_turn(connection, history_id, next_id, followup)

        assert restored[turn_id] == replace(saved, figures=[replace(found[0], image_bytes=None)])
        assert load_conversation(connection, history_id)[next_id] == followup
        connection.execute("ALTER TABLE unavailable_figures RENAME TO figures")
        assert load_conversation(connection, history_id, include_figures=True)[turn_id] == saved


@pytest.mark.parametrize("history_enabled", [False, True], ids=["session", "database"])
def test_ask_stays_available_during_figure_outage(figure_database, monkeypatch, history_enabled):
    """画像テーブルが停止しても履歴の有無にかかわらず質問・本文回答・出典を利用できる。"""

    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest

    from medical_rag.models import AnswerResult, DocumentSummary
    from medical_rag.ui import chat, history, sidebar
    from medical_rag.ui.authentication import PASSWORD_INPUT_STATE_KEY

    monkeypatch.setenv("APP_CHAT_HISTORY_ENABLED", "1" if history_enabled else "0")
    monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", "1")
    monkeypatch.setenv("APP_ACCESS_PASSWORD", "local-ui-verification")
    monkeypatch.setattr(chat, "load_settings", lambda: SimpleNamespace(
        database_url="test", openai_embedding_model="test", openai_chat_model="test",
        embedding_dimensions=1536,
    ))
    monkeypatch.setattr(chat, "OpenAI", object)
    monkeypatch.setattr(chat, "connect_database", lambda _url: figure_database())
    monkeypatch.setattr(sidebar, "load_documents_on_first_render", lambda: None)
    monkeypatch.setattr(indexing, "extract_figures", lambda _path: FigureExtraction([FIGURE], []))
    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1] * len(texts), "test", 0,
    ))
    monkeypatch.setattr(retrieval, "embed_texts", lambda *_a, **_k: EmbeddingResult(
        [VECTOR_1], "test", 0,
    ))
    monkeypatch.setattr(chat, "generate_answer", lambda _q, chunks, **_: AnswerResult(
        "本文検索による追加の回答", chunks, None, None,
    ))
    conversation_id, turn_id = uuid4(), uuid4()
    with figure_database() as connection:
        apply_figure_migration(connection)
        index(connection, include_figures=True)
        sources = search_similar_figures(connection, query_embedding=VECTOR_1)
        save_turn(connection, conversation_id, turn_id, ChatTurn("過去の質問", "保存済みの回答", [], sources))
        connection.execute("ALTER TABLE figures RENAME TO unavailable_figures")

    monkeypatch.setattr(history, "load_database_url", lambda: "test")
    monkeypatch.setattr(history, "psycopg", SimpleNamespace(
        connect=lambda _url: figure_database(), Error=psycopg.Error,
    ))
    app = AppTest.from_file(ROOT / "app.py", default_timeout=10).run()
    app.text_input(key=PASSWORD_INPUT_STATE_KEY).set_value("local-ui-verification")
    app.button[0].click().run()
    app.session_state["indexed_documents"] = [DocumentSummary(1, "synthetic.pdf", "", 1)]
    if history_enabled:
        app.selectbox(key=history.SELECTION_KEY).select(conversation_id).run()
        assert any(item.value == "保存済みの回答" for item in app.markdown)
        assert any(item.value == FIGURE.caption for item in app.text)
        assert not app.button(key="ask_button").disabled

    app.text_input(key="question_input").input("続きの質問")
    app.button(key="ask_button").click().run()

    assert not app.exception and not app.error
    assert any("関連Figureを取得できませんでした" in item.value for item in app.warning)
    assert any(item.value == "本文検索による追加の回答" for item in app.markdown)
    assert any("synthetic.pdf" in item.label for item in app.expander)
    with figure_database() as connection:
        turns = load_conversation(connection, conversation_id)
        assert len(turns) == (2 if history_enabled else 1)


def test_pre_figure_history_remains_readable_with_feature_enabled(figure_database):
    """003の適用前に機能を有効にしても既存のテキスト出典を復元できる。"""

    history_id, turn_id = uuid4(), uuid4()
    first = ChatTurn("旧質問", "旧回答", [TEXT_SOURCE])
    with figure_database() as connection:
        save_turn(connection, history_id, turn_id, first)

        turns = load_conversation(connection, history_id, include_figures=True)

        assert turns == {turn_id: first}


def test_failed_backfill_leaves_document_retryable(figure_database, monkeypatch):
    """一時的な画像処理障害の後、同一PDFで本文を維持してFigureだけを登録し直せる。"""

    from medical_rag.processing.pdf_loader import PDFLoadError

    monkeypatch.setattr(indexing, "embed_texts", lambda texts, **_: EmbeddingResult(
        [VECTOR_1] * len(texts), "test", 0,
    ))

    def fail_extraction(_path):
        raise PDFLoadError("描画失敗")

    with figure_database() as connection:
        apply_figure_migration(connection)
        original = index(connection, include_figures=False)
        monkeypatch.setattr(indexing, "extract_figures", fail_extraction)

        with pytest.raises(PDFLoadError):
            index(connection, include_figures=True)

        assert not figures_indexed(connection, original.document_id)
        assert not search_similar_figures(connection, query_embedding=VECTOR_1)
        monkeypatch.setattr(indexing, "extract_figures", lambda _: FigureExtraction([FIGURE], []))
        retried = index(connection, include_figures=True)
        assert retried.document_id == original.document_id and retried.chunk_count == 0
        assert retried.figure_count == 1 and figures_indexed(connection, original.document_id)
