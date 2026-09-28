"""PostgreSQL + pgvector実体を使うDay 3・Day 4 Integration Test。

通常のpytestでは実行せず、RUN_DB_INTEGRATION=1を明示した場合だけ実行する。
OpenAI APIは呼ばず、EmbeddingResultへ決定的なテスト用ベクトルを渡す。
"""

import os
from pathlib import Path

import pytest

from medical_rag.external.embeddings import EmbeddingResult
from medical_rag.models import Chunk
from medical_rag.storage.vector_store import (
    VectorStoreError,
    connect_database,
    find_document_id_by_hash,
    list_documents,
    search_similar_chunks,
    save_document_and_chunks,
)


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def db_connection():
    """明示実行時だけDBへ接続し、schemaを適用した接続を返す。"""

    if os.getenv("RUN_DB_INTEGRATION") != "1":
        pytest.skip("RUN_DB_INTEGRATION=1 is required")
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("DATABASE_URL is required")

    connection = connect_database(database_url)
    schema = Path(__file__).parents[2] / "sql" / "001_init.sql"
    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute(schema.read_text(encoding="utf-8"))
    yield connection

    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM documents WHERE file_hash LIKE %s",
                ("integration-test-%",),
            )
    connection.close()


def _test_embedding_result(count: int) -> EmbeddingResult:
    """OpenAIを呼ばず、DBのvector(1536)へ入る固定長ベクトルを作る。"""

    return EmbeddingResult(
        vectors=[[0.001] * 1536 for _ in range(count)],
        model="test-only-embedding-model",
        total_tokens=0,
    )


def _search_embedding_result() -> EmbeddingResult:
    """検索順を確認するため、Query Vectorと一致する固定ベクトルを作る。"""

    vector_a = [0.0] * 1536
    vector_a[0] = 1.0
    vector_b = [0.0] * 1536
    vector_b[0] = 1.0
    return EmbeddingResult(
        vectors=[vector_a, vector_b],
        model="test-only-search-model",
        total_tokens=0,
    )


def _ranked_embedding_result() -> EmbeddingResult:
    """cosine distanceが0、0.2、1.0になる固定ベクトルを作る。

    Query Vectorを[1, 0, 0, ...]とした場合、以下の3ベクトルはすべて
    長さ1になるように作っている。そのため、内積がcosine similarityになり、
    pgvectorが計算するcosine distanceの期待値を手計算できる。
    """

    vector_closest = [0.0] * 1536
    vector_closest[0] = 1.0

    vector_second = [0.0] * 1536
    vector_second[0] = 0.8
    vector_second[1] = 0.6

    vector_third = [0.0] * 1536
    vector_third[1] = 1.0

    return EmbeddingResult(
        vectors=[vector_closest, vector_second, vector_third],
        model="test-only-ranked-search-model",
        total_tokens=0,
    )


def _delete_test_document(connection, file_hash: str) -> None:
    """同じテストを再実行できるよう、対象hashだけを削除する。"""

    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM documents WHERE file_hash = %s", (file_hash,))


def test_save_document_and_chunks_persists_metadata_and_vector(db_connection) -> None:
    """Documentと複数Chunkの本文・ページ・Embeddingが保存されることを確認する。"""

    # 準備: 2ページのChunkと、同じ件数の1536次元ベクトルを作る。
    file_hash = "integration-test-save"
    _delete_test_document(db_connection, file_hash)
    chunks = [
        Chunk(page_number=1, chunk_index=0, text="first", token_count=1),
        Chunk(page_number=2, chunk_index=0, text="second", token_count=1),
    ]

    # 実行: DocumentとChunkを1つのtransactionで保存する。
    document_id = save_document_and_chunks(
        db_connection,
        filename="integration.pdf",
        file_hash=file_hash,
        chunks=chunks,
        embedding_result=_test_embedding_result(2),
    )

    # 検証: 後続Retrievalが必要とするmetadataとvector次元をDBから確認する。
    with db_connection.transaction():
        with db_connection.cursor() as cursor:
            document = cursor.execute(
                "SELECT filename, file_hash FROM documents WHERE id = %s",
                (document_id,),
            ).fetchone()
            rows = cursor.execute(
                """
                SELECT page_number, chunk_index, content, token_count,
                       vector_dims(embedding)
                FROM chunks
                WHERE document_id = %s
                ORDER BY page_number, chunk_index
                """,
                (document_id,),
            ).fetchall()

    assert document == ("integration.pdf", file_hash)
    assert rows == [(1, 0, "first", 1, 1536), (2, 0, "second", 1, 1536)]


def test_duplicate_hash_reuses_existing_document_without_new_chunks(db_connection) -> None:
    """同じhashの再保存で新しいDocument・Chunkを追加しないことを確認する。"""

    # 準備: 最初のDocumentを登録する。
    file_hash = "integration-test-duplicate"
    _delete_test_document(db_connection, file_hash)
    first_id = save_document_and_chunks(
        db_connection,
        filename="first.pdf",
        file_hash=file_hash,
        chunks=[Chunk(page_number=1, chunk_index=0, text="first", token_count=1)],
        embedding_result=_test_embedding_result(1),
    )

    # 実行: 同じhashで、異なる内容を再保存する。
    second_id = save_document_and_chunks(
        db_connection,
        filename="second.pdf",
        file_hash=file_hash,
        chunks=[Chunk(page_number=1, chunk_index=0, text="second", token_count=1)],
        embedding_result=_test_embedding_result(1),
    )

    # 検証: 既存IDが返り、既存の1 Document・1 Chunkだけが残る。
    assert second_id == first_id
    assert find_document_id_by_hash(db_connection, file_hash) == first_id
    with db_connection.transaction():
        with db_connection.cursor() as cursor:
            document_count = cursor.execute(
                "SELECT count(*) FROM documents WHERE file_hash = %s", (file_hash,)
            ).fetchone()[0]
            chunk_count = cursor.execute(
                "SELECT count(*) FROM chunks WHERE document_id = %s", (first_id,)
            ).fetchone()[0]
    assert document_count == 1
    assert chunk_count == 1


def test_list_documents_returns_registered_pdf_and_chunk_count(db_connection) -> None:
    """実PostgreSQLから、UIに表示するPDF一覧とChunk件数を取得できることを確認する。"""

    # 準備: 1つのDocumentへ2件のChunkを保存する。
    file_hash = "integration-test-list"
    _delete_test_document(db_connection, file_hash)
    document_id = save_document_and_chunks(
        db_connection,
        filename="listed.pdf",
        file_hash=file_hash,
        chunks=[
            Chunk(page_number=1, chunk_index=0, text="first", token_count=1),
            Chunk(page_number=2, chunk_index=0, text="second", token_count=1),
        ],
        embedding_result=_test_embedding_result(2),
    )

    # 実行: 実DBのJOINとCOUNTを通して登録済みPDF一覧を取得する。
    documents = list_documents(db_connection)

    # 検証: 対象Documentのfilename・ID・Chunk件数が一覧へ反映される。
    target = next(document for document in documents if document.document_id == document_id)
    assert target.filename == "listed.pdf"
    assert target.chunk_count == 2


def test_save_rolls_back_document_when_chunk_insert_fails(db_connection) -> None:
    """Chunk保存途中の制約違反でDocumentも残らないことを確認する。"""

    # 準備: 同じページ・indexを持つChunkを2件入れ、UNIQUE制約違反を起こす。
    file_hash = "integration-test-rollback"
    _delete_test_document(db_connection, file_hash)
    chunks = [
        Chunk(page_number=1, chunk_index=0, text="first", token_count=1),
        Chunk(page_number=1, chunk_index=0, text="duplicate", token_count=1),
    ]

    # 実行・検証: 保存は失敗し、transaction全体がVectorStoreErrorになる。
    with pytest.raises(VectorStoreError, match="save failed"):
        save_document_and_chunks(
            db_connection,
            filename="rollback.pdf",
            file_hash=file_hash,
            chunks=chunks,
            embedding_result=_test_embedding_result(2),
        )
    assert find_document_id_by_hash(db_connection, file_hash) is None


def test_search_similar_chunks_returns_nearest_chunks_with_metadata(db_connection) -> None:
    """実際のpgvectorで、Query Vectorに近い順のChunkとmetadataを取得できることを確認する。"""

    # 準備: Query Vectorと同じベクトルを2つ保存する。既存の他Documentを含むDBでも、
    # 一致距離0の2件をtop_k=2で取得できるようにして検索範囲の契約も確認する。
    file_hash = "integration-test-retrieval"
    _delete_test_document(db_connection, file_hash)
    chunks = [
        Chunk(page_number=2, chunk_index=0, text="nearest page two", token_count=3),
        Chunk(page_number=1, chunk_index=1, text="nearest page one", token_count=3),
    ]
    document_id = save_document_and_chunks(
        db_connection,
        filename="retrieval.pdf",
        file_hash=file_hash,
        chunks=chunks,
        embedding_result=_search_embedding_result(),
    )
    query_vector = [0.0] * 1536
    query_vector[0] = 1.0

    # 実行: 全Documentを対象に、距離の小さい上位2件を検索する。
    results = search_similar_chunks(
        db_connection,
        query_embedding=query_vector,
        top_k=2,
    )

    # 検証: 保存した2件が距離0で取得され、filename・ページ・本文が保持される。
    assert len(results) == 2
    assert {result.document_id for result in results} == {document_id}
    assert [(result.page_number, result.chunk_index) for result in results] == [
        (2, 0),
        (1, 1),
    ]
    assert [result.filename for result in results] == [
        "retrieval.pdf",
        "retrieval.pdf",
    ]
    assert [result.content for result in results] == [
        "nearest page two",
        "nearest page one",
    ]
    assert all(result.distance == pytest.approx(0.0) for result in results)


def test_search_similar_chunks_orders_different_distances_with_pgvector(
    db_connection,
) -> None:
    """実pgvectorが計算したdistanceの小さい順にChunkを返すことを確認する。"""

    # 準備: Query Vectorとのdistanceが既知になる3つのChunkを同じDocumentへ保存する。
    # ほかのテストデータがDBにあっても対象3件を比較できるよう、top_kは十分大きくし、
    # 検証時に今回のdocument_idの結果だけを取り出す。
    file_hash = "integration-test-distance-order"
    _delete_test_document(db_connection, file_hash)
    chunks = [
        Chunk(page_number=1, chunk_index=0, text="closest", token_count=1),
        Chunk(page_number=1, chunk_index=1, text="second", token_count=1),
        Chunk(page_number=1, chunk_index=2, text="third", token_count=1),
    ]
    document_id = save_document_and_chunks(
        db_connection,
        filename="distance-order.pdf",
        file_hash=file_hash,
        chunks=chunks,
        embedding_result=_ranked_embedding_result(),
    )
    query_vector = [0.0] * 1536
    query_vector[0] = 1.0

    # 実行: 実際のpgvectorの<=>演算子で全体を検索する。
    results = search_similar_chunks(
        db_connection,
        query_embedding=query_vector,
        top_k=100,
    )

    # 検証: DBが計算したdistanceと、距離の小さい順の相対的な並びを確認する。
    target_results = [
        result for result in results if result.document_id == document_id
    ]
    assert [result.content for result in target_results] == [
        "closest",
        "second",
        "third",
    ]
    assert [result.distance for result in target_results] == pytest.approx(
        [0.0, 0.2, 1.0], abs=1e-6
    )
