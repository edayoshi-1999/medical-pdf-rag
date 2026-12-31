"""PostgreSQL + pgvectorへのDocument・Chunk保存と検索を担当するモジュール。

このモジュールは、Embedding済みChunkをdocumentsとchunksへtransaction内で
保存し、Query Vectorを使ってChunkを距離順に検索する。質問のEmbeddingを作る
責務はapplication/retrieval.pyとexternal/embeddings.pyに分けるため、このモジュールは
DB処理に集中する。
"""

import math
from collections.abc import Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from ..config import DEFAULT_EMBEDDING_DIMENSIONS
from ..external.embeddings import EmbeddingResult
from ..models import Chunk, DocumentSummary, RetrievedChunk


class VectorStoreError(RuntimeError):
    """PostgreSQLまたはpgvector処理に失敗したことを表す例外。"""


def connect_database(database_url: str) -> psycopg.Connection:
    """PostgreSQLへ接続し、その接続でpgvectorを扱えるよう登録する。

    Args:
        database_url: PostgreSQLの接続URL。Secretをエラーメッセージへ含めない。

    Returns:
        pgvectorのVector adapterが登録済みのDB接続。

    Raises:
        VectorStoreError: 接続またはadapter登録に失敗した場合。
    """

    if not database_url.strip():
        raise ValueError("database_url must not be empty")

    connection: psycopg.Connection | None = None
    try:
        connection = psycopg.connect(database_url)
        register_vector(connection)
        return connection
    except Exception as error:
        if connection is not None:
            connection.close()
        raise VectorStoreError("PostgreSQL connection failed") from error


def find_document_id_by_hash(
    connection: psycopg.Connection, file_hash: str
) -> int | None:
    """file_hashに一致するDocument IDを検索する。

    この関数はEmbedding APIを呼ぶ前に利用する。既存Documentが見つかったら、
    呼び出し側はEmbeddingとDBへの再登録をスキップして既存IDを再利用する。
    """

    _validate_file_hash(file_hash)
    try:
        with connection.transaction():
            with connection.cursor() as cursor:
                row = cursor.execute(
                    "SELECT id FROM documents WHERE file_hash = %s",
                    (file_hash,),
                ).fetchone()
        return int(row[0]) if row is not None else None
    except Exception as error:
        raise VectorStoreError("Document hash lookup failed") from error


def list_documents(connection: psycopg.Connection) -> list[DocumentSummary]:
    """DBに登録されたDocumentを新しい順に取得する。

    UIが「どのPDFをIndexing済みか」を表示するための読み取り処理である。
    Chunk本文やEmbeddingは返さず、一覧に必要なDocument情報とChunk件数だけを返す。
    検索対象を全Documentとする現在のMVPで、登録済み資料の範囲を見える化する。

    Raises:
        VectorStoreError: 一覧取得に失敗した場合。
    """

    try:
        with connection.transaction():
            with connection.cursor() as cursor:
                rows = cursor.execute(
                    """
                    SELECT d.id, d.filename, d.created_at, COUNT(c.id) AS chunk_count
                    FROM documents AS d
                    LEFT JOIN chunks AS c ON c.document_id = d.id
                    GROUP BY d.id, d.filename, d.created_at
                    ORDER BY d.created_at DESC, d.id DESC
                    """
                ).fetchall()
        return [
            DocumentSummary(
                document_id=int(row[0]),
                filename=str(row[1]),
                created_at=str(row[2]),
                chunk_count=int(row[3]),
            )
            for row in rows
        ]
    except Exception as error:
        raise VectorStoreError("Document list retrieval failed") from error


def save_document_and_chunks(
    connection: psycopg.Connection,
    *,
    filename: str,
    file_hash: str,
    chunks: Sequence[Chunk],
    embedding_result: EmbeddingResult,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> int:
    """DocumentとChunkを保存して、既存呼び出し元へ文書IDを返す。"""

    document_id, _ = register_document_and_chunks(
        connection, filename=filename, file_hash=file_hash, chunks=chunks,
        embedding_result=embedding_result, expected_dimensions=expected_dimensions,
    )
    return document_id


def register_document_and_chunks(
    connection: psycopg.Connection,
    *,
    filename: str,
    file_hash: str,
    chunks: Sequence[Chunk],
    embedding_result: EmbeddingResult,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> tuple[int, bool]:
    """DocumentとEmbedding済みChunkを1つのtransactionで保存する。

    Args:
        connection: :func:`connect_database`で作成したDB接続。
        filename: Source表示に使うPDFファイル名。
        file_hash: PDF bytesから計算した重複判定用hash。
        chunks: Day 2のChunk一覧。順番はEmbeddingResultと一致させる。
        embedding_result: Chunkと同じ件数・順番のEmbedding結果。
        expected_dimensions: DBへ保存するベクトル次元。schemaのvector(n)と揃える。

    Returns:
        文書IDと、この呼び出しで新規登録したかどうか。

    Raises:
        ValueError: 入力件数、本文、hash、またはベクトル次元が不正な場合。
        VectorStoreError: DB保存に失敗した場合。失敗時はtransactionをrollbackし、
            Documentだけ・Chunkの一部だけが残らない。

    Design note:
        通常はこの関数の前にfind_document_id_by_hashを呼び、既存hashならAPIを
        呼ばない。ここでもUNIQUE制約とON CONFLICTを使うのは、同時実行などで
        事前確認をすり抜けた場合にも重複Documentを作らないためである。
    """

    if not filename.strip():
        raise ValueError("filename must not be empty")
    _validate_file_hash(file_hash)
    if not chunks:
        raise ValueError("chunks must not be empty")
    if len(chunks) != len(embedding_result.vectors):
        raise ValueError("chunks and embeddings must have the same length")
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")

    for chunk, vector in zip(chunks, embedding_result.vectors):
        if not chunk.text.strip():
            raise ValueError("chunk text must not be empty")
        if len(vector) != expected_dimensions:
            raise ValueError("embedding vector dimension does not match expectation")

    try:
        with connection.transaction():
            with connection.cursor() as cursor:
                document_row = cursor.execute(
                    """
                    INSERT INTO documents (filename, file_hash)
                    VALUES (%s, %s)
                    ON CONFLICT (file_hash) DO NOTHING
                    RETURNING id
                    """,
                    (filename, file_hash),
                ).fetchone()

                if document_row is None:
                    # 既存Documentを再利用する。新しいChunkは追加しないため、
                    # 同じPDFの再登録でデータが二重にならない。
                    existing_row = cursor.execute(
                        "SELECT id FROM documents WHERE file_hash = %s",
                        (file_hash,),
                    ).fetchone()
                    if existing_row is None:
                        raise VectorStoreError("Document disappeared after conflict")
                    return int(existing_row[0]), False

                document_id = int(document_row[0])
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        document_id, page_number, chunk_index,
                        content, token_count, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            document_id,
                            chunk.page_number,
                            chunk.chunk_index,
                            chunk.text,
                            chunk.token_count,
                            Vector(vector),
                        )
                        for chunk, vector in zip(chunks, embedding_result.vectors)
                    ],
                )
                return document_id, True
    except VectorStoreError:
        raise
    except Exception as error:
        # transactionコンテキストが例外を検知してrollbackする。ここではSecretを
        # 含む可能性のあるDB例外をそのまま画面へ出さず、アプリ固有例外へ変換する。
        raise VectorStoreError("Document and Chunk save failed") from error


def _validate_file_hash(file_hash: str) -> None:
    """重複判定のキーが空でないことを確認する。"""

    if not file_hash.strip():
        raise ValueError("file_hash must not be empty")


def search_similar_chunks(
    connection: psycopg.Connection,
    *,
    query_embedding: Sequence[float],
    top_k: int,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> list[RetrievedChunk]:
    """Query Vectorに近いChunkを全Documentから取得する。

    Args:
        connection: :func:`connect_database`で作成したDB接続。
        query_embedding: ユーザーの質問をEmbeddingしたベクトル。
        top_k: 距離の小さい順に取得する最大件数。
        expected_dimensions: Query Vectorに期待する次元数。DBのvector(n)と揃える。

    Returns:
        cosine distanceの昇順に並んだRetrievedChunkの一覧。DBにChunkがない場合は
        空のlistを返す。top_kよりChunk数が少ない場合は存在する件数だけ返す。

    Raises:
        ValueError: top_k、次元、またはベクトルの値が不正な場合。
        VectorStoreError: PostgreSQLで検索に失敗した場合。

    Design note:
        MVPではDocumentを限定せず、登録済みの全Documentを検索する。ANN indexは
        まだ使わず、pgvectorのcosine distanceを計算して正確に並べる。
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    vector = validate_query_embedding(query_embedding, expected_dimensions)

    try:
        with connection.transaction():
            with connection.cursor() as cursor:
                rows = cursor.execute(
                    """
                    SELECT
                        c.document_id,
                        d.filename,
                        c.page_number,
                        c.chunk_index,
                        c.content,
                        c.token_count,
                        c.embedding <=> %s AS distance
                    FROM chunks AS c
                    JOIN documents AS d ON d.id = c.document_id
                    ORDER BY distance ASC, c.id ASC
                    LIMIT %s
                    """,
                    (Vector(vector), top_k),
                ).fetchall()

        return [
            RetrievedChunk(
                document_id=int(row[0]),
                filename=str(row[1]),
                page_number=int(row[2]),
                chunk_index=int(row[3]),
                content=str(row[4]),
                token_count=int(row[5]),
                distance=float(row[6]),
            )
            for row in rows
        ]
    except VectorStoreError:
        raise
    except Exception as error:
        # DBの接続情報やSQL内部の詳細をそのまま画面へ出さず、呼び出し側が
        # VectorStoreErrorとして扱える境界に変換する。
        raise VectorStoreError("Similar Chunk search failed") from error


def validate_query_embedding(
    query_embedding: Sequence[float], expected_dimensions: int
) -> list[float]:
    """検索前にQuery Vectorの次元と数値を検証する。"""

    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")
    if len(query_embedding) != expected_dimensions:
        raise ValueError("query embedding dimension does not match expectation")

    try:
        vector = [float(value) for value in query_embedding]
    except (TypeError, ValueError) as error:
        raise ValueError("query embedding must contain numeric values") from error
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("query embedding must contain finite values")
    return vector
