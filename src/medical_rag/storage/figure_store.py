"""Figureの登録状態・画像・ベクトルをPostgreSQLで管理する。"""

from collections.abc import Sequence

import psycopg
from pgvector import Vector

from ..config import DEFAULT_EMBEDDING_DIMENSIONS
from ..models import Figure, FigureSource
from .vector_store import VectorStoreError, validate_query_embedding


def figures_indexed(connection: psycopg.Connection, document_id: int) -> bool:
    """再アップロード時に処理済みかを確認し、解析やEmbeddingの重複を避ける。"""

    try:
        with connection.transaction():
            row = connection.execute(
                "SELECT figures_indexed_at IS NOT NULL FROM documents WHERE id = %s",
                (document_id,),
            ).fetchone()
            return row is not None and bool(row[0])
    except psycopg.Error as error:
        raise VectorStoreError("Figure indexing status lookup failed") from error


def save_pending_figures(
    connection: psycopg.Connection,
    document_id: int,
    figures: Sequence[Figure],
    vectors: Sequence[Sequence[float]],
) -> int | None:
    """未処理の文書に図と完了状態を一括保存し、競合で再利用したらNoneを返す。"""

    if len(figures) != len(vectors):
        raise ValueError("Figure and embedding counts must match")
    try:
        with connection.transaction(), connection.cursor() as cursor:
            row = cursor.execute(
                "SELECT figures_indexed_at FROM documents WHERE id = %s FOR UPDATE",
                (document_id,),
            ).fetchone()
            if row is None:
                raise VectorStoreError("Document disappeared before Figure save")
            # 先行する登録が同じ文書のロックを持っていた場合、その確定後の状態を使う。
            if row[0] is not None:
                return None
            if figures:
                cursor.executemany(
                    """
                    INSERT INTO figures (
                        document_id, page_number, figure_index, label, image_bytes,
                        caption, nearby_text, search_text, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (document_id, figure.page_number, figure.figure_index, figure.label,
                         figure.image_bytes, figure.caption, figure.nearby_text,
                         figure.search_text, Vector(vector))
                        for figure, vector in zip(figures, vectors, strict=True)
                    ],
                )
            cursor.execute(
                "UPDATE documents SET figures_indexed_at = clock_timestamp() WHERE id = %s",
                (document_id,),
            )
            return len(figures)
    except psycopg.Error as error:
        raise VectorStoreError("Figure save failed") from error


def search_similar_figures(
    connection: psycopg.Connection,
    *,
    query_embedding: Sequence[float],
    top_k: int = 3,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> list[FigureSource]:
    """同一の質問ベクトルで図を順位付けし、上位の画像と出典だけを取得する。"""

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    vector = validate_query_embedding(query_embedding, expected_dimensions)
    try:
        # 画像を読み出す前に順位を確定し、同距離の順序も図IDで固定する。
        with connection.transaction():
            rows = connection.execute(
                """
                WITH ranked AS MATERIALIZED (
                    SELECT id, embedding <=> %s AS distance
                    FROM figures
                    ORDER BY distance, id
                    LIMIT %s
                )
                SELECT f.id, d.filename, f.page_number, f.label, f.caption,
                       r.distance, f.image_bytes
                FROM ranked AS r
                JOIN figures AS f ON f.id = r.id
                JOIN documents AS d ON d.id = f.document_id
                ORDER BY r.distance, r.id
                """,
                (Vector(vector), top_k),
            ).fetchall()
        return [FigureSource(*row) for row in rows]
    except psycopg.Error as error:
        raise VectorStoreError("Similar Figure search failed") from error
