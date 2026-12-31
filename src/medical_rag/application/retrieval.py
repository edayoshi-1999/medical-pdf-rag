"""質問から関連Chunkを取得するRetrieval application layer。

このモジュールは、質問のEmbeddingとDBのVector Searchを順番に組み合わせる。
Embedding APIの詳細はexternal/embeddings.py、SQLとPostgreSQLの詳細は
storage/vector_store.pyが
担当するため、ここでは「質問を受け取り、検索結果を返す」流れだけを表現する。

回答文の生成は行わない。RetrievedChunkをDay 5のGenerationへ渡す前に、Day 4で
検索結果そのものを確認できるようにする。
"""

from dataclasses import dataclass

from openai import OpenAI
import psycopg

from ..config import DEFAULT_EMBEDDING_DIMENSIONS
from ..external.embeddings import embed_texts
from ..models import FigureSource, RetrievedChunk
from ..storage.figure_store import search_similar_figures
from ..storage.vector_store import VectorStoreError, search_similar_chunks


DEFAULT_RETRIEVAL_TOP_K = 5


@dataclass(frozen=True)
class SearchResult:
    """回答用Chunkと表示用Figureを保持し、Figure検索だけの失敗を区別する。"""

    chunks: list[RetrievedChunk]
    figures: list[FigureSource]
    figure_search_failed: bool = False


def retrieve(
    question: str,
    *,
    connection: psycopg.Connection,
    client: OpenAI,
    model: str,
    top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> list[RetrievedChunk]:
    """質問をEmbeddingし、関連するChunkを距離順に取得する。

    Args:
        question: ユーザーが入力した質問。
        connection: pgvector adapter登録済みのPostgreSQL接続。
        client: OpenAIクライアント。Unit Testではfakeへ差し替える。
        model: Chunk保存時と同じEmbeddingモデル名。
        top_k: 取得する最大Chunk件数。初期値は5件。
        expected_dimensions: 質問ベクトルに期待する次元数。

    Returns:
        cosine distanceの小さい順に並んだRetrievedChunkの一覧。検索対象が空なら
        空のlistを返す。

    Raises:
        ValueError: 質問が空、またはtop_k・次元が不正な場合。
        EmbeddingError: 質問のEmbeddingに失敗した場合。
        VectorStoreError: pgvector検索に失敗した場合。

    Data flow:
        question → embed_texts([question]) → query vector → search_similar_chunks
        → RetrievedChunk list
    """

    query_embedding = _embed_query(question, client, model, top_k, expected_dimensions)
    return search_similar_chunks(
        connection,
        query_embedding=query_embedding,
        top_k=top_k,
        expected_dimensions=expected_dimensions,
    )


def retrieve_with_figures(
    question: str,
    *,
    connection: psycopg.Connection,
    client: OpenAI,
    model: str,
    top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> SearchResult:
    """一度作った質問ベクトルで、別々のトランザクションで本文と図を検索する。"""

    query_embedding = _embed_query(question, client, model, top_k, expected_dimensions)
    chunks = search_similar_chunks(
        connection, query_embedding=query_embedding, top_k=top_k,
        expected_dimensions=expected_dimensions,
    )
    try:
        figures = search_similar_figures(
            connection, query_embedding=query_embedding,
            expected_dimensions=expected_dimensions,
        )
    except VectorStoreError:
        return SearchResult(chunks, [], figure_search_failed=True)
    return SearchResult(chunks, figures)


def _embed_query(
    question: str, client: OpenAI, model: str, top_k: int, expected_dimensions: int,
) -> list[float]:
    """両方の索引と同じモデルで質問を一回だけベクトル化する。"""

    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")
    return embed_texts(
        [question], client=client, model=model, expected_dimensions=expected_dimensions,
    ).vectors[0]
