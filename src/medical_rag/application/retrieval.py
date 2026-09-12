"""質問から関連Chunkを取得するRetrieval application layer。

このモジュールは、質問のEmbeddingとDBのVector Searchを順番に組み合わせる。
Embedding APIの詳細はexternal/embeddings.py、SQLとPostgreSQLの詳細は
storage/vector_store.pyが
担当するため、ここでは「質問を受け取り、検索結果を返す」流れだけを表現する。

回答文の生成は行わない。RetrievedChunkをDay 5のGenerationへ渡す前に、Day 4で
検索結果そのものを確認できるようにする。
"""

from openai import OpenAI
import psycopg

from ..config import DEFAULT_EMBEDDING_DIMENSIONS
from ..external.embeddings import embed_texts
from ..models import RetrievedChunk
from ..storage.vector_store import search_similar_chunks


DEFAULT_RETRIEVAL_TOP_K = 5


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

    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")

    # Chunk作成時と同じEmbedding境界を使う。質問だけ別の変換を行うと、
    # DB内のChunk Vectorと比較する空間が一致しなくなる可能性がある。
    embedding_result = embed_texts(
        [question],
        client=client,
        model=model,
        expected_dimensions=expected_dimensions,
    )
    query_embedding = embedding_result.vectors[0]

    # ここではLLMを呼ばず、検索結果だけを返す。Retrieval failureとGeneration
    # failureを後で切り分けられるようにするためである。
    return search_similar_chunks(
        connection,
        query_embedding=query_embedding,
        top_k=top_k,
        expected_dimensions=expected_dimensions,
    )
