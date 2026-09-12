"""OpenAI Embedding APIとの境界を担当するモジュール。

このモジュールは、Chunk本文の配列を1回の通常のEmbeddingリクエストへ渡し、
返ってきたベクトルを元のChunk順に並べ直して返す。DB保存やVector Searchは
担当しないため、EmbeddingとRetrievalを分離して確認できる。
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from openai import OpenAI

from ..config import DEFAULT_EMBEDDING_DIMENSIONS


class EmbeddingError(RuntimeError):
    """Embedding API呼び出し、またはレスポンス検証に失敗したことを表す例外。"""


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding APIから得た、Chunk順に対応する結果。

    Attributes:
        vectors: 入力した本文と同じ順番のベクトル一覧。
        model: APIレスポンスに記録されたモデル名。
        total_tokens: APIレスポンスの利用token数。コスト確認の手掛かりになる。
    """

    vectors: list[list[float]]
    model: str
    total_tokens: int


def embed_texts(
    texts: Sequence[str],
    *,
    client: OpenAI,
    model: str,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> EmbeddingResult:
    """複数の本文をEmbeddingし、入力順に対応したベクトルを返す。

    Args:
        texts: EmbeddingするChunk本文の配列。空文字や空白だけの本文は受け付けない。
        client: OpenAIクライアント。Unit Testではfake clientに差し替える。
        model: 使用するEmbeddingモデル名。コードへ固定値を書かない。
        expected_dimensions: APIへ要求し、レスポンスで検証するベクトル次元。

    Returns:
        入力本文と同じ順番に並んだEmbeddingResult。

    Raises:
        ValueError: 本文配列が空、本文が空、または次元設定が不正な場合。
        EmbeddingError: API呼び出しに失敗した場合、またはレスポンスの件数・
            index・ベクトル次元が期待と一致しない場合。

    Design note:
        レスポンスの配列順を暗黙に信頼せず、各要素の`index`を検証する。
        これにより、EmbeddingとChunkの対応ずれをDB保存前に検出できる。
    """

    if not texts:
        raise ValueError("texts must not be empty")
    if any(not text.strip() for text in texts):
        raise ValueError("texts must not contain empty text")
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")
    if not model.strip():
        raise ValueError("model must not be empty")

    try:
        response = client.embeddings.create(
            input=list(texts),
            model=model,
            # text-embedding-3系では次元数を指定できる。DBのvector(n)と
            # 同じ設定値を渡し、さらに返却後にも実測値を検証する。
            dimensions=expected_dimensions,
        )
    except Exception as error:
        # APIキーや接続URLなどが例外文字列へ含まれる可能性を考え、利用者へ
        # そのまま返さず、詳細はcauseとして保持する。Secretはログへ出さない。
        raise EmbeddingError("Embedding API request failed") from error

    try:
        vectors_by_index = _extract_vectors_by_index(
            response.data,
            expected_count=len(texts),
            expected_dimensions=expected_dimensions,
        )
        vectors = [vectors_by_index[index] for index in range(len(texts))]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise EmbeddingError("Embedding API response was invalid") from error

    response_model = str(getattr(response, "model", model))
    usage = getattr(response, "usage", None)
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
    return EmbeddingResult(
        vectors=vectors,
        model=response_model,
        total_tokens=total_tokens,
    )


def _extract_vectors_by_index(
    data: Sequence[object], *, expected_count: int, expected_dimensions: int
) -> dict[int, list[float]]:
    """Embeddingレスポンスをindexで検証し、入力位置ごとの辞書へ変換する。"""

    if len(data) != expected_count:
        raise ValueError("embedding response count does not match input count")

    vectors_by_index: dict[int, list[float]] = {}
    for item in data:
        index = getattr(item, "index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < expected_count
            or index in vectors_by_index
        ):
            raise ValueError("embedding response contains an invalid index")

        raw_vector = getattr(item, "embedding")
        vector = [float(value) for value in raw_vector]
        if len(vector) != expected_dimensions:
            raise ValueError("embedding vector dimension does not match expectation")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("embedding vector contains a non-finite value")
        vectors_by_index[index] = vector

    if set(vectors_by_index) != set(range(expected_count)):
        raise ValueError("embedding response indexes are incomplete")
    return vectors_by_index
