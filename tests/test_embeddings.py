from types import SimpleNamespace

import pytest

from medical_rag.external.embeddings import EmbeddingError, embed_texts


class FakeEmbeddings:
    """OpenAIのembeddings.createだけを再現する、決定的なテストダブル。"""

    def __init__(self, response: object | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """呼び出し引数を記録し、準備したレスポンスまたは例外を返す。"""

        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAI:
    """テスト対象が必要とするembeddings属性だけを持つfake client。"""

    def __init__(self, embeddings: FakeEmbeddings):
        self.embeddings = embeddings


def _response(*items: object, model: str = "text-embedding-3-small") -> object:
    """OpenAI SDKレスポンスに似た、テスト用の最小オブジェクトを作る。"""

    return SimpleNamespace(
        data=list(items),
        model=model,
        usage=SimpleNamespace(total_tokens=12),
    )


def test_embed_texts_sends_multiple_inputs_and_maps_by_index() -> None:
    """複数Chunkを1リクエストへ送り、indexで元の入力順へ戻せることを確認する。"""

    # 準備: 返却順を意図的に逆にし、indexが対応付けに使われることを検証する。
    embedding_0 = [0.1, 0.2, 0.3]
    embedding_1 = [0.4, 0.5, 0.6]
    fake_embeddings = FakeEmbeddings(
        response=_response(
            SimpleNamespace(index=1, embedding=embedding_1),
            SimpleNamespace(index=0, embedding=embedding_0),
        )
    )

    # 実行: fake clientへ2つの本文を渡す。期待次元はテスト用に3へ下げる。
    result = embed_texts(
        ["Chunk A", "Chunk B"],
        client=FakeOpenAI(fake_embeddings),
        model="text-embedding-3-small",
        expected_dimensions=3,
    )

    # 検証: APIには配列・モデル・次元が渡され、結果は入力順に並ぶ。
    assert fake_embeddings.calls == [
        {
            "input": ["Chunk A", "Chunk B"],
            "model": "text-embedding-3-small",
            "dimensions": 3,
        }
    ]
    assert result.vectors == [embedding_0, embedding_1]
    assert result.model == "text-embedding-3-small"
    assert result.total_tokens == 12


def test_embed_texts_rejects_empty_text_before_api_call() -> None:
    """空本文をAPIへ送らず、入力不正として早期に拒否することを確認する。"""

    # 準備: 呼び出し回数を確認できるfakeを用意する。
    fake_embeddings = FakeEmbeddings()

    # 実行・検証: 空白本文を含む入力はValueErrorになり、APIを呼ばない。
    with pytest.raises(ValueError, match="empty text"):
        embed_texts(
            ["有効な本文", "  "],
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )
    assert fake_embeddings.calls == []


def test_embed_texts_converts_api_failure_to_application_error() -> None:
    """外部APIの例外をアプリ固有例外へ変換し、呼び出し側で扱えることを確認する。"""

    # 準備: OpenAI SDKが失敗した状態をfakeで再現する。
    fake_embeddings = FakeEmbeddings(error=TimeoutError("test-only timeout"))

    # 実行・検証: SecretやSDK固有詳細を利用者へ直接出さず、EmbeddingErrorにする。
    with pytest.raises(EmbeddingError, match="Embedding API request failed"):
        embed_texts(
            ["Chunk"],
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )


def test_embed_texts_rejects_dimension_mismatch() -> None:
    """APIから返った次元がDB契約と違う場合、保存前に拒否することを確認する。"""

    # 準備: 期待3次元に対して2次元のレスポンスを作る。
    fake_embeddings = FakeEmbeddings(
        response=_response(SimpleNamespace(index=0, embedding=[0.1, 0.2]))
    )

    # 実行・検証: 次元不一致はEmbeddingErrorとなる。
    with pytest.raises(EmbeddingError, match="response was invalid"):
        embed_texts(
            ["Chunk"],
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )


def test_embed_texts_rejects_duplicate_or_out_of_range_index() -> None:
    """indexの重複や範囲外を検出し、誤ったChunkへ保存しないことを確認する。"""

    # 準備: 2入力なのにindex=2を含む不正レスポンスを作る。
    fake_embeddings = FakeEmbeddings(
        response=_response(
            SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3]),
            SimpleNamespace(index=2, embedding=[0.4, 0.5, 0.6]),
        )
    )

    # 実行・検証: 不正indexを検出してDB保存前に失敗する。
    with pytest.raises(EmbeddingError, match="response was invalid"):
        embed_texts(
            ["Chunk A", "Chunk B"],
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )
