"""Day 4 RetrievalのUnit Test。

OpenAI APIとPostgreSQLは外部境界のfakeへ置き換え、質問のEmbeddingから検索結果の
組み立てまでを決定的に検証する。実際のpgvector演算子の動作はIntegration Testで
確認する。
"""

from types import SimpleNamespace

import pytest

from medical_rag.external.embeddings import EmbeddingError
from medical_rag.models import RetrievedChunk
from medical_rag.application.retrieval import retrieve
from medical_rag.storage.vector_store import VectorStoreError, search_similar_chunks


class FakeEmbeddings:
    """OpenAIのembeddings.createだけを再現するテストダブル。"""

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
    """Retrievalが必要とするembeddings属性だけを持つfake client。"""

    def __init__(self, embeddings: FakeEmbeddings):
        self.embeddings = embeddings


class FakeTransaction:
    """psycopgのtransaction context managerを再現するfake。"""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class FakeCursor:
    """SELECT結果を固定値で返す、DB cursorのテストダブル。"""

    def __init__(self, connection: "FakeConnection"):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query: str, params: tuple[object, ...]):
        """検索SQLとパラメータを記録し、self.connectionの行を返す。"""

        self.connection.query = query
        self.connection.params = params
        if self.connection.error is not None:
            raise self.connection.error
        return self

    def fetchall(self):
        """fake DBが準備した検索結果を返す。"""

        return self.connection.rows


class FakeConnection:
    """検索関数が使うtransactionとcursorだけを再現するDB fake。"""

    def __init__(self, rows: list[tuple[object, ...]], error: Exception | None = None):
        self.rows = rows
        self.error = error
        self.query: str | None = None
        self.params: tuple[object, ...] | None = None

    def transaction(self):
        """transaction context managerを返す。"""

        return FakeTransaction()

    def cursor(self):
        """検索結果を返すcursorを作る。"""

        return FakeCursor(self)


def _response(vector: list[float]) -> object:
    """質問1件分のEmbedding APIレスポンスを作る。"""

    return SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=vector)],
        model="text-embedding-3-small",
        usage=SimpleNamespace(total_tokens=7),
    )


def _rows() -> list[tuple[object, ...]]:
    """DBが距離順に返したと仮定した、検索結果のfixtureを作る。"""

    return [
        (10, "pathology.pdf", 2, 0, "closest", 3, 0.12),
        (10, "pathology.pdf", 1, 1, "second", 4, 0.28),
        (11, "respiratory.pdf", 4, 0, "third", 5, 0.41),
    ]


def test_retrieve_embeds_question_and_returns_retrieved_chunks() -> None:
    """質問を1回Embeddingし、Top-kの本文・出典・距離を返すことを確認する。"""

    # 準備: 質問用fake APIと、距離順のDB検索結果を用意する。
    fake_embeddings = FakeEmbeddings(response=_response([0.1, 0.2, 0.3]))
    connection = FakeConnection(_rows()[:2])

    # 実行: Retrievalの公開関数へ質問とtop_k=2を渡す。
    results = retrieve(
        "扁平上皮癌の組織学的特徴は？",
        connection=connection,
        client=FakeOpenAI(fake_embeddings),
        model="text-embedding-3-small",
        top_k=2,
        expected_dimensions=3,
    )

    # 検証: 質問がAPIへ渡り、DB結果のmetadataとdistanceが保たれる。
    assert fake_embeddings.calls == [
        {
            "input": ["扁平上皮癌の組織学的特徴は？"],
            "model": "text-embedding-3-small",
            "dimensions": 3,
        }
    ]
    assert results == [
        RetrievedChunk(
            document_id=10,
            filename="pathology.pdf",
            page_number=2,
            chunk_index=0,
            content="closest",
            token_count=3,
            distance=0.12,
        ),
        RetrievedChunk(
            document_id=10,
            filename="pathology.pdf",
            page_number=1,
            chunk_index=1,
            content="second",
            token_count=4,
            distance=0.28,
        ),
    ]
    assert connection.params is not None
    assert connection.params[1] == 2


def test_search_similar_chunks_uses_cosine_distance_order_and_limit() -> None:
    """DB検索関数がcosine distanceの昇順とLIMITをSQLへ指定することを確認する。"""

    # 準備: DBが返す行と、3次元のQuery Vectorを用意する。
    connection = FakeConnection(_rows()[:2])

    # 実行: DB検索だけを呼び出し、RetrievalとDB処理の境界を確認する。
    results = search_similar_chunks(
        connection,
        query_embedding=[0.1, 0.2, 0.3],
        top_k=2,
        expected_dimensions=3,
    )

    # 検証: 検索結果がDBの距離順で返り、SQLに距離順とLIMITがある。
    assert [result.distance for result in results] == [0.12, 0.28]
    assert connection.query is not None
    assert "<=>" in connection.query
    assert "ORDER BY distance ASC" in connection.query
    assert "LIMIT %s" in connection.query


def test_search_similar_chunks_returns_empty_list_when_database_has_no_chunks() -> None:
    """検索対象Chunkがない場合に、障害ではなく空のlistを返すことを確認する。"""

    # 準備: DBが0行を返す状態を作る。
    connection = FakeConnection([])

    # 実行: 有効なQuery Vectorで検索する。
    results = search_similar_chunks(
        connection,
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5,
        expected_dimensions=3,
    )

    # 検証: 0件は正常な検索結果として空のlistになる。
    assert results == []


def test_retrieve_rejects_invalid_question_and_top_k_before_external_calls() -> None:
    """不正な質問やtop_kでEmbedding・DBへ進まないことを確認する。"""

    # 準備: 呼び出し回数を記録できるfakeを用意する。
    fake_embeddings = FakeEmbeddings(response=_response([0.1, 0.2, 0.3]))
    connection = FakeConnection(_rows())

    # 実行・検証: 空質問と0件指定は、外部処理の前にValueErrorになる。
    with pytest.raises(ValueError, match="question must not be empty"):
        retrieve(
            "   ",
            connection=connection,
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        retrieve(
            "質問",
            connection=connection,
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            top_k=0,
            expected_dimensions=3,
        )
    assert fake_embeddings.calls == []
    assert connection.query is None


def test_search_similar_chunks_rejects_wrong_dimension_before_database_call() -> None:
    """Query Vectorの次元不一致でDB検索せず、契約違反を検出することを確認する。"""

    # 準備: 期待3次元に対して2次元のQuery Vectorを作る。
    connection = FakeConnection(_rows())

    # 実行・検証: 次元不一致はValueErrorとなり、SQLを実行しない。
    with pytest.raises(ValueError, match="dimension does not match"):
        search_similar_chunks(
            connection,
            query_embedding=[0.1, 0.2],
            top_k=5,
            expected_dimensions=3,
        )
    assert connection.query is None


def test_retrieve_propagates_embedding_failure_without_database_search() -> None:
    """Query Embedding失敗時にDB検索せず、EmbeddingErrorを伝えることを確認する。"""

    # 準備: OpenAI APIが失敗する状態をfakeで再現する。
    fake_embeddings = FakeEmbeddings(error=TimeoutError("test-only timeout"))
    connection = FakeConnection(_rows())

    # 実行・検証: API境界のEmbeddingErrorが呼び出し側へ伝わる。
    with pytest.raises(EmbeddingError, match="Embedding API request failed"):
        retrieve(
            "質問",
            connection=connection,
            client=FakeOpenAI(fake_embeddings),
            model="text-embedding-3-small",
            expected_dimensions=3,
        )
    assert connection.query is None


def test_search_similar_chunks_converts_database_failure_to_vector_store_error() -> None:
    """DB検索失敗をアプリ固有例外へ変換し、DB詳細を直接返さないことを確認する。"""

    # 準備: DB cursorが失敗する状態をfakeで再現する。
    connection = FakeConnection([], error=ConnectionError("test-only database failure"))

    # 実行・検証: VectorStoreErrorになり、内部のDB例外文言は公開メッセージにしない。
    with pytest.raises(VectorStoreError, match="Similar Chunk search failed"):
        search_similar_chunks(
            connection,
            query_embedding=[0.1, 0.2, 0.3],
            top_k=5,
            expected_dimensions=3,
        )


def test_figure_retrieval_reuses_vector_and_keeps_chunks_on_figure_failure(monkeypatch):
    """質問ベクトルを一度だけ生成し、Figure障害でも既存の本文検索結果を返す。"""

    from medical_rag.application import retrieval
    from medical_rag.external.embeddings import EmbeddingResult
    from medical_rag.storage.vector_store import VectorStoreError

    vector = [1.0, 0.0]
    embedded = []
    chunks = [object()]
    queries = []

    def embed(texts, **_kwargs):
        embedded.extend(texts)
        return EmbeddingResult([vector], "fake", 1)

    def chunk_search(_connection, *, query_embedding, **_kwargs):
        queries.append(query_embedding)
        return chunks

    def figure_search(_connection, *, query_embedding, **_kwargs):
        queries.append(query_embedding)
        raise VectorStoreError("Figure test failure")

    monkeypatch.setattr(retrieval, "embed_texts", embed)
    monkeypatch.setattr(retrieval, "search_similar_chunks", chunk_search)
    monkeypatch.setattr(retrieval, "search_similar_figures", figure_search)
    result = retrieval.retrieve_with_figures(
        "図はどれ？", connection=object(), client=object(), model="fake", expected_dimensions=2,
    )
    assert embedded == ["図はどれ？"]
    assert len(queries) == 2 and all(item is vector for item in queries)
    assert result.chunks == chunks
    assert result.figures == []
    assert result.figure_search_failed
