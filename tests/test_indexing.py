"""Indexing application layerのUnit Test。

PDF Loader、Embedding API、Vector Storeを境界でfakeへ置き換え、PDF bytesから
Indexing結果までの順序と、重複Upload・空PDF時の観測可能な振る舞いを確認する。
"""

from pathlib import Path

import pytest

from medical_rag.application import indexing
from medical_rag.external.embeddings import EmbeddingResult
from medical_rag.models import Chunk, IndexingResult, PageText


class FakeConnection:
    """Indexingが依存するDB接続を表すテスト用の識別オブジェクト。"""


class FakeClient:
    """Embedding APIを呼ばないテスト用のOpenAI client。"""


def test_index_pdf_runs_pipeline_and_deletes_temporary_file(monkeypatch) -> None:
    """新規PDFがhash確認、抽出、Chunking、Embedding、保存の順で処理されることを確認する。"""

    # Arrange: 各境界の呼び出し順と引数を記録するfakeを準備する。
    calls: list[str] = []
    temporary_paths: list[Path] = []
    connection = FakeConnection()
    chunk = Chunk(page_number=1, chunk_index=0, text="本文", token_count=1)

    def fake_find(_connection, file_hash):
        calls.append(f"find:{file_hash}")
        return None

    def fake_load(path):
        calls.append("load")
        path = Path(path)
        temporary_paths.append(path)
        assert path.exists()
        return [PageText(page_number=1, text="本文")], []

    def fake_chunk(_pages):
        calls.append("chunk")
        return [chunk]

    def fake_embed(texts, **_kwargs):
        calls.append("embed")
        assert texts == ["本文"]
        return EmbeddingResult(vectors=[[0.1, 0.2, 0.3]], model="test", total_tokens=1)

    def fake_save(_connection, **kwargs):
        calls.append("save")
        assert kwargs["filename"] == "sample.pdf"
        assert kwargs["chunks"] == [chunk]
        return 42

    monkeypatch.setattr(indexing, "find_document_id_by_hash", fake_find)
    monkeypatch.setattr(indexing, "load_pdf_with_report", fake_load)
    monkeypatch.setattr(indexing, "chunk_pages", fake_chunk)
    monkeypatch.setattr(indexing, "embed_texts", fake_embed)
    monkeypatch.setattr(indexing, "save_document_and_chunks", fake_save)

    # Act: 新規PDFのIndexingを実行する。
    result = indexing.index_pdf(
        "sample.pdf",
        b"pdf bytes for test",
        connection=connection,
        client=FakeClient(),
        embedding_model="test-embedding-model",
        expected_dimensions=3,
    )

    # Assert: 処理順、結果、temporary fileのcleanupを確認する。
    assert calls[0].startswith("find:")
    assert calls[1:] == ["load", "chunk", "embed", "save"]
    assert result == IndexingResult(
        document_id=42,
        filename="sample.pdf",
        file_hash="dbd1a0f4f2349b911f0a5daef0de13549a67d1c80479b1379ba115e03c0c5db0",
        chunk_count=1,
        reused=False,
    )
    assert temporary_paths
    assert not temporary_paths[0].exists()


def test_index_pdf_reuses_existing_document_before_pdf_or_embedding(monkeypatch) -> None:
    """同じPDFの再Uploadでは、PDF処理とEmbedding APIを呼ばず既存IDを返すことを確認する。"""

    # Arrange: hash lookupだけが既存IDを返し、後続境界は呼ばれたら失敗するfakeにする。
    calls: list[str] = []
    monkeypatch.setattr(
        indexing,
        "find_document_id_by_hash",
        lambda _connection, _file_hash: calls.append("find") or 7,
    )
    monkeypatch.setattr(indexing, "load_pdf_with_report", lambda _path: calls.append("load"))
    monkeypatch.setattr(indexing, "chunk_pages", lambda _pages: calls.append("chunk"))
    monkeypatch.setattr(
        indexing,
        "embed_texts",
        lambda *_args, **_kwargs: calls.append("embed"),
    )
    monkeypatch.setattr(
        indexing,
        "save_document_and_chunks",
        lambda *_args, **_kwargs: calls.append("save"),
    )

    # Act: 既存hashに一致するPDFを再Indexingする。
    result = indexing.index_pdf(
        "same.pdf",
        b"same PDF",
        connection=FakeConnection(),
        client=FakeClient(),
        embedding_model="test-embedding-model",
        expected_dimensions=3,
    )

    # Assert: hash確認だけを行い、既存IDを再利用した結果になる。
    assert calls == ["find"]
    assert result.document_id == 7
    assert result.reused is True
    assert result.chunk_count == 0


def test_index_pdf_rejects_pdf_without_chunks_before_embedding(monkeypatch) -> None:
    """本文Chunkが0件のPDFをEmbeddingせず、temporary fileも削除することを確認する。"""

    # Arrange: Loaderは空ページだけ返し、Chunkerも空listを返す。
    temporary_paths: list[Path] = []
    monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_args: None)

    def fake_load(path):
        path = Path(path)
        temporary_paths.append(path)
        return [PageText(page_number=1, text="")], []

    monkeypatch.setattr(indexing, "load_pdf_with_report", fake_load)
    monkeypatch.setattr(indexing, "chunk_pages", lambda pages: [])
    monkeypatch.setattr(
        indexing,
        "embed_texts",
        lambda *args, **kwargs: pytest.fail("空PDFではEmbeddingを呼ばない"),
    )

    # Act / Assert: 空ChunkはIndexingErrorになり、外部APIへ進まない。
    with pytest.raises(indexing.IndexingError, match="no extractable text"):
        indexing.index_pdf(
            "empty.pdf",
            b"not-empty-bytes-but-no-text",
            connection=FakeConnection(),
            client=FakeClient(),
            embedding_model="test-embedding-model",
            expected_dimensions=3,
        )
    assert temporary_paths
    assert not temporary_paths[0].exists()
