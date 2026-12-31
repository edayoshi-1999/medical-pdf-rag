"""Uploaded PDFを検索可能なDocument・Chunkへ登録するapplication layer。

このモジュールはStreamlitの画面を描画しない。UIから受け取ったfilenameとPDF bytesを
受け取り、PDF Loader、Chunking、Embedding、Vector Storeを決められた順番でつなぐ。
そのため、同じIndexing処理を将来FastAPIなど別の入口からも再利用できる。

UploadedFileはメモリ上のbytesを持つ一方、Day 1のload_pdfはファイルパスを受け取る。
この差を埋めるため、処理中だけ一時PDFを作り、finallyで削除する。
"""

from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import psycopg
from openai import OpenAI

from ..config import DEFAULT_EMBEDDING_DIMENSIONS
from ..external.embeddings import embed_texts
from ..models import IndexingResult
from ..processing.chunking import chunk_pages
from ..processing.figures import extract_figures
from ..processing.pdf_loader import check_copy_permission, load_pdf_with_report
from ..storage.figure_store import figures_indexed, save_pending_figures
from ..storage.vector_store import (
    VectorStoreError,
    find_document_id_by_hash,
    register_document_and_chunks,
    save_document_and_chunks,
)


class IndexingError(RuntimeError):
    """PDFをIndexing可能な状態へ変換できなかったことを表す例外。"""


def index_pdf(
    filename: str,
    pdf_bytes: bytes,
    *,
    connection: psycopg.Connection,
    client: OpenAI,
    embedding_model: str,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    include_figures: bool = False,
) -> IndexingResult:
    """PDF bytesをIndexingし、新規登録または既存Documentの結果を返す。

    Args:
        filename: UIでUploadされたPDFのファイル名。Source表示にも使う。
        pdf_bytes: PDF本体のbytes。ファイル名ではなく中身からhashを計算する。
        connection: pgvector adapter登録済みのPostgreSQL接続。
        client: OpenAIクライアント。Unit Testではfakeへ差し替える。
        embedding_model: ChunkをEmbeddingするモデル名。
        expected_dimensions: EmbeddingとDBに期待するベクトル次元。
        include_figures: 画像とキャプションを抽出し、Figure索引も登録するか。

    Returns:
        document_id、filename、file_hash、新規Chunk件数、重複再利用かを含む結果。

    Raises:
        ValueError: filename、PDF bytes、モデル、次元が不正な場合。
        IndexingError: 一時ファイル作成やPDFに検索可能な本文がない場合。
        PDFLoadError: PDF読み込みまたはページ抽出に失敗した場合。
        EmbeddingError: Embedding APIまたはレスポンス検証に失敗した場合。
        VectorStoreError: hash確認またはDB保存に失敗した場合。
    """

    _validate_inputs(filename, pdf_bytes, embedding_model, expected_dimensions)
    file_hash = sha256(pdf_bytes).hexdigest()

    # API料金と同じPDFの二重保存を避けるため、PDF解析やEmbeddingより先にhashを確認する。
    existing_document_id = find_document_id_by_hash(connection, file_hash)
    if existing_document_id is not None and (
        not include_figures or figures_indexed(connection, existing_document_id)
    ):
        return IndexingResult(
            document_id=existing_document_id,
            filename=filename,
            file_hash=file_hash,
            chunk_count=0,
            reused=True,
        )

    temporary_path: Path | None = None
    try:
        temporary_path = _write_temporary_pdf(pdf_bytes)
        chunks = []
        chunk_embeddings = None
        unverified_pages = ()
        if existing_document_id is None:
            pages, report = load_pdf_with_report(temporary_path)
            unverified_pages = tuple(item.page_number for item in report if not item.compared)
            chunks = chunk_pages(pages)
            if not chunks:
                raise IndexingError("PDF contains no extractable text")
        else:
            check_copy_permission(temporary_path)

        # 図の登録も依頼されたときは、両経路の権限検査を外部送信より先に終える。
        extraction = extract_figures(temporary_path) if include_figures else None
        if chunks:
            chunk_embeddings = embed_texts(
                [chunk.text for chunk in chunks],
                client=client,
                model=embedding_model,
                expected_dimensions=expected_dimensions,
            )
        figure_vectors: list[list[float]] = []
        if extraction is not None:
            search_texts = [figure.search_text for figure in extraction.figures]
            for offset in range(0, len(search_texts), 64):
                figure_vectors.extend(embed_texts(
                    search_texts[offset:offset + 64],
                    client=client,
                    model=embedding_model,
                    expected_dimensions=expected_dimensions,
                ).vectors)

        # 外部APIはロックの外で実行し、新規PDFのChunkとFigureは同時に確定する。
        inserted = False
        with connection.transaction() if include_figures else nullcontext():
            document_id = existing_document_id
            if chunk_embeddings is not None:
                chunk_data = dict(
                    filename=filename,
                    file_hash=file_hash,
                    chunks=chunks,
                    embedding_result=chunk_embeddings,
                    expected_dimensions=expected_dimensions,
                )
                if include_figures:
                    document_id, inserted = register_document_and_chunks(connection, **chunk_data)
                else:
                    document_id = save_document_and_chunks(connection, **chunk_data)
                    inserted = True
            assert document_id is not None
            figure_count = None
            if extraction is not None:
                figure_count = save_pending_figures(
                    connection, document_id, extraction.figures, figure_vectors,
                )
        exclusions = []
        if extraction is not None and figure_count is not None:
            exclusions = extraction.exclusions
        return IndexingResult(
            document_id=document_id,
            filename=filename,
            file_hash=file_hash,
            chunk_count=len(chunks) if inserted else 0,
            reused=not inserted,
            figure_count=figure_count,
            unverified_pages=unverified_pages,
            excluded_image_count=len(exclusions),
            figure_exclusion_reasons=dict(Counter(exclusion.reason for exclusion in exclusions)),
        )
    except (IndexingError, ValueError, VectorStoreError):
        raise
    finally:
        # PDF本文を一時的に置く目的はLoaderへpathを渡すことだけなので、成功・失敗を
        # 問わず処理終了時に削除する。削除失敗は元の処理結果を隠さないようにする。
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _validate_inputs(
    filename: str,
    pdf_bytes: bytes,
    embedding_model: str,
    expected_dimensions: int,
) -> None:
    """Indexing処理や外部APIへ進む前に入力を検証する。"""

    if not filename.strip():
        raise ValueError("filename must not be empty")
    if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
        raise ValueError("pdf_bytes must not be empty")
    if not embedding_model.strip():
        raise ValueError("embedding_model must not be empty")
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be greater than 0")


def _write_temporary_pdf(pdf_bytes: bytes) -> Path:
    """PDF bytesを一時ファイルへ保存し、Loaderへ渡すpathを返す。"""

    try:
        with NamedTemporaryFile(
            prefix="medical-rag-", suffix=".pdf", delete=False
        ) as file:
            file.write(pdf_bytes)
            return Path(file.name)
    except OSError as error:
        raise IndexingError("Could not create temporary PDF") from error
