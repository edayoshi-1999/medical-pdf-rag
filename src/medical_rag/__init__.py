"""医学PDF RAGアプリのコアパッケージ。

このパッケージでは、StreamlitなどのUIから分離したRAGの中核処理を
段階的に追加する。Day 1・Day 2のPDF処理に加え、Day 3ではEmbeddingと
PostgreSQL保存の境界を公開し、Day 4ではRetrievalの境界を公開する。
"""

from .processing.chunking import chunk_pages
from .config import ConfigurationError, Settings, load_settings
from .application.retrieval import DEFAULT_RETRIEVAL_TOP_K, retrieve
from .external.embeddings import EmbeddingError, EmbeddingResult, embed_texts
from .models import Chunk, PageText, RetrievedChunk
from .processing.pdf_loader import PDFLoadError, load_pdf
from .storage.vector_store import (
    VectorStoreError,
    connect_database,
    find_document_id_by_hash,
    search_similar_chunks,
    save_document_and_chunks,
)

__all__ = [
    "Chunk",
    "ConfigurationError",
    "EmbeddingError",
    "EmbeddingResult",
    "PDFLoadError",
    "PageText",
    "RetrievedChunk",
    "Settings",
    "VectorStoreError",
    "chunk_pages",
    "connect_database",
    "embed_texts",
    "find_document_id_by_hash",
    "load_pdf",
    "load_settings",
    "search_similar_chunks",
    "save_document_and_chunks",
    "DEFAULT_RETRIEVAL_TOP_K",
    "retrieve",
]
