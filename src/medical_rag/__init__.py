"""医学PDF RAGアプリのコアパッケージ。

このパッケージでは、StreamlitなどのUIから分離したRAGの中核処理を
段階的に追加する。Day 1・Day 2のPDF処理、Day 3のEmbeddingとPostgreSQL保存、
Day 4のRetrieval、Day 5のPromptとGenerationの境界を順に公開する。
"""

from .processing.chunking import chunk_pages
from .config import ConfigurationError, Settings, load_settings
from .application.generation import NO_CONTEXT_ANSWER, generate_answer
from .application.retrieval import DEFAULT_RETRIEVAL_TOP_K, retrieve
from .external.embeddings import EmbeddingError, EmbeddingResult, embed_texts
from .external.openai_generation import GenerationError, generate_text
from .models import (
    AnswerResult,
    Chunk,
    GenerationPrompt,
    GenerationResult,
    PageText,
    RetrievedChunk,
)
from .processing.pdf_loader import PDFLoadError, load_pdf
from .application.prompting import build_context, build_generation_prompt
from .storage.vector_store import (
    VectorStoreError,
    connect_database,
    find_document_id_by_hash,
    search_similar_chunks,
    save_document_and_chunks,
)

__all__ = [
    "Chunk",
    "AnswerResult",
    "ConfigurationError",
    "EmbeddingError",
    "EmbeddingResult",
    "GenerationError",
    "GenerationPrompt",
    "GenerationResult",
    "PDFLoadError",
    "PageText",
    "RetrievedChunk",
    "Settings",
    "VectorStoreError",
    "NO_CONTEXT_ANSWER",
    "build_context",
    "build_generation_prompt",
    "chunk_pages",
    "connect_database",
    "embed_texts",
    "find_document_id_by_hash",
    "generate_answer",
    "generate_text",
    "load_pdf",
    "load_settings",
    "search_similar_chunks",
    "save_document_and_chunks",
    "DEFAULT_RETRIEVAL_TOP_K",
    "retrieve",
]
