"""医学PDF RAGアプリのコアパッケージ。

このパッケージでは、StreamlitなどのUIから分離したRAGの中核処理を
段階的に追加する。Day 1ではPageTextとPDF Loader、Day 2ではChunkingを公開する。
"""

from .chunking import chunk_pages
from .models import Chunk, PageText
from .pdf_loader import PDFLoadError, load_pdf

__all__ = ["Chunk", "PDFLoadError", "PageText", "chunk_pages", "load_pdf"]
