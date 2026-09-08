"""医学PDF RAGアプリのコアパッケージ。

このパッケージでは、StreamlitなどのUIから分離したRAGの中核処理を
段階的に追加する。Day 1ではPageTextとPDF Loaderを公開する。
"""

from .models import PageText
from .pdf_loader import PDFLoadError, load_pdf

__all__ = ["PDFLoadError", "PageText", "load_pdf"]
