"""RAGパイプラインで受け渡す基本データ構造を定義するモジュール。

Day 1ではPDFページの抽出結果であるPageTextを定義し、Day 2では
検索・Embeddingの単位となるChunkを追加する。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """PDFの1ページ分の抽出テキストとページ番号。

    ``page_number``は、将来Sourceとして「p. 42」のように表示するため、
    Pythonの配列indexとは異なり1始まりで保持する。
    """

    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """1ページ分の本文を分割した、検索・Embeddingの最小単位。

    ``document_id``はまだ持たせない。Day 2ではPDF処理とChunkingに集中し、
    DBのdocumentsテーブルで発行されるdocument_idはDay 3の保存時に関連付ける。
    """

    page_number: int
    chunk_index: int
    text: str
    token_count: int
