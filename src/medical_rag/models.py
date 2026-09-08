"""RAGパイプラインで受け渡す基本データ構造を定義するモジュール。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """PDFの1ページ分の抽出テキストとページ番号。

    ``page_number``は、将来Sourceとして「p. 42」のように表示するため、
    Pythonの配列indexとは異なり1始まりで保持する。
    """

    page_number: int
    text: str
