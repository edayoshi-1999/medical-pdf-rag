"""RAGパイプラインで受け渡す基本データ構造を定義するモジュール。

Day 1ではPDFページの抽出結果であるPageTextを定義し、Day 2では
検索・Embeddingの単位となるChunkを追加した。Day 4では、質問に対する
検索結果を表すRetrievedChunkを追加する。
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


@dataclass(frozen=True)
class RetrievedChunk:
    """質問に対してVector Searchで取得されたChunkと検索結果情報。

    Embeddingベクトルそのものは、検索結果として画面やGenerationへ渡す必要が
    ないため保持しない。一方、本文と出典はContext構築やSource表示に必要であり、
    distanceは「なぜこのChunkが上位なのか」を確認するために保持する。

    Attributes:
        document_id: 所属するDocumentのDB上のID。
        filename: Source表示に使うPDFファイル名。
        page_number: PDF上の1始まりのページ番号。
        chunk_index: ページ内でのChunk番号。
        content: 検索で取得されたChunk本文。
        token_count: Chunk本文のtoken数。
        distance: Query Vectorとのcosine distance。小さいほど近い。
    """

    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    distance: float
