"""RAGパイプラインで受け渡す基本データ構造を定義するモジュール。

Day 1ではPDFページの抽出結果であるPageTextを定義し、Day 2では
検索・Embeddingの単位となるChunkを追加した。Day 4では、質問に対する
検索結果を表すRetrievedChunkを追加し、Day 5ではPromptとGenerationの結果を
表すデータ構造を追加する。
"""

from dataclasses import dataclass, field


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


@dataclass(frozen=True)
class GenerationPrompt:
    """Responses APIへ渡す、指示と入力を分けたPrompt。

    ``instructions``には回答方針や禁止事項を入れ、``input``には今回の質問と
    Retrievalで得たContextを入れる。役割を分けることで、Prompt構築処理を
    OpenAI API呼び出しから独立してテスト・確認できる。
    """

    instructions: str
    input: str


@dataclass(frozen=True)
class GenerationResult:
    """LLMの外部API呼び出しから得た回答テキスト。

    Source情報はこの型に含めない。正式なSourceはLLMが生成した文字列ではなく、
    呼び出し前から保持しているRetrievedChunkを使うためである。
    """

    answer: str
    model: str
    response_id: str | None


@dataclass(frozen=True)
class AnswerResult:
    """Application層が返す回答と、検索結果由来のSource。

    ``answer``はGenerationの出力、``sources``はRetrievedChunkの一覧であり、
    2つを同じ文字列へ埋め込まずに保持する。将来のUIはこの2つを別々に表示できる。
    """

    answer: str
    sources: list[RetrievedChunk]
    model: str | None
    response_id: str | None


@dataclass(frozen=True)
class DocumentSummary:
    """DBに登録されているPDFを画面へ表示するための概要。"""

    document_id: int
    filename: str
    created_at: str
    chunk_count: int


@dataclass(frozen=True)
class IndexingResult:
    """PDF Indexingの結果をUIへ返す値。

    ``reused`` がTrueのときは既存の文書とChunkを再利用した。Figureの追加処理は
    独立しており、``figure_count`` は今回登録した図の件数（図の処理を省いた場合はNone）を表す。
    """

    document_id: int
    filename: str
    file_hash: str
    chunk_count: int
    reused: bool
    figure_count: int | None = None
    unverified_pages: tuple[int, ...] = ()
    excluded_image_count: int = 0
    figure_exclusion_reasons: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Figure:
    """抽出した画像と、同じページで結び付けた検索用の文章。"""

    page_number: int
    figure_index: int
    label: str
    image_bytes: bytes = field(repr=False)
    caption: str
    nearby_text: str

    @property
    def search_text(self) -> str:
        """キャプションと周辺本文を一つのテキストEmbeddingにする。"""

        return "\n".join(filter(None, (self.caption, self.nearby_text)))


@dataclass(frozen=True)
class FigureSource:
    """質問時の画像候補。削除後も履歴のラベルとキャプションは保持する。"""

    figure_id: int | None
    filename: str
    page_number: int
    label: str
    caption: str
    distance: float
    image_bytes: bytes | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ChatTurn:
    """会話履歴に表示する質問・回答・Sourceの1組。"""

    question: str
    answer: str
    sources: list[RetrievedChunk]
    figures: list[FigureSource] = field(default_factory=list)
