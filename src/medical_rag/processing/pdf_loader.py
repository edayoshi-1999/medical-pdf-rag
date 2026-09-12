"""PDFをページ単位のPageTextへ変換するモジュール。

このモジュールの責務はPDFからテキストを抽出することまでである。
Chunking、Embedding、DB保存、UI表示は後続のモジュールが担当する。
"""

from pathlib import Path

from pypdf import PdfReader

from ..models import PageText


class PDFLoadError(RuntimeError):
    """PDFの読み込みまたはページのテキスト抽出に失敗したことを表す例外。"""


def load_pdf(path: str | Path) -> list[PageText]:
    """PDFの全ページからテキストを抽出し、PageTextのリストを返す。

    Args:
        path: 読み込むPDFファイルのパス。文字列とPathの両方を受け付ける。

    Returns:
        PDFのページ順に並んだPageTextのリスト。抽出結果がNoneのページは
        空文字として保持し、ページ番号は1始まりにする。

    Raises:
        PDFLoadError: PDFを読み込めない場合、または特定ページの抽出に
            失敗した場合。ページ抽出の失敗時は問題のページ番号を含める。
    """

    pdf_path = Path(path)
    try:
        reader = PdfReader(pdf_path)
    except Exception as error:
        raise PDFLoadError(f"Failed to read PDF: {pdf_path}") from error

    # reader.pagesのindexは0始まりだが、Source表示に合わせて1始まりに変換する。
    pages: list[PageText] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text()
        except Exception as error:
            raise PDFLoadError(
                f"Failed to extract text from page {page_number}: {pdf_path}"
            ) from error

        pages.append(PageText(page_number=page_number, text=text or ""))

    return pages
