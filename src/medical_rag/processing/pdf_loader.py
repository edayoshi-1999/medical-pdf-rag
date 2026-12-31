"""PDFからページ単位の本文を取得し、和文が欠落するページを補う。"""

from contextlib import closing
import logging
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.constants import UserAccessPermissions
import pypdfium2 as pdfium
from pypdfium2 import raw

from ..models import PageText
from .pdfium_runtime import PDFIUM_LOCK


_LOG = logging.getLogger(__name__)
_JAPANESE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u9fff]")
_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\uf8ff\ufffd]")


class PDFLoadError(RuntimeError):
    """PDFの読み取りや品質確認に失敗したことを表す例外。"""


class PDFCopyRestrictedError(PDFLoadError):
    """コピーを許可していないPDFを外部APIや索引へ流さないための例外。"""


def load_pdf(path: str | Path) -> list[PageText]:
    """pypdfとPDFiumの本文を照合し、1始まりのページ番号と本文を返す。

    ページの順序・空ページを維持する。Unicodeへの変換で和文が失われた場合は
    同じページのPDFium出力を使う。コピー不可のPDFは抽出の前に拒否する。
    """
    pdf_path = Path(path)
    primary = _read_pypdf(pdf_path)
    try:
        alternative = _read_pdfium(pdf_path)
    except PDFCopyRestrictedError:
        raise
    except (pdfium.PdfiumError, OSError, ValueError) as error:
        # 比較器が読めないときは従来の可読本文を使う。明らかな化けは黙って登録しない。
        _LOG.warning("PDFiumによる本文の比較ができませんでした。")
        if any(_looks_corrupt(text) for text in primary):
            raise PDFLoadError("PDFの文字化けを解消できませんでした。") from error
        return [PageText(i, text) for i, text in enumerate(primary, 1)]

    if len(primary) != len(alternative):
        raise PDFLoadError("本文抽出器間でPDFのページ数が一致しません。")
    return [
        PageText(i, _select_text(main, other, i))
        for i, (main, other) in enumerate(zip(primary, alternative, strict=True), 1)
    ]


def _read_pypdf(path: Path) -> list[str]:
    """通常のパーサーで閲覧できるPDFを開き、コピー権限を確認して抽出する。"""
    try:
        reader = PdfReader(path)
    except Exception as error:
        raise PDFLoadError("PDFを開けませんでした。") from error
    with reader:
        if reader.is_encrypted and (
            reader.are_permissions_valid is not True
            or not (reader.user_access_permissions or 0) & UserAccessPermissions.EXTRACT
        ):
            raise PDFCopyRestrictedError("PDFのコピー権限を確認できませんでした。")

        pages = []
        for number, page in enumerate(reader.pages, 1):
            try:
                pages.append(page.extract_text() or "")
            except Exception as error:
                raise PDFLoadError(f"Failed to extract text from page {number}") from error
        return pages


def _read_pdfium(path: Path) -> list[str]:
    """描画エンジンの文字レイヤーを、Figure処理と同じ排他制御の下で読む。"""
    texts = []
    with PDFIUM_LOCK, pdfium.PdfDocument(path) as document:
        if not raw.FPDF_GetDocPermissions(document) & UserAccessPermissions.EXTRACT:
            raise PDFCopyRestrictedError("PDFはコピーを許可していません。")
        for page in document:
            with closing(page), closing(page.get_textpage()) as text_page:
                texts.append(text_page.get_text_bounded().replace("\r\n", "\n"))
    return texts


def _looks_corrupt(text: str) -> bool:
    """置換文字や非表示文字が密集する本文を判定する。少数の混入では拒否しない。"""
    bad = len(_INVALID_TEXT.findall(text))
    return bad >= 8 and bad * 20 >= len("".join(text.split()))


def _select_text(primary: str, alternative: str, page_number: int) -> str:
    """ページ全体の言語を決めつけず、同じページで回復した和文を比較する。"""
    if alternative.strip() and not _looks_corrupt(alternative):
        recovered = len(_JAPANESE.findall(alternative))
        kept = len(_JAPANESE.findall(primary))
        # 図や英文のページも自然な入力。少量のCJK文字が増えただけでは切り替えない。
        kana = len(_KANA.findall(alternative))
        primary_bad = len(_INVALID_TEXT.findall(primary))
        fewer_bad_chars = (
            primary_bad >= 8 and len(_INVALID_TEXT.findall(alternative)) * 2 <= primary_bad
        )
        if not primary.strip() or (
            recovered - kept >= 12 and kept * 3 < recovered and (kana >= 4 or fewer_bad_chars)
        ):
            return alternative
    if _looks_corrupt(primary):
        raise PDFLoadError(f"文字化けを解消できませんでした（page {page_number}）。")
    return primary
