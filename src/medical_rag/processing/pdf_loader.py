"""PDFからページ単位の本文を取得し、和文が欠落するページを補う。"""

from contextlib import closing
from dataclasses import dataclass
import logging
from pathlib import Path
import re

import pypdf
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


@dataclass(frozen=True)
class PageExtraction:
    """本文やファイル名を含めず、抽出結果を後から検証するための記録。"""

    page_number: int
    extractor: str
    reason: str
    compared: bool
    loader_version: int = 2
    pypdf_version: str = pypdf.__version__
    pdfium_version: str = str(pdfium.PYPDFIUM_INFO)
    pdfium_engine_version: str = str(pdfium.PDFIUM_INFO)


def load_pdf(path: str | Path) -> list[PageText]:
    """従来の呼び出し元にはページ順の本文だけを返す。"""
    return load_pdf_with_report(path)[0]


def load_pdf_with_report(path: str | Path) -> tuple[list[PageText], list[PageExtraction]]:
    """権限を確認した二つの抽出器を照合し、本文とページごとの採用理由を返す。"""
    primary = _read_pypdf(Path(path))
    alternative = _read_pdfium(Path(path))
    if len(primary) != len(alternative):
        raise PDFLoadError("本文抽出器間でPDFのページ数が一致しません。")

    pages = []
    report = []
    for i, (main, other) in enumerate(zip(primary, alternative, strict=True), 1):
        text, decision = _select_text(main, other, i)
        pages.append(PageText(i, text))
        report.append(decision)
    if any(not item.compared for item in report):
        _LOG.warning("一部ページで本文抽出器を比較できませんでした。")
    return pages, report


def _open_reader(path: Path) -> PdfReader:
    """PDFを開き、コピー権限が確認できた場合だけreaderを返す。"""
    try:
        reader = PdfReader(path)
    except Exception as error:
        raise PDFLoadError("PDFを開けませんでした。") from error
    try:
        if reader.is_encrypted and (
            reader.are_permissions_valid is not True
            or not (reader.user_access_permissions or 0) & UserAccessPermissions.EXTRACT
        ):
            raise PDFCopyRestrictedError("PDFのコピー権限を確認できませんでした。")
    except Exception as error:
        reader.close()
        raise PDFCopyRestrictedError("PDFのコピー権限を確認できませんでした。") from error
    return reader


def check_copy_permission(path: Path) -> None:
    """既存文書への図の追加時もpypdf側の権限検査を行う。"""
    with _open_reader(path):
        pass


def _read_pypdf(path: Path) -> list[str | None]:
    """権限判定後のページ抽出エラーだけを、空ページとは異なるNoneで保持する。"""
    pages = []
    with _open_reader(path) as reader:
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append(None)
    return pages


def _read_pdfium(path: Path) -> list[str | None]:
    """権限確認が完了するまで、代替本文を採用する処理には進まない。"""
    texts = []
    try:
        with PDFIUM_LOCK, pdfium.PdfDocument(path) as document:
            if not raw.FPDF_GetDocPermissions(document) & UserAccessPermissions.EXTRACT:
                raise PDFCopyRestrictedError("PDFはコピーを許可していません。")
            for page in document:
                with closing(page):
                    try:
                        with closing(page.get_textpage()) as text_page:
                            text = text_page.get_text_bounded().replace("\r\n", "\n")
                    except (pdfium.PdfiumError, OSError, ValueError):
                        text = None
                    texts.append(text)
    except (pdfium.PdfiumError, OSError, ValueError) as error:
        raise PDFLoadError("PDFiumでPDFの権限またはページを確認できません。") from error
    return texts


def _looks_corrupt(text: str) -> bool:
    """置換文字や非表示文字が密集する本文を判定する。少数の混入では拒否しない。"""
    bad = len(_INVALID_TEXT.findall(text))
    return bad >= 8 and bad * 20 >= len("".join(text.split()))


def _select_text(
    primary: str | None, alternative: str | None, page_number: int,
) -> tuple[str, PageExtraction]:
    """一方だけで読めた場合、両者で比較できた場合、復元不能を分ける。"""
    if primary is None or alternative is None:
        available = alternative if primary is None else primary
        if not available or not available.strip() or _looks_corrupt(available):
            raise PDFLoadError(f"抽出失敗または文字化けのため登録できません（page {page_number}）。")
        if primary is None:
            return available, PageExtraction(page_number, "pdfium", "pypdf_failed", False)
        return available, PageExtraction(page_number, "pypdf", "pdfium_failed", False)

    if alternative.strip() and not _looks_corrupt(alternative):
        if not primary.strip():
            return alternative, PageExtraction(page_number, "pdfium", "empty_primary", True)

        # 文字化けの解消は言語に依存しない。短いラベルへの置換は防ぐ。
        bad = len(_INVALID_TEXT.findall(primary))
        fewer_errors = bad >= 8 and len(_INVALID_TEXT.findall(alternative)) * 2 <= bad
        if _looks_corrupt(primary) and fewer_errors:
            letters = sum(c.isalpha() and not _INVALID_TEXT.match(c) for c in alternative)
            if letters >= 12 and letters >= sum(c.isalpha() for c in primary) * 0.5:
                return alternative, PageExtraction(page_number, "pdfium", "corruption_reduced", True)

        recovered = len(_JAPANESE.findall(alternative))
        kept = len(_JAPANESE.findall(primary))
        kana = len(_KANA.findall(alternative))
        if recovered - kept >= 12 and kept * 3 < recovered and (kana >= 4 or fewer_errors):
            return alternative, PageExtraction(page_number, "pdfium", "japanese_recovered", True)

        # かなの増加とページ全体の文字量の増加が同時に大きい場合は部分欠落も補う。
        if (recovered - kept >= 100 and kept * 2 <= recovered
                and kana - len(_KANA.findall(primary)) >= 20
                and len("".join(alternative.split())) >= len("".join(primary.split())) * 1.5):
            return alternative, PageExtraction(page_number, "pdfium", "partial_japanese_loss", True)

    if _looks_corrupt(primary):
        raise PDFLoadError(f"文字化けを解消できませんでした（page {page_number}）。")
    return primary, PageExtraction(page_number, "pypdf", "primary_kept", True)
