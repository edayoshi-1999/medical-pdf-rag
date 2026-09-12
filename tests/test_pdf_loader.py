from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, StreamObject

from medical_rag.models import PageText
from medical_rag.processing.pdf_loader import PDFLoadError, load_pdf


def _write_text_pdf(path: Path) -> None:
    """テスト用に、文字ページと空ページを持つ2ページPDFを作成する。

    実際のPDFを使って公開関数を検証するためのfixture helper。
    医学知識や外部ファイルに依存しない、決定的な入力を毎回作る。
    """

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = StreamObject()
    stream._data = b"BT /F1 12 Tf 72 200 Td (Medical text) Tj ET"
    page[NameObject("/Contents")] = writer._add_object(stream)

    writer.add_blank_page(width=300, height=300)
    with path.open("wb") as file:
        writer.write(file)


def test_load_pdf_returns_text_and_one_based_page_numbers(tmp_path: Path) -> None:
    """文字を含むページのtextと、1始まりのページ番号を返すことを確認する。"""

    # 準備: 文字ページと空ページを持つテストPDFを作る。
    pdf_path = tmp_path / "sample.pdf"
    _write_text_pdf(pdf_path)

    # 実行: PDF Loaderの公開関数を呼ぶ。
    pages = load_pdf(pdf_path)

    # 検証: ページ順、抽出text、1始まりのpage_numberを確認する。
    assert pages[0] == PageText(page_number=1, text="Medical text")
    assert pages[1] == PageText(page_number=2, text="")


def test_load_pdf_reports_page_when_extraction_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ページ抽出に失敗したとき、ページ番号付きPDFLoadErrorになることを確認する。"""

    # 準備: extract_textが失敗するFakeReaderをPDF Loaderの境界に差し替える。
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"not used by the fake reader")

    class BrokenPage:
        def extract_text(self) -> str:
            raise ValueError("invalid content stream")

    class FakeReader:
        def __init__(self, _path: Path) -> None:
            pass

        pages = [BrokenPage()]

    monkeypatch.setattr("medical_rag.processing.pdf_loader.PdfReader", FakeReader)

    # 実行・検証: ページ番号を含むアプリ固有例外が伝わることを確認する。
    with pytest.raises(PDFLoadError, match="page 1"):
        load_pdf(pdf_path)
