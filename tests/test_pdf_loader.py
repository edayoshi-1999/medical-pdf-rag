from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.constants import UserAccessPermissions
from pypdf.generic import DictionaryObject, NameObject, StreamObject

from medical_rag.application import indexing
from medical_rag.models import PageText
from medical_rag.processing.figures import extract_figures
from medical_rag.processing import pdf_loader
from medical_rag.processing.pdf_loader import PDFCopyRestrictedError, PDFLoadError, load_pdf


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
        is_encrypted = False

        def __init__(self, _path: Path) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        pages = [BrokenPage()]

    monkeypatch.setattr("medical_rag.processing.pdf_loader.PdfReader", FakeReader)

    # 実行・検証: ページ番号を含むアプリ固有例外が伝わることを確認する。
    with pytest.raises(PDFLoadError, match="page 1"):
        load_pdf(pdf_path)


def test_page_selection_recovers_japanese_without_replacing_sound_text(monkeypatch):
    """置換文字がなくても大きな和文欠落を補い、英文と和文の可読ページは維持する。"""
    primary = ["Latin-looking broken codes.", "A valid English abstract.", "日本語の症例を記載した。", ""]
    restored = "日本語医学論文の本文を復元した。測定値は二つの時点で比較した。"
    alternative = [restored, "A valid English abstract. 図1", "日本語の症例を記載した。段落の改行が異なる。", ""]
    monkeypatch.setattr(pdf_loader, "_read_pypdf", lambda _path: primary)
    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _path: alternative)
    assert load_pdf("sample.pdf") == [
        PageText(1, restored), PageText(2, primary[1]), PageText(3, primary[2]), PageText(4, ""),
    ]


def test_corruption_in_both_extractors_is_rejected(monkeypatch):
    """両方とも制御文字が密集するページをEmbeddingへ流さない。"""
    monkeypatch.setattr(pdf_loader, "_read_pypdf", lambda _path: ["valid", "\x06" * 20])
    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _path: ["valid", "\ufffd" * 20])
    with pytest.raises(PDFLoadError, match="page 2"):
        load_pdf("sample.pdf")


def test_pdfium_failure_preserves_existing_readable_pages(monkeypatch):
    """比較器が失敗しても、可読なpypdfの出力が通常の機能から使える。"""
    def fail(_path):
        raise pdf_loader.pdfium.PdfiumError("比較器エラー")

    monkeypatch.setattr(pdf_loader, "_read_pdfium", fail)
    monkeypatch.setattr(pdf_loader, "_read_pypdf", lambda _path: ["Readable page"])
    assert load_pdf("sample.pdf") == [PageText(1, "Readable page")]
    monkeypatch.setattr(pdf_loader, "_read_pypdf", lambda _path: ["\x06" * 20])
    with pytest.raises(PDFLoadError, match="文字化け"):
        load_pdf("sample.pdf")


@pytest.mark.parametrize("allow_copy", [True, False])
def test_encrypted_pdf_uses_standard_permissions(tmp_path, monkeypatch, allow_copy):
    """公開閲覧できるAES PDFでも、本文とFigureの両入口でコピー制限を尊重する。"""
    source = tmp_path / "source.pdf"
    _write_text_pdf(source)
    output = tmp_path / "aes.pdf"
    permissions = UserAccessPermissions(0xFFFFFFFC)
    if not allow_copy:
        permissions &= ~UserAccessPermissions.EXTRACT
    writer = PdfWriter()
    writer.append(source)
    assert len(writer.pages) == 2
    writer.pdf_header = "%PDF-1.7"
    writer.encrypt("", "synthetic-owner", algorithm="AES-256", permissions_flag=permissions)
    writer.write(output)
    if allow_copy:
        assert load_pdf(output) == [PageText(1, "Medical text"), PageText(2, "")]
        assert extract_figures(output).figures == []
    else:
        with pytest.raises(PDFCopyRestrictedError):
            load_pdf(output)
        with pytest.raises(PDFCopyRestrictedError):
            extract_figures(output)
        monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_args: None)
        monkeypatch.setattr(indexing, "embed_texts", lambda *_args, **_kwargs: pytest.fail("コピー制限のあるPDFを送信"))
        with pytest.raises(PDFCopyRestrictedError):
            indexing.index_pdf(
                output.name, output.read_bytes(), connection=None, client=None,
                embedding_model="offline", include_figures=True,
            )
