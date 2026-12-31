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

    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _: [None])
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
    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _path: [None])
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

        monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_args: 7)
        monkeypatch.setattr(indexing, "figures_indexed", lambda *_args: False)
        with pytest.raises(PDFCopyRestrictedError):
            indexing.index_pdf(
                output.name, output.read_bytes(), connection=None, client=None,
                embedding_model="offline", include_figures=True,
            )


@pytest.mark.parametrize(("primary", "other", "reason"), [
    ("日本語の本文です" * 50, "日本語の本文です" * 125, "partial_japanese_loss"),
    ("\ufffd" * 40, "Medical examination and clinical findings", "corruption_reduced"),
    ("A readable English page", "診療" * 250, "primary_kept"),
    ("和文が読めます" * 80, "和文が読めます" * 85, "primary_kept"),
    ("英語の図", "英語の図と短い説明", "primary_kept"),
    ("\x02" * 12 + "Prior text", "An English caption for the medical diagram", "corruption_reduced"),
])
def test_selection_reason(primary, other, reason):
    """大きな部分欠落と英文復元を区別し、通常の英文・和文・短い図説明を維持する。"""
    text, item = pdf_loader._select_text(primary, other, 1)
    assert text == (primary if reason == "primary_kept" else other)
    assert item.compared and item.reason == reason
    assert item.pypdf_version and item.pdfium_version and item.pdfium_engine_version
    assert item.loader_version == 2


def test_partial_extraction_failure_is_page_local(tmp_path, monkeypatch):
    """権限確認後の本文抽出障害だけを代替し、前後ページの比較結果を保持する。"""
    path = tmp_path / "failed-page.pdf"
    _write_text_pdf(path)
    with pdf_loader.PdfReader(path) as doc:
        def fail(self):
            raise ValueError("page failure")
        monkeypatch.setattr(type(doc.pages[0]), "extract_text", fail)
        assert pdf_loader._read_pypdf(path) == [None, None]
    monkeypatch.setattr(pdf_loader, "_read_pypdf", lambda _: ["Text", None, "Readable", ""])
    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _: ["Text", "Restored", None, ""])
    pages, report = pdf_loader.load_pdf_with_report(path)
    assert [p.text for p in pages] == ["Text", "Restored", "Readable", ""]
    assert [p.page_number for p in report if not p.compared] == [2, 3]
    assert report[1].reason == "pypdf_failed" and report[2].reason == "pdfium_failed"


@pytest.mark.parametrize("fallback", [None, "", "  ", "\ufffd" * 10])
def test_failed_primary_requires_a_readable_alternative(fallback):
    """一方が抽出に失敗し、他方も読めなければ登録を中止する。"""
    with pytest.raises(PDFLoadError, match="page 2"):
        pdf_loader._select_text(None, fallback, 2)


@pytest.mark.parametrize("existing", [False, True])
def test_pdfium_permission_mismatch_prevents_text_and_figure_embedding(
    monkeypatch, tmp_path, existing,
):
    """pypdfが許可してもPDFiumが拒否したら、新規・図追加ともに一切送信しない。"""
    path = tmp_path / "permission.pdf"
    _write_text_pdf(path)
    monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_: 1 if existing else None)
    monkeypatch.setattr(indexing, "figures_indexed", lambda *_: False)
    monkeypatch.setattr(pdf_loader.raw, "FPDF_GetDocPermissions", lambda *_: 0)
    monkeypatch.setattr(indexing, "embed_texts", lambda *_a, **_kw: pytest.fail("権限確認前に送信"))
    with pytest.raises(PDFCopyRestrictedError):
        indexing.index_pdf(
            path.name, path.read_bytes(), connection=None, client=None,
            embedding_model="offline", include_figures=True,
        )


def test_late_figure_rejection_precedes_embedding(monkeypatch, tmp_path):
    """本文の検査後に図側で拒否されても、本文の外部呼び出しを開始しない。"""
    path = tmp_path / "late-refusal.pdf"
    _write_text_pdf(path)
    monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_: None)
    monkeypatch.setattr(indexing, "embed_texts", lambda *_a, **_kw: pytest.fail("図の確認前に送信"))

    def reject(_path):
        raise PDFCopyRestrictedError("図側で拒否")

    monkeypatch.setattr(indexing, "extract_figures", reject)
    with pytest.raises(PDFCopyRestrictedError):
        indexing.index_pdf(
            path.name, path.read_bytes(), connection=None, client=None,
            embedding_model="offline", include_figures=True,
        )


def test_pdfium_open_failure_is_not_a_comparison_warning(monkeypatch, tmp_path):
    """権限を確かめる前にPDFiumが開けない場合、本文があっても登録を中断する。"""
    path = tmp_path / "unknown-permissions.pdf"
    _write_text_pdf(path)

    def fail(_path):
        raise pdf_loader.pdfium.PdfiumError("permission unknown")

    monkeypatch.setattr(pdf_loader.pdfium, "PdfDocument", fail)
    with pytest.raises(PDFLoadError, match="権限"):
        load_pdf(path)


def test_indexing_reports_single_extractor_page(tmp_path, monkeypatch):
    """登録結果の警告ページだけをUIに渡し、本文や失敗の内部情報を含めない。"""
    from medical_rag.external.embeddings import EmbeddingResult

    path = tmp_path / "comparison.pdf"
    _write_text_pdf(path)
    monkeypatch.setattr(pdf_loader, "_read_pdfium", lambda _: [None, ""])
    monkeypatch.setattr(indexing, "find_document_id_by_hash", lambda *_: None)
    monkeypatch.setattr(indexing, "save_document_and_chunks", lambda *_a, **_kw: 10)
    monkeypatch.setattr(
        indexing, "embed_texts", lambda *_a, **_kw: EmbeddingResult([[0.1, 0.2]], "offline", 1),
    )
    result = indexing.index_pdf(
        path.name, path.read_bytes(), connection=None, client=None,
        embedding_model="offline", expected_dimensions=2,
    )
    assert result.unverified_pages == (1,)
