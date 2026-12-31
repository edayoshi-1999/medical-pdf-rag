"""人工PDFでキャプションと埋め込み画像の対応付けを検証する。"""

from io import BytesIO

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject, TextStringObject,
)

from medical_rag.processing import figures
from medical_rag.processing.pdf_loader import PDFLoadError


def _japanese_font() -> DictionaryObject:
    """和文の文字位置と折り返しを再現するため、PDFの日本語用文字コードを指定する。"""

    descendant = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/CIDFontType0"),
        NameObject("/BaseFont"): NameObject("/HeiseiMin-W3"),
        NameObject("/CIDSystemInfo"): DictionaryObject({
            NameObject("/Registry"): TextStringObject("Adobe"),
            NameObject("/Ordering"): TextStringObject("Japan1"),
            NameObject("/Supplement"): NumberObject(4),
        }),
    })
    return DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type0"),
        NameObject("/BaseFont"): NameObject("/HeiseiMin-W3"),
        NameObject("/Encoding"): NameObject("/UniJIS-UCS2-H"),
        NameObject("/DescendantFonts"): ArrayObject([descendant]),
    })


def make_pdf(pages) -> bytes:
    """PDF描画座標とJPEG変換後も区別できる画像の色をテストから指定できる。"""

    writer = PdfWriter()
    for placements, labels in pages:
        page = writer.add_blank_page(612, 792)
        resources = DictionaryObject()
        operations = []
        for index, (x, y, width, height, color) in enumerate(placements):
            image = DecodedStreamObject()
            image.update({
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Image"),
                NameObject("/Width"): NumberObject(24),
                NameObject("/Height"): NumberObject(24),
                NameObject("/BitsPerComponent"): NumberObject(8),
                NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            })
            image.set_data(bytes(color) * (24 * 24))
            name = NameObject(f"/Im{index}")
            resources[name] = writer._add_object(image)
            operations.append(f"q {width} 0 0 {height} {x} {y} cm {name} Do Q")
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/XObject"): resources,
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })}),
        })
        for x, y, text in labels:
            if text.isascii():
                operations.append(f"BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET")
            else:
                page["/Resources"]["/Font"][NameObject("/JP")] = _japanese_font()
                encoded = text.encode("utf-16-be").hex()
                operations.append(f"BT /JP 12 Tf 1 0 0 1 {x} {y} Tm <{encoded}> Tj ET")
        contents = DecodedStreamObject()
        contents.set_data("\n".join(operations).encode())
        page[NameObject("/Contents")] = writer._add_object(contents)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_extract_figures_supports_two_columns_above_and_below(tmp_path):
    """二列の上下キャプションを混同せず、実際の色・ページ・周辺本文も保持する。"""

    pdf = tmp_path / "two-columns.pdf"
    pdf.write_bytes(make_pdf([
        ([], [(60, 720, "An earlier page with no figures")]),
        ([(60, 500, 180, 100, (230, 20, 20)), (330, 500, 180, 100, (20, 20, 230))],
         [(330, 610, "Fig. 2 Right caption"), (60, 480, "Figure 1 Left caption"),
          (60, 430, "The left image is red"), (330, 670, "The right image is blue")]),
    ]))
    result = figures.extract_figures(pdf)
    assert not result.exclusions
    assert [(f.page_number, f.figure_index, f.label) for f in result.figures] == [
        (2, 1, "Figure 1"), (2, 2, "Fig. 2"),
    ]
    left, right = result.figures
    assert left.caption == "Figure 1 Left caption"
    assert right.caption == "Fig. 2 Right caption"
    assert "left image is red" in left.search_text and "right image" not in left.search_text
    assert "right image is blue" in right.search_text and "left image" not in right.search_text
    with Image.open(BytesIO(left.image_bytes)) as image:
        assert image.getpixel((20, 20))[0] > 200
    with Image.open(BytesIO(right.image_bytes)) as image:
        assert image.getpixel((20, 20))[2] > 200


def test_extract_figures_skips_panels_missing_and_ambiguous_captions(tmp_path):
    """別画像の共有キャプション、装飾画像、上下候補の競合が誤登録されない。"""

    color = (80, 90, 110)
    pdf = tmp_path / "excluded.pdf"
    pdf.write_bytes(make_pdf([
        ([(60, 500, 80, 100, color), (153, 500, 80, 100, color)],
         [(90, 480, "Figure 1 Two panels")]),
        ([(60, 500, 180, 100, color), (500, 690, 14, 14, color)],
         [(60, 480, "Caption without a figure label")]),
        ([(60, 500, 180, 100, color)],
         [(60, 480, "Fig. 2 Below"), (60, 610, "Fig. 3 Above")]),
    ]))
    result = figures.extract_figures(pdf)
    assert result.figures == []
    assert [(row.page_number, row.reason) for row in result.exclusions] == [
        (1, "adjacent_panels"), (1, "adjacent_panels"),
        (2, "small_image"), (2, "missing_caption"),
        (3, "ambiguous_caption"),
    ]


def test_extract_figures_bounds_total_stored_image_bytes(tmp_path, monkeypatch):
    """同じPDFの画像バイト数が上限に達したら、後続図を除外する。"""

    color = (80, 90, 110)
    pdf = tmp_path / "limits.pdf"
    pdf.write_bytes(make_pdf([
        ([(60, 500, 180, 100, color)], [(60, 480, "Fig. 1 First")]),
        ([(60, 500, 180, 100, color)], [(60, 480, "Fig. 2 Second")]),
    ]))
    monkeypatch.setattr(figures, "_image_bytes", lambda *_args: b"123")
    monkeypatch.setattr(figures, "MAX_DOCUMENT_IMAGE_BYTES", 5)
    result = figures.extract_figures(pdf)
    assert [figure.label for figure in result.figures] == ["Fig. 1"]
    assert result.exclusions == [figures.FigureExclusion(2, "document_size")]


def test_three_figures_keep_multilingual_captions_in_their_columns(tmp_path):
    """同じ高さの三列でも、日英の折り返し行と図番号を隣の図へ混ぜない。"""

    pdf = tmp_path / "three-columns.pdf"
    pdf.write_bytes(make_pdf([(
        [(40, 500, 140, 100, (200, 0, 0)), (230, 500, 140, 100, (0, 200, 0)),
         (420, 500, 140, 100, (0, 0, 200))],
        [(40, 480, "Fig. 1 Left"), (40, 466, "左側の説明"),
         (230, 480, "図２　中央の図"), (230, 466, "Middle caption"),
         (420, 480, "Figure 3 Right"), (420, 466, "Second line")],
    )]))

    result = figures.extract_figures(pdf)

    assert [item.caption.split() for item in result.figures] == [
        ["Fig.", "1", "Left", "左側の説明"], ["図２", "中央の図", "Middle", "caption"],
        ["Figure", "3", "Right", "Second", "line"],
    ]


@pytest.mark.parametrize("body_y, caption_y", [(487, 466), (608, 620)])
def test_body_between_caption_and_image_prevents_assignment(tmp_path, body_y, caption_y):
    """図の上下どちらでも画像との間に本文があれば別の説明を結び付けない。"""

    pdf = tmp_path / "intervening.pdf"
    pdf.write_bytes(make_pdf([(
        [(60, 500, 180, 100, (80, 90, 110))],
        [(60, body_y, "This is unrelated body text."), (60, caption_y, "Fig. 1 Other caption")],
    )]))

    result = figures.extract_figures(pdf)

    assert not result.figures
    assert result.exclusions == [figures.FigureExclusion(1, "intervening_text")]


@pytest.mark.parametrize(("target", "method", "failure"), [
    (figures.pdfium.PdfImage, "get_bitmap", figures.pdfium.PdfiumError),
    (figures.pdfium.PdfBitmap, "to_pil", ValueError),
    (Image.Image, "save", OSError),
])
def test_render_error_allows_retry_instead_of_permanent_exclusion(
    tmp_path, monkeypatch, target, method, failure,
):
    """描画、画像変換、JPEG書き出しの障害は再試行できる読込エラーになる。"""

    pdf = tmp_path / "retry.pdf"
    pdf.write_bytes(make_pdf([(
        [(60, 500, 180, 100, (80, 90, 110))], [(60, 480, "Fig. 1 Caption")],
    )]))

    def fail_render(*_args, **_kwargs):
        raise failure("描画失敗")

    monkeypatch.setattr(target, method, fail_render)
    with pytest.raises(PDFLoadError):
        figures.extract_figures(pdf)


def test_oversized_image_is_excluded_and_other_images_are_indexed(tmp_path, monkeypatch):
    """容量上限で除外した場合は理由を残し、残りの図の処理を続ける。"""

    pdf = tmp_path / "pixel-limit.pdf"
    pdf.write_bytes(make_pdf([(
        [(50, 500, 100, 100, (200, 0, 0)), (250, 500, 300, 60, (0, 50, 200))],
        [(50, 480, "Fig. 1 First"), (250, 480, "Fig. 2 Second")],
    )]))
    monkeypatch.setattr(figures, "MAX_IMAGE_PIXELS", 1000)

    result = figures.extract_figures(pdf)

    assert [item.label for item in result.figures] == ["Fig. 1"]
    assert result.exclusions == [figures.FigureExclusion(1, "image_size")]


@pytest.mark.parametrize("caption_x, description, expected", [
    (312, "Computed tomography at admission", ["Fig. 1", "Fig. 2"]),
    (260, "Computed tomography at admission", ["Fig. 1"]),
    (312, "Short label", ["Fig. 1"]),
    (312, "Computed tomography at presentation showing multiple abnormalities", ["Fig. 1"]),
])
def test_caption_left_of_narrower_image(tmp_path, caption_x, description, expected):
    """小さな左はみ出しを許容し、重なりが少ない行や右にも大きくはみ出す行を除く。"""
    pdf = tmp_path / "caption-alignment.pdf"
    pdf.write_bytes(make_pdf([(
        [(60, 490, 215, 210, (230, 20, 20)), (330, 100, 185, 590, (20, 20, 230))],
        [(60, 470, "Fig. 1 Chest radiograph"), (caption_x, 86, f"Fig. 2 {description}")],
    )]))

    result = figures.extract_figures(pdf)
    assert [item.label for item in result.figures] == expected
    if "Fig. 2" in expected:
        right = result.figures[1]
        assert right.caption == f"Fig. 2 {description}"
        assert "Chest radiograph" not in right.search_text
        with Image.open(BytesIO(right.image_bytes)) as image:
            assert image.getpixel((12, 12))[2] > 200
    else:
        assert result.exclusions == [figures.FigureExclusion(1, "missing_caption")]
