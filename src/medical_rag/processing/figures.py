"""PDFの描画位置から画像とキャプションを結び、Figure検索用テキストを作る。"""

from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
import unicodedata

from PIL import Image
import pypdfium2 as pdfium
from pypdfium2 import raw
from pypdf.constants import UserAccessPermissions

from ..models import Figure
from .pdf_loader import PDFCopyRestrictedError, PDFLoadError
from .pdfium_runtime import PDFIUM_LOCK


MAX_IMAGE_BYTES = 2 * 1024**2
MAX_DOCUMENT_IMAGE_BYTES = 20 * 1024**2
MAX_IMAGE_PIXELS = 16_000_000
CAPTION_START = re.compile(r"^(図\s*\d+|Fig(?:ure)?\.?\s*\d+)(?=\s|[.:：　\x07]|$)", re.I)
BODY_REFERENCE = re.compile(r"^\s*(?:は|に示|のよう|を参照|では)")


@dataclass(frozen=True)
class Box:
    """PDF座標の矩形。yが増える方向はページの上。"""

    left: float
    bottom: float
    right: float
    top: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom

    def horizontal_overlap(self, other: "Box") -> float:
        return min(self.right, other.right) - max(self.left, other.left)

    def vertical_overlap(self, other: "Box") -> float:
        return min(self.top, other.top) - max(self.bottom, other.bottom)

    def union(self, other: "Box") -> "Box":
        return Box(min(self.left, other.left), min(self.bottom, other.bottom),
                   max(self.right, other.right), max(self.top, other.top))


@dataclass(frozen=True)
class TextLine:
    """文字列と、その行を囲む文字の矩形。"""

    text: str
    box: Box


@dataclass(frozen=True)
class FigureExclusion:
    """除外した画像のページ番号と理由。PDF本文を診断ログに出さない。"""

    page_number: int
    reason: str


@dataclass(frozen=True)
class FigureExtraction:
    """抽出したFigureと、保存対象にならなかった画像の内訳。"""

    figures: list[Figure]
    exclusions: list[FigureExclusion]


def extract_figures(pdf_path: Path) -> FigureExtraction:
    """埋め込み画像とテキストを同じ座標系で照合し、画像・出典・除外理由を返す。"""

    figures: list[Figure] = []
    exclusions: list[FigureExclusion] = []
    total_image_bytes = 0
    try:
        with PDFIUM_LOCK, pdfium.PdfDocument(pdf_path) as document:
            # 本文がすでに登録され、Figureだけ追加する経路でもコピー制限を尊重する。
            if not raw.FPDF_GetDocPermissions(document) & UserAccessPermissions.EXTRACT:
                raise PDFCopyRestrictedError("PDFはコピーを許可していません。")
            for page_number, page in enumerate(document, start=1):
                with closing(page):
                    candidates, rejected = _extract_page(
                        page, page_number, MAX_DOCUMENT_IMAGE_BYTES - total_image_bytes,
                    )
                exclusions.extend(rejected)
                total_image_bytes += sum(len(figure.image_bytes) for figure in candidates)
                figures.extend(candidates)
    except (pdfium.PdfiumError, OSError, ValueError) as error:
        # 描画・変換の失敗は未処理のまま残し、同じPDFを再送できるようにする。
        raise PDFLoadError("Figureの読み取りまたは画像変換に失敗しました。") from error
    return FigureExtraction(figures, exclusions)


def _extract_page(
    page: pdfium.PdfPage, page_number: int, remaining_image_bytes: int,
) -> tuple[list[Figure], list[FigureExclusion]]:
    """一対一で対応するFigureを上から下、同じ高さなら左から右へ返す。"""

    images = []
    exclusions: list[FigureExclusion] = []
    for image in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]):
        # Form内の画像は親の描画変換も必要なので、MVPでは直接描画の画像を扱う。
        if image.level:
            exclusions.append(FigureExclusion(page_number, "nested_image"))
        else:
            images.append(image)
    if not images:
        return [], exclusions
    boxes = [Box(*image.get_bounds()) for image in images]
    with closing(page.get_textpage()) as text_page:
        lines = _read_lines(text_page)
    captions = {}
    for i, line in enumerate(lines):
        normalized = unicodedata.normalize("NFKC", line.text)
        match = CAPTION_START.match(normalized)
        if match and not BODY_REFERENCE.match(normalized[match.end():]):
            captions[i] = match[1]
    caption_indices = set(captions)
    caption_lines = {i: _caption_line_indices(lines, i, caption_indices) for i in captions}
    all_caption_lines = {i for indices in caption_lines.values() for i in indices}

    # まず全画像とキャプションの対応候補を作り、両側から一対一か確認する。
    eligible = [i for i, box in enumerate(boxes) if min(box.width, box.height) >= 30]
    matches = {
        i: [j for j in captions if _beside_caption(boxes[i], lines[j].box)]
        for i in eligible
    }
    figures: list[Figure] = []
    order = sorted(range(len(images)), key=lambda i: (-round(boxes[i].top / 10), boxes[i].left))
    for i in order:
        reason = _exclusion_reason(i, eligible, boxes, matches)
        if reason is not None:
            exclusions.append(FigureExclusion(page_number, reason))
            continue
        caption_index = matches[i][0]
        if _has_intervening_text(boxes[i], lines, caption_lines[caption_index]):
            exclusions.append(FigureExclusion(page_number, "intervening_text"))
            continue
        if remaining_image_bytes <= 0:
            exclusions.append(FigureExclusion(page_number, "document_size"))
            continue
        image_bytes = _image_bytes(images[i], boxes[i])
        if image_bytes is None:
            exclusions.append(FigureExclusion(page_number, "image_size"))
            continue
        if len(image_bytes) > remaining_image_bytes:
            exclusions.append(FigureExclusion(page_number, "document_size"))
            continue
        remaining_image_bytes -= len(image_bytes)
        caption = " ".join(lines[j].text for j in caption_lines[caption_index])[:1500]
        nearby = _nearby_text(lines, lines[caption_index].box, boxes[i], all_caption_lines)
        figures.append(Figure(
            page_number, len(figures) + 1, captions[caption_index], image_bytes,
            caption, nearby,
        ))
    return figures, exclusions


def _exclusion_reason(
    index: int, eligible: list[int], boxes: list[Box], matches: dict[int, list[int]],
) -> str | None:
    """近接パネルや候補の競合を除外し、単一画像の一意な対応だけを残す。"""

    if index not in matches:
        return "small_image"
    box = boxes[index]
    for other in eligible:
        if other == index:
            continue
        neighbor = boxes[other]
        x_overlap = box.horizontal_overlap(neighbor)
        y_overlap = box.vertical_overlap(neighbor)
        if (x_overlap >= -20 and y_overlap > min(box.height, neighbor.height) * 0.5
                or y_overlap >= -20 and x_overlap > min(box.width, neighbor.width) * 0.5):
            return "adjacent_panels"
    if not matches[index]:
        return "missing_caption"
    if len(matches[index]) != 1 or any(
        matches[index][0] in candidates for other, candidates in matches.items() if other != index
    ):
        return "ambiguous_caption"
    return None


def _beside_caption(image: Box, line: Box) -> bool:
    """画像と同じ列にあり、すぐ下かすぐ上にあるキャプション行を判定する。"""

    overlap = image.horizontal_overlap(line)
    aligned = (
        image.left - 8 <= line.left <= image.right - 4
        and overlap >= min(line.width, image.width) * 0.5
    )
    # 列幅に合わせた説明の下に幅の狭い図が置かれると、説明が図の左にはみ出す。
    # 図をほぼ覆い、両端が図に近い行に限ってこの配置を許す。
    wider_caption = (
        image.left - 24 <= line.left < image.left - 8
        and line.right <= image.right + 24
        and overlap >= image.width * 0.8
    )
    if not (aligned or wider_caption):
        return False
    return -2 <= image.bottom - line.top <= 29 or -2 <= line.bottom - image.top <= 22


def _has_intervening_text(image: Box, lines: list[TextLine], caption: list[int]) -> bool:
    """同じ列の画像と説明の間に本文がある場合は対応付けを保留する。"""

    first = lines[caption[0]].box
    if first.bottom >= image.top - 2:
        # 上側の説明では、折り返した最終行が画像に最も近い。
        low, high = image.top, lines[caption[-1]].box.bottom
    else:
        low, high = first.top, image.bottom
    return any(
        i not in caption and low < (line.box.bottom + line.box.top) / 2 < high
        and image.horizontal_overlap(line.box) > 0
        for i, line in enumerate(lines)
    )


def _read_lines(text_page: pdfium.PdfTextPage) -> list[TextLine]:
    """PDFiumの文字の矩形を、改行と大きな座標差で行にまとめる。"""

    lines: list[TextLine] = []
    text: list[str] = []
    box: Box | None = None
    last_glyph: Box | None = None

    def finish_line() -> None:
        nonlocal box, last_glyph
        if box is not None:
            line_text = "".join(text).strip()
            if line_text:
                # フォントが途中で切り替わると、同じ行でも別のテキスト断片になる。
                previous = lines[-1] if lines else None
                if (previous and abs(previous.box.bottom - box.bottom) < 2
                        and -1 <= box.left - previous.box.right <= 4):
                    lines[-1] = TextLine(previous.text + line_text, previous.box.union(box))
                else:
                    lines.append(TextLine(line_text, box))
        text.clear()
        box = last_glyph = None

    for index in range(text_page.count_chars()):
        codepoint = raw.FPDFText_GetUnicode(text_page, index)
        if codepoint in (10, 13):
            finish_line()
            continue
        if not 0 < codepoint <= 0x10FFFF:
            continue
        character = chr(codepoint)
        if character.isspace() or codepoint == 7:
            if text:
                text.append(" ")
            continue
        if not character.isprintable():
            continue
        glyph = Box(*text_page.get_charbox(index))
        # 一部の和文フォントでは字形の高さがほぼ0になるため、文字枠で補う。
        if glyph.height < 1:
            glyph = Box(*text_page.get_charbox(index, loose=True))
        if last_glyph is not None and (
            abs(glyph.bottom - last_glyph.bottom) > max(glyph.height, last_glyph.height) * 0.8
            or glyph.left < last_glyph.left - 4
            or glyph.left - last_glyph.right > 30
        ):
            finish_line()
        text.append(character)
        box = glyph if box is None else box.union(glyph)
        last_glyph = glyph
    finish_line()
    return lines


def _caption_line_indices(lines: list[TextLine], index: int, caption_indices: set[int]) -> list[int]:
    """同じ列の連続行をキャプションの折り返しとして保持する。"""

    first = previous = lines[index]
    used = [index]
    # 異なる列の本文が同じ高さにあっても、キャプションの続きへ取り込まない。
    # 一段組の横長図では、キャプションが画像幅よりわずかに広い場合がある。
    for next_index in range(index + 1, min(index + 5, len(lines))):
        line = lines[next_index]
        if (next_index in caption_indices or abs(line.box.left - first.box.left) > 20
                or not 1 <= previous.box.bottom - line.box.bottom <= first.box.height * 2.1
                or not first.box.height * 0.67 <= line.box.height <= first.box.height * 1.4):
            break
        used.append(next_index)
        previous = line
    return used


def _nearby_text(lines: list[TextLine], caption: Box, image: Box, used: set[int]) -> str:
    """すべてのキャプション行を除き、同じ列で近い本文を500文字まで採る。"""

    nearby = [
        line for i, line in enumerate(lines)
        if i not in used and len(line.text) >= 8
        and image.left - 35 <= line.box.left < image.right
        and image.horizontal_overlap(line.box) >= min(image.width, line.box.width) * 0.6
        and abs(line.box.bottom - caption.bottom) <= 110
    ]
    nearest = sorted(nearby, key=lambda line: abs(line.box.bottom - caption.bottom))[:6]
    nearest.sort(key=lambda line: -line.box.bottom)
    return " ".join(line.text for line in nearest)[:500]


def _image_bytes(image: pdfium.PdfImage, box: Box) -> bytes | None:
    """表示用JPEGを返す。画素数・保存バイト数が上限を超えた場合だけNoneを返す。

    描画や変換の例外は抽出元へ伝え、失敗したPDFが処理済みになるのを防ぐ。
    """

    width, height = image.get_px_size()
    scale = max(width / box.width, height / box.height)
    if max(width * height, box.width * box.height * scale**2) > MAX_IMAGE_PIXELS:
        return None
    bitmap = image.get_bitmap(render=True)
    # PDFiumのバッファと共有しない画像にしてからビットマップを解放する。
    picture = bitmap.to_pil().convert("RGBA")
    del bitmap
    background = Image.new("RGB", picture.size, "white")
    background.paste(picture, mask=picture.getchannel("A"))
    output = BytesIO()
    background.save(output, format="JPEG", quality=90)
    data = output.getvalue()
    return data if len(data) <= MAX_IMAGE_BYTES else None
