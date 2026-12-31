"""PageTextをtoken単位のChunkへ変換するモジュール。

このモジュールの責務は、ページごとの本文を検索しやすい大きさへ分割し、
Chunk metadataを付けて返すことまでである。Embedding、DB保存、検索、
LLMによる回答生成は後続のモジュールが担当する。
"""

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass

import tiktoken

from ..models import Chunk, PageText


DEFAULT_ENCODING_NAME = "cl100k_base"
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class PositionedChunk:
    """Chunkと、抽出ページのUTF-8上の半開区間を保持する。"""

    chunk: Chunk
    start_byte: int
    end_byte: int


def chunk_pages(
    pages: Sequence[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING_NAME,
) -> list[Chunk]:
    """PageTextをページをまたがないChunkのリストへ変換する。

    Args:
        pages: PDF Loaderが返したページ順のPageText。各ページは独立して処理する。
        chunk_size: 1つのChunkに含めるtoken数の上限。
        chunk_overlap: 隣り合うChunkで重複させるtoken数。
        encoding_name: tiktokenで使用するencoding名。初期値はcl100k_base。

    Returns:
        入力ページ順、各ページ内のChunk順に並んだChunkのリスト。
        空のPageTextからはChunkを作らない。

    Raises:
        ValueError: chunk_sizeまたはchunk_overlapが不正な場合。
        ValueError: 指定したencoding_nameをtiktokenが取得できない場合。
    """

    return [
        item.chunk
        for item in chunk_pages_with_offsets(pages, chunk_size, chunk_overlap, encoding_name)
    ]


def chunk_pages_with_offsets(
    pages: Sequence[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING_NAME,
) -> Iterator[PositionedChunk]:
    """通常と同じChunkに、分割時に決まる原文位置を付けて返す。"""

    _validate_chunk_parameters(chunk_size, chunk_overlap)
    encoding = tiktoken.get_encoding(encoding_name)

    # ページをまたぐとSourceのページ番号と本文の対応が分かりにくくなるため、
    # token列をPDF全体で連結せず、PageTextごとに独立して処理する。
    for page in pages:
        if not page.text.strip():
            # 空のPageTextはLoaderの結果として保持するが、検索対象にはしない。
            continue

        token_ids = encoding.encode(page.text)
        byte_offsets = _utf8_safe_byte_offsets(encoding, token_ids)
        safe_boundaries = byte_offsets.keys()
        page_chunk_index = 0
        start = 0
        previous_safe_start = -1
        step = chunk_size - chunk_overlap

        while start < len(token_ids):
            # token境界がUTF-8文字の途中にある場合があるため、開始位置を
            # 直前の安全な境界へ寄せる。これにより日本語が「�」になりにくい。
            safe_start = _nearest_safe_start(
                safe_boundaries,
                requested_start=start,
                minimum_start=previous_safe_start,
            )
            desired_end = min(safe_start + chunk_size, len(token_ids))
            safe_end = _nearest_safe_end(
                safe_boundaries,
                safe_start=safe_start,
                desired_end=desired_end,
            )
            window = token_ids[safe_start:safe_end]
            # safe_start / safe_endはUTF-8文字の境界なので、strictでも復元できる。
            chunk_text = encoding.decode(window, errors="strict")
            yield PositionedChunk(
                Chunk(
                    page_number=page.page_number,
                    chunk_index=page_chunk_index,
                    text=chunk_text,
                    token_count=len(window),
                ),
                byte_offsets[safe_start],
                byte_offsets[safe_end],
            )

            page_chunk_index += 1
            previous_safe_start = safe_start
            # 最後のwindowがページ末尾まで到達したら、overlap分だけ戻って
            # 末尾のtokenだけを重複させた不要なChunkを作らず終了する。
            if safe_end >= len(token_ids):
                break
            if safe_end > desired_end:
                # size内に安全な境界がない場合は、文字を壊さないために
                # 最小限だけsizeを超えている。この場合もoverlapを保って進む。
                start = safe_end - chunk_overlap
            else:
                start = safe_start + step


def _validate_chunk_parameters(chunk_size: int, chunk_overlap: int) -> None:
    """Chunkingのループが成立するパラメータかを事前に検証する。"""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size")


def _utf8_safe_byte_offsets(
    encoding: tiktoken.Encoding, token_ids: list[int]
) -> dict[int, int]:
    """UTF-8文字の途中にならないtoken indexを、原文のbyte位置に対応付ける。

    tiktokenのtokenは、必ずしもUnicode文字単位ではない。tokenのバイト列を
    連結したとき、次のbyteがUTF-8の継続byteでない位置を安全な境界とする。
    """

    token_bytes = [encoding.decode_single_token_bytes(token_id) for token_id in token_ids]
    all_bytes = b"".join(token_bytes)
    boundaries = {0: 0}
    byte_offset = 0

    for token_index, current_token_bytes in enumerate(token_bytes, start=1):
        byte_offset += len(current_token_bytes)
        if byte_offset == len(all_bytes) or all_bytes[byte_offset] & 0b11000000 != 0b10000000:
            boundaries[token_index] = byte_offset

    return boundaries


def _nearest_safe_start(
    boundaries: Collection[int], *, requested_start: int, minimum_start: int
) -> int:
    """要求位置以前にある、最も近いUTF-8安全境界を返す。

    前回と同じ境界を返すと、極端に小さいchunk_sizeでループが進まない。
    そのため、前回の開始位置より後ろにある境界だけを候補にする。
    """

    candidates = [
        boundary
        for boundary in boundaries
        if minimum_start < boundary <= requested_start
    ]
    if candidates:
        return max(candidates)

    # 次の安全境界が要求位置より先にない場合は、前回の境界を再利用する。
    # 終了位置が前回より先へ進むため、呼び出し元のループは停止しない。
    return minimum_start


def _nearest_safe_end(
    boundaries: Collection[int], *, safe_start: int, desired_end: int
) -> int:
    """sizeを超えない範囲で、要求位置以前にある安全な終了位置を返す。

    もし安全な終了位置が見つからない場合は、文字を壊さないことを優先して
    次の安全境界まで進める。通常のchunk_size=600ではほぼ発生しない。
    """

    candidates = [
        boundary
        for boundary in boundaries
        if safe_start < boundary <= desired_end
    ]
    if candidates:
        return max(candidates)

    return min(boundary for boundary in boundaries if boundary > safe_start)
