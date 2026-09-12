from collections.abc import Sequence

import pytest
import tiktoken

from medical_rag.processing.chunking import chunk_pages
from medical_rag.models import Chunk, PageText


def _token_ids(text: str) -> list[int]:
    """テストで期待するtoken範囲を作るため、実装と同じencodingを取得する。"""

    return tiktoken.get_encoding("cl100k_base").encode(text)


def test_short_page_becomes_one_chunk_with_actual_token_count() -> None:
    """Chunk size未満のページが、本文を保った1つのChunkになることを確認する。"""

    # 準備: Chunk sizeより短いページを用意する。
    page = PageText(page_number=2, text="急性炎症では好中球が集積します。")

    # 実行: ページをChunkへ変換する。
    chunks = chunk_pages([page], chunk_size=600, chunk_overlap=100)

    # 検証: 本文、ページ番号、index、実際のtoken数を確認する。
    assert chunks == [
        Chunk(
            page_number=2,
            chunk_index=0,
            text=page.text,
            token_count=len(_token_ids(page.text)),
        )
    ]


def test_overlapping_chunks_cover_expected_token_ranges() -> None:
    """隣接Chunkが指定数だけ重複し、最後に不要なChunkを作らないことを確認する。"""

    # 準備: 6 tokenより十分長い本文を用意し、size=6、overlap=2で分割する。
    page = PageText(
        page_number=1,
        text=("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu " * 8),
    )
    source_ids = _token_ids(page.text)

    # 実行: overlap付きChunkingを行う。
    chunks = chunk_pages([page], chunk_size=6, chunk_overlap=2)

    # 検証: 最初の3つが4 tokenずつ進み、最後のChunkでページ末尾に到達する。
    assert len(chunks) == (len(source_ids) - 6 + 4 - 1) // 4 + 1
    assert _token_ids(chunks[0].text) == source_ids[0:6]
    assert _token_ids(chunks[1].text) == source_ids[4:10]
    assert _token_ids(chunks[2].text) == source_ids[8:14]
    assert chunks[-1].token_count <= 6


def test_chunks_are_created_per_page_and_index_resets() -> None:
    """ページをまたがず、各ページのchunk_indexが0から始まることを確認する。"""

    # 準備: どちらも複数Chunkになる2ページを用意する。
    pages = [
        PageText(page_number=1, text="PAGE_ONE_CONTENT " * 10),
        PageText(page_number=2, text="PAGE_TWO_CONTENT " * 10),
    ]

    # 実行: 2ページをまとめてChunkingする。
    chunks = chunk_pages(pages, chunk_size=6, chunk_overlap=2)

    # 検証: 出力順、ページ番号、ページ内index、本文のページ分離を確認する。
    page_numbers = [chunk.page_number for chunk in chunks]
    assert page_numbers == sorted(page_numbers)
    for page_number in (1, 2):
        page_chunks = [chunk for chunk in chunks if chunk.page_number == page_number]
        assert page_chunks
        assert [chunk.chunk_index for chunk in page_chunks] == list(range(len(page_chunks)))
    assert all("PAGE_TWO" not in chunk.text for chunk in chunks if chunk.page_number == 1)
    assert all("PAGE_ONE" not in chunk.text for chunk in chunks if chunk.page_number == 2)


def test_japanese_text_is_not_broken_at_chunk_boundaries() -> None:
    """日本語の文字途中で分割して、置換文字をChunkへ混入させないことを確認する。"""

    # 準備: token境界とUnicode文字境界が一致しない日本語本文を用意する。
    page = PageText(page_number=3, text="医学資料の本文を検索用に分割します。" * 10)

    # 実行: 日本語本文を小さめのChunkへ分割する。
    chunks = chunk_pages([page], chunk_size=6, chunk_overlap=2)

    # 検証: 文字化けを示す置換文字がなく、各Chunkが有効な本文である。
    assert chunks
    assert all("�" not in chunk.text for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.token_count <= 6 for chunk in chunks)


def test_tiny_chunk_size_still_makes_progress_for_japanese_text() -> None:
    """極端に小さいsizeでもループが停止せず、本文を失わないことを確認する。"""

    # 準備: 1文字が複数tokenになる日本語本文を用意する。
    page = PageText(page_number=1, text="医学" * 5)

    # 実行: 文字境界の調整が必要になるchunk_size=1で分割する。
    chunks = chunk_pages([page], chunk_size=1, chunk_overlap=0)

    # 検証: 処理が進み、overlap=0なので本文全体が一度ずつ復元される。
    assert chunks
    assert "".join(chunk.text for chunk in chunks) == page.text
    assert all("�" not in chunk.text for chunk in chunks)


def test_empty_page_text_creates_no_chunk() -> None:
    """空白だけのPageTextを保持したまま、空Chunkを生成しないことを確認する。"""

    # 準備: 空文字と空白だけのページを用意する。
    pages = [PageText(page_number=1, text=""), PageText(page_number=2, text="  \n")]

    # 実行: 空ページをChunkingする。
    chunks = chunk_pages(pages)

    # 検証: 検索対象となるChunkは生成されない。
    assert chunks == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunk_parameters_raise_value_error(
    chunk_size: int, chunk_overlap: int
) -> None:
    """不正なsizeやoverlapを拒否し、無限ループを防ぐことを確認する。"""

    # 準備: パラメータ検証に到達するための最小ページを用意する。
    pages: Sequence[PageText] = [PageText(page_number=1, text="本文")]

    # 実行・検証: 不正な組み合わせはValueErrorになる。
    with pytest.raises(ValueError):
        chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
