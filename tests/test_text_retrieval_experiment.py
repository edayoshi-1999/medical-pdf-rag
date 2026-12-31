"""本文比較での順位打ち切りと、ページ・根拠の採点の違いを検証する。"""

from hashlib import sha256

import pytest

from medical_rag.evaluation.scoring import score
from medical_rag.evaluation.text_experiment import _covers_range, _summary, evidence_chunks, evidence_ranks
from medical_rag.models import Chunk, PageText
from medical_rag.processing.chunking import PositionedChunk, chunk_pages, chunk_pages_with_offsets


def test_requested_k_keeps_original_ranks_and_page_recall():
    """同じページの重複も順位を消費し、kを広げたときだけ7位の正解に届く。"""
    question = {"target": "text", "expected": [{"doc": "B", "page": 1}], "match_policy": "any"}
    ranked = [{"doc": "A", "page": 1}] * 6 + [{"doc": "B", "page": 1}]
    indexed = {("B", 1, None)}
    assert score(question, ranked, indexed)["hit"] == 0
    assert score(question, ranked, indexed, top_k=5)["hit"] == 0
    scored = score(question, ranked, indexed, top_k=10)
    assert scored["first_rank"] == 7
    assert scored["rr"] == pytest.approx(1 / 7)
    assert scored["recall"] == 1


def test_anchor_follows_the_content_across_chunk_boundaries():
    """同じページの二つのChunkが揃ったときだけ、境界をまたぐ根拠が被覆される。"""
    page = "前段は背景。\n 根拠の結果はここ。\t末尾は補足。"
    normalized = " ".join(page.split())
    phrase = "根拠の結果はここ。"
    start = normalized.index(phrase)
    anchor = {"id": "result", "doc": "A", "page": 2, "start": start,
              "end": start + len(phrase), "page_sha256": sha256(normalized.encode()).hexdigest()}
    evidence = {"t01": [anchor]}
    pages = {("A", 2): page}
    cut = page.index("結果")

    def positioned(i, left, right):
        return PositionedChunk(
            Chunk(2, i, page[left:right], 5),
            len(page[:left].encode()), len(page[:right].encode()),
        )

    split = {"A": [positioned(0, 0, cut), positioned(1, cut, len(page))]}
    facts = evidence_chunks(evidence, pages, split)["t01"]
    candidates = [{"doc": "A", "page": 2, "chunk": i} for i in (0, 1)]
    assert evidence_ranks(candidates, facts) == {"result": []}
    assert not _covers_range(facts["result"], {("A", 2, 0)})
    assert not _covers_range(facts["result"], {("A", 2, 1)})
    assert _covers_range(facts["result"], {("A", 2, 0), ("A", 2, 1)})

    gap = {"A": [positioned(0, 0, cut), positioned(1, cut + 1, len(page))]}
    facts = evidence_chunks(evidence, pages, gap)["t01"]
    assert not _covers_range(facts["result"], {("A", 2, 0), ("A", 2, 1)})

    together = {"A": [positioned(0, 0, page.index("根拠")),
                      positioned(1, page.index("根拠"), len(page))]}
    facts = evidence_chunks(evidence, pages, together)["t01"]
    assert evidence_ranks(candidates, facts) == {"result": [[2, "A", 2, 1]]}
    with pytest.raises(ValueError, match="ページ版"):
        evidence_chunks(evidence, {("A", 2): page + "改訂"}, together)


def test_repeated_overlapping_chunks_keep_original_offsets():
    """重複する同一文を再検索せず、空白が変わるページでも実際の出現箇所に対応する。"""
    page = " ".join(["abc"] * 18) + "\n\t" + " ".join(["abc"] * 18)
    normalized = " ".join(page.split())
    anchor = {"id": "fact", "doc": "A", "page": 1, "start": 80, "end": 83,
              "page_sha256": sha256(normalized.encode()).hexdigest()}
    pages = [PageText(1, page)]
    located = list(chunk_pages_with_offsets(pages, 4, 1))
    assert [item.chunk for item in located] == chunk_pages(pages, 4, 1)
    raw = page.encode()
    assert all(raw[item.start_byte:item.end_byte].decode() == item.chunk.text for item in located)
    facts = evidence_chunks({"t01": [anchor]}, {("A", 1): page}, {"A": located})["t01"]
    candidates = [{"doc": "A", "page": 1, "chunk": item.chunk.chunk_index} for item in located]
    assert evidence_ranks(candidates, facts) == {"fact": [[8, "A", 1, 7]]}


def test_control_excluded_from_page_metrics_but_included_in_cost():
    """対照の候補は根拠の成功に入れず、転送したtokenと検索時間の集計には含める。"""
    positive = dict(hit=1, rr=0.5, recall=0.5, tokens=400, sql_ms=[1, 2, 3],
                    evidence_single_chunk_complete=False, evidence_union_complete=True)
    control = dict(candidate_count=3, first_distance=0.9, tokens=600, sql_ms=[4, 5, 6],
                   evidence_single_chunk_complete=None, evidence_union_complete=None)
    def row(item):
        return {"by_k": {str(k): item for k in (3, 5, 10, 20)}}

    result = _summary({"t01": row(positive), "n01": row(control)})["3"]
    assert result["positives"] == result["hits"] == result["controls_with_candidates"] == 1
    assert result["mrr"] == 0.5 and result["mean_retrieved_tokens"] == 500
    assert result["median_sql_ms"] == 3.5
    assert result["evidence_questions"] == 1
    assert result["evidence_single_chunk_complete"] == 0
    assert result["evidence_union_complete"] == 1
