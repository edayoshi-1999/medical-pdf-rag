"""本文比較での順位打ち切りと、ページ・根拠の採点の違いを検証する。"""

from hashlib import sha256

import pytest

from medical_rag.evaluation.scoring import score
from medical_rag.evaluation.text_experiment import evidence_chunks, evidence_ranks, _summary
from medical_rag.models import Chunk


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
    """ページが同じでも根拠を含まないChunkや、根拠の途中までのChunkは数えない。"""
    page = "前段は背景。 根拠の結果はここ。 末尾は補足。"
    anchor = {"id": "result", "doc": "A", "page": 2, "start": 8, "end": 17,
              "page_sha256": sha256(page.encode()).hexdigest()}
    evidence = {"t01": [anchor]}
    normalized = {("A", 2): page}
    split = {"A": [Chunk(2, 0, page[:13], 5), Chunk(2, 1, page[13:], 5)]}
    assert evidence_chunks(evidence, normalized, split)["t01"]["result"] == set()
    together = {"A": [Chunk(2, 0, page[:7], 4), Chunk(2, 1, page[8:], 7)]}
    facts = evidence_chunks(evidence, normalized, together)["t01"]
    candidates = [{"doc": "A", "page": 2, "chunk": i} for i in (0, 1)]
    assert evidence_ranks(candidates, facts) == {"result": [[2, "A", 2, 1]]}
    with pytest.raises(ValueError, match="ページ版"):
        evidence_chunks(evidence, {("A", 2): page + "改訂"}, together)


def test_control_excluded_from_page_metrics_but_included_in_cost():
    """対照の候補は根拠の成功に入れず、転送したtokenと検索時間の集計には含める。"""
    positive = dict(hit=1, rr=0.5, recall=0.5, tokens=400, sql_ms=[1, 2, 3],
                    evidence_complete=False)
    control = dict(candidate_count=3, first_distance=0.9, tokens=600, sql_ms=[4, 5, 6],
                   evidence_complete=None)
    def row(item):
        return {"by_k": {str(k): item for k in (3, 5, 10, 20)}}

    result = _summary({"t01": row(positive), "n01": row(control)})["3"]
    assert result["positives"] == result["hits"] == result["controls_with_candidates"] == 1
    assert result["mrr"] == 0.5 and result["mean_retrieved_tokens"] == 500
    assert result["median_sql_ms"] == 3.5 and result["evidence_complete"] == 0
