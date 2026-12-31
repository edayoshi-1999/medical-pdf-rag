"""日本語Baselineの座標変換と採点を外部サービスなしで確認する。"""

from hashlib import sha256
import json

import pytest

from medical_rag.evaluation.japanese_baseline import byte_spans, map_facts, score, summarize
from medical_rag.evaluation.japanese_evidence import ROOT


@pytest.mark.parametrize(("raw", "expected"), [
    (" A\n漢ﬀ", [(1, 2), (3, 6), (6, 9), (6, 9)]),
    ("e\u0301 B", [(0, 3), (4, 5)]),
    ("가 Å", [(0, 6), (7, 10)]),
    ("漢 字 漢 字", [(0, 3), (4, 7), (8, 11), (12, 15)]),
])
def test_nfkc_byte_spans(raw, expected):
    """空白・マルチバイト・互換文字の展開・合成で元の位置を失わない。"""
    assert byte_spans(raw) == expected


def test_mapping_uses_selected_occurrence():
    """反復する文字列でも厳密照合で指定された2回目の区間を使う。"""
    source = {"doc": "A", "page": 1}
    q = {"expected": [{"any_of": [source, source]}]}
    audit = {"facts": [[[[2, 4]], "ambiguous"]]}
    assert map_facts(q, audit, {("A", 1): "漢 字 漢 字"}, {}) == [
        [(("A", 1), [(8, 15)])],
    ]


def test_retrieval_and_or_overlap():
    """代替出典で1事実を満たし、もう1事実に複数Chunkが必要な場合を採点する。"""
    q = {"expected": [
        {"any_of": [{"doc": "A", "page": 1}, {"doc": "B", "page": 2}]},
        {"any_of": [{"doc": "A", "page": 3}]},
    ]}
    facts = [
        [(("A", 1), [(90, 99)]), (("B", 2), [(0, 12)])],
        [(("A", 3), [(90, 120)])],
    ]
    candidates = [
        {"doc": "A", "page": 3, "chunk": 1},
        {"doc": "B", "page": 2, "chunk": 0},
        {"doc": "A", "page": 3, "chunk": 2},
    ]
    positions = {("A", 3, 1): (80, 105), ("B", 2, 0): (0, 20), ("A", 3, 2): (100, 130)}
    result = score(q, facts, candidates, positions)
    assert result["status"] == "evidence_found"
    assert result["page_all_facts"]
    assert result["evidence"] == {
        "fact_first_ranks": [2, 3], "complete_rank": 3, "single_chunk_per_fact": False,
    }
    positions["A", 3, 2] = (106, 130)
    result = score(q, facts, candidates, positions)
    assert result["page_all_facts"]
    assert result["status"] == "retrieval_miss"
    assert result["evidence"]["fact_first_ranks"] == [2, None]
    assert score(q, [facts[0], []], candidates, positions)["status"] == "unmapped_evidence"


def test_control_page_is_diagnostic_only():
    """対照の別時点の候補を記録し、正解ページや根拠の点数は付けない。"""
    source = {"doc": "A", "page": 1}
    assert score(
        {"expected": [], "near_misses": [source]}, [],
        [{"doc": "B", "page": 1}, source], {},
    ) == {"status": "control", "near_miss_page_ranks": [2]}


def test_published_baseline_is_bound_to_the_fixed_inputs():
    """公開結果の条件・固定50問の順序・集計を元データに照らして検証する。"""
    data = json.loads((ROOT / "baseline.json").read_bytes())
    raw_config = (ROOT / "baseline-config.json").read_bytes()
    raw_questions = (ROOT / "questions.json").read_bytes()
    assert data["config"] == json.loads(raw_config)
    assert data["config_sha256"] == sha256(raw_config).hexdigest()
    assert data["questions_sha256"] == sha256(raw_questions).hexdigest()
    rows = data["results"]
    assert [r["id"] for r in rows] == [q["id"] for q in json.loads(raw_questions)]
    assert {r["id"] for r in rows if r["status"] == "unmapped_evidence"} == {"j12", "j29"}
    assert all(len(r["top_5"]) == 5 for r in rows)
    assert data["summary"] == summarize(rows)
