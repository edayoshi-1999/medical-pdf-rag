"""原本を共有せずに日本語v2の固定版と照合の境界条件を検査する。"""

from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import runpy

import pytest


DATA = Path(__file__).resolve().parents[1] / "evaluation" / "v2-jp"
VERIFY = runpy.run_path(str(DATA / "verify.py"))
QUESTIONS = json.loads((DATA / "questions.json").read_bytes())
MANIFEST = json.loads((DATA / "manifest.json").read_bytes())
AUDIT = json.loads((DATA / "evidence-audit.json").read_bytes())


def test_frozen_japanese_dataset():
    """ローカル用の原本10本、質問と照合記録の対応、分類ごとの分母を保証する。"""
    assert MANIFEST["local_only"] is True
    assert sha256((DATA / "questions.json").read_bytes()).hexdigest() == MANIFEST["questions_sha256"]
    assert MANIFEST["questions_sha256"] == AUDIT["questions_sha256"]
    assert [q["id"] for q in QUESTIONS] == [f"j{i:02}" for i in range(1, 51)]
    assert len({q["question"] for q in QUESTIONS}) == 50
    assert Counter(q["category"] for q in QUESTIONS) == {
        "single": 12, "multiple": 10, "numeric": 8, "similar": 8, "variant": 6,
        "unanswerable": 6,
    }
    docs = MANIFEST["documents"]
    assert set(docs) == {f"JP{i:02}" for i in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]}
    candidates = json.loads((DATA / "candidates.json").read_bytes())["candidates"]
    for item in candidates:
        if item["id"] in docs:
            doc = docs[item["id"]]
            assert item["pdf_sha256"] == doc["sha256"]
            assert item["pdf_pages"] == doc["pages"] == len(doc["page_sha256"])
    assert len(AUDIT["pages"]) == 67
    assert list(AUDIT["questions"]) == [q["id"] for q in QUESTIONS]


def test_facts_and_controls():
    """対照を正例から除外し、全事実の回答・出典と原本上の順序を保証する。"""
    docs = MANIFEST["documents"]
    used = set()
    for q in QUESTIONS:
        assert q["question"].strip() and q["answer"].strip() and q["tags"]
        result = AUDIT["questions"][q["id"]]
        if q["category"] == "unanswerable":
            assert q["expected"] == [] and result["status"] == "control"
            assert q["absence_reason"] and q["review_terms"]
            assert set(q["checked_docs"]) == set(docs)
            assert bool(q["near_misses"]) == (q["tags"] == ["時点違い"])
            sources = q["near_misses"]
            assert len(result["near_misses"]) == len(sources)
            for source, diagnostic in zip(sources, result["near_misses"], strict=True):
                assert diagnostic["reference"] == source["spans"]
                assert isinstance(diagnostic["loader"], list)
        else:
            assert q["expected"] and result["status"] in {"mapped", "review"}
            assert q["answer"] == "".join(f["answer"] for f in q["expected"])
            assert len(result["facts"]) == len(q["expected"])
            sources = []
            for f, matches in zip(q["expected"], result["facts"], strict=True):
                assert f["answer"] and f["any_of"] and len(matches) == len(f["any_of"])
                sources.extend(f["any_of"])
            used.update(s["doc"] for s in sources)
        for s in sources:
            assert s["location"] and 1 <= s["page"] <= docs[s["doc"]]["pages"]
            assert f"{s['doc']}/{s['page']}" in AUDIT["pages"]
            assert s["spans"]
            previous = 0
            for start, end in s["spans"]:
                assert previous <= start < end
                previous = end
            if "cell" in s:
                cell = s["cell"]
                assert all(cell[k] for k in ("table", "row", "column", "unit", "value"))
                assert all(value in q["answer"] for value in cell["value"])
    assert used == set(docs)


def test_required_facts_and_alternative_pages():
    """一つの代替ページで一事実を満たせるが、別の必須事実も必要になる。"""
    pages = {("A", 1): ("人数", ""), ("A", 2): ("人数", "人数"), ("A", 3): ("値", "")}
    a, b, c = [
        {"doc": "A", "page": n, "spans": [[0, length]]}
        for n, length in [(1, 2), (2, 2), (3, 1)]
    ]
    q = {"expected": [{"any_of": [a, b]}, {"any_of": [c]}]}
    assert VERIFY["audit_question"](q, pages)["status"] == "review"
    pages["A", 3] = ("値", "値")
    assert VERIFY["audit_question"](q, pages)["status"] == "mapped"


def test_location_and_control_character():
    """列の逆転、重複、符号欠落を検出し、制御文字のある候補を成功から外す。"""
    locate = VERIFY["locate"]
    source = {"location": "表", "spans": [[0, 2], [2, 4]]}
    assert locate(source, "時点−1", "−1時点") == "reordered"
    assert locate(source, "時点−1", "時点時点−1") == "ambiguous"
    assert locate(source, "時点−1", "時点1") == "unmatched"
    with pytest.raises(ValueError, match="範囲外"):
        locate(source, "時点", "時点")
    inspect = VERIFY["inspect_difference"]
    span = {"spans": [[0, 3]]}
    assert inspect(span, "a-b", "a\x02b") == {"candidate": [[0, 3]], "control_02": [1]}
    assert inspect(span, "a-b", "a\x02c") == "unmatched"
    assert inspect(span, "1-2", "1\x022") == "unmatched"


@pytest.mark.parametrize(
    ("actual", "diagnostic"),
    [
        ("条件値", [[0, 2], [2, 3]]),
        ("条件条件値", "ambiguous"),
        ("値条件", "reordered"),
        ("条件", "unmatched"),
    ],
)
def test_control_records_near_miss_diagnostics(actual, diagnostic):
    """対照の出典候補の照合結果を残し、正例の根拠には加えない。"""
    source = {"doc": "A", "page": 1, "spans": [[0, 2], [2, 3]]}
    question = {"expected": [], "review_terms": ["値"], "near_misses": [source]}
    result = VERIFY["audit_question"](question, {("A", 1): ("条件値", actual)})
    assert result == {
        "status": "control", "term_pages": {"A": [1]},
        "near_misses": [{"reference": [[0, 2], [2, 3]], "loader": diagnostic}],
    }


def test_control_records_ambiguous_reference():
    """原本側に同じ文字列が二つある場合も照合結果を捨てない。"""
    source = {"doc": "A", "page": 1, "spans": [[2, 4]]}
    question = {"expected": [], "review_terms": ["条件"], "near_misses": [source]}
    result = VERIFY["audit_question"](question, {("A", 1): ("条件条件", "条件")})
    assert result["near_misses"] == [{"reference": "ambiguous", "loader": [[0, 2]]}]


def test_frozen_audit_does_not_hide_unmatched_evidence():
    """全候補の対応を検査し、英単語の制御文字2か所を厳密一致から除外する。"""
    review = set()
    offsets = set()
    for q in QUESTIONS:
        if not q["expected"]:
            continue
        result = AUDIT["questions"][q["id"]]
        for fact, matches in zip(q["expected"], result["facts"], strict=True):
            if not any(isinstance(match, list) for match in matches):
                review.add(q["id"])
            for source, match in zip(fact["any_of"], matches, strict=True):
                if isinstance(match, dict):
                    offsets.update((source["doc"], source["page"], n) for n in match["control_02"])
                    match = match["candidate"]
                assert isinstance(match, list)
                for (a, b), (c, d) in zip(source["spans"], match, strict=True):
                    assert b - a == d - c
        assert result["status"] == ("review" if q["id"] in review else "mapped")
    assert review == {"j12", "j29"}
    assert len(offsets) == 2


def test_wrong_pdf_fails_before_extraction(tmp_path):
    """台帳と異なるPDFは抽出器に渡す前に拒否する。"""
    path = tmp_path / "JP01.pdf"
    path.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="PDFの版"):
        VERIFY["read_reference"](path, MANIFEST["documents"]["JP01"])


def test_learning_table_matches_reference_answers():
    """学習記録の質問、回答、各参照ページが採点データと一致することを保証する。"""
    learning = DATA.parents[1] / "docs" / "learning" / "japanese-evaluation-v2.html"
    rows = [
        line for line in learning.read_text(encoding="utf-8").splitlines()
        if re.search(r'<th scope="row">j[0-9]{2}</th>', line)
    ]
    for q, row in zip(QUESTIONS, rows, strict=True):
        assert f'>{q["id"]}</th>' in row
        assert escape(q["question"]) in row and escape(q["answer"]) in row
        if not q["expected"]:
            assert escape(q["absence_reason"]) in row
        for fact in q["expected"]:
            for source in fact["any_of"]:
                ref = f"{source['doc']} p.{source['page']}（{source['location']}）"
                assert escape(ref) in row
