"""原本で固定した採点規則と評価CLIの送信前検証を実APIなしで確認する。"""

import json
from pathlib import Path
from stat import S_IMODE
import sys
from types import SimpleNamespace

import pytest

from medical_rag.evaluation import __main__ as cli
from medical_rag.evaluation import runner
from medical_rag.evaluation.dataset import load_dataset, validate_questions
from medical_rag.evaluation.scoring import score, summarize

DATA = Path("evaluation/v1")
QUESTIONS = json.loads((DATA / "questions.json").read_text())
DOCS = json.loads((DATA / "documents.json").read_text())


def pages(values):
    """手計算表の資料記号とページを候補列に変換する。"""
    return [{"doc": value[0], "page": int(value[1]), "distance": 0.1} for value in values.split()]


def test_frozen_questions():
    """初版の配分と複数正解の数、本文と図の対照条件を固定する。"""
    validate_questions(QUESTIONS, {doc["doc"]: doc["pages"] for doc in DOCS})
    assert len(DOCS) == 5 and len(QUESTIONS) == 30
    text = [q for q in QUESTIONS if q["target"] == "text" and q["expected"]]
    assert len(text) == 20 and sum(len(q["expected"]) > 1 for q in text) >= 5
    assert {(q["target"], q["control_type"]) for q in QUESTIONS if not q["expected"]} == {
        (kind, control) for kind in ("text", "figure") for control in ("related", "unrelated")
    }


@pytest.mark.parametrize("patch", [
    {"question": ""}, {"expected": []}, {"match_policy": "invalid"},
    {"expected": [{"doc": "A", "page": 7, "reason": "範囲外"}]},
    {"expected": [{"doc": "Z", "page": 1, "reason": "未知"}]},
    {"expected": [{"doc": "A", "page": 1}]},
    {"target": "figure"}, {"expected": QUESTIONS[0]["expected"] * 2},
])
def test_invalid_questions(patch):
    """質問と出典の不整合は評価の開始前に検出する。"""
    with pytest.raises(ValueError):
        validate_questions([{**QUESTIONS[0], **patch}], {"A": 5})


def test_manual_example():
    """同じページは順位を消費し、Recallに一度だけ加算する。"""
    rows = []
    for expected, retrieved in [("A2 A4", "B2 A2 A2 C1 A3"), ("B1", "A1 A2 C1 C2 B2")]:
        q = dict(expected=pages(expected), target="text", match_policy="any")
        row = dict(**q, scored=True, elapsed_ms=1)
        row.update(score(q, pages(retrieved), set()))
        rows.append(row)
    summary = summarize(rows)
    assert summary["page_hit_rate_at_5"] == 0.5
    assert summary["page_mrr_at_5"] == summary["page_recall_at_5"] == 0.25
    assert summary["figure_mrr_at_3"] is None
    assert rows[0]["missing"][0]["cause"] == "not_indexed"


@pytest.mark.parametrize("policy,met", [("all", False), ("any", True)])
def test_multiple_answers(policy, met):
    """複数正解の要求は達成判定だけを変え、順位点は同じになる。"""
    q = dict(target="text", expected=pages("A2 A4"), match_policy=policy)
    result = score(q, pages("B1 B2 B3 B4 A2"), {("A", 4, None)})
    assert (result["hit"], result["rr"], result["recall"]) == (1, 0.2, 0.5)
    assert result["sources_satisfied"] is met
    assert result["missing"][0]["cause"] == "retrieval_miss"


def test_figures_and_controls():
    """同じページでも図番号を区別し、正解なしは候補の出現だけを集計する。"""
    q = next(q for q in QUESTIONS if q["id"] == "f01")
    correct = q["expected"][0]
    assert score(q, [], set())["rr"] == 0
    assert score(q, [{**correct, "label": "別図"}], set())["hit"] == 0
    assert score(q, [correct], set())["rr"] == 1
    control = next(q for q in QUESTIONS if q["id"] == "n01")
    row = dict(**control, scored=True, elapsed_ms=2)
    row.update(score(control, pages("A1"), set()))
    report = summarize([row])
    assert report["page_mrr_at_5"] is None
    assert report["text"]["control_candidate_rate"] == 1


def test_figure_failure_keeps_text(monkeypatch):
    """本文の得点を保持し、図障害のある質問を実行エラーと時間集計で区別する。"""
    chunk = SimpleNamespace(document_id=1, page_number=2, chunk_index=0, distance=0.1)
    result = SimpleNamespace(chunks=[chunk], figures=[], figure_search_failed=True)
    monkeypatch.setattr(runner, "retrieve_with_figures", lambda *a, **kw: result)
    settings = SimpleNamespace(openai_embedding_model="test", embedding_dimensions=1536)
    rows = [runner._query(q, None, None, settings, {1: "A"}, {}, {("A", 2, None)})
            for q in QUESTIONS if q["id"] in ("t01", "f01")]
    for row in rows:
        row["elapsed_ms"] = 100
    metrics = summarize(rows)
    assert metrics["questions_with_errors"] == metrics["figure_search_failed_questions"] == 2
    assert (metrics["text"]["scored"], metrics["text"]["unscored"]) == (1, 0)
    assert (metrics["figure"]["scored"], metrics["figure"]["unscored"]) == (0, 1)
    assert metrics["page_mrr_at_5"] == 1
    assert metrics["figure_mrr_at_3"] is None
    assert metrics["median_ms_without_errors"] is None
    healthy_text = {k: v for k, v in rows[0].items() if k != "error"}
    healthy_text["elapsed_ms"] = 10
    search_error = dict(rows[0], scored=False, error="search_failed")
    del search_error["hit"]
    metrics = summarize([*rows, healthy_text, search_error])
    assert metrics["questions_with_errors"] == 3
    assert metrics["figure_search_failed_questions"] == 2
    assert metrics["median_ms_without_errors"] == 10


def test_report_replacement_stays_private(tmp_path):
    """途中結果を置換してもJSONは所有者だけが読み書きできる。"""
    output = tmp_path / "report.json"
    cli.save_report(output, {"step": 1})
    cli.save_report(output, {"step": 2})
    assert json.loads(output.read_text()) == {"step": 2}
    assert S_IMODE(output.stat().st_mode) == 0o600


def test_permission_before_registration(tmp_path, monkeypatch):
    """送信許可の欠落と原本不一致はDBやAPIへ進む前に検出する。"""
    (tmp_path / "questions.json").write_text("[]")
    (tmp_path / "A.pdf").write_bytes(b"invalid")
    for allowed in (False, True):
        manifest = [{**DOCS[0], "embedding_allowed": allowed}]
        (tmp_path / "documents.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError):
            load_dataset(tmp_path, tmp_path)


def test_cli_stops_without_opt_in(monkeypatch, tmp_path):
    """API指定がなければ設定の読み込みも外部送信も行わない。"""
    monkeypatch.setattr(sys, "argv", ["evaluation", "--dataset", str(DATA),
                                    "--pdf-dir", str(tmp_path), "--output", str(tmp_path / "r")])
    monkeypatch.setattr(cli, "load_settings", lambda: pytest.fail("設定読み込み"))
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 2


def test_failure_does_not_leak(monkeypatch, capsys):
    """処理エラーを0点から区別し、例外の生値を出力しない。"""
    def fail(*args, **kwargs):
        raise RuntimeError("非公開の疑似値")

    monkeypatch.setattr(runner, "retrieve_with_figures", fail)
    settings = SimpleNamespace(openai_embedding_model="test", embedding_dimensions=1536)
    row = runner._query(QUESTIONS[0], None, None, settings, {}, {}, set())
    assert row["error"] == "search_failed" and "hit" not in row
    assert "非公開の疑似値" not in json.dumps(row, ensure_ascii=False)
    monkeypatch.setattr(cli, "load_dataset", fail)
    monkeypatch.setattr(sys, "argv", ["evaluation", "--dataset", "v1", "--pdf-dir", "x",
                                    "--output", "out", "--real-api"])
    assert cli.main() == 1
    assert "非公開の疑似値" not in capsys.readouterr().err


def test_beyond_cutoff():
    """本文6位と図4位の正解は主指標に加点しない。"""
    for target, k in (("text", 5), ("figure", 3)):
        q = next(q for q in QUESTIONS if q["target"] == target)
        correct = q["expected"][0]
        outside = [{**correct, "doc": "Z"}] * k + [correct]
        assert score(q, outside, set())["hit"] == 0
