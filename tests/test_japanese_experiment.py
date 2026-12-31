"""日本語比較実験の順位一致と条件ごとの隔離を検査する。"""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from medical_rag.evaluation import japanese_experiment as experiment
from medical_rag.evaluation.japanese_evidence import ROOT


def test_limits_and_evidence_use_same_order(monkeypatch):
    """Kの先頭範囲で採点し、呼び出し回数と順位不一致時の停止を確認する。"""
    question = {
        "id": "j01",
        "expected": [{"any_of": [{"doc": "A", "page": 1}]}],
    }
    chunks = [SimpleNamespace(document_id=1, page_number=1, chunk_index=i, token_count=100)
              for i in range(20)]
    positions = {("A", 1, i): (10 * i, 10 * (i + 1)) for i in range(20)}
    limits = []

    def search(connection, *, top_k, **kw):
        limits.append(top_k)
        return chunks[:top_k]

    monkeypatch.setattr(experiment, "search_similar_chunks", search)
    row = experiment.measure(
        None, question, [], 1536, {1: "A"}, [[(("A", 1), [(38, 42)])]], positions, 0,
    )
    assert len(limits) == 1 + len(experiment.TOP_K) * experiment.REPEATS
    assert row["by_k"]["3"]["status"] == "retrieval_miss"
    assert row["by_k"]["5"]["evidence"]["complete_rank"] == 5
    summary = experiment.summarize_condition([row])
    assert summary["3"]["page_hit_rate_at_3"] == 1
    assert summary["5"]["evidence_complete_rate_all_at_5"] == 1
    assert summary["20"]["mean_returned_tokens"] == 2000

    def wrong_order(connection, *, top_k, **kw):
        return chunks[:top_k] if top_k == 20 else chunks[1:top_k + 1]

    monkeypatch.setattr(experiment, "search_similar_chunks", wrong_order)
    with pytest.raises(ValueError, match="順位"):
        experiment.measure(None, question, [], 1536, {1: "A"}, [], positions, 0)


@pytest.mark.parametrize("fail_last", [False, True])
def test_question_embeddings_and_checkpoint_are_shared(monkeypatch, fail_last):
    """質問ベクトルを再利用し、完了索引だけをロールバック後に記録する。"""
    monkeypatch.setattr(experiment, "SPLITS", ((600, 100), (300, 50)))
    questions = [{"id": "j01", "question": "質問"}]
    audit = dict.fromkeys(("loader_version", "pypdf", "pdfium", "pdfium_engine"))
    state = []
    calls = []
    saved = []

    class Connection:
        @contextmanager
        def transaction(self, *, force_rollback=False):
            try:
                yield
            finally:
                if force_rollback:
                    state.clear()

        def execute(self, query):
            return SimpleNamespace(fetchone=lambda: ("16", "0.8"))

    def index(*args):
        assert not state
        state.append("registered")
        if saved and fail_last:
            raise RuntimeError("登録中断")
        return {1: "A"}, 1, 2

    def embed(texts, **kw):
        calls.append(texts)
        return SimpleNamespace(vectors=[[1]], model="model", total_tokens=1)

    def save(report):
        assert not state
        saved.append(deepcopy(report))

    monkeypatch.setattr(experiment, "index_documents", index)
    monkeypatch.setattr(experiment, "embed_texts", embed)
    monkeypatch.setattr(experiment, "measure", lambda *a: {})
    monkeypatch.setattr(experiment, "summarize_condition", lambda rows: {})
    prepared = (
        {"questions_sha256": "data", "documents": {}}, questions, audit, {},
        [(size, overlap, {}, {}) for size, overlap in experiment.SPLITS],
    )

    def run():
        return experiment.run(
            Connection(), None, {"embedding_model": "model", "dimensions": 1536},
            prepared, {}, "baseline", save,
        )

    if fail_last:
        with pytest.raises(RuntimeError, match="登録中断"):
            run()
        assert [r["comparable"] for r in saved] == [False]
    else:
        assert run()["comparable"]
        assert [r["comparable"] for r in saved] == [False, True]
    assert not state
    assert calls == [["質問"]]


def test_recorded_comparison_covers_every_fixed_condition_and_question():
    """保存した2回分の実験が同じBaselineと固定48条件に対応することを保証する。"""
    baseline = (ROOT / "baseline.json").read_bytes()
    first = json.loads((ROOT / "chunking-top-k-results.json").read_bytes())
    repeat = json.loads((ROOT / "chunking-top-k-reproducibility.json").read_bytes())
    ids = [q["id"] for q in json.loads((ROOT / "questions.json").read_bytes())]
    assert first["baseline_sha256"] == sha256(baseline).hexdigest()
    assert first["comparable"] and first["planned_conditions"] == 48
    assert first["provenance"] == repeat["provenance"]
    assert list(first["query_embedding_ms"]) == ids
    settings = []
    for index in first["indexes"]:
        assert [q["id"] for q in index["questions"]] == ids
        for k, summary in index["summary"].items():
            settings.append((index["chunk_size"], index["overlap"], int(k)))
            completions = sum(q["by_k"][k]["status"] == "evidence_found" for q in index["questions"])
            assert summary["complete_evidence_questions"] == completions
    assert settings == [(*split, k) for split in experiment.SPLITS for k in experiment.TOP_K]
    assert settings == [(r["chunk_size"], r["overlap"], r["top_k"]) for r in repeat["conditions"]]
