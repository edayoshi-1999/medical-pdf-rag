"""DBやAPIに依存せず、アプリから返された候補の順番をそのまま採点する。"""

from statistics import mean, median

from .dataset import source_key


# 集計と検索条件の記録で、主指標・補助指標の打ち切り順位を共有する。
LIMITS = {"text": ("page", 5, 3), "figure": ("figure", 3, 1)}


def score(
    question: dict, candidates: list[dict], indexed: set[tuple], *, top_k: int | None = None,
) -> dict:
    """取得順位を維持し、正解の重複だけをRecallから除く。対照には順位点を付けない。"""
    candidates = candidates[:LIMITS[question["target"]][1] if top_k is None else top_k]
    expected = question["expected"]
    if not expected:
        return {
            "control_type": question["control_type"],
            "candidate_count": len(candidates),
            "first_distance": candidates[0]["distance"] if candidates else None,
        }

    keys = set(map(source_key, expected))
    ranks = [i for i, item in enumerate(candidates, 1) if source_key(item) in keys]
    found = keys.intersection(map(source_key, candidates))
    missing = []
    for item in expected:
        key = source_key(item)
        if key not in found:
            cause = "retrieval_miss" if key in indexed else "not_indexed"
            missing.append({**item, "cause": cause})

    return {
        "match_policy": question["match_policy"],
        "first_rank": ranks[0] if ranks else None,
        "hit": int(bool(ranks)),
        "rr": 1 / ranks[0] if ranks else 0,
        "recall": len(found) / len(keys),
        "missing": missing,
        "sources_satisfied": bool(found) if question["match_policy"] == "any" else not missing,
    }


def summarize(rows: list[dict]) -> dict:
    """正解あり、対照、通信障害の分母を分け、各問を同じ重みで集計する。"""
    summary = {
        "questions": len(rows),
        "questions_with_errors": sum("error" in row for row in rows),
        "figure_search_failed_questions": sum(
            row.get("error") == "figure_search_failed" for row in rows
        ),
    }
    times = [r["elapsed_ms"] for r in rows if "error" not in r]
    summary["median_ms_without_errors"] = median(times) if times else None
    for target, (unit, k, small) in LIMITS.items():
        group = [r for r in rows if r["target"] == target]
        answers = [r for r in group if r["expected"] and "hit" in r]
        controls = [r for r in group if "control_type" in r and "candidate_count" in r]
        scored = sum(r["scored"] for r in group)
        summary[target] = {
            "total": len(group),
            "scored": scored,
            "unscored": len(group) - scored,
            "positives": len(answers),
            "hits": sum(r["hit"] for r in answers),
            "more_than_k": sum(len(r["expected"]) > k for r in answers),
            "controls": len(controls),
            "controls_with_candidates": sum(r["candidate_count"] > 0 for r in controls),
            "control_candidate_rate": mean(bool(r["candidate_count"]) for r in controls)
            if controls else None,
        }
        for name, field in (("hit_rate", "hit"), ("mrr", "rr"), ("recall", "recall")):
            summary[f"{unit}_{name}_at_{k}"] = mean(r[field] for r in answers) if answers else None
        summary[f"{unit}_hit_rate_at_{small}"] = (
            mean(0 < (r["first_rank"] or 0) <= small for r in answers) if answers else None
        )
    return summary
