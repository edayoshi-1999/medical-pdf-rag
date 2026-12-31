"""固定した日本語50問でChunking・Top Kの48条件を比較するCLI。"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from dotenv import load_dotenv
from openai import OpenAI

from ..config import load_database_url
from ..external.embeddings import embed_texts
from ..storage.vector_store import search_similar_chunks
from .__main__ import save_report
from .database import evaluation_database
from .japanese_baseline import (
    build_chunks, collect_provenance, index_documents, load_inputs, score, summarize,
)
from .japanese_evidence import ROOT


TOP_K = (3, 5, 10, 20)
SPLITS = ((600, 100), *(p for p in product((300, 600, 900, 1200), (0, 50, 100))
                        if p != (600, 100)))
REPEATS = 3


def elapsed_ms(start: int) -> float:
    """計測区間の長さをミリ秒で返す。"""
    return round((perf_counter_ns() - start) / 1_000_000, 6)


def prepare(pdf_dir: Path, config: dict, baseline: dict) -> tuple:
    """比較に使う版と抽出結果を照合し、12通りのChunkを事前に作る。"""
    manifest, questions, audit, facts, documents = load_inputs(pdf_dir, config)
    if (baseline["config"] != config
            or baseline["questions_sha256"] != manifest["questions_sha256"]
            or baseline["documents"] != manifest["documents"]
            or baseline["loader_pages"] != audit["pages"]):
        raise ValueError("Baselineの実験条件・原本または抽出結果が異なります")
    indexes = [
        (size, overlap, *build_chunks(documents, dict(config, chunk_size=size, overlap=overlap)))
        for size, overlap in SPLITS
    ]
    return manifest, questions, audit, facts, indexes


def measure(connection, question, vector, dimensions, ids, facts, positions, query_ms) -> dict:
    """Kごとに実検索を計時し、Top 20の先頭K件と順位が等しいことを確認する。"""
    def search(k):
        return search_similar_chunks(
            connection, query_embedding=vector, top_k=k, expected_dimensions=dimensions,
        )

    full = search(max(TOP_K))
    if len(full) != max(TOP_K):
        raise ValueError("検索候補数が不足しています")
    candidates = [
        dict(doc=ids[c.document_id], page=c.page_number, chunk=c.chunk_index, tokens=c.token_count)
        for c in full
    ]
    times = {k: [] for k in TOP_K}
    for i in range(REPEATS):
        for k in TOP_K[i:] + TOP_K[:i]:
            start = perf_counter_ns()
            result = search(k)
            times[k].append(elapsed_ms(start))
            if result != full[:k]:
                raise ValueError("Top Kの順位がTop 20の先頭K件と異なります")

    return {
        "id": question["id"],
        "top_20": [[c["doc"], c["page"], c["chunk"], c["tokens"]] for c in candidates],
        "by_k": {str(k): {
            f"top_{k}": candidates[:k],
            "returned_tokens": sum(c["tokens"] for c in candidates[:k]),
            "query_embedding_ms": query_ms,
            "search_ms": median(times[k]),
            "search_samples_ms": times[k],
            **score(question, facts, candidates[:k], positions),
        } for k in TOP_K},
    }


def summarize_condition(rows: list[dict]) -> dict:
    """Baselineと同じ採点を使い、計時はKごとの全試行を集計する。"""
    result = {}
    for k in TOP_K:
        scores = [row["by_k"][str(k)] for row in rows]
        summary = summarize(scores, top_k=k)
        summary.pop("median_query_embedding_ms")
        summary["median_search_ms"] = median(t for r in scores for t in r["search_samples_ms"])
        result[str(k)] = summary
        # 取得元はTop 20に一度だけ保存し、各Kの候補はその先頭K件とする。
        for score_row in scores:
            del score_row[f"top_{k}"], score_row["query_embedding_ms"], score_row["search_ms"]
    return result


def run(connection, client, config, prepared, provenance, baseline_digest, save) -> dict:
    """質問ベクトルを共有し、索引ごとの測定が終わるたびに結果を保存する。"""
    manifest, questions, audit, facts, indexes = prepared
    model, dims = config["embedding_model"], config["dimensions"]
    with connection.transaction():
        db_version, vector_version = connection.execute(
            "SELECT current_setting('server_version'), extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()

    vectors = {}
    query_tokens = 0
    for q in questions:
        start = perf_counter_ns()
        response = embed_texts([q["question"]], client=client, model=model, expected_dimensions=dims)
        if response.model != model:
            raise ValueError("質問のEmbeddingモデルが設定と異なります")
        vectors[q["id"]] = (response.vectors[0], elapsed_ms(start))
        query_tokens += response.total_tokens

    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_sha256": baseline_digest, "questions_sha256": manifest["questions_sha256"],
        "documents": manifest["documents"], "provenance": provenance, "config": config,
        "loader": {k: audit[k] for k in ("loader_version", "pypdf", "pdfium", "pdfium_engine")},
        "postgres": db_version, "pgvector": vector_version,
        "query_embedding_tokens": query_tokens,
        "query_embedding_ms": {k: ms for k, (_, ms) in vectors.items()},
        "top_k": list(TOP_K), "search_repeats": REPEATS,
        "candidate_fields": ["doc", "page", "chunk", "tokens"],
        "planned_indexes": len(SPLITS), "planned_conditions": len(SPLITS) * len(TOP_K),
        "comparable": False, "indexes": [],
    }
    for size, overlap, positioned, positions in indexes:
        with connection.transaction(force_rollback=True):
            start = perf_counter_ns()
            ids, tokens, api_ms = index_documents(connection, client, config, manifest, positioned)
            index_ms = elapsed_ms(start)
            rows = []
            for q in questions:
                vector, query_ms = vectors[q["id"]]
                rows.append(measure(
                    connection, q, vector, dims, ids, facts.get(q["id"], []), positions, query_ms,
                ))
        summary = summarize_condition(rows)
        report["indexes"].append(dict(
            chunk_size=size, overlap=overlap, chunks=sum(map(len, positioned.values())),
            index_embedding_tokens=tokens, index_embedding_ms=api_ms, index_ms=index_ms,
            summary=summary, questions=rows,
        ))
        report["comparable"] = len(report["indexes"]) == report["planned_indexes"]
        save(report)
    return report


def main() -> int:
    """ローカルの事前検証と、外部Embeddingを使う測定を切り替える。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--real-api", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.real_api and args.output is None:
        parser.error("--real-api には --output が必要です")
    stage = "資料・Baselineの照合"
    reserved = False
    try:
        config = json.loads((ROOT / "baseline-config.json").read_bytes())
        baseline = (ROOT / "baseline.json").read_bytes()
        prepared = prepare(args.pdf_dir, config, json.loads(baseline))
        if args.check:
            for size, overlap, positioned, _ in prepared[-1]:
                print(size, overlap, sum(map(len, positioned.values())))
            return 0
        stage = "来歴・接続・出力先の確認"
        provenance = collect_provenance(ROOT.parents[1])
        load_dotenv()
        if os.getenv("OPENAI_BASE_URL"):
            raise ValueError("実行にはOpenAIの既定の接続先を使ってください")
        os.close(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        reserved = True
        with evaluation_database(load_database_url()) as connection, OpenAI() as client:
            stage = "比較実験"
            result = run(
                connection, client, config, prepared, provenance, sha256(baseline).hexdigest(),
                lambda data: save_report(args.output, data),
            )
        print(f"索引{len(result['indexes'])}件・比較{result['planned_conditions']}条件を測定しました。")
        return 0 if result["comparable"] else 1
    except Exception as error:
        print(f"{stage}で中断しました（{type(error).__name__}）。", file=sys.stderr)
        return 1
    finally:
        if reserved and args.output.stat().st_size == 0:
            args.output.unlink()


if __name__ == "__main__":
    sys.exit(main())
