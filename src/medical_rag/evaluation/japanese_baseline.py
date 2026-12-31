"""日本語50問を専用DBに登録した本文だけで採点する明示実行CLI。"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter_ns
import unicodedata

from dotenv import load_dotenv
from openai import OpenAI

from ..config import load_database_url
from ..external.embeddings import EmbeddingError, embed_texts
from ..processing.chunking import chunk_pages_with_offsets
from ..storage.vector_store import register_document_and_chunks, search_similar_chunks
from .__main__ import save_report
from .database import evaluation_database
from .japanese_evidence import ROOT, load_and_audit, normalize


def byte_spans(text: str) -> list[tuple[int, int]]:
    """正規化後の各文字が由来する元本文のバイト区間を返す。

    合成や並べ替えで変化した末尾には、その変化に関わった元文字全体を
    割り当てる。展開で生まれた複数文字は同じ元区間を共有する。
    """
    previous = ""
    spans = []
    offset = 0
    for index, char in enumerate(text, 1):
        end = offset + len(char.encode())
        current = unicodedata.normalize("NFKC", text[:index])
        common = len(previous)
        if not current.startswith(previous):
            common = 0
            for before, after in zip(previous, current):
                if before != after:
                    break
                common += 1
        start = spans[common][0] if common < len(spans) else offset
        spans[common:] = [(start, end)] * (len(current) - common)
        previous, offset = current, end
    return [span for ch, span in zip(previous, spans, strict=True) if not ch.isspace()]


def map_facts(question: dict, audit: dict, texts: dict, coordinates: dict) -> list[list]:
    """厳密照合済みの代替候補を、同一ページのChunkと比べられる座標へ戻す。"""
    facts = []
    for fact, matches in zip(question["expected"], audit["facts"], strict=True):
        alternatives = []
        for source, match in zip(fact["any_of"], matches, strict=True):
            if not isinstance(match, list):
                continue
            page = source["doc"], source["page"]
            if page not in coordinates:
                coordinates[page] = byte_spans(texts[page])
            spans = coordinates[page]
            if len(spans) != len(normalize(texts[page])):
                raise ValueError("正規化座標の長さが異なります")
            alternatives.append((page, [(spans[a][0], spans[b - 1][1]) for a, b in match]))
        facts.append(alternatives)
    return facts


def covers(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    """バイト区間の和集合が根拠全体を覆うか判定する。"""
    position = start
    for left, right in sorted(intervals):
        if left > position:
            break
        position = max(position, right)
        if position >= end:
            return True
    return False


def score(question: dict, facts: list[list], candidates: list[dict], positions: dict) -> dict:
    """ページと根拠を独立に採点し、対照では近似出典の取得を記録する。"""
    pages = [(c["doc"], c["page"]) for c in candidates]
    if not question["expected"]:
        near = {(s["doc"], s["page"]) for s in question["near_misses"]}
        return {
            "status": "control",
            "near_miss_page_ranks": [i for i, key in enumerate(pages, 1) if key in near],
        }

    expected = [{(s["doc"], s["page"]) for s in f["any_of"]} for f in question["expected"]]
    ranks = [next((i for i, key in enumerate(pages, 1) if key in allowed), None)
             for allowed in expected]
    first = min((r for r in ranks if r is not None), default=None)
    row = {
        "page_first_rank": first,
        "page_reciprocal_rank": 1 / first if first else 0,
        "page_fact_recall": sum(r is not None for r in ranks) / len(ranks),
        "page_all_facts": all(r is not None for r in ranks),
    }
    if not all(facts):
        return dict(row, status="unmapped_evidence", evidence=None)

    # 取得順位を保ちながら同じページのバイト区間を累積する。
    intervals = {}
    union_ranks = [None] * len(facts)
    single = [False] * len(facts)
    for rank, (key, candidate) in enumerate(zip(pages, candidates, strict=True), 1):
        interval = positions[*key, candidate["chunk"]]
        intervals.setdefault(key, []).append(interval)
        for i, alternatives in enumerate(facts):
            if union_ranks[i] is None and any(
                all(covers(a, b, intervals.get(page, [])) for a, b in spans)
                for page, spans in alternatives
            ):
                union_ranks[i] = rank
            single[i] |= any(
                page == key and all(interval[0] <= a < b <= interval[1] for a, b in spans)
                for page, spans in alternatives
            )
    complete = all(r is not None for r in union_ranks)
    return dict(row, status="evidence_found" if complete else "retrieval_miss", evidence={
        "fact_first_ranks": union_ranks,
        "complete_rank": max(union_ranks) if complete else None,
        "single_chunk_per_fact": all(single),
    })


def summarize(rows: list[dict], top_k: int = 5) -> dict:
    """44問全体、照合済み正例、対照6問を別々の分母で集計する。"""
    positives = [r for r in rows if r["status"] != "control"]
    mapped = [r for r in positives if r["evidence"] is not None]
    controls = [r for r in rows if r["status"] == "control"]
    complete = sum(r["status"] == "evidence_found" for r in mapped)
    return {
        "questions": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
        "positive_questions": len(positives), "mapped_questions": len(mapped),
        f"page_hit_rate_at_{top_k}": mean(r["page_first_rank"] is not None for r in positives),
        f"page_mrr_at_{top_k}": mean(r["page_reciprocal_rank"] for r in positives),
        f"page_fact_recall_at_{top_k}": mean(r["page_fact_recall"] for r in positives),
        f"page_all_facts_at_{top_k}": mean(r["page_all_facts"] for r in positives),
        "complete_evidence_questions": complete,
        f"evidence_complete_rate_all_at_{top_k}": complete / len(positives),
        f"evidence_complete_rate_mapped_at_{top_k}": complete / len(mapped) if mapped else None,
        f"evidence_fact_recall_mapped_at_{top_k}": mean(
            sum(rank is not None for rank in r["evidence"]["fact_first_ranks"])
            / len(r["evidence"]["fact_first_ranks"]) for r in mapped
        ) if mapped else None,
        f"evidence_complete_mrr_mapped_at_{top_k}": mean(
            1 / r["evidence"]["complete_rank"] if r["evidence"]["complete_rank"] else 0
            for r in mapped
        ) if mapped else None,
        "single_chunk_per_fact_questions": sum(r["evidence"]["single_chunk_per_fact"] for r in mapped),
        "control_questions": len(controls),
        "controls_with_candidates": sum(bool(r[f"top_{top_k}"]) for r in controls),
        "controls_with_near_miss_page": sum(bool(r["near_miss_page_ranks"]) for r in controls),
        "mean_returned_tokens": mean(r["returned_tokens"] for r in rows),
        "median_query_embedding_ms": median(r["query_embedding_ms"] for r in rows),
        "median_search_ms": median(r["search_ms"] for r in rows),
    }


def load_inputs(pdf_dir: Path, config: dict) -> tuple:
    """固定集合を読み、原本根拠をLoader出力のUTF-8位置に対応づける。"""
    manifest, questions, documents, audit = load_and_audit(pdf_dir)
    if (config["dataset_version"] != manifest["version"]
            or config["documents"] != list(documents) or len(questions) != 50
            or config["top_k"] != 5 or config["distance"] != "cosine"):
        raise ValueError("Baselineの資料集合・質問版・検索条件が異なります")
    texts = {(doc, p.page_number): p.text for doc, pages in documents.items() for p in pages}
    coordinates = {}
    facts = {
        q["id"]: map_facts(q, audit["questions"][q["id"]], texts, coordinates)
        for q in questions if q["expected"]
    }
    return manifest, questions, audit, facts, documents


def build_chunks(documents: dict, config: dict) -> tuple[dict, dict]:
    """各論文のChunkと、採点で使う元ページ上の位置を返す。"""
    positioned = {
        doc: list(chunk_pages_with_offsets(
            pages, config["chunk_size"], config["overlap"], config["encoding"]
        )) for doc, pages in documents.items()
    }
    if any(not items for items in positioned.values()):
        raise ValueError("本文Chunkのない資料が含まれています")
    positions = {
        (doc, item.chunk.page_number, item.chunk.chunk_index): (item.start_byte, item.end_byte)
        for doc, items in positioned.items() for item in items
    }
    return positioned, positions


def prepare(pdf_dir: Path, config: dict) -> tuple:
    """固定集合とBaselineのChunkを全て送信前に検証する。"""
    manifest, questions, audit, facts, documents = load_inputs(pdf_dir, config)
    return manifest, questions, audit, facts, *build_chunks(documents, config)


def index_documents(connection, client, config: dict, manifest: dict, positioned: dict) -> tuple:
    """アプリの登録処理で一つの条件を索引化し、文書IDとAPI利用量を返す。"""
    model, dims = config["embedding_model"], config["dimensions"]
    ids = {}
    indexed_tokens = 0
    embedding_ms = 0
    for doc, items in positioned.items():
        chunks = [item.chunk for item in items]
        start = perf_counter_ns()
        vectors = embed_texts([c.text for c in chunks], client=client, model=model, expected_dimensions=dims)
        embedding_ms += (perf_counter_ns() - start) / 1_000_000
        if vectors.model != model:
            raise ValueError("使用されたEmbeddingモデルが設定と異なります")
        indexed_tokens += vectors.total_tokens
        pk, inserted = register_document_and_chunks(
            connection, filename=f"{doc}.pdf", file_hash=manifest["documents"][doc]["sha256"],
            chunks=chunks, embedding_result=vectors, expected_dimensions=dims,
        )
        if not inserted:
            raise ValueError("既存の評価DBに上書きできません")
        ids[pk] = doc

    return ids, indexed_tokens, embedding_ms


def run(connection, client, config: dict, prepared: tuple) -> dict:
    """全資料を索引化して固定50問を1回ずつ検索し、本文を含まない結果を返す。"""
    manifest, questions, audit, facts, positioned, positions = prepared
    model, dims = config["embedding_model"], config["dimensions"]

    db_version, vector_version = connection.execute(
        "SELECT current_setting('server_version'), extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    ids, indexed_tokens, embedding_ms = index_documents(
        connection, client, config, manifest, positioned,
    )

    rows = []
    query_tokens = 0
    for q in questions:
        start = perf_counter_ns()
        vector = embed_texts([q["question"]], client=client, model=model, expected_dimensions=dims)
        query_ms = (perf_counter_ns() - start) / 1_000_000
        if vector.model != model:
            raise ValueError("質問のEmbeddingモデルが設定と異なります")
        query_tokens += vector.total_tokens
        start = perf_counter_ns()
        results = search_similar_chunks(
            connection, query_embedding=vector.vectors[0], top_k=config["top_k"], expected_dimensions=dims,
        )
        search_ms = (perf_counter_ns() - start) / 1_000_000
        candidates = [dict(doc=ids[c.document_id], page=c.page_number, chunk=c.chunk_index,
                           tokens=c.token_count, distance=c.distance) for c in results]
        if len(candidates) != config["top_k"]:
            raise ValueError("Top Kの候補が不足しています")
        rows.append(dict(
            id=q["id"], category=q["category"], top_5=candidates,
            returned_tokens=sum(c["tokens"] for c in candidates),
            query_embedding_ms=round(query_ms, 3), search_ms=round(search_ms, 3),
            **score(q, facts.get(q["id"], []), candidates, positions),
        ))
    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config, "questions_sha256": manifest["questions_sha256"],
        "documents": manifest["documents"],
        "loader": {k: audit[k] for k in ("loader_version", "pypdf", "pdfium", "pdfium_engine")},
        "loader_pages": audit["pages"],
        "postgres": db_version, "pgvector": vector_version,
        "chunks": {doc: len(items) for doc, items in positioned.items()},
        "openai_tokens": {"index": indexed_tokens, "queries": query_tokens},
        "index_embedding_ms": round(embedding_ms, 3),
        "summary": summarize(rows), "results": rows,
    }


def collect_provenance(repo: Path) -> dict:
    """測定開始時のコードと依存関係の版を、作業ファイル名を含めず記録する。"""
    git_sha = None
    git_dirty = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=repo, text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        # Git情報を取得できない環境でも、未確認とクリーンを区別する。
        pass

    poppler = subprocess.check_output(
        ["pdftotext", "-v"], stderr=subprocess.STDOUT, text=True,
    ).splitlines()[0].removeprefix("pdftotext version ").strip()
    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "tiktoken": version("tiktoken"),
        "poppler": poppler,
        "openai_sdk": version("openai"),
    }


def main() -> int:
    """ローカル事前検証か、明示的に許可された外部Embeddingを実行する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="原本・根拠・Chunkをローカルで検証")
    mode.add_argument("--real-api", action="store_true", help="全10本の本文Chunkと50問をOpenAIへ送信")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.real_api and not args.output:
        parser.error("実測には --output が必要です")
    stage = "資料・質問・根拠の検証"
    reserved = False
    completed = False
    try:
        raw = (ROOT / "baseline-config.json").read_bytes()
        config = json.loads(raw)
        prepared = prepare(args.pdf_dir, config)
        if args.check:
            print(json.dumps({
                "chunks": {doc: len(items) for doc, items in prepared[4].items()},
                "questions": dict(Counter(x["status"] for x in prepared[2]["questions"].values())),
            }, ensure_ascii=False, indent=2))
            return 0
        stage = "測定時の版の取得"
        provenance = collect_provenance(ROOT.parents[1])
        stage = "出力先と接続先の確認"
        os.close(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        reserved = True
        load_dotenv()
        if os.getenv("OPENAI_BASE_URL"):
            raise ValueError("評価ではOpenAIの既定の接続先を利用してください")
        with evaluation_database(load_database_url()) as connection, OpenAI() as client:
            stage = "Embedding・登録・検索"
            with connection.transaction():
                report = run(connection, client, config, prepared)
                report["config_sha256"] = sha256(raw).hexdigest()
                report["provenance"] = provenance
                stage = "結果保存"
                save_report(args.output, report)
                stage = "評価DBの確定"
            completed = True
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return 0
    except EmbeddingError as error:
        status = getattr(error.__cause__, "status_code", None)
        print(f"Embeddingで中断しました（HTTPステータス: {status or '不明'}）。", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{stage}で中断しました（{type(error).__name__}）。", file=sys.stderr)
        return 1
    finally:
        if reserved and not completed:
            try:
                args.output.unlink(missing_ok=True)
            except OSError:
                print("未完了の出力を削除できませんでした。", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
