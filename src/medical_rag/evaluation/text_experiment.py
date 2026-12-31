"""評価専用DBで本文の分割設定とTop Kを比較する明示実行CLI。"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from openai import OpenAI

from ..config import load_settings
from ..external.embeddings import embed_texts
from ..processing.chunking import DEFAULT_ENCODING_NAME, chunk_pages
from ..processing.pdf_loader import load_pdf
from ..storage.vector_store import register_document_and_chunks, search_similar_chunks
from .__main__ import save_report
from .database import evaluation_database
from .dataset import load_dataset
from .scoring import score

TOP_K = (3, 5, 10, 20)
SETTINGS = ((600, 100), *(pair for pair in product(
    (300, 600, 900, 1200), (0, 50, 100),
) if pair != (600, 100)))
REPEATS = 3


def _elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def _normalized(text: str) -> str:
    return " ".join(text.split())


def evidence_chunks(evidence: dict, pages: dict, manifest: dict) -> dict:
    """原本の文字範囲を含むChunk番号を、分割設定ごとに対応付ける。"""
    spans = defaultdict(list)
    for doc, chunks in manifest.items():
        starts = {}
        for chunk in chunks:
            key = (doc, chunk.page_number)
            if key not in pages:
                continue
            fragment = _normalized(chunk.text)
            start = pages[key].find(fragment, starts.get(key, 0))
            if start < 0:
                raise ValueError("原本でChunkの位置を確定できません")
            starts[key] = start + 1
            spans[key].append((chunk.chunk_index, start, start + len(fragment)))

    mapping = {}
    for question, facts in evidence.items():
        mapping[question] = {}
        for fact in facts:
            key = fact["doc"], fact["page"]
            body = pages[key]
            begin, end = fact["start"], fact["end"]
            if sha256(body.encode()).hexdigest() != fact["page_sha256"] or not 0 <= begin < end <= len(body):
                raise ValueError("根拠のページ版または文字範囲が一致しません")
            mapping[question][fact["id"]] = {
                (*key, index) for index, left, right in spans[key] if left <= begin < end <= right
            }
    return mapping


def evidence_ranks(candidates: list[dict], facts: dict) -> dict:
    """一つの根拠を完全に含む候補をすべて記録し、複数の根拠も独立に追う。"""
    return {
        name: [
            [rank, row["doc"], row["page"], row["chunk"]]
            for rank, row in enumerate(candidates, 1)
            if (row["doc"], row["page"], row["chunk"]) in locations
        ]
        for name, locations in facts.items()
    }


def _load_pages(dataset):
    """ハッシュ検証済みバイト列を既存PDF Loaderで一度だけ抽出する。"""
    with TemporaryDirectory() as directory:
        pages = {}
        for doc, data in dataset.files.items():
            path = Path(directory) / f"{doc}.pdf"
            path.write_bytes(data)
            pages[doc] = load_pdf(path)
    return pages


def _index(connection, chunks_by_doc, hashes, client, settings):
    """一条件のChunkだけを、現行Embeddingとアプリの登録関数で保存する。"""
    doc_ids = {}
    api_tokens = 0
    dims = settings.embedding_dimensions
    for doc, chunks in chunks_by_doc.items():
        vectors = embed_texts(
            [c.text for c in chunks], client=client,
            model=settings.openai_embedding_model, expected_dimensions=dims,
        )
        api_tokens += vectors.total_tokens
        pk, inserted = register_document_and_chunks(
            connection, filename=f"{doc}.pdf", file_hash=hashes[doc], chunks=chunks,
            embedding_result=vectors, expected_dimensions=dims,
        )
        if not inserted:
            raise ValueError("実験DBに既存データがあります")
        doc_ids[pk] = doc
    return doc_ids, api_tokens


def _measure(connection, question, vector, dimensions, ids, chunk_count, indexed, facts):
    """全順位で正解の位置を調べ、各LIMITの返却結果と検索時間も測る。"""
    def search(k):
        return search_similar_chunks(
            connection, query_embedding=vector, top_k=k, expected_dimensions=dimensions,
        )

    full = search(chunk_count)
    candidates = [
        dict(doc=ids[c.document_id], page=c.page_number, chunk=c.chunk_index,
             tokens=c.token_count, distance=c.distance)
        for c in full
    ]
    ranks = evidence_ranks(candidates, facts)
    row = {
        "page_rank_full": score(question, candidates, indexed, top_k=chunk_count).get("first_rank"),
        "evidence_ranks": ranks,
        "by_k": {},
    }
    if facts:
        row["top_20"] = candidates[:20]

    samples = defaultdict(list)
    for repeat in range(REPEATS):
        for k in TOP_K[repeat:] + TOP_K[:repeat]:
            start = perf_counter_ns()
            retrieved = search(k)
            samples[k].append(round(_elapsed_ms(start), 6))
            if retrieved != full[:k]:
                raise ValueError("検索の返却順が全順位と一致しません")

    for k in TOP_K:
        subset = candidates[:k]
        metrics = score(question, subset, indexed, top_k=k)
        fields = ("hit", "rr", "recall") if question["expected"] else ("candidate_count", "first_distance")
        row["by_k"][str(k)] = {
            **{key: metrics[key] for key in fields},
            "tokens": sum(c["tokens"] for c in subset),
            "sql_ms": samples[k],
            "evidence_complete": all(r and r[0][0] <= k for r in ranks.values()) if facts else None,
        }
    return row


def _summary(rows):
    """正解ありの本文指標と、本文22問の時間・取得トークンを集計する。"""
    result = {}
    for k in map(str, TOP_K):
        all_rows = [row["by_k"][k] for row in rows.values()]
        positives = [row for row in all_rows if "hit" in row]
        controls = [row for row in all_rows if "candidate_count" in row]
        result[k] = {
            "positives": len(positives),
            "hits": sum(row["hit"] for row in positives),
            "hit_rate": mean(row["hit"] for row in positives),
            "mrr": mean(row["rr"] for row in positives),
            "recall": mean(row["recall"] for row in positives),
            "mean_retrieved_tokens": mean(row["tokens"] for row in all_rows),
            "median_sql_ms": median(t for row in all_rows for t in row["sql_ms"]),
            "evidence_complete": sum(row["evidence_complete"] is True for row in all_rows),
            "controls_with_candidates": sum(row["candidate_count"] > 0 for row in controls),
        }
    return result


def run(dataset, evidence, connection, client, settings):
    """全条件で質問ベクトルを共用し、条件ごとの登録をロールバックする。"""
    questions = [q for q in dataset.questions if q["target"] == "text"]
    if not set(evidence) <= {q["id"] for q in questions if q["expected"]}:
        raise ValueError("根拠の質問IDが評価データにありません")
    pages = _load_pages(dataset)
    evidence_pages = {(fact["doc"], fact["page"]) for facts in evidence.values() for fact in facts}
    normalized = {
        (doc, p.page_number): _normalized(p.text)
        for doc, items in pages.items() for p in items if (doc, p.page_number) in evidence_pages
    }
    indexes = []
    for size, overlap in SETTINGS:
        chunks = {doc: chunk_pages(items, size, overlap) for doc, items in pages.items()}
        indexes.append((size, overlap, chunks, evidence_chunks(evidence, normalized, chunks)))

    vectors, embedding_times = {}, {}
    for q in questions:
        start = perf_counter_ns()
        vectors[q["id"]] = embed_texts(
            [q["question"]], client=client, model=settings.openai_embedding_model,
            expected_dimensions=settings.embedding_dimensions,
        ).vectors[0]
        embedding_times[q["id"]] = round(_elapsed_ms(start), 3)

    results = []
    for size, overlap, chunks, mapping in indexes:
        chunk_count = sum(map(len, chunks.values()))
        indexed = {(doc, c.page_number, None) for doc, items in chunks.items() for c in items}
        # 専用DBの同一接続で測り、条件が終わるたびにその条件の行だけを戻す。
        with connection.transaction(force_rollback=True):
            start = perf_counter_ns()
            ids, tokens = _index(connection, chunks, dataset.hashes, client, settings)
            index_ms = round(_elapsed_ms(start), 3)
            rows = {
                q["id"]: _measure(
                    connection, q, vectors[q["id"]], settings.embedding_dimensions,
                    ids, chunk_count, indexed, mapping.get(q["id"], {}),
                )
                for q in questions
            }
        results.append(dict(
            chunk_size=size, overlap=overlap, chunk_count=chunk_count,
            index_embedding_tokens=tokens, index_ms=index_ms, summary=_summary(rows), questions=rows,
        ))
    return dict(
        measured_at=datetime.now(timezone.utc).isoformat(),
        git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dataset=dataset.version, dataset_digest=dataset.digest, hashes=dataset.hashes,
        model=settings.openai_embedding_model, dimensions=settings.embedding_dimensions,
        encoding=DEFAULT_ENCODING_NAME, top_k=TOP_K, sql_repeats=REPEATS,
        text_questions=len(questions), figure_questions_excluded=len(dataset.questions)-len(questions),
        embedding_ms=embedding_times, conditions=results,
    )


def main() -> int:
    """接続先・資料を検証してから実APIへ送信し、未使用のパスへ結果を保存する。"""
    parser = argparse.ArgumentParser(description="本文のChunkingとTop Kを比較する")
    for option in ("dataset", "pdf-dir", "evidence", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--real-api", action="store_true")
    args = parser.parse_args()
    if not args.real_api:
        parser.error("--real-api を指定してください")

    reserved = False
    try:
        dataset = load_dataset(args.dataset, args.pdf_dir)
        evidence = json.loads(args.evidence.read_text())
        settings = load_settings()
        if os.getenv("OPENAI_BASE_URL"):
            raise ValueError("実行にはアプリと同じOpenAI接続先を使ってください")
        os.close(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        reserved = True
        with evaluation_database(settings.database_url) as connection, OpenAI() as client:
            result = run(dataset, evidence, connection, client, settings)
        save_report(args.output, result)
        return 0
    except Exception:
        print("実験を中断しました。資料・根拠の版、接続設定、出力先を確認してください。", file=sys.stderr)
        return 1
    finally:
        if reserved and args.output.stat().st_size == 0:
            args.output.unlink()


if __name__ == "__main__":
    sys.exit(main())
