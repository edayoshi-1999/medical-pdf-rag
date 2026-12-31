"""評価専用DBで本文の分割設定とTop Kを比較する明示実行CLI。"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from openai import OpenAI

from ..config import load_settings
from ..external.embeddings import embed_texts
from ..processing.chunking import DEFAULT_ENCODING_NAME, chunk_pages_with_offsets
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


@dataclass(frozen=True)
class EvidenceCoverage:
    """一つの根拠の原文範囲と、各Chunkが覆う部分を保持する。"""

    start: int
    end: int
    parts: dict[tuple[str, int, int], tuple[int, int]]


def _byte_boundaries(text: str) -> list[int]:
    """空白正規化後の文字境界を、元のUTF-8の位置に戻す。"""
    leading = len(text) - len(text.lstrip())
    offset = len(text[:leading].encode())
    boundaries = [offset]
    for piece in re.finditer(r"\S|\s+", text.strip()):
        offset += len(piece.group().encode())
        boundaries.append(offset)
    return boundaries


def evidence_chunks(evidence: dict, pages: dict, manifest: dict) -> dict:
    """正規化した根拠座標を、同じ原文上のChunkのバイト範囲と照合する。"""
    spans = defaultdict(list)
    for doc, items in manifest.items():
        for item in items:
            key = (doc, item.chunk.page_number)
            if key in pages:
                spans[key].append((item.chunk.chunk_index, item.start_byte, item.end_byte))

    normalized = {key: " ".join(text.split()) for key, text in pages.items()}
    boundaries = {key: _byte_boundaries(text) for key, text in pages.items()}

    mapping = {}
    for question, facts in evidence.items():
        mapping[question] = {}
        for fact in facts:
            key = fact["doc"], fact["page"]
            body = normalized[key]
            begin, end = fact["start"], fact["end"]
            if sha256(body.encode()).hexdigest() != fact["page_sha256"] or not 0 <= begin < end <= len(body):
                raise ValueError("根拠のページ版または文字範囲が一致しません")
            start, stop = boundaries[key][begin], boundaries[key][end]
            parts = {
                (*key, index): (max(start, left), min(stop, right))
                for index, left, right in spans[key] if left < stop and start < right
            }
            mapping[question][fact["id"]] = EvidenceCoverage(start, stop, parts)
    return mapping


def evidence_ranks(candidates: list[dict], facts: dict) -> dict:
    """一つの根拠を完全に含む候補をすべて記録し、複数の根拠も独立に追う。"""
    return {
        name: [
            [rank, row["doc"], row["page"], row["chunk"]]
            for rank, row in enumerate(candidates, 1)
            if coverage.parts.get((row["doc"], row["page"], row["chunk"]))
            == (coverage.start, coverage.end)
        ]
        for name, coverage in facts.items()
    }


def _covers_range(coverage: EvidenceCoverage, keys: set[tuple]) -> bool:
    """取得Chunkの区間を結合し、根拠内に一箇所でも欠落があれば偽を返す。"""
    end = coverage.start
    for left, right in sorted(coverage.parts[key] for key in keys & coverage.parts.keys()):
        if left > end:
            return False
        end = max(end, right)
    return end == coverage.end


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
        keys = {(row["doc"], row["page"], row["chunk"]) for row in subset}
        metrics = score(question, subset, indexed, top_k=k)
        fields = ("hit", "rr", "recall") if question["expected"] else ("candidate_count", "first_distance")
        row["by_k"][str(k)] = {
            **{key: metrics[key] for key in fields},
            "tokens": sum(c["tokens"] for c in subset),
            "sql_ms": samples[k],
            "evidence_single_chunk_complete": (
                all(r and r[0][0] <= k for r in ranks.values()) if facts else None
            ),
            "evidence_union_complete": (
                all(_covers_range(coverage, keys) for coverage in facts.values()) if facts else None
            ),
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
            "evidence_questions": sum(row["evidence_single_chunk_complete"] is not None for row in all_rows),
            "evidence_single_chunk_complete": sum(
                row["evidence_single_chunk_complete"] is True for row in all_rows
            ),
            "evidence_union_complete": sum(row["evidence_union_complete"] is True for row in all_rows),
            "controls_with_candidates": sum(row["candidate_count"] > 0 for row in controls),
        }
    return result


def run(dataset, evidence, connection, client, settings, *, save=None):
    """全条件で質問ベクトルを共用し、条件ごとの登録をロールバックする。"""
    questions = [q for q in dataset.questions if q["target"] == "text"]
    if not set(evidence) <= {q["id"] for q in questions if q["expected"]}:
        raise ValueError("根拠の質問IDが評価データにありません")
    pages = _load_pages(dataset)
    evidence_pages = {(fact["doc"], fact["page"]) for facts in evidence.values() for fact in facts}
    evidence_text = {
        (doc, p.page_number): p.text
        for doc, items in pages.items() for p in items if (doc, p.page_number) in evidence_pages
    }
    indexes = []
    for size, overlap in SETTINGS:
        positioned = {
            doc: list(chunk_pages_with_offsets(items, size, overlap))
            for doc, items in pages.items()
        }
        chunks = {doc: [item.chunk for item in items] for doc, items in positioned.items()}
        indexes.append((size, overlap, chunks, evidence_chunks(evidence, evidence_text, positioned)))

    vectors, embedding_times = {}, {}
    for q in questions:
        start = perf_counter_ns()
        vectors[q["id"]] = embed_texts(
            [q["question"]], client=client, model=settings.openai_embedding_model,
            expected_dimensions=settings.embedding_dimensions,
        ).vectors[0]
        embedding_times[q["id"]] = round(_elapsed_ms(start), 3)

    report = dict(
        started_at=datetime.now(timezone.utc).isoformat(),
        git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dataset=dataset.version, dataset_digest=dataset.digest, hashes=dataset.hashes,
        model=settings.openai_embedding_model, dimensions=settings.embedding_dimensions,
        encoding=DEFAULT_ENCODING_NAME, top_k=TOP_K, sql_repeats=REPEATS,
        text_questions=len(questions), figure_questions_excluded=len(dataset.questions) - len(questions),
        embedding_ms=embedding_times, conditions=[], planned_conditions=len(indexes), comparable=False,
    )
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
        report["conditions"].append(dict(
            chunk_size=size, overlap=overlap, chunk_count=chunk_count,
            index_embedding_tokens=tokens, index_ms=index_ms, summary=_summary(rows), questions=rows,
        ))
        report["comparable"] = len(report["conditions"]) == report["planned_conditions"]
        if save is not None:
            save(report)
    return report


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
            run(dataset, evidence, connection, client, settings,
                save=lambda report: save_report(args.output, report))
        return 0
    except Exception:
        print("実験を中断しました。資料・根拠の版、接続設定、出力先を確認してください。", file=sys.stderr)
        return 1
    finally:
        if reserved and args.output.stat().st_size == 0:
            args.output.unlink()


if __name__ == "__main__":
    sys.exit(main())
