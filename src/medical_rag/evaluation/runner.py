"""アプリと同じ索引・質問検索を実行し、DB内のIDを固定した原本の出典に変換する。"""

from collections import Counter
from datetime import datetime, timezone
import math
import subprocess
from time import perf_counter

from ..application.indexing import index_pdf
from ..application.retrieval import retrieve_with_figures
from ..processing.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from .dataset import Dataset, source_key
from .scoring import LIMITS, score, summarize


def _inventory(connection, dataset: Dataset):
    """同名の資料を区別し、正解が索引に存在するかを調べる。"""
    by_hash = {value: key for key, value in dataset.hashes.items()}
    with connection.transaction():
        docs = connection.execute("SELECT id, file_hash FROM documents").fetchall()
        if {digest for _, digest in docs} != set(by_hash):
            raise ValueError("資料一覧と登録結果が一致しません")
        documents = {pk: by_hash[digest] for pk, digest in docs}
        chunks = connection.execute("SELECT document_id, page_number FROM chunks").fetchall()
        figures = connection.execute("SELECT id, document_id, page_number, label FROM figures").fetchall()
    pages = {(documents[pk], page, None) for pk, page in chunks}
    images = {pk: (documents[doc], page, label) for pk, doc, page, label in figures}
    return documents, images, pages | set(images.values()), len(chunks)


def _candidates(result, target, documents, images):
    """本文や画像を省き、同一ページの重複も含めて返却順を保存する。"""
    candidates = []
    if target == "text":
        for chunk in result.chunks:
            candidates.append({
                "doc": documents[chunk.document_id], "page": chunk.page_number,
                "chunk": chunk.chunk_index, "distance": chunk.distance,
            })
    else:
        for figure in result.figures:
            doc, page, label = images[figure.figure_id]
            candidates.append({
                "doc": doc, "page": page, "label": label, "distance": figure.distance,
            })
    if not all(math.isfinite(item["distance"]) for item in candidates):
        raise ValueError("距離が不正です")
    if len(candidates) > LIMITS[target][1]:
        raise ValueError("検索上限と評価条件が一致しません")
    return candidates


def _query(q, connection, client, settings, documents, images, indexed):
    """一問の失敗を保持する。図側だけの障害では本文の採点が可能。"""
    row = {"id": q["id"], "target": q["target"], "expected": q["expected"], "scored": False}
    start = perf_counter()
    try:
        result = retrieve_with_figures(
            q["question"], connection=connection, client=client,
            model=settings.openai_embedding_model, expected_dimensions=settings.embedding_dimensions,
            top_k=LIMITS["text"][1],
        )
    except Exception:
        row["error"] = "search_failed"
        return row
    finally:
        row["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)

    if result.figure_search_failed:
        row["error"] = "figure_search_failed"
        if q["target"] == "figure":
            return row
    candidates = _candidates(result, q["target"], documents, images)
    row.update(score(q, candidates, indexed), candidates=candidates, scored=True)
    if q["target"] == "text":
        expected = set(map(source_key, q["expected"]))
        row["evidence_review"] = [
            {"doc": doc, "page": page, "status": "未確認", "chunks": [
                item["chunk"] for item in candidates if source_key(item) == (doc, page, None)
            ], "note": ""}
            for doc, page, _ in sorted(expected.intersection(map(source_key, candidates)))
        ]
    return row


def run(dataset: Dataset, connection, client, settings, save) -> dict:
    """登録後に資料を再照合し、一問ごとに進捗を保存する。中途終了分は比較から外す。"""
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    report = {
        "started": datetime.now(timezone.utc).isoformat(), "git_sha": revision,
        "dataset": dataset.version, "digest": dataset.digest, "hashes": dataset.hashes,
        "model": settings.openai_embedding_model, "dimensions": settings.embedding_dimensions,
        "chunk_size": DEFAULT_CHUNK_SIZE, "overlap": DEFAULT_CHUNK_OVERLAP,
        "text_k": LIMITS["text"][1], "figure_k": LIMITS["figure"][1], "planned": len(dataset.questions),
        "comparable": False, "questions": [],
    }
    start = perf_counter()
    excluded = Counter()
    for doc, pdf in dataset.files.items():
        result = index_pdf(
            f"{doc}.pdf", pdf, connection=connection, client=client,
            embedding_model=settings.openai_embedding_model,
            expected_dimensions=settings.embedding_dimensions, include_figures=True,
        )
        if result.reused:
            raise ValueError("既存資料を検出しました")
        excluded.update(result.figure_exclusion_reasons)
    report["index_ms"] = round((perf_counter() - start) * 1000, 3)
    documents, images, indexed, chunk_count = _inventory(connection, dataset)
    report.update(documents=len(documents), chunks=chunk_count, figures=len(images),
                  excluded=dict(excluded))
    rows = report["questions"]
    for question in dataset.questions:
        rows.append(_query(question, connection, client, settings, documents, images, indexed))
        report["summary"] = summarize(rows)
        report["comparable"] = (
            len(rows) == report["planned"] and report["summary"]["questions_with_errors"] == 0
        )
        save(report)
    return report
