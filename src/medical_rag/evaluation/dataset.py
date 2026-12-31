"""原本と質問を外部送信前に検査し、検査済みのバイト列を登録へ渡す。"""

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from pypdf import PdfReader


@dataclass(frozen=True)
class Dataset:
    """入力の再読み込みによる差し替えを防ぎ、採点と登録で同じ版を使う。"""

    version: str
    digest: str
    hashes: dict[str, str]
    files: dict[str, bytes]
    questions: list[dict]


def _require(valid: object) -> None:
    """入力値そのものを例外に含めずに検証を中止する。"""
    if not valid:
        raise ValueError("評価データの形式、利用条件、またはPDFの版を確認してください")


def _filled(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def source_key(source: dict) -> tuple:
    """本文は文書とページ、図はさらに原本ラベルで一致を判定する。"""
    return source["doc"], source["page"], source.get("label")


def validate_questions(questions: list, pages: dict[str, int]) -> None:
    """外部呼び出しの前に全問のID、正解集合、対照条件と出典の範囲を確認する。"""
    _require(isinstance(questions, list) and questions)
    seen = set()
    for q in questions:
        _require(isinstance(q, dict) and _filled(q.get("question")))
        _require(_filled(q.get("id")) and q["id"] not in seen)
        seen.add(q["id"])
        _require(q.get("target") in ("text", "figure"))
        answers = q.get("expected")
        _require(isinstance(answers, list))
        if not answers:
            _require("match_policy" not in q and _filled(q.get("absence_reason")))
            _require(q.get("control_type") in ("related", "unrelated"))
            continue
        _require("control_type" not in q and "absence_reason" not in q)
        _require(q.get("match_policy") in ("any", "all"))
        _require(len(answers) > 1 or q["match_policy"] == "any")
        for answer in answers:
            _require(isinstance(answer, dict) and _filled(answer.get("reason")))
            _require(answer.get("doc") in pages and type(answer.get("page")) is int)
            _require(1 <= answer["page"] <= pages[answer["doc"]])
            if q["target"] == "figure":
                _require(_filled(answer.get("label")))
            else:
                _require("label" not in answer)
        _require(len(set(map(source_key, answers))) == len(answers))


def load_dataset(directory: Path, pdf_dir: Path) -> Dataset:
    """手元のPDFを資料一覧のハッシュと照合し、採点に使う版を固定する。"""
    manifest = (directory / "documents.json").read_bytes()
    raw = (directory / "questions.json").read_bytes()
    documents = json.loads(manifest)
    questions = json.loads(raw)
    _require(isinstance(documents, list) and documents)
    pages, files, hashes = {}, {}, {}
    for item in documents:
        doc = item["doc"]
        _require(re.fullmatch(r"[A-Za-z0-9_-]+", doc) and doc not in files)
        _require(item.get("embedding_allowed") is True)
        _require(item.get("license") == "https://creativecommons.org/licenses/by/4.0/")
        _require(all(_filled(item.get(k)) for k in ("authors", "title", "url", "doi", "checked")))
        date.fromisoformat(item["checked"])
        data = (pdf_dir / f"{doc}.pdf").read_bytes()
        digest = sha256(data).hexdigest()
        _require(digest == item["sha256"] and digest not in hashes.values())
        count = len(PdfReader(BytesIO(data)).pages)
        _require(type(item["pages"]) is int and count == item["pages"] > 0)
        pages[doc], files[doc], hashes[doc] = count, data, digest
    validate_questions(questions, pages)
    return Dataset(directory.name, sha256(manifest + b"\0" + raw).hexdigest(), hashes, files, questions)
