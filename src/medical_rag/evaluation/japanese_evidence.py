"""日本語50問の版、原本の座標、現行Loader上の対応をローカルで検証する。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import unicodedata

from medical_rag.processing.pdf_loader import check_copy_permission, load_pdf_with_report


ROOT = Path(__file__).resolve().parents[3] / "evaluation" / "v2-jp"


def normalize(text: str) -> str:
    """互換文字と組版空白を正規化し、数値の正負と大文字小文字を区別する。"""
    return "".join(unicodedata.normalize("NFKC", text).split())


def digest(text: str) -> str:
    """正規化済みページをUTF-8で固定し、抽出器の違いによる座標ずれを検出する。"""
    return sha256(text.encode("utf-8")).hexdigest()


def read_reference(path: Path, document: dict) -> list[str]:
    """ローカル原本の版と権限を確認し、全ページの参照座標を復元する。"""
    if sha256(path.read_bytes()).hexdigest() != document["sha256"]:
        raise ValueError(f"{path.name}: PDFの版が異なります")
    check_copy_permission(path)
    result = subprocess.run(
        ["pdftotext", "-raw", "-enc", "UTF-8", str(path.resolve()), "-"],
        check=True, capture_output=True,
    )
    pages = [normalize(t) for t in result.stdout.decode().removesuffix("\f").split("\f")]
    if [digest(t) for t in pages] != document["page_sha256"]:
        raise ValueError(f"{path.name}: 参照ページの抽出結果が異なります")
    return pages


def locate(source: dict, reference: str, actual: str) -> list[list[int]] | str:
    """同一ページ上の各範囲が一意に一致する場合だけLoader側の座標を返す。"""
    mapped = []
    for start, end in source["spans"]:
        if not 0 <= start < end <= len(reference):
            raise ValueError(f"{source['location']}: 原本の範囲外です")
        part = reference[start:end]
        offset = actual.find(part)
        if offset < 0:
            return "unmatched"
        if actual.find(part, offset + 1) >= 0:
            return "ambiguous"
        if mapped and offset < mapped[-1][1]:
            return "reordered"
        mapped.append([offset, offset + len(part)])
    return mapped


def inspect_difference(source: dict, reference: str, actual: str) -> list | str | dict:
    """原本の英単語内のハイフンだけを対象に、制御文字の影響を診断する。"""
    match = locate(source, reference, actual)
    if match != "unmatched" or "\x02" not in actual:
        return match
    # 補正候補は採点から外し、他の欠落が混在する場合も完全一致にしない。
    candidate = locate(source, reference, actual.replace("\x02", "-"))
    if isinstance(candidate, list):
        differences = [
            pos for start, end in candidate for pos in range(start, end)
            if actual[pos] == "\x02"
        ]
        if differences and all(
            0 < pos < len(actual) - 1
            and "a" <= actual[pos - 1] <= "z"
            and "a" <= actual[pos + 1] <= "z"
            for pos in differences
        ):
            return {"candidate": candidate, "control_02": differences}
    return match


def audit_question(question: dict, pages: dict) -> dict:
    """必須事実ごとに代替記述を照合する。対照の紛らわしい箇所は採点対象外。"""
    if not question["expected"]:
        # 語があるページは不在理由の再点検にのみ使う。
        terms = [normalize(t).casefold() for t in question["review_terms"]]
        hits = {}
        for (doc, page), (reference, _) in pages.items():
            if any(term in reference.casefold() for term in terms):
                hits.setdefault(doc, []).append(page)
        near_misses = []
        for source in question["near_misses"]:
            reference, actual = pages[source["doc"], source["page"]]
            near_misses.append({
                "reference": locate(source, reference, reference),
                "loader": inspect_difference(source, reference, actual),
            })
        return {"status": "control", "term_pages": hits, "near_misses": near_misses}
    facts = []
    for fact in question["expected"]:
        matches = []
        for source in fact["any_of"]:
            reference, actual = pages[source["doc"], source["page"]]
            matches.append(inspect_difference(source, reference, actual))
        facts.append(matches)
    complete = all(any(isinstance(m, list) for m in matches) for matches in facts)
    return {"status": "mapped" if complete else "review", "facts": facts}


def load_and_audit(pdf_dir: Path) -> tuple[dict, list[dict], dict, dict]:
    """固定した原本をLoaderで抽出し、同じページを照合とChunkingに渡す。"""
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    raw = (ROOT / "questions.json").read_bytes()
    if sha256(raw).hexdigest() != manifest["questions_sha256"]:
        raise ValueError("質問と根拠の版が異なります")
    questions = json.loads(raw)
    pages = {}
    documents = {}
    report = {"questions_sha256": manifest["questions_sha256"], "pages": {}}
    if manifest["local_only"] is not True:
        raise ValueError("ローカル検証専用の版が必要です")
    candidates = json.loads((ROOT / "candidates.json").read_bytes())["candidates"]
    selected = {c["id"]: c["pdf_sha256"] for c in candidates if c["design_role"] != "excluded"}
    if {k: v["sha256"] for k, v in manifest["documents"].items()} != selected:
        raise ValueError("候補台帳の採用資料と版が異なります")
    for doc, document in manifest["documents"].items():
        path = pdf_dir / f"{doc}.pdf"
        reference = read_reference(path, document)
        loaded, decisions = load_pdf_with_report(path)
        documents[doc] = loaded
        if len(loaded) != document["pages"]:
            raise ValueError(f"{doc}: ページ数が異なります")
        for n, (original, page, decision) in enumerate(
            zip(reference, loaded, decisions, strict=True), 1
        ):
            if page.page_number != n or decision.page_number != n:
                raise ValueError(f"{doc}: ページ番号が不連続です")
            if "loader_version" not in report:
                report.update(
                    loader_version=decision.loader_version,
                    pypdf=decision.pypdf_version,
                    pdfium=decision.pdfium_version,
                    pdfium_engine=decision.pdfium_engine_version,
                )
            actual = normalize(page.text)
            pages[doc, n] = original, actual
            report["pages"][f"{doc}/{n}"] = [decision.extractor, digest(actual)]
    report["questions"] = {q["id"]: audit_question(q, pages) for q in questions}
    return manifest, questions, documents, report


def verify(pdf_dir: Path) -> dict:
    """本文を出力せず、固定した原本と全問の照合記録を返す。"""
    return load_and_audit(pdf_dir)[3]


def main() -> None:
    """互換CLIから渡された原本を検証する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_dir", type=Path)
    result = verify(parser.parse_args().pdf_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
