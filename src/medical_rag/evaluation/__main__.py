"""明示した評価版と空の専用DBで実API測定を行うCLI。"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from openai import OpenAI

from ..config import figure_search_enabled, load_settings
from .database import evaluation_database
from .dataset import load_dataset
from .runner import run


def save_report(output: Path, report: dict) -> None:
    """ローカルの実行結果は所有者だけが読めるファイルに書き切ってから置換する。"""
    temp = None
    try:
        with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main() -> int:
    """入力と接続先の検証を送信より先に行い、障害時は終了コードで知らせる。"""
    parser = argparse.ArgumentParser(description="専用DBで本文と図の検索品質を測定する")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-api", action="store_true", help="登録文と質問の実Embeddingを許可する")
    args = parser.parse_args()
    if not args.real_api:
        parser.error("実測には --real-api が必要です")
    stage = "資料と質問の検証"
    reserved = False
    try:
        dataset = load_dataset(args.dataset, args.pdf_dir)
        stage = "アプリ設定の確認"
        settings = load_settings()
        if not figure_search_enabled() or os.getenv("OPENAI_BASE_URL"):
            raise ValueError("初回測定の設定を確認してください")
        stage = "出力先の確保"
        os.close(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        reserved = True
        stage = "専用DBの識別と空状態の確認"
        with evaluation_database(settings.database_url) as connection:
            stage = "資料登録と検索"
            with OpenAI() as client:
                report = run(dataset, connection, client, settings,
                             lambda data: save_report(args.output, data))
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return 0 if report["comparable"] else 1
    except Exception:
        print(f"{stage}で中断しました。設定と入力を確認してください。", file=sys.stderr)
        return 1
    finally:
        if reserved and args.output.exists() and args.output.stat().st_size == 0:
            args.output.unlink()


if __name__ == "__main__":
    sys.exit(main())
