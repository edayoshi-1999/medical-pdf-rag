"""Herdr用scriptがpane操作前に安全条件を検証する振る舞いを保証する。"""

import os
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "herdr-dev"


def test_help_displays_invocation_without_touching_herdr() -> None:
    """利用方法を表示でき、Herdr paneを操作せず終了することを保証する。"""
    result = subprocess.run(
        [str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert './scripts/herdr-dev "実装タスク"' in result.stdout
    assert "指揮役Codex用pane" in result.stdout


def test_refuses_to_run_without_herdr_environment() -> None:
    """HERDR_ENVがないとpane作成前に終了することを保証する。"""
    environment = os.environ.copy()
    environment.pop("HERDR_ENV", None)

    result = subprocess.run(
        [str(SCRIPT), "テスト用タスク"],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    assert result.returncode != 0
    assert "HERDR_ENV=1" in result.stderr
