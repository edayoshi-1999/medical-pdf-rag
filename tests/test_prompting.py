"""Prompt構築のUnit Test。

Prompt構築は外部APIを使わない純粋な処理なので、入力と出力の関係を中心に確認する。
Source identifier、出典metadata、質問、回答方針が欠落するとGenerationの根拠を
追跡できなくなるため、それらを観測可能な文字列として検証する。
"""

import pytest

from medical_rag.models import RetrievedChunk
from medical_rag.application.prompting import (
    EMPTY_CONTEXT,
    build_context,
    build_generation_prompt,
)


def _chunk(
    *, filename: str, page_number: int, content: str, chunk_index: int = 0
) -> RetrievedChunk:
    """Promptテストで使う最小限のRetrievedChunkを作る。"""

    return RetrievedChunk(
        document_id=1,
        filename=filename,
        page_number=page_number,
        chunk_index=chunk_index,
        content=content,
        token_count=10,
        distance=0.2,
    )


def test_build_context_adds_source_identifiers_and_preserves_chunk_order() -> None:
    """各Source番号が正しい出典・本文と対応し、入力順も保たれることを確認する。"""

    # 準備: 距離順を想定した2件のRetrievedChunkを用意する。
    chunks = [
        _chunk(
            filename="pathology.pdf",
            page_number=42,
            content="角化真珠の説明",
            chunk_index=0,
        ),
        _chunk(
            filename="respiratory.pdf",
            page_number=3,
            content="気流制限の説明",
            chunk_index=1,
        ),
    ]

    # 実行: RetrievedChunkをContext文字列へ変換する。
    context = build_context(chunks)

    # 検証: ブロック全体を固定値と比較し、Source番号とmetadata・本文の対応まで確認する。
    # 単に各文字列がContext内に存在するだけでは、S1とS2の出典が入れ替わっても
    # テストを通過する可能性があるため、ここでは出力形式を観測可能な契約として検証する。
    assert context.split("\n\n") == [
        "\n".join(
            [
                "[S1]",
                "file: pathology.pdf",
                "page: 42",
                "chunk: 0",
                "content:",
                "角化真珠の説明",
            ]
        ),
        "\n".join(
            [
                "[S2]",
                "file: respiratory.pdf",
                "page: 3",
                "chunk: 1",
                "content:",
                "気流制限の説明",
            ]
        ),
    ]


def test_build_context_returns_empty_string_when_no_chunks_exist() -> None:
    """RetrievedChunkがない場合に、架空の資料をContextへ追加しないことを確認する。"""

    # 実行: 空の検索結果からContextを作る。
    context = build_context([])

    # 検証: Sourceや本文を捏造せず、空文字を返す。
    assert context == ""


def test_build_generation_prompt_separates_instructions_and_input() -> None:
    """回答方針とContext・質問がGenerationPromptの別フィールドになることを確認する。"""

    # 準備: Contextを作るためのRetrievedChunkを1件用意する。
    chunks = [_chunk(filename="pathology.pdf", page_number=42, content="組織学的特徴")]

    # 実行: 質問と検索結果からPromptを構築する。
    prompt = build_generation_prompt("組織学的特徴は？", chunks)

    # 検証: instructionsに回答方針、inputに具体的なContextと質問が入る。
    assert "Contextを根拠に回答" in prompt.instructions
    assert "Contextに書かれていない情報" in prompt.instructions
    assert "[S1]" in prompt.input
    assert "file: pathology.pdf" in prompt.input
    assert "Question:\n組織学的特徴は？" in prompt.input
    assert "Contextを根拠に回答" not in prompt.input


def test_build_generation_prompt_marks_empty_context_explicitly() -> None:
    """空ContextをPromptへ渡す場合も、空状態が明示されることを確認する。"""

    # 実行: RetrievedChunkがない状態でPromptを構築する。
    prompt = build_generation_prompt("資料に記載はありますか？", [])

    # 検証: 空Contextを通常の資料と誤認しない目印が入力に入る。
    assert EMPTY_CONTEXT in prompt.input
    assert "[S1]" not in prompt.input


def test_build_generation_prompt_rejects_empty_question() -> None:
    """空質問をPromptへ入れず、API呼び出し前に入力エラーにすることを確認する。"""

    # 実行・検証: 空白だけの質問はValueErrorになる。
    with pytest.raises(ValueError, match="question must not be empty"):
        build_generation_prompt("   ", [])
