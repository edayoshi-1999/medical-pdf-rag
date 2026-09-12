"""RetrievedChunkから回答を生成するapplication layer。

このモジュールはRetrievalそのものを実行せず、既に取得されたRetrievedChunkを
Prompt構築とGenerationへ渡す。検索結果が0件の場合だけは、根拠なしでLLMを呼ばない
というアプリケーション上の判断を行い、固定メッセージを返す。
"""

from collections.abc import Sequence

from openai import OpenAI

from ..external.openai_generation import generate_text
from ..models import AnswerResult, RetrievedChunk
from .prompting import build_generation_prompt


NO_CONTEXT_ANSWER = "資料中に十分な情報がありません。"


def generate_answer(
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    client: OpenAI,
    model: str,
) -> AnswerResult:
    """Retrieval結果を使って回答を生成し、Sourceを別フィールドで返す。

    Args:
        question: ユーザーの質問。
        retrieved_chunks: Day 4のRetrieval結果。通常は距離順の一覧。
        client: OpenAIクライアント。空結果の場合は使用しない。
        model: 使用するChatモデル名。

    Returns:
        ``answer``と、Sourceの正本であるRetrievedChunk一覧を含むAnswerResult。
        Chunkが0件なら固定メッセージと空のSource一覧を返す。

    Raises:
        ValueError: 質問が空の場合。
        GenerationError: PromptまたはAPI呼び出しに失敗した場合。
    """

    if not question.strip():
        raise ValueError("question must not be empty")

    sources = list(retrieved_chunks)
    if not sources:
        # Retrieval結果がないときにLLMへ一般知識で補完させず、API料金も発生させない。
        return AnswerResult(
            answer=NO_CONTEXT_ANSWER,
            sources=[],
            model=None,
            response_id=None,
        )

    prompt = build_generation_prompt(question, sources)
    generation_result = generate_text(prompt, client=client, model=model)
    return AnswerResult(
        answer=generation_result.answer,
        sources=sources,
        model=generation_result.model,
        response_id=generation_result.response_id,
    )
