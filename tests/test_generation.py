"""Prompt・GenerationのUnit Test。

OpenAI APIは外部サービスなので、通常のpytestでは呼び出さない。responses.create
だけを再現するfakeを境界へ置き、APIへ渡す引数、レスポンス変換、失敗時の例外、
空のRetrieval結果に対するAPI未呼び出しを決定的に検証する。
"""

from types import SimpleNamespace

import pytest

from medical_rag.application.generation import NO_CONTEXT_ANSWER, generate_answer
from medical_rag.external.openai_generation import GenerationError, generate_text
from medical_rag.models import GenerationPrompt, RetrievedChunk


class FakeResponses:
    """OpenAIのresponses.createだけを再現する、決定的なテストダブル。"""

    def __init__(self, response: object | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """呼び出し引数を記録し、準備したレスポンスまたは例外を返す。"""

        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAI:
    """Generationが必要とするresponses属性だけを持つfake client。"""

    def __init__(self, responses: FakeResponses):
        self.responses = responses


def _prompt() -> GenerationPrompt:
    """Generation APIへ渡すPromptのfixtureを作る。"""

    return GenerationPrompt(
        instructions="Contextを根拠に日本語で回答してください。",
        input="Context:\n[S1] 組織学的特徴\n\nQuestion:\n特徴は？",
    )


def _response(
    answer: str, *, status: str = "completed", model: str = "gpt-5-nano"
) -> object:
    """Responses APIの必要部分だけを持つテスト用レスポンスを作る。"""

    return SimpleNamespace(
        output_text=answer,
        status=status,
        model=model,
        id="resp_test_only",
    )


def _chunk() -> RetrievedChunk:
    """Application層テストで使うRetrievedChunkを作る。"""

    return RetrievedChunk(
        document_id=1,
        filename="pathology.pdf",
        page_number=42,
        chunk_index=0,
        content="角化真珠が認められる。",
        token_count=8,
        distance=0.1,
    )


def test_generate_text_calls_responses_api_and_returns_output_text() -> None:
    """PromptをResponses APIへ送り、output_textを回答として返すことを確認する。"""

    # 準備: 回答を持つfake responseと、呼び出し記録用のfake clientを作る。
    fake_responses = FakeResponses(response=_response("  Contextに基づく回答です。  "))

    # 実行: Generation API境界を呼び出す。
    result = generate_text(
        _prompt(),
        client=FakeOpenAI(fake_responses),
        model="gpt-5-nano",
    )

    # 検証: 回答がtrimされ、モデル・response idが保持される。保存無効化も確認する。
    assert result.answer == "Contextに基づく回答です。"
    assert result.model == "gpt-5-nano"
    assert result.response_id == "resp_test_only"
    assert fake_responses.calls == [
        {
            "model": "gpt-5-nano",
            "instructions": "Contextを根拠に日本語で回答してください。",
            "input": "Context:\n[S1] 組織学的特徴\n\nQuestion:\n特徴は？",
            "store": False,
        }
    ]


def test_generate_text_converts_api_failure_to_generation_error() -> None:
    """Responses APIの例外をGenerationErrorへ変換し、SDK詳細を直接返さないことを確認する。"""

    # 準備: 外部APIがタイムアウトした状態をfakeで再現する。
    fake_responses = FakeResponses(error=TimeoutError("test-only timeout"))

    # 実行・検証: アプリ固有例外になることを確認する。
    with pytest.raises(GenerationError, match="Generation API request failed"):
        generate_text(_prompt(), client=FakeOpenAI(fake_responses), model="gpt-5-nano")


def test_generate_text_rejects_incomplete_response() -> None:
    """未完了のResponses APIレスポンスを成功回答として扱わないことを確認する。"""

    # 準備: output_textがあってもstatusがincompleteのレスポンスを作る。
    fake_responses = FakeResponses(response=_response("途中の回答", status="incomplete"))

    # 実行・検証: 未完了レスポンスはGenerationErrorになる。
    with pytest.raises(GenerationError, match="not completed"):
        generate_text(_prompt(), client=FakeOpenAI(fake_responses), model="gpt-5-nano")


def test_generate_text_rejects_empty_output_text() -> None:
    """空のoutput_textを成功扱いせず、GenerationErrorにすることを確認する。"""

    # 準備: API成功扱いだが本文が空のレスポンスを作る。
    fake_responses = FakeResponses(response=_response("   "))

    # 実行・検証: 空回答は表示可能なGenerationResultにならない。
    with pytest.raises(GenerationError, match="empty output"):
        generate_text(_prompt(), client=FakeOpenAI(fake_responses), model="gpt-5-nano")


def test_generate_text_rejects_empty_model_before_api_call() -> None:
    """モデル名が空の場合に、無効なAPIリクエストを送らないことを確認する。"""

    # 準備: 呼び出し回数を確認できるfakeを作る。
    fake_responses = FakeResponses(response=_response("回答"))

    # 実行・検証: API呼び出し前にValueErrorとなる。
    with pytest.raises(ValueError, match="model must not be empty"):
        generate_text(_prompt(), client=FakeOpenAI(fake_responses), model=" ")
    assert fake_responses.calls == []


def test_generate_text_rejects_empty_prompt_fields_before_api_call() -> None:
    """Promptの指示または入力が空なら、無効なAPIリクエストを送らないことを確認する。"""

    # 準備: 呼び出し回数を確認できるfakeを作る。
    fake_responses = FakeResponses(response=_response("回答"))

    # 実行・検証: instructionsが空の場合はAPI呼び出し前に拒否する。
    with pytest.raises(ValueError, match="prompt instructions must not be empty"):
        generate_text(
            GenerationPrompt(instructions=" ", input="質問"),
            client=FakeOpenAI(fake_responses),
            model="gpt-5-nano",
        )
    assert fake_responses.calls == []

    # 実行・検証: inputが空の場合も同じくAPIを呼ばない。
    with pytest.raises(ValueError, match="prompt input must not be empty"):
        generate_text(
            GenerationPrompt(instructions="指示", input="\n"),
            client=FakeOpenAI(fake_responses),
            model="gpt-5-nano",
        )
    assert fake_responses.calls == []


def test_generate_answer_returns_fixed_message_without_calling_api_when_no_chunks() -> None:
    """検索結果0件ならLLMを呼ばず、固定メッセージと空Sourceを返すことを確認する。"""

    # 準備: 呼ばれたら失敗するfakeを作り、API呼び出しがないことを検証可能にする。
    fake_responses = FakeResponses(error=AssertionError("API must not be called"))

    # 実行: RetrievedChunkが0件のApplication処理を呼び出す。
    result = generate_answer(
        "資料に記載はありますか？",
        [],
        client=FakeOpenAI(fake_responses),
        model="gpt-5-nano",
    )

    # 検証: 固定文で終了し、Sourceも空である。
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []
    assert result.model is None
    assert result.response_id is None
    assert fake_responses.calls == []


def test_generate_answer_keeps_sources_separate_from_generated_answer() -> None:
    """回答とSourceが分離され、Sourceの正本がRetrievedChunkのまま保たれることを確認する。"""

    # 準備: APIは回答文だけを返すfakeにし、Sourceを含むChunkを用意する。
    fake_responses = FakeResponses(response=_response("[S1]に基づく回答です。"))
    source = _chunk()

    # 実行: RetrievedChunkを使ったApplication層のGenerationを呼び出す。
    result = generate_answer(
        "組織学的特徴は？",
        [source],
        client=FakeOpenAI(fake_responses),
        model="gpt-5-nano",
    )

    # 検証: 回答文字列と、元のfilename/pageを持つSource一覧が別々に返る。
    assert result.answer == "[S1]に基づく回答です。"
    assert result.sources == [source]
    assert result.sources[0].filename == "pathology.pdf"
    assert result.sources[0].page_number == 42


def test_generate_answer_rejects_empty_question_before_using_retrieval_results() -> None:
    """空質問ではPromptやGenerationへ進まず、入力エラーになることを確認する。"""

    # 準備: APIを呼ばれたら失敗するfakeと、通常なら有効なSourceを用意する。
    fake_responses = FakeResponses(error=AssertionError("API must not be called"))

    # 実行・検証: Sourceがあっても、空質問はAPI呼び出し前に拒否される。
    with pytest.raises(ValueError, match="question must not be empty"):
        generate_answer(
            "  ",
            [_chunk()],
            client=FakeOpenAI(fake_responses),
            model="gpt-5-nano",
        )
    assert fake_responses.calls == []
