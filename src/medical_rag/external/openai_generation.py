"""OpenAI Responses APIとのGeneration境界を担当するモジュール。

Promptの内容を作る責務はapplication/prompting.py、空のRetrieval結果を固定文へ変換する
アプリケーション上の判断はapplication/generation.pyに分ける。このモジュールは
「受け取ったPromptをOpenAI APIへ送り、回答テキストを検証して返す」ことだけを担当する。
"""

from openai import OpenAI

from ..models import GenerationPrompt, GenerationResult


class GenerationError(RuntimeError):
    """Responses API呼び出し、またはレスポンス検証に失敗したことを表す例外。"""


def generate_text(
    prompt: GenerationPrompt,
    *,
    client: OpenAI,
    model: str,
) -> GenerationResult:
    """PromptをResponses APIへ送り、検証済みの回答テキストを返す。

    Args:
        prompt: ``instructions``と``input``に分かれたGeneration用Prompt。
        client: OpenAIクライアント。Unit Testではfakeへ差し替える。
        model: 使用するChatモデル名。設定値から渡し、コードへ固定しない。

    Returns:
        回答本文、実際にレスポンスへ記録されたモデル名、response id。

    Raises:
        ValueError: モデル名やPromptの必須部分が空の場合。
        GenerationError: API呼び出し失敗、未完了レスポンス、空の回答の場合。

    Design note:
        ``store=False``を明示する。OpenAI側のレスポンス保存設定であり、アプリの
        PostgreSQLへ保存したRetrievedChunkやSource表示とは別の仕組みである。
    """

    if not model.strip():
        raise ValueError("model must not be empty")
    if not prompt.instructions.strip():
        raise ValueError("prompt instructions must not be empty")
    if not prompt.input.strip():
        raise ValueError("prompt input must not be empty")

    try:
        response = client.responses.create(
            model=model,
            instructions=prompt.instructions,
            input=prompt.input,
            # 医学資料を扱う学習用アプリのため、API側のレスポンス保存を明示的に
            # 無効化する。これはローカルDBのChunk保存とは別の設定である。
            store=False,
        )
    except Exception as error:
        # SDKの例外文字列に接続情報や入力内容が含まれる可能性を考え、画面へ
        # そのまま伝えず、呼び出し側が扱うアプリ固有例外へ変換する。
        raise GenerationError("Generation API request failed") from error

    status = getattr(response, "status", None)
    if status is not None and status != "completed":
        raise GenerationError("Generation API response was not completed")

    answer = getattr(response, "output_text", None)
    if not isinstance(answer, str) or not answer.strip():
        # Responses APIのoutput配列はmessage以外の項目も取り得るため、
        # output[0]を直接読むのではなくSDKのoutput_textを使う。空の場合は成功にしない。
        raise GenerationError("Generation API returned empty output")

    response_id = getattr(response, "id", None)
    if not isinstance(response_id, str):
        response_id = None

    return GenerationResult(
        answer=answer.strip(),
        model=str(getattr(response, "model", model)),
        response_id=response_id,
    )
