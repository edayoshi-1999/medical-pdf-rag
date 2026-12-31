"""Embedding・Generation・DB処理で使う環境設定を読み込むモジュール。

このモジュールの責務は、環境変数や`.env`からEmbedding、Generation、DB接続に
必要な設定を読み込み、アプリケーションが利用しやすい型へ変換することである。
APIキーそのものはSettingsへ保存しない。OpenAI SDKが環境変数から読むため、
アプリケーション内でSecretを持ち回ったり、設定を表示したりする必要がない。
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_EMBEDDING_DIMENSIONS = 1536


class ConfigurationError(ValueError):
    """必須設定がない、または設定値の形式が不正なことを表す例外。"""


@dataclass(frozen=True)
class Settings:
    """Embedding・Generation・PostgreSQL処理で共有する非Secret設定。

    Attributes:
        openai_embedding_model: Chunkをベクトル化するEmbeddingモデル名。
        openai_chat_model: 回答を生成するChatモデル名。
        embedding_dimensions: APIへ要求し、レスポンスで検証する次元数。
        database_url: PostgreSQLへ接続するための接続URL。

    Note:
        OpenAI APIキーはこのdataclassへ含めない。Secretを不用意にreprやHTMLへ
        出力できないようにし、OpenAI SDKには環境変数から読み込ませる。
    """

    openai_embedding_model: str
    openai_chat_model: str
    embedding_dimensions: int
    database_url: str


def load_settings(dotenv_path: str | Path | None = None) -> Settings:
    """環境変数からEmbedding・Generation・DB設定を読み込み、検証済みSettingsを返す。

    Args:
        dotenv_path: 読み込む`.env`のパス。省略時はpython-dotenvの標準動作で
            プロジェクト周辺の`.env`を探す。テストでは一時ファイルを指定できる。

    Returns:
        Secret値を保持しない、Embeddingモデル・Chatモデル・次元・DB URLの設定。

    Raises:
        ConfigurationError: 必須環境変数がない、または次元が整数でない場合。
    """

    load_dotenv(dotenv_path=dotenv_path)

    # APIキーはOpenAI SDKが参照するが、Settingsには保存しない。それでも、
    # 実APIを呼ぶ処理へ進む前に未設定を分かりやすく検出する。
    _require_environment_value("OPENAI_API_KEY")
    embedding_model = _require_environment_value("OPENAI_EMBEDDING_MODEL")
    chat_model = _require_environment_value("OPENAI_CHAT_MODEL")
    database_url = _require_environment_value("DATABASE_URL")

    raw_dimensions = os.getenv(
        "EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS)
    ).strip()
    try:
        dimensions = int(raw_dimensions)
    except ValueError as error:
        raise ConfigurationError("EMBEDDING_DIMENSIONS must be an integer") from error
    if dimensions <= 0:
        raise ConfigurationError("EMBEDDING_DIMENSIONS must be greater than 0")

    return Settings(
        openai_embedding_model=embedding_model,
        openai_chat_model=chat_model,
        embedding_dimensions=dimensions,
        database_url=database_url,
    )


def _require_environment_value(name: str) -> str:
    """指定した環境変数を取り出し、空値を明示的な設定エラーに変換する。"""

    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigurationError(f"{name} is not set")
    return value


def load_database_url() -> str:
    """履歴の読み書きに必要なDB設定を、OpenAI設定と独立して取得する。"""

    load_dotenv()
    return _require_environment_value("DATABASE_URL")


def figure_search_enabled() -> bool:
    """Figure検索はComposeと同様に未設定・空欄でも有効とし、0で無効化する。"""

    return os.getenv("APP_FIGURE_SEARCH_ENABLED", "") in ("", "1")
