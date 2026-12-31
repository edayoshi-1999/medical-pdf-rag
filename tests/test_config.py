import pytest

from medical_rag.config import ConfigurationError, figure_search_enabled, load_settings


def test_load_settings_returns_typed_day3_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """環境変数がSettingsへ読み込まれ、次元がintへ変換されることを確認する。"""

    # 準備: 外部の実Credentialを使わず、テスト専用のダミー設定を環境変数へ入れる。
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-5-nano")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test-only@localhost/test")

    # 実行: Day 3設定を読み込む。
    settings = load_settings(dotenv_path="/path/that/does/not/exist/.env")

    # 検証: Embeddingモデル、次元、DB URLが期待する型・値になることを確認する。
    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.openai_chat_model == "gpt-5-nano"
    assert settings.embedding_dimensions == 1536
    assert settings.database_url == "postgresql://test-only@localhost/test"
    # APIキーをSettingsへ保持しないこともSecret漏洩防止の契約として確認する。
    assert not hasattr(settings, "openai_api_key")


def test_load_settings_rejects_missing_required_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """必須環境変数がない場合、曖昧な接続失敗ではなく設定エラーになることを確認する。"""

    # 準備: APIキーだけを意図的に未設定にする。
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test-only@localhost/test")

    # 実行・検証: 実APIを呼ぶ前にConfigurationErrorとなることを確認する。
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        load_settings(dotenv_path="/path/that/does/not/exist/.env")


def test_load_settings_rejects_non_positive_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DBのvector次元として使えない0以下の設定を拒否することを確認する。"""

    # 準備: その他の必須設定を満たし、次元だけを不正値にする。
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-5-nano")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "0")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test-only@localhost/test")

    # 実行・検証: 保存処理へ進む前に設定エラーとなることを確認する。
    with pytest.raises(ConfigurationError, match="greater than 0"):
        load_settings(dotenv_path="/path/that/does/not/exist/.env")


@pytest.mark.parametrize(("value", "enabled"), [(None, True), ("", True), ("1", True), ("0", False)])
def test_figure_search_defaults_to_enabled(monkeypatch, value, enabled):
    """設定なし・空欄でもFigure検索を使え、0を指定した環境は本文検索に限定できる。"""

    if value is None:
        monkeypatch.delenv("APP_FIGURE_SEARCH_ENABLED", raising=False)
    else:
        monkeypatch.setenv("APP_FIGURE_SEARCH_ENABLED", value)

    assert figure_search_enabled() is enabled
