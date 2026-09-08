def test_medical_rag_package_can_be_imported() -> None:
    """プロジェクトの基本パッケージをpytestからimportできることを確認する。"""

    # 準備・実行: パッケージをimportする。
    import medical_rag

    # 検証: パッケージのモジュール説明が存在する。
    assert medical_rag.__doc__
