def test_medical_rag_package_can_be_imported() -> None:
    # Arrange / Act
    import medical_rag

    # Assert
    assert medical_rag.__doc__
