"""実PDF・実OpenAI API・実PostgreSQLを使うApplication統合テスト。

このテストはブラウザを起動せず、Indexing、Retrieval、GenerationのApplication層を
直接つなぐ。通常のpytestでは実行せず、`RUN_REAL_API_INTEGRATION=1`を明示した場合
だけ実行する。実API料金が発生するため、Unit TestやDBだけのIntegration Testとは
分離している。
"""

import os
from hashlib import sha256
from pathlib import Path

import pytest
from openai import OpenAI
import psycopg

from medical_rag.application.generation import generate_answer
from medical_rag.application.indexing import index_pdf
from medical_rag.application.retrieval import retrieve
from medical_rag.config import load_settings
from medical_rag.storage.vector_store import connect_database


pytestmark = [
    pytest.mark.integration,
    pytest.mark.real_api,
]


SAMPLE_PDF = Path(__file__).parents[2] / "samples" / "medical_rag_test_3pages.pdf"


def test_real_pdf_flows_from_indexing_to_retrieval_and_generation() -> None:
    """実PDFがIndexingされ、検索結果を使って実LLM回答まで到達することを確認する。"""

    # 実API料金と実DBへの書き込みを伴うため、明示的な環境変数がない場合はskipする。
    if os.getenv("RUN_REAL_API_INTEGRATION") != "1":
        pytest.skip("RUN_REAL_API_INTEGRATION=1 is required")
    if not SAMPLE_PDF.exists():
        pytest.fail(f"sample PDF does not exist: {SAMPLE_PDF}")

    # Arrange: .envのモデル・次元・DB設定と、既存のテスト用医学PDFを読み込む。
    settings = load_settings()
    client = OpenAI()
    # 同じサンプルPDFを通常データとして登録している場合に削除しないよう、
    # PDF末尾へテスト専用コメントを追加して、通常のファイルとは異なるhashにする。
    # PDFの本文は変えないため、Loader・Chunking・Retrievalの確認内容は変わらない。
    pdf_bytes = SAMPLE_PDF.read_bytes() + b"\n% medical-rag-real-integration-test\n"
    file_hash = sha256(pdf_bytes).hexdigest()
    connection = connect_database(settings.database_url)

    try:
        _delete_test_document(connection, file_hash)

        # Act 1: 実PDFをPageText・Chunk・Embeddingへ変換し、実DBへ保存する。
        indexing_result = index_pdf(
            SAMPLE_PDF.name,
            pdf_bytes,
            connection=connection,
            client=client,
            embedding_model=settings.openai_embedding_model,
            expected_dimensions=settings.embedding_dimensions,
        )

        # Act 2: 質問を実Embeddingし、実pgvectorから関連Chunkを取得する。
        question = "扁平上皮癌の組織学的な特徴は何ですか？"
        retrieved_chunks = retrieve(
            question,
            connection=connection,
            client=client,
            model=settings.openai_embedding_model,
            top_k=5,
            expected_dimensions=settings.embedding_dimensions,
        )

        # Act 3: Retrieval結果だけをContextとして、実gpt-5-nanoで回答を生成する。
        answer_result = generate_answer(
            question,
            retrieved_chunks,
            client=client,
            model=settings.openai_chat_model,
        )

        # Assert: Application間のデータ連携と、Source表示に必要な値を検証する。
        assert indexing_result.reused is False
        assert indexing_result.filename == SAMPLE_PDF.name
        assert indexing_result.chunk_count > 0
        assert retrieved_chunks
        # MVPは全Document検索なので、既存DocumentのChunkが混ざることを許容する。
        # ここでは「検索結果がSource表示可能なmetadataを持つこと」を確認し、
        # 特定PDFが必ず1位になることはRetrieval評価の責務として分ける。
        assert all(chunk.filename for chunk in retrieved_chunks)
        assert all(chunk.page_number >= 1 for chunk in retrieved_chunks)
        assert all(chunk.content.strip() for chunk in retrieved_chunks)
        assert answer_result.answer.strip()
        assert answer_result.sources == retrieved_chunks
        # 設定値のaliasは、APIレスポンスでは日付付きsnapshot名になる場合がある。
        # そのため、設定文字列との完全一致ではなく実使用モデルが返ることを確認する。
        assert answer_result.model
        assert answer_result.response_id
    finally:
        # 実行途中で失敗してもテスト用Documentを残さず、次回実行を独立させる。
        _delete_test_document(connection, file_hash)
        connection.close()


def _delete_test_document(connection: psycopg.Connection, file_hash: str) -> None:
    """このテストが作成したfile_hashのDocumentとCascade対象Chunkを削除する。"""

    # file_hashはPDF内容から計算した値なので、テスト対象以外のDocumentには一致しない。
    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM documents WHERE file_hash = %s", (file_hash,))
