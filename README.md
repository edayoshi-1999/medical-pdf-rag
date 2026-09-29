# 医学PDF RAGアプリ

医学PDFを対象にした、学習用・技術検証用のRAG（Retrieval-Augmented Generation）アプリです。

## Project Overview

PDFからテキストを抽出し、文章を検索しやすいChunkへ分割します。各ChunkをEmbeddingしてPostgreSQL + pgvectorへ保存し、質問に関連するChunkをRetrievalします。そのContextをLLMへ渡して回答をGenerationし、PDF名やページ番号を検索結果由来のSourceとして保持します。

```text
PDF → PageText → Chunk → Embedding → pgvector
                                      ↑
質問 → Query Embedding → Retrieval → Context → Generation → 回答 + Source
```

現在はDay 6までのRAG CoreとStreamlit UI（PDF Indexing、全Document検索、回答・Source表示）が実装済みです。会話DB永続化とDocument単位の検索絞り込みは後続課題です。RAGの各処理は、理解しながら小さく実装しています。

## Motivation

AI API、RAG、PythonによるAIプロトタイプ、Retrieval評価を実際に学習し、「なぜこの設計にしたか」を自分の言葉で説明できる状態を目指します。

## Tech Stack

MVPではPython、Streamlit、pypdf、tiktoken、OpenAI API、PostgreSQL、pgvector、psycopg、pytest、Docker Composeを使用します。依存関係は、各開発ステップで必要になった時点で追加します。

## Setup

Python環境はuvで管理します。Phase 0の環境構築は次のコマンドで行います。

```bash
uv sync --dev
uv run pytest
```

APIキーなどのSecretは`.env`で管理します。`.env`はGit管理せず、`.env.example`には値を書きません。

commit前にはpre-commitでSecret、秘密鍵、YAML/TOMLの構文、merge conflictを検査します。

```bash
uvx --from pre-commit pre-commit install
uvx --from pre-commit pre-commit run --all-files
```

## Usage

StreamlitアプリとPostgreSQL + pgvectorはDocker Composeで起動できます。`.env`を用意してください。

```bash
docker compose up --build
```

ブラウザで `http://localhost:8501` を開きます。Compose内のアプリはDBサービス名`db`へ接続します。uv/venvからアプリだけを起動する場合は、DBをComposeで起動したうえで`uv run streamlit run app.py`を実行してください。

画面では、サイドバーからPDFを選択してIndexingし、「登録済みPDF一覧を更新」でDBに登録されたPDFを確認できます。質問時は登録済みの全Documentを検索し、回答とRetrievedChunk由来のSourceを別々に表示します。

Streamlit UIの設計・実装・自己レビューは [Day 6実装後レビュー](docs/learning/streamlit-ui-after.html) を確認してください。RAG Coreの実装状況は [TASKS.md](TASKS.md) も参照してください。

手動でPDF Loaderを確認する場合は、サンプルPDFを使います。

```bash
uv run python - <<'PY'
from pathlib import Path

from medical_rag.processing.pdf_loader import load_pdf

pages = load_pdf(Path("samples/medical_rag_test_3pages.pdf"))
print(f"page_count={len(pages)}")
for page in pages:
    print(f"page_number={page.page_number}, text_length={len(page.text)}")
PY
```

このPDFはRAGの手動動作確認用の人工的な医学資料であり、実際の診断や治療判断には使用しません。

## Medical Safety Notice

このアプリは学習用・技術検証用です。診断、治療判断、医療機器、実臨床での意思決定を目的としません。生成された回答を医学的なGround Truthとして無条件に信頼しないでください。

## Scope and Limitations

MVPではテキストを抽出できるPDFのみを対象とし、スキャン画像PDF、OCR、handwritten documents、病理画像やCT/MRI/X線画像の理解、図表の高度な構造解析、multimodal RAGは対象外とします。

LangChainやLlamaIndexは原則として使わず、PDF読み込み、Chunking、Embedding、Vector Search、Prompt構築、Retrieval、Generationを可能な限り自分たちで実装します。

詳細な方針は [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md)、開発ルールは [AGENTS.md](AGENTS.md) を参照してください。
