# 医学PDF RAGアプリ

医学PDFを対象にした、学習用・技術検証用のRAG（Retrieval-Augmented Generation）アプリです。

## Project Overview

PDFからテキストを抽出し、文章を検索しやすいChunkへ分割します。各ChunkをEmbeddingしてPostgreSQL + pgvectorへ保存し、質問に関連するChunkをRetrievalします。そのContextをLLMへ渡して回答をGenerationし、PDF名やページ番号を検索結果由来のSourceとして保持します。

```text
PDF → PageText → Chunk → Embedding → pgvector
                                      ↑
質問 → Query Embedding → Retrieval → Context → Generation → 回答 + Source
```

現在はText RAGのCoreとStreamlit UI（PDF Indexing、全Document検索、回答・Source表示）が実装済みです。面接用の短期公開向けに、共通パスワードによる簡易アクセスゲートも追加しています。Railway + Supabaseへの設定と画面操作は開発者が確認済みです。Figure検索は既定で有効です。会話履歴の保存はローカルで個別に設定できます。

Figure対応では、画像そのものをAIに解釈させず、PDF上のcaptionや周辺本文を既存のテキスト検索で検索し、その説明に結び付く元画像を表示します。Vision LLM、画像Embedding、Figure検索方式の比較実験はMVPでは行いません。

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

APIキーと共通パスワードなどのSecretは`.env`で管理します。`.env`はGit管理せず、`.env.example`には実際の値を書きません。`APP_ACCESS_PASSWORD`が未設定の場合、アプリはRAG画面へ進めないようになっています。

commit前にはpre-commitでSecret、秘密鍵、YAML/TOMLの構文、merge conflictを検査します。

```bash
uvx --from pre-commit pre-commit install
uvx --from pre-commit pre-commit run --all-files
```

## Usage

StreamlitアプリとPostgreSQL + pgvectorはDocker Composeで起動できます。`.env.example`を`.env`へコピーし、OpenAI API設定と面接デモ用の強いランダムな`APP_ACCESS_PASSWORD`を設定してください。正解パスワードは画面やログに出さず、面接相手へ個別に共有し、デモ後は公開を停止します。

```bash
docker compose up --build
```

ブラウザで `http://localhost:8501` を開きます。Compose内のアプリはDBサービス名`db`へ接続します。uv/venvからアプリだけを起動する場合は、DBをComposeで起動したうえで`uv run streamlit run app.py`を実行してください。

ローカルComposeでは`app.py`と`src/`をコンテナへ読み取り専用で共有し、起動コマンドでStreamlitの`--server.runOnSave=true`を有効にしています。通常のPythonコード変更はファイルを保存するとStreamlitが自動再実行するため、毎回のイメージ再ビルドは不要です。Compose設定を変更した後は、アプリコンテナを一度だけ再作成してください。

```bash
docker compose up -d --force-recreate app
```

`pyproject.toml`、`uv.lock`、DockerfileやOS依存ライブラリを変更した場合は、引き続きイメージの再ビルドが必要です。

```bash
docker compose up -d --build app
```

このbind mountはローカル開発用Composeだけの設定です。RailwayはDockerfileからイメージを作るため、ホスト側ソースのmountを使いません。

画面では、サイドバーからPDFを選択してIndexingし、「登録済みPDF一覧を更新」でDBに登録されたPDFを確認できます。質問時は登録済みの全Documentを検索し、回答とRetrievedChunk由来のSourceを別々に表示します。

### ローカルで会話履歴を有効にする

新規のCompose DBでは初期化時に会話用のSQLが実行されます。既存のCompose DBには、起動したDBに対して次のSQLを適用してください。

```bash
docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/002_conversation_history.sql
```

ローカルの `.env` に `APP_CHAT_HISTORY_ENABLED=1` を設定し、Composeでは `docker compose up -d --force-recreate app`、uv/venvではStreamlitの再起動で反映します。サイドバーの「保存済みの会話」から開き直せます。「新しい会話」を選んで質問すると別の履歴に保存されます。

既定値は `0` です。有効にした環境では、共通パスワードを通過した利用者全員が同じDBの履歴を閲覧できます。[会話永続化の学習記録](docs/learning/conversation-persistence.html)

Streamlit UIの設計・実装・自己レビューは [Day 6実装後レビュー](docs/learning/streamlit-ui-after.html)、パスワードゲートの設計・実装・自己レビューは[アクセスゲートの学習記録](docs/learning/google-login-auth.html)を確認してください。RAG Coreの実装状況は [TASKS.md](TASKS.md) も参照してください。

### ローカルでFigure検索を有効にする

新規のCompose DBではFigure用SQLも初期化時に実行されます。既存のDBには先に `sql/001_init.sql` と `sql/002_conversation_history.sql` が適用されていることを確認し、次を実行します。

```bash
docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/003_figures.sql
```

Figureの登録と検索は既定で有効です。Composeでは `docker compose up -d --build app`、uv/venvでは `uv sync --locked` の後にStreamlitを再起動します。以前の `.env` に `APP_FIGURE_SEARCH_ENABLED=0` が残っている場合は、その行を削除するか `1` に変更してください。`0` を指定すると本文検索だけを利用できます。

登録済みPDFは同じファイルを再アップロードすると、既存Chunkを利用してFigureを追加します。質問時は回答の下に最大3件の関連Figure候補を表示します。画像付きの履歴を復元する場合は `APP_CHAT_HISTORY_ENABLED=1` も設定します。

回答の根拠は本文Chunkです。図は質問とキャプション・周辺本文の距離順に選ぶため、質問と無関係な図も候補に入ります。履歴で画像を取得できない場合も、保存済みの図番号とキャプションを確認できます。会話の本文や保存先を読み込めない場合は、復旧まで質問の送信を停止します。

指定論文3本・登録図8点に対し、ChromeからStreamlitのAskで日本語5問を評価しました。実アプリの `text-embedding-3-small` では期待図が1位に入ったのは2問、3位以内は5問、MRRは0.667でした。対象外の図についての質問と無関係な質問にも、各3件の候補が表示されました。先に測定したローカルの `multilingual-e5-small` の結果は学習記録に併記しています。

対応するPDFの範囲と検証結果は[Figure検索の学習記録](docs/learning/figure-retrieval.html)を参照してください。

Docker Compose上のPythonコードを保存時に反映する仕組みは[Docker開発ループの学習記録](docs/learning/docker-development-loop.html)にまとめています。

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

## 検索品質評価

[評価CLIの再実行手順](evaluation/README.md)と[5本30問の初回測定・失敗分析](docs/learning/retrieval-evaluation.html#baseline)を参照してください。

## Medical Safety Notice

このアプリは学習用・技術検証用です。診断、治療判断、医療機器、実臨床での意思決定を目的としません。生成された回答を医学的なGround Truthとして無条件に信頼しないでください。

## Scope and Limitations

MVPではテキストを抽出できるPDFを対象とします。スキャン画像PDF、OCR、handwritten documents、画像の見た目に基づく検索、Vision LLMによる画像理解、病理画像やCT/MRI/X線画像の医学的解釈、図表の高度な構造解析は対象外です。埋め込みFigureはcaption・周辺本文を使って検索し、元画像を結果表示します。

LangChainやLlamaIndexは原則として使わず、PDF読み込み、Chunking、Embedding、Vector Search、Prompt構築、Retrieval、Generationを可能な限り自分たちで実装します。

詳細な方針は [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md)、開発ルールは [AGENTS.md](AGENTS.md) を参照してください。
