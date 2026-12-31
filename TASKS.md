# 医学PDF RAGアプリ 開発タスク

このファイルは、医学PDF RAGアプリの開発タスクと学習ステップを管理する。

- プロジェクトの方針: [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md)
- Codexへの開発ルール: [AGENTS.md](AGENTS.md)
- 学習しながら実装するskill: [understand-before-coding](skills/understand-before-coding/SKILL.md)

## 完成条件

機能が動作するだけでなく、各ステップについて以下を満たす。

- 何を実装したか説明できる
- データがどのように流れるか説明できる
- なぜその設計にしたか説明できる
- テスト結果を確認できる
- Retrieval failureとGeneration failureを切り分けられる
- 検索品質をHit Rate、MRR、Recallなどで評価できる

## 全体のデータフロー

```text
PDF
  ↓
ページ単位のテキスト抽出（PageText）
  ↓
token単位の分割（Chunk）
  ↓
Embedding
  ↓
PostgreSQL + pgvectorへ保存

質問
  ↓
Query Embedding
  ↓
cosine distanceによるVector Search
  ↓
Top-k Chunks（Retrieval）
  ↓
ContextとしてPromptへ渡す
  ↓
LLMによる回答生成（Generation）
  ↓
回答 + PDF名 + ページ番号 + Chunk抜粋
```

## 現在の進捗

| 範囲 | 状態 | 現在できること |
| --- | --- | --- |
| Phase 0 | ほぼ完了 | uv、依存関係、`.env`運用、pre-commit、Secret検出の基盤を確認済み。安全なfixtureを使った検出失敗の確認のみ未実施。 |
| Day 1 | 完了 | PDFからページ番号付きの`PageText`を作成し、抽出失敗・空ページをテストできる。 |
| Day 2 | 完了 | `PageText`をページ単位・token単位の`Chunk`へ分割し、chunk size・overlap・metadataを確認できる。 |
| Day 3 | 完了 | ChunkをEmbeddingし、`vector(1536)`としてPostgreSQL + pgvectorへ保存できる。同一`file_hash`の重複Embeddingも防止できる。 |
| Day 4 | 実装・検証完了（理解確認待ち） | 質問Embedding、exact cosine distance検索、Top-kのRetrievalを実装・検証済み。責務ごとのディレクトリ整理も完了。 |
| Day 5 | 実装・Unit Test・自己レビュー完了（理解確認待ち） | RetrievedChunkからContextとPromptを構築し、OpenAI Responses API境界とGenerationを実装。空結果時はAPIを呼ばず固定文を返す。 |

> Day 3完了時点では、ベクトルの作成・保存までが対象です。質問に対するVector Search、Retrieval結果の表示、LLMによるGenerationはまだDay 4以降の対象です。

## Phase 0: プロジェクト準備

- [x] ローカル安全ハーネスの設計を学習記録HTMLにまとめる
- [x] `.gitignore`で`.env`をGit対象外にする
- [x] `.env.example`を作成する
- [x] `pre-commit` hookを導入する
- [x] Gitleaks、private key、YAML/TOML、merge conflictのチェックを設定する
- [ ] pre-commitの検出失敗を安全なfixtureで確認する
- [x] `pyproject.toml`を作成する
- [x] Pythonの実行環境を決める（uvまたはvenv）
- [x] `.env.example`を作成する
- [x] `.gitignore`を作成する
- [x] `src/medical_rag/`と`tests/`の基本構成を作る
- [x] 医療用途ではなく学習・技術検証用であることをREADMEに明記する

## Phase 1: PDF処理

### Day 1: PDF → PageText

学習すること: PDF、ページ単位のテキスト抽出、metadataの保持

- [x] `PageText`データ構造を設計する
- [x] `pypdf`でPDFを読み込む
- [x] ページごとにテキストを抽出する
- [x] ページ番号を保持する
- [x] 空ページの扱いを決める
- [x] PDF抽出失敗時のエラー処理を決める
- [x] PDF Loaderのpytestを書く
- [x] 設計説明を学習記録HTMLに書く
- [x] 実装結果とテスト結果を同じHTMLに追記する
- [x] 実装内容の理解確認クイズに回答する

### Day 2: PageText → Chunk

学習すること: token、chunk size、overlap、Chunk metadata

- [x] tokenとは何かを確認する
- [x] `tiktoken`によるtokenize方法を確認する
- [x] `chunk_size`の単位と初期値を決める
- [x] `chunk_overlap`の目的と初期値を決める
- [x] ページをまたがないChunkingを実装する
- [x] `page_number`、`chunk_index`、`token_count`を保持する
- [x] Chunk sizeとoverlapの境界値をテストする
- [x] 実際のChunk出力を確認する
- [x] 設計・実装結果を同じHTMLに記録する
- [x] 理解確認クイズに回答する

## Phase 2: EmbeddingとVector Store

### Day 3: Embedding + PostgreSQL + pgvector

学習すること: Embedding、ベクトルの次元、cosine distance、pgvector

- [x] OpenAI Embeddings APIの公式仕様を確認する
- [x] Embeddingモデルを設定値にする
- [x] textからembeddingを取得する処理を実装する
- [x] Embeddingの次元とAPIレスポンスを確認する
- [x] Docker ComposeでPostgreSQL + pgvectorを起動する
- [x] Pythonアプリはローカルのuv/venvで実行し、DBだけをDockerで起動する構成を確認する
- [x] 開発初期にアプリ全体をDocker化しない理由を説明する
- [x] `documents`テーブルを作成する
- [x] `chunks`テーブルを作成する
- [x] file hashによる重複PDFの扱いを決める
- [x] 複数Chunkを1回の通常Embedding APIリクエストでEmbeddingし、DBへ保存する
- [x] PostgreSQL接続失敗とEmbedding失敗を扱う
- [x] DB保存処理をテストする
- [x] 設計・実装結果を同じHTMLに記録する
- [x] 理解確認クイズに回答する

### Day 4: Retrieval

学習すること: Query Embedding、Vector Search、Top-k、cosine distance

- [x] 質問をEmbeddingする
- [x] `embedding <=> query_embedding`の意味を確認する
- [x] exact vector searchを実装する
- [x] Top-k件数を設定可能にする
- [x] Chunkの本文、ページ、距離を検索結果に含める
- [x] RetrievalとGenerationを別モジュールに保つ
- [x] LLMを使わず検索結果を表示・確認する
- [x] RetrievalのTop-k件数とmetadataをテストする
- [x] PDF処理・外部API・DB・application層のディレクトリ構成を整理する
- [x] 整理後のimportと全テストを確認する
- [x] 検索結果の実データを確認する
- [x] 2つのテストPDFをDBへ登録し、複数PDF横断検索とfilename/page metadataを確認する
- [x] 設計・実装結果を同じHTMLに記録する
- [ ] 理解確認クイズに回答する

> Day 4の実装、Unit Test、実PostgreSQL + pgvectorによるIntegration Test、サンプルPDFの実検索結果確認、実装レビューは完了。残るのは理解確認クイズへの回答。

## Phase 3: GenerationとUI

### Day 5: Prompt + Generation

学習すること: Context、Prompt、RetrievalとGenerationの分離

- [x] Retrieved ChunksからContextを構築する
- [x] Source identifierをContextに付ける
- [x] Context外の情報を補完しないPromptを作る
- [x] Contextに情報がない場合の回答方針を決める
- [x] OpenAI Responses API等の現行公式仕様を確認する
- [x] LLM API呼び出しを実装する
- [x] API失敗時のエラー処理を実装する
- [x] Generation部分を外部APIなしでテストする
- [x] Retrieved Chunksがある場合とない場合を確認する
- [x] サンプルPDFで実際のQuery Embedding・Retrieval・gpt-5-nano Generationを確認する
- [x] 設計・実装結果を同じHTMLに記録する
- [ ] 理解確認クイズに回答する

### Day 6: Streamlit UI

学習すること: UIとRAG Coreの責務分離、Indexingと質問処理

- [x] PDF Uploadを実装する
- [x] PDF Indexing操作を実装する
- [x] 質問入力とAskボタンを実装する
- [x] 回答を表示する
- [x] filename、page number、Chunk抜粋をSourceとして表示する
- [x] 現在の会話を`st.session_state`で管理する
- [x] 会話と出典のDB永続化をDay 6Bで実装する
- [x] Indexing中・質問中・エラー時の表示を作る
- [ ] 例外のcauseは、整備したログ基盤へ記録し、画面には安全な概要だけを表示する
- [x] StreamlitコードにRAGの中核ロジックを混在させない
- [ ] UIの主要操作を手動確認する
- [x] 設計HTMLと実装後レビューHTMLへ結果を記録する
- [ ] 理解確認クイズに回答する

### Day 6B: 会話とSourceのDB永続化

学習すること: 永続化、親子テーブル、外部キー、会話ログとConversation memoryの違い

- [x] 会話DBのデータモデルと、共通パスワード環境での利用範囲を設計する
- [x] `conversations`、`messages`、`message_sources`の責務と関係を決める
- [x] DB migrationを追加し、既存schemaへの適用・更新方法を確認する
- [x] User質問とAssistant回答を保存する
- [x] Sourceのfilename・page・excerpt等を回答メッセージへ紐付けて保存する
- [x] 会話一覧・会話詳細の取得と、画面再表示を実装する
- [x] DB保存失敗時に会話表示・再試行がどうなるかを設計する
- [x] Unit TestとPostgreSQL Integration Testを作成する
- [x] アプリ再起動後の会話・Source復元を確認する（一時PostgreSQLと別プロセスのStreamlit AppTest）
- [x] 設計・実装結果を[学習記録HTML](docs/learning/conversation-persistence.html)へ記録する
- [ ] 理解確認クイズに回答する

会話ログは画面再表示のために保存する。MVPでは過去の会話を自動的にLLM Promptへ渡すConversation memoryを追加しない。

### Day 6A後: アプリケーションログの最小基盤

学習すること: Python logging、ログレベル、画面表示と開発者向けログの責務分離

- [ ] アプリケーションログの出力方針を決める（MVPでは標準出力・標準エラー）
- [ ] Streamlit起動時にロガーを一度だけ設定する
- [ ] `INFO` / `WARNING` / `ERROR`が実際に表示されることを確認する
- [ ] Secret、PDF本文、個人情報をログへ出さないルールを確認する
- [ ] ログ設定のUnit Testまたは手動確認方法を決める
- [ ] 設計・実装結果を学習記録HTMLへ記録する
- [ ] 理解確認クイズに回答する

### Day 7: 統合確認

- [ ] PDF UploadからSource表示までを通して確認する
- [x] 実PDF + 実OpenAI Embedding / Responses API + 実PostgreSQLをApplication層で通して確認する
- [ ] アプリを再起動しても過去の会話とSourceが残ることを確認する
- [ ] Retrieval結果とGeneration結果を個別に確認する
- [ ] 空PDF、空ページ、重複Uploadを確認する
- [ ] OpenAI API失敗時を確認する
- [ ] PostgreSQL接続失敗時を確認する
- [ ] causeの詳細やSecretが画面に露出せず、調査に必要な詳細がログへ残ることを確認する
- [ ] 全テストを実行する
- [ ] 必要に応じて`design-pr-review`を実行する
- [ ] レビュー結果を学習記録HTMLへ追記する
- [ ] MVPの動作範囲を確定する

### Day 7.5: アプリのDocker化とRailway + Supabaseデプロイ

学習すること: Python実行環境、コンテナ、クラウド実行環境の責務分離

- [ ] ローカルのuv/venv + Docker PostgreSQL構成でRAG全体が動くことを確認する
- [x] Streamlitアプリ用の`Dockerfile`を作成する
- [x] コンテナ内で`0.0.0.0:$PORT`にStreamlitをbindする
- [x] Docker ComposeでStreamlit + PostgreSQL + pgvectorを接続する
- [ ] SupabaseにPostgreSQL + pgvectorを用意してschemaを作成する
- [ ] Railwayの環境変数へSupabaseの`DATABASE_URL`とAPIキーを設定する
- [ ] Railwayへデプロイして、PDF登録からSource表示まで確認する
- [ ] Railwayのログ、リソース使用量、Supabaseの容量・バックアップ条件を確認する
- [ ] Docker化前後でPythonコードの責務が変わっていないことを確認する

## Phase 4: Retrieval評価

### Day 8〜9: 評価データセット

学習すること: Ground Truth、Relevant page、評価データの作り方

- [ ] 評価対象PDFを決める
- [ ] 20〜50問程度の質問を作成する
- [ ] 質問ごとにRelevant pageを設定する
- [ ] Chunk IDではなくページ番号をGround Truthにする
- [ ] 可能な限り信頼できる医学資料を使う
- [ ] 質問と正解ページの根拠を確認する

### Day 10: 評価指標

学習すること: Hit@k、Hit Rate@k、MRR、Recall@k

- [ ] Hit@kを実装する
- [ ] Hit Rate@kを実装する
- [ ] MRRを実装する
- [ ] Recall@kを実装する
- [ ] relevant pageが1つの場合をテストする
- [ ] relevant pageが複数の場合をテストする
- [ ] 正解が検索結果にない場合をテストする
- [ ] 評価結果をJSONまたはCSVへ保存する

### Day 11: パラメータ比較

- [ ] chunk size 300、600、1000を比較する
- [ ] overlap 0、50、100を比較する
- [ ] Top-k 3、5、必要に応じて10を比較する
- [ ] Hit Rate@kとMRRを比較表にまとめる
- [ ] 結果から初期設定を決定する
- [ ] パラメータ変更がRetrievalへ与えた影響を説明する

### Day 12: Failure Analysis

- [ ] 検索に失敗した質問を抽出する
- [ ] expected pageを表示する
- [ ] retrieved pagesを表示する
- [ ] retrieved textを表示する
- [ ] similarity / distanceを表示する
- [ ] 失敗理由の仮説を記録する
- [ ] 必要に応じてChunkingや評価データを見直す

## Phase 5: ドキュメントとポートフォリオ

### Day 13: README

- [ ] Project Overview
- [ ] Motivation
- [ ] Architecture
- [ ] Tech Stack
- [ ] RAG Pipeline
- [ ] PDF Extraction
- [ ] Chunking
- [ ] Embedding
- [ ] pgvector
- [ ] Retrieval
- [ ] Prompt
- [ ] Generation
- [ ] Source Citation
- [ ] Evaluation Dataset
- [ ] Metrics
- [ ] Experiment Results
- [ ] Failure Analysis
- [ ] Setup
- [ ] Usage
- [ ] Limitations
- [ ] Future Work
- [ ] 設計理由
- [ ] 医療用途ではないこと

### Day 14: 整理とデモ準備

- [ ] 不要なコード・依存関係を整理する
- [ ] 全テストを実行する
- [ ] Retrieval結果のスクリーンショットを用意する
- [ ] Streamlit画面のスクリーンショットを用意する
- [ ] デモ手順を整理する
- [ ] 面接で説明するデータフローを整理する
- [ ] Chunk size、overlap、Top-kの選定理由を整理する
- [ ] Retrieval failureとGeneration failureの説明を整理する
- [ ] 最終的な設計を自分の言葉で説明する

## 将来候補（MVP完了後）

- [ ] `page_start` / `page_end`によるページ横断Chunk
- [ ] HNSWまたはIVFFlat
- [ ] Reranking
- [ ] BM25 / Hybrid Search
- [ ] Query rewriting
- [ ] OCR
- [ ] 図表や画像の処理
- [ ] multimodal RAG
- [ ] Next.js + FastAPIへの移行

MVPが完了するまでは、上記を原則として実装しない。
