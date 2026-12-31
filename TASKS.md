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
ページ単位のテキスト抽出（PageText） + 埋め込みFigure抽出
  ↓
本文 → token単位の分割（Chunk）
Figure → caption / 周辺本文を使った検索テキスト
  ↓
本文Chunk / Figure検索テキストをText Embedding
  ↓
PostgreSQL + pgvectorへ保存（Figure本体は永続ストレージ参照）

質問
  ↓
Query Embedding
  ├─ cosine distance → Top-k Chunks → Context → LLM → 回答 + Text Sources
  └─ cosine distance → 関連Figure → 画像 + PDF名 + ページ番号 + caption
```

## 現在の進捗

| 範囲 | 状態 | 現在できること |
| --- | --- | --- |
| Phase 0 | ほぼ完了 | uv、依存関係、`.env`運用、pre-commit、Secret検出の基盤を確認済み。安全なfixtureを使った検出失敗の確認のみ未実施。 |
| Day 1 | 完了 | PDFからページ番号付きの`PageText`を作成し、抽出失敗・空ページをテストできる。 |
| Day 2 | 完了 | `PageText`をページ単位・token単位の`Chunk`へ分割し、chunk size・overlap・metadataを確認できる。 |
| Day 3 | 完了 | ChunkをEmbeddingし、`vector(1536)`としてPostgreSQL + pgvectorへ保存できる。同一`file_hash`の重複Embeddingも防止できる。 |
| Day 4–5 | 実装・テスト・実API確認済み | Text RetrievalとGenerationを分離し、Source付き回答を生成できる。理解確認は必要に応じて再訪する。 |
| Day 6A | 実装済み | StreamlitからIndexing、質問、回答、Source表示を操作できる。会話状態は現在`session_state`で保持する。 |
| Day 6B | ローカル向け実装済み | 明示的に有効化すると、会話とSourceをPostgreSQLに保存し、会話一覧から復元できる。 |
| Railway + Supabase | ユーザー確認済み | 利用者による設定・画面操作で一通り問題がないことを確認済み。今回はクラウドへ再接続して検証していない。容量・バックアップ条件は別途確認が必要。 |
| Figure検索MVP | ローカル向け実装済み | キャプションと周辺本文を使った検索、画像表示、会話履歴の復元を実装した。[検証結果](docs/learning/figure-retrieval.html) |
| Retrieval評価基盤 | 初回測定済み | [本文・Figureの測定結果と失敗分析](docs/learning/retrieval-evaluation.html) |

次は現行の検索品質を測定し、失敗例を調べてから本文検索の比較実験へ進む。既存ログ・統合確認の残作業も追跡する。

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
- [x] 会話とSourceのDB永続化をDay 6Bで実装する
- [x] Indexing中・質問中・エラー時の表示を作る
- [ ] 例外のcauseは、整備したログ基盤へ記録し、画面には安全な概要だけを表示する
- [x] StreamlitコードにRAGの中核ロジックを混在させない
- [x] UIの主要操作を手動確認する（利用者によるローカル・公開画面の操作確認）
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

- [x] PDF UploadからSource表示までを通して確認する（利用者報告に基づく。今回再検証はしていない）
- [x] 実PDF + 実OpenAI Embedding / Responses API + 実PostgreSQLをApplication層で通して確認する
- [x] アプリを再起動しても過去の会話とSourceが残ることを確認する（Dockerとブラウザで確認済み）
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

- [x] ローカルのuv/venv + Docker PostgreSQL構成でRAG全体が動くことを確認する（過去の動作確認）
- [x] Streamlitアプリ用の`Dockerfile`を作成する
- [x] コンテナ内で`0.0.0.0:$PORT`にStreamlitをbindする
- [x] Docker ComposeでStreamlit + PostgreSQL + pgvectorを接続する
- [x] SupabaseにPostgreSQL + pgvectorを用意してschemaを作成する（ユーザー確認済み）
- [x] Railwayの環境変数へSupabaseの`DATABASE_URL`とAPIキーを設定する（ユーザー確認済み）
- [x] Railwayへデプロイして、PDF登録からSource表示まで確認する（ユーザーから一通り問題なしとの報告。今回再検証はしていない）
- [ ] Railwayのログ、リソース使用量、Supabaseの容量・バックアップ条件を確認する
- [x] Docker化前後でPythonコードの責務が変わっていないことを確認する（Docker化時の確認）

## Phase 4: Figure検索MVP

学習すること: PDF内画像の抽出、caption・周辺本文との関連付け、既存Text EmbeddingによるFigure Retrieval

この機能では画像の見た目をAIに理解させない。検索対象はFigureに結び付いたPDF由来のテキストで、見つかったFigure画像を回答と別に表示する。スキャンPDF/OCR、Vision LLM、Image Embedding、Figure方式間の比較実験は行わない。

### Figure MVPの作業順

- [x] 実装対象PDFと、埋め込み画像のみを対象にする範囲を決める
- [x] 抽出画像をPostgreSQLの `bytea` に保存する
- [x] PDFからFigure画像を抽出し、page numberとfigure indexを保持する
- [x] PDFに記載されたcaption・周辺本文をFigureへ結び付ける
- [x] caption・周辺本文から`search_text`を作り、既存のText Embeddingを使う
- [x] DB schemaへFigure metadata、embedding、画像本体を保存し、履歴から図IDで参照する
- [x] 同じQuery Embeddingで本文Chunk検索とFigure検索を別々に実行する
- [x] 関連Figureを回答とは別のUI領域に、画像・filename・page・caption付きで表示する
- [x] 抽出漏れ・caption対応ミス・検索漏れを実PDFで確認する
- [x] 固定方式でFigure Hit@k等の基本評価と失敗例の確認を行う
- [x] Unit Test、DB Integration Test、Application通し確認を行う
- [x] 設計・実装結果と自己レビューを学習記録HTMLに記録する
- [ ] 理解確認クイズを確認する

画像抽出・caption対応の品質が資料形式に依存するため、まず少数の手元PDFで抽出結果を目視確認してから大量Indexingへ進む。

## Phase 5: Text Retrieval評価

[評価基盤の設計](docs/learning/retrieval-evaluation.html) に沿って、Day 8〜10とDay 12の失敗分析を先に進める。本文と並行して、Phase 4の固定方式でFigureの順位も記録する。Day 11の比較実験は初回の測定後に行う。

### Day 8〜9: 評価データセット

学習すること: Ground Truth、Relevant page、評価データの作り方

- [x] 評価対象PDFを決める
- [x] 20〜50問程度の質問を作成する
- [x] 質問ごとにRelevant pageを設定する
- [x] Chunk IDではなくページ番号をGround Truthにする
- [x] 可能な限り信頼できる医学資料を使う
- [x] 質問と正解ページの根拠を確認する

### Day 10: 評価指標

学習すること: Hit@k、Hit Rate@k、MRR、Recall@k

- [x] Hit@kを実装する
- [x] Hit Rate@kを実装する
- [x] MRRを実装する
- [x] Recall@kを実装する
- [x] relevant pageが1つの場合をテストする
- [x] relevant pageが複数の場合をテストする
- [x] 正解が検索結果にない場合をテストする
- [x] 評価結果をJSONまたはCSVへ保存する

### Day 11: パラメータ比較

- [x] chunk size 300、600、900、1200を比較する
- [x] overlap 0、50、100を比較する
- [x] Top K 3、5、10、20を比較する
- [x] [Hit Rate・MRR・Recallとコストを比較する](docs/learning/retrieval-evaluation.html#text-experiment-results)
- [ ] 候補を新しい固定質問で比較し、結果からアプリの初期設定を決定する
- [x] パラメータ変更がRetrievalへ与えた影響を説明する

### Day 12: Failure Analysis

- [x] 検索に失敗した質問を抽出する
- [x] expected pageを表示する
- [x] retrieved pagesを表示する
- [x] 代表例のretrieved textをローカルで目視確認し、根拠の有無を記録する
- [x] similarity / distanceを表示する
- [x] 失敗理由の仮説を記録する
- [x] 測定を基にChunkingの比較実験を行う

## Phase 6: ドキュメントとポートフォリオ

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
- [ ] Vision LLMによる画像説明・理解
- [ ] Image Embeddingによる画像の見た目検索
- [ ] 画像を入力するmultimodal generation
- [ ] Next.js + FastAPIへの移行

MVPが完了するまでは、上記を原則として実装しない。
