# 医学PDF RAGアプリ 個人開発プロジェクト

このリポジトリでは、医学PDFを対象としたRAG（Retrieval-Augmented Generation）アプリを個人開発する。

開発者はWeb開発経験があり、Python、Webアプリケーション、DB、Git、API、テスト、コードリーディングの基本は理解している。一方、LLM、RAG、Embedding、Vector、Chunking、Retrieval、Semantic Search、cosine similarity、cosine distance、Reranking、RAG評価は初心者である。

AI関連の概念は、実装と結びつけて説明する。目的は完成コードを得ることだけではなく、以下を自分の言葉で説明できるようになることである。

- RAGが内部で何をしているか
- Embedding、Chunking、Vector Searchとは何か
- RetrievalとGenerationの違い
- PostgreSQL + pgvectorによるベクトル検索
- RAGの検索性能の数値評価
- 実装した設計の理由

## プロジェクトの目的

AI・Webエンジニア系の長期インターン・アルバイト応募に向けた学習およびポートフォリオ制作を目的とする。

以下を実際に経験する。

- AI APIを利用したプロダクト開発
- RAG / LLMアプリ開発
- PythonによるAIプロトタイプ開発
- AIアプリの評価

「LangChainを使ったら動いた」で終わらず、構成の理由、内部処理、検索品質の評価方法まで説明できる状態を目指す。

## 作るアプリと基本フロー

医学PDFをアップロードすると、その内容について質問できる学習用・技術検証用RAGアプリを作る。

```text
PDF
↓
PDFからテキスト抽出（ページ情報を保持）
↓
文章をChunkに分割
↓
各ChunkをEmbedding
↓
PostgreSQL + pgvectorへ保存
```

加えて、テキストPDFに埋め込まれたFigureを、captionや周辺本文を使って検索できるようにする。画像のピクセル自体を理解・Embeddingするのではなく、既存のテキストEmbeddingで関連するFigureを検索し、元画像を結果として表示する。

```text
埋め込み画像 + PDF上のcaption / 周辺本文
↓
Figure検索用テキスト
↓
既存のText Embedding
↓
Figure Retrieval
↓
元画像 + PDF名 + ページ番号 + caption
```

質問時は、本文ChunkのRetrievalとFigure Retrievalを分ける。LLMには本文ChunkをContextとして渡し、検索されたFigureは回答とは別の領域に表示する。

```text
質問 → Query Embedding ─┬→ Chunk検索 → Context → LLM → 回答 + Text Sources
                        └→ Figure検索 ───────────────→ 関連Figure表示
```

Vision LLMによる画像解釈、画像Embeddingによる見た目検索、Figure検索方式の比較実験は現MVPでは行わない。Figure検索の基本動作・正解Figureが見つかるかの確認は行う。既存Text Retrievalの評価計画（Hit Rate、MRR、chunk size等）は別の学習目標として維持する。

## 用語と設計方針

### Chunk

PDFの文章を検索しやすいサイズに分割した小さな文章。MVPではページをまたがず、ページ単位で分割する。

### Chunk size と Overlap

最初の候補は `chunk_size = 600 tokens`、`chunk_overlap = 100 tokens` とする。最終的には以下を比較する。

- chunk size: 300、600、1000
- overlap: 0、50、100（必要なら追加）

```text
chunk_size = 600, overlap = 100 の場合
Chunk 1: token 1〜600
Chunk 2: token 501〜1100
```

Chunkingは可能な限り自前で実装し、tiktokenでtokenizeする。

### Embedding

文章を意味的特徴を持つ数値ベクトルへ変換する処理。ChunkとQueryの意味的距離を比較するために使う。Embeddingモデル名はコードに直書きせず設定値にする。

実装時には、入力、APIレスポンス、ベクトルの次元、検索に利用できる理由を説明する。

### Retrieval と Generation

必ず別々に実行・確認できる構成にする。

```text
Retrieval:
question → query embedding → vector search → Top-k chunks

Generation:
question + retrieved chunks → LLM → answer
```

回答が不正確な場合、正解Chunkを検索できなかったRetrieval failureと、正解Chunkは検索できたが回答生成に失敗したGeneration failureを切り分けられるようにする。RAG全体を巨大な1関数にまとめない。

### Vector Search

質問もEmbeddingし、Chunkのベクトルとのcosine distanceを比較する。MVPではexact vector searchを使い、HNSWやIVFFlatなどのANN indexは使わない。

```sql
SELECT ...
FROM chunks
ORDER BY embedding <=> query_embedding
LIMIT 5;
```

`<=>` はpgvectorでcosine distanceを計算し、距離が小さい順に並べる演算子である。

## MVPの技術構成

- Python
- Streamlit
- pypdf
- tiktoken
- OpenAI API
- PostgreSQL
- pgvector
- psycopg
- pytest
- Docker Compose

環境変数は `.env` を使い、依存関係管理は `pyproject.toml` を使う。可能ならuvを利用するが、環境との相性が悪ければ無理に使わない。

MVPでは原則としてLangChain、LlamaIndexを使わない。PDF読み込み、Chunking、Embedding API呼び出し、pgvectorへの保存、Vector Search、Prompt構築、Retrieval、Generationを可能な限り自分たちで実装する。

## 開発環境とデプロイ方針

Pythonの実行環境とPostgreSQLの実行環境は、学習段階に応じて分ける。最初からアプリ全体をDocker化すると、Python、DB、コンテナの問題が同時に発生し、RAGのデータフローを追いにくくなるためである。

### 開発初期

```text
Windows
├─ Pythonアプリ（uvまたはvenv）
└─ Docker Compose
   └─ PostgreSQL + pgvector
```

- Pythonコードはローカルのuv/venvで実行する
- PostgreSQLとpgvectorだけをDocker Composeで起動する
- Pythonから`localhost:5432`のDBへ接続する
- `docker-compose.yml`はローカル開発用DBの再現に使う

### RAGのローカル完成後

```text
Docker Compose
├─ Streamlit / Pythonアプリ
└─ PostgreSQL + pgvector
```

RAGのIndexing、Retrieval、Generation、Streamlit UIがローカルで一通り動作した後に、Pythonアプリ用の`Dockerfile`を追加する。これにより、venvからDockerへの移行理由を、実際の実行環境の差分と結び付けて確認できる。

### Railwayへのデプロイ

```text
GitHub
  ↓
Railway
└─ Streamlit / Pythonサービス
       ↓ DATABASE_URL + TLS
Supabase
└─ PostgreSQL + pgvector
```

- Railwayでは、まずPythonアプリをDockerfileからデプロイする
- PostgreSQL + pgvectorはSupabaseのマネージドDBを使う
- Supabase側で`vector`拡張を有効化し、`sql/001_init.sql`を適用する
- RailwayからSupabaseへの接続にはDashboardが案内する接続文字列を使い、TLSを有効にする
- APIキー、`DATABASE_URL`などはRailwayの環境変数で管理し、コードやDockerfileへ書かない
- Free/Hobbyの利用条件、リソース使用量、Supabaseの容量・停止・バックアップ条件をデプロイ前に確認する

Cloudflare Workers/Containersは将来比較する対象とし、MVPの最初のデプロイ先にはしない。Workers PythonはPyodide上で動作し、通常のStreamlit + CPython構成と実行モデルが異なるためである。

## PDFとFigureの対象範囲

MVPでは、PDFビューア上で文章を選択・コピーできるテキストPDFを対象とする。PDFに埋め込まれた画像はFigureとして抽出し、PDFに実際に記載されたcaptionや同じページの周辺本文を検索用テキストにして検索する。画像は検索結果として表示するが、画像自体をAIに解釈させる機能ではない。

対象外:

- スキャン画像のみのPDF、OCR
- handwritten documents
- Vision LLMによる画像説明・画像理解
- 画像の見た目を使うImage Embedding検索
- 画像からの病理・CT・MRI・X線の医学的解釈
- Figure内のpanel分割や高度な図表構造解析
- 画像をLLMに入力するmultimodal generation

caption・周辺本文と画像の対応付けが正しいか、実PDFで確認する。Figure画像の保存先は、Railwayでの再起動・再デプロイ後も参照できる永続性を考慮し、実装前に決定する。

開発初期は動作確認用の人工医学PDFを使ってよい。まずは10〜15ページ程度の資料1つで完成させる。生成AIによる医学知識をGround Truthとして無条件に信頼しない。

このアプリは診断、治療判断、医療機器、実臨床での意思決定を目的としない。学習用・技術検証用であることをREADME等に明記する。

## データモデル

PDF読み込み時からページ番号を保持する。

```python
@dataclass
class PageText:
    page_number: int
    text: str
```

Chunkにもページ情報を保持する。

```python
@dataclass
class Chunk:
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    token_count: int
```

MVPではページをまたぐChunkを避ける。将来は `page_start`、`page_end` に発展可能とする。

PostgreSQLには最低限以下を保存する。

```text
documents:
  id, filename, file_hash, created_at

chunks:
  id, document_id, page_number, chunk_index,
  content, token_count, embedding

figures:
  id, document_id, page_number, figure_index,
  image_ref, caption, nearby_text, search_text, embedding
```

`figures`は実装時に既存schemaと整合させる候補である。画像本体をDBに保存するか、永続的なファイル/object storageへ保存して`image_ref`を持つかを事前に決める。過剰なDB設計はしない。

## モジュールの責務

```text
pdf_loader.py                 PDF → pageごとのtext
chunking.py                   page text → chunks
external/embeddings.py        text → embedding（外部API境界）
storage/vector_store.py       PostgreSQLへの保存・検索
application/retrieval.py      question → Top-k chunks
application/prompting.py    question + context → LLM prompt
external/openai_generation.py   LLM API呼び出し
application/generation.py   PromptとAPIを組み合わせるapplication layer
rag.py          RetrievalとGenerationを組み合わせるapplication layer
app.py          Streamlit UI
```

Streamlit依存のコードとRAGコアロジックは分離し、将来 `Next.js → FastAPI → RAG Core` に移行できるようにする。ただし過剰なClean Architecture、factory、abstract class、DI framework、目的のないrepository patternは導入しない。

重要なデータには適切なtype hintsとdataclassを使う。

## PromptとUI

Promptはシンプルにする。

- 渡したContextを根拠として回答する
- Contextにない情報を補完しない
- 十分な情報がなければその旨を回答する
- 使用したSourceを回答と紐付ける

StreamlitのMVPに必要な機能:

- PDF Upload
- PDFのIndexing
- 質問入力
- Askボタン
- 回答表示
- Source表示

SourceにはPDF filename、page number、該当Chunkの一部を表示する。UIデザインよりRAG内部の実装を優先する。

Figureは回答の正式な根拠としてLLMに生成させず、Retrieved Figureを正本として別領域に表示する。表示項目はPDF filename、page number、Figure番号、PDFに記載されたcaptionとする。

## エラー処理とセキュリティ

最低限、PDF text extraction失敗、空PDF、textがほぼ存在しないPDF、OpenAI API failure、PostgreSQL connection failure、Embedding failure、invalid environment variable、duplicate uploadを考慮する。ただしMVPで過剰なリトライ基盤は作らない。

API Keyをコードに書かず、`.env` を使用する。`.env` はcommitしない。`.env.example` を用意する。著作権や個人情報に問題のあるPDFをGitHubへcommitしない。

## テスト方針

各ステップでpytestを書く。テストは観測可能な振る舞いを検証し、実装詳細に結びつけない。AAA（Arrange-Act-Assert）構造、テストの独立性、決定性を保つ。実ネットワークに依存するテストは作らず、外部APIは境界でmock等に置き換える。

主な検証項目:

PDF Loader:

- ページ数
- page_number
- text
- 空ページ

Chunking:

- chunk size
- overlap
- page number保持
- chunk index
- token数

Retrieval:

- Top-k件数
- metadata
- score / distance
- query

Metrics:

- Hit@k
- Hit Rate@k
- MRR
- Recall@k

## Retrieval評価

最終的に20〜50問程度の評価データを作る。Chunk IDをGround Truthとして固定せず、まずページ番号をGround Truthとする。

```json
{
  "question": "扁平上皮癌の組織学的特徴は？",
  "relevant_pages": [42]
}
```

将来、Evidence span方式へ発展させる。

### 指標

#### Hit@k

正解ページを含むChunkがTop-kに1つでも存在するか。

#### Hit Rate@k

全質問のうちHit@kとなった割合。

#### MRR

正解の最初の出現順位の逆数を全質問で平均する。

#### Recall@k

複数のRelevantページがある場合、取得できたRelevant件数を全Relevant件数で割る。

Chunk size、overlap、Top-kを比較し、結果を次のように記録する。

このパラメータ比較は既存のText Retrieval評価に関するもの。Figure検索MVPでは方式間の比較をせず、caption + 周辺本文を使う固定方式の検索結果を評価・失敗分析する。

```text
| chunk_size | overlap | Hit@3 | Hit@5 | MRR |
|------------|---------|-------|-------|-----|
```

失敗したQuestionについては、expected page、retrieved pages、retrieved text、similarity / distance、検索できなかった可能性を確認する。

## 開発順序

### Day 1: PDF → PageText

- 最小限のproject setup
- PageTextのデータ構造
- pypdfによるPDF読み込み
- ページ番号保持
- 空ページへの対応
- pytest

### Day 2: PageText → Chunk

- tiktoken
- token chunking
- overlap
- metadata
- tests

### Day 3: Embedding + PostgreSQL + pgvector

- Docker Compose
- PostgreSQL
- pgvector
- schema
- Embedding API
- chunk保存

### Day 4: Retrieval

- Question
- Embedding
- cosine search
- Top-k Chunk
- LLMを使わず検索結果を確認

### Day 5: Generation

- Question + Retrieved Context → LLM → Answer
- Source表示

### Day 6: Streamlit

- PDF upload
- indexing
- question
- answer
- source

### Day 6A後: アプリケーションログの最小基盤

- Python `logging`の出力方針を決める
- Streamlit起動時にロガーを設定する
- `INFO`、`WARNING`、`ERROR`が表示されることを確認する
- Secret、PDF本文、個人情報をログへ出さないことを確認する

### Day 7: テスト・リファクタリング・バグ修正

### Day 7.5: アプリのDocker化とRailwayデプロイ

- ローカルのuv/venvとDocker PostgreSQLで動く構成を確認する
- Streamlitアプリ用の`Dockerfile`を作る
- コンテナ内でStreamlitが`0.0.0.0`とRailwayの`PORT`を使って起動するようにする
- Docker ComposeでStreamlit + PostgreSQL + pgvectorを接続する
- SupabaseにPostgreSQL + pgvectorを用意し、schemaを作成する
- Railwayの環境変数へSupabaseの`DATABASE_URL`、APIキーなどを設定する
- Railwayへデプロイし、PDF登録、Retrieval、回答、Source表示を確認する
- リソース使用量、ログ、DBの永続化とバックアップの扱いを確認する

この段階までは、PythonコードをDockerへ移行すること自体を目的にしない。ローカルでRAGの処理を説明でき、動作確認できた後に、実行環境を再現するための手段としてDocker化する。

### Day 8〜14: 評価優先

- Day 8〜9: 評価Question dataset作成
- Day 10: Hit@k、Hit Rate@k、MRR、Recall@k
- Day 11: Chunk size / overlap比較
- Day 12: Failure analysis
- Day 13: README作成
- Day 14: 整理・スクリーンショット・デモ準備

## MVPで実装しないもの

- Authentication / Authorization / 複数ユーザー
- OCR、scanned PDF
- 画像の見た目に基づく検索、Vision LLM、画像入力を含むmultimodal generation
- 病理画像・CT等の画像自体から医学的判断を行う機能
- Conversation memory（過去ログを自動でLLM Promptへ渡す機能）、Agent
- LangChain、LlamaIndex
- Reranker、BM25、Hybrid Search、Query rewriting
- HNSW、IVFFlat
- Next.js、FastAPI、Kubernetes、高度なCloud Infrastructure
- 複数LLM Provider切り替え
- 凝ったUI

新しい機能を追加したくなった場合は、「現在のMVPに本当に必要か」を検討する。

## 開発時の進め方

完成コードを一気に大量生成せず、1ステップずつ進める。各ステップで次の順に説明する。

1. 今から何を作るか
2. なぜ必要か
3. RAG全体のどこに当たるか
4. データがどう流れるか
5. 実装方針
6. 必要なコード
7. テスト
8. 実行方法
9. 実行結果の確認ポイント

新しいAI/RAG概念は、コードを書く前に実装と結びつけて簡潔に説明する。

学習価値のある判断では、AとBの選択肢、推奨理由、トレードオフを説明する。ただし細部で開発を止めず、明らかなものは合理的なデフォルトを選び、その理由を伝える。

既存ファイルがある場合は、最初に構成、責務、型、命名、テスト、依存関係を確認する。変更前に呼び出し元、テスト、データモデル、DB、importへの影響範囲を確認する。

APIやライブラリについて不確かな場合は、OpenAI、PostgreSQL、pgvector、Streamlit、pypdf、tiktoken、psycopg、pytestの公式ドキュメントを優先する。

コードを編集した場合は、最後に以下を簡潔に報告する。

```markdown
## 今回変更したもの
- xxx

## なぜ変更したか
- xxx

## 実行したテスト
- xxx

## 結果
- xxx

## 次にやること
- xxx
```

最も重要なのは、「AIに全部作ってもらった」ではなく、「AIを開発支援に使いながら、自分でRAGの仕組みを理解して実装・検証した」状態になることである。
