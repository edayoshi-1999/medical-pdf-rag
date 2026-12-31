# 検索評価の再実行

初回の評価では、公開医学論文5本を登録し、日本語30問を現行の検索で測定しました。[全30問の結果](v1/baseline.json)と[測定結果・失敗分析](../docs/learning/retrieval-evaluation.html#baseline)を参照してください。資料一覧と質問は最初の検索前に固定しています。[資料一覧](v1/documents.json) · [質問と正解](v1/questions.json)

## 入力とDB

1. 資料一覧のURLからPDFを取得し、Git管理外のディレクトリに `A.pdf` から `E.pdf` として保存します。各PDFのライセンスは原本で確認済みです。実行時はSHA-256とページ数を照合します。
2. 通常アプリとは別の使い捨てPostgreSQLクラスタを用意し、管理者として評価用DBに `sql/001_init.sql` から `003_figures.sql` までを順に適用します。評価専用のログインロールに `pg_control_system()` の実行権限、対象6テーブルのSELECT、`documents`・`chunks`・`figures` のINSERT、`documents` のUPDATE、対象シーケンスのUSAGEを付与します。
3. 準備した評価DBで `SELECT system_identifier, current_database() FROM pg_catalog.pg_control_system();` を実行します。クラスタ識別子とDB名をスラッシュで連結して `EVALUATION_DATABASE_ID` に設定します。評価用の接続情報は `EVALUATION_DATABASE_URL` に設定します。
4. 通常アプリの実際の接続先を `DATABASE_URL` に設定します。CLIは通常DBに読み取り専用のトランザクションで接続し、クラスタを識別します。通常ロールで識別権限がない場合は管理者に確認してください。両接続のクラスタが同じ場合、識別できない場合、評価DBにデータが残っている場合は中断します。測定し直すときは、新しく用意した空の評価DBを使います。

## 実行

アプリと同じEmbeddingモデル・次元を設定し、Figure検索を有効にします。次のコマンドは、PDFから抽出した本文と図の検索用テキストおよび質問をOpenAIのEmbedding APIに送ります。認証情報は環境変数かGit管理外の `.env` に設定してください。

```bash
uv run python -m medical_rag.evaluation \
  --dataset evaluation/v1 --pdf-dir /path/to/evaluation-pdfs \
  --output /tmp/rag-baseline-new.json --real-api
```

未使用の出力パスを指定します。結果は質問ごとに保存します。途中で停止した場合や処理エラーを含む場合は `comparable: false` となります。CLIは出典と距離を保存し、根拠の目視欄を未確認にします。目視ではPDFと取得したDB上の本文を照合し、状態・Chunk番号・理由を記録します。リポジトリに置いた初回結果は出典識別子、数値、自作の分析メモだけを含む共有用の記録です。

評価CLIはDBセッションが終了するまでadvisory lockを保持します。同じロックを使う別の評価CLIは登録やAPI利用の前に停止します。ほかのDBクライアントによる書き込みには効かないため、実行中は評価DBを専用にしてください。

## 集計の読み方

- `questions_with_errors` は、検索処理のどこかでエラーがあった質問数です。その内数の `figure_search_failed_questions` は、本文を取得できて図検索だけが失敗した質問数です。
- `text.scored` と `figure.scored` は、各対象で採点または対照集計ができた質問数です。結果を集計できなかった質問は同じ対象の `unscored` に入ります。順位指標の分母は `positives` です。
- 図だけが失敗した場合、本文対象の質問は採点を続け、図対象の質問は未採点とします。どちらの場合も実行は比較対象外になり、該当質問の所要時間は `median_ms_without_errors` の計算から除外します。

初回測定の `baseline.json` は測定時のキーを保持しています。全体の `errors` は現行の `questions_with_errors`、対象別の `errors` は `unscored`、`median_ms` は `median_ms_without_errors` に対応します。初回測定はエラー0件でした。

## 本文のTop K・Chunking比較

同じ資料と接続設定で、次のコマンドを実行します。実験は本文22問を使い、図8問は本文の分母から外します。Chunkサイズ4通り・overlap 3通りを専用DBの同一接続で順に測ります。条件ごとの書き込みはロールバックし、質問Embeddingは全条件で共用します。

```bash
uv run python -m medical_rag.evaluation.text_experiment \
  --dataset evaluation/v1 --pdf-dir /path/to/evaluation-pdfs \
  --evidence evaluation/text-experiment/evidence.json \
  --output /tmp/text-experiment-new.json --real-api
```

出力先は未使用のパスにします。条件を一つ完了するごとに結果を保存します。途中で失敗した実行は `comparable: false` となり、完了した条件を確認できます。

[根拠範囲](text-experiment/evidence.json)は抽出したページの空白を正規化した文字列の版と、その中の0始まり・終端を含まない文字位置で記録しています。評価時は元のUTF-8バイト位置に戻し、分割時に確定した各Chunkの区間と照合します。`evidence_ranks` の各行は、根拠範囲を完全に含むChunkの検索順位（1始まり）、資料ID、PDFページ（1始まり）、ページ内Chunk番号（0始まり）の順です。

- `evidence_single_chunk_complete` は、質問で指定した各根拠範囲がそれぞれ一つの取得Chunkに収まったときに真になります。範囲が複数あれば、それぞれ別のChunkにあっても構いません。
- `evidence_union_complete` は、取得Chunkの区間を出典ごとに重ね合わせ、指定の全範囲を隙間なく覆えたときに真になります。両指標の集計は `evidence_questions`（v1では注目の5問）が分母です。根拠範囲を設定していない質問は `null` として扱います。

両指標は事前指定の文字範囲を取得できたかを示します。回答の正確さや根拠を適切に使ったかは、生成結果を別途確認する必要があります。

`sql_ms` は質問Embeddingを除いた検索関数の実時間です。全順位取得で暖まった接続を使い、各kで順番をずらして3回測ります。pgvectorの実行に加え、DBからの本文転送とPythonでの結果変換を含みます。取得token数はChunk内の重複分を含み、モデルへ渡すプロンプト全体のtoken数とは異なります。

## 日本語評価データセット v2（ローカル照合用）

[50問・参考回答・出典の一覧](../docs/learning/japanese-evaluation-v2.html#questions) · [固定した質問と原本根拠](v2-jp/questions.json) · [照合の再現手順と採点基準](v2-jp/README.md)

10本の日本語論文を対象に、根拠のある44問と資料だけでは回答できない6問を収録した。実APIを使う上記のコマンドはv1専用。v2ではローカルのPDFを使って根拠の位置と抽出結果を検証する。検索の実測手順と全50問の結果は[日本語検索Baseline](v2-jp/README.md#日本語検索baselineの実行)を参照する。

[公開候補の適性調査と50問の設計](../docs/learning/japanese-evaluation-v2.html)と[候補台帳](v2-jp/candidates.json)を参照してください。候補台帳は、抽出器の適性と資料ごとの利用条件を確認するための記録です。

[本文ローダーの改善・比較手順](../docs/learning/pdf-loader.html#japanese-text)と[論文別・ページ別の検証](v2-jp/loader-verification.json)も公開しています。日本語v2の索引を作る際は、使用する抽出器の版を固定し、検証用の空DBに同じ原本を登録します。
