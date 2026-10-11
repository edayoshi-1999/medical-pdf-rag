# Project instructions

このリポジトリは、医学PDFを対象にした学習用・技術検証用RAGアプリを作るプロジェクトです。詳細な目的、技術構成、データモデル、開発順序、MVPの範囲は [PROJECT_GUIDELINES.md](PROJECT_GUIDELINES.md) を参照してください。

## 開発上の不変ルール

- 開発の中心はRAGの仕組みを理解すること。完成コードの量を優先しない。
- 新しい概念は、コードを書く前に実装との関係を短く説明する。
- ソースコード内のコメントとdocstringは日本語で書き、ファイルの責務、データフロー、各関数の入力・出力・設計理由を理解できるようにする。
- テストには、そのテストが何の振る舞いを保証するのかを日本語で説明する。
- 既存コード・テスト・依存関係を確認してから変更する。
- 変更範囲は小さく保ち、RetrievalとGenerationを分離する。
- MVPではPython + Streamlit + PostgreSQL/pgvectorを使い、LangChain・LlamaIndex・過剰な抽象化は避ける。
- 実装後はテストを実行し、データフローと設計理由を説明する。
- 作業単位ごとに学習記録HTMLを1つ使い、設計時の説明と実装後の自己レビューを同じファイルへ追記する。
- 完了条件は「動いた」だけでなく、開発者が自分の言葉で説明できること。
- 医療上の診断・治療判断を目的とする機能として扱わない。

## Secret管理と外部API

- APIキー、Token、Password、秘密鍵などのCredentialをコードへ直接記述しない。
- ローカルのSecretは`.env`で管理する。ただし`.env`はGit管理せず、`.env.example`には実際の値を書かない。
- Secretをログ、標準出力、学習記録HTML、テストfixtureへ出力しない。
- Unit testでは原則として実際のOpenAI APIやその他の外部APIを呼ばず、境界でmockまたはstubを使う。
- 実APIを使うIntegration testや評価処理は、通常のUnit testと分離し、明示的な実行にする。
- commit前にはリポジトリのpre-commitとSecret検出を実行する。
- GitHub Secret ScanningとPush Protectionは現時点では未導入であり、公開時に別途検討する。

## 作業手順

実装や設計を伴う依頼では、利用可能なら `skills/understand-before-coding/SKILL.md` の手順を使う。skillの手順とこのファイルのルールが衝突した場合は、このファイルを優先する。

## 標準開発フロー

各機能は、原則として次の順番で進める。

```text
設計説明（HTML）
  ↓
重要な設計判断を確認
  ↓
小さく実装
  ↓
テスト
  ↓
同じHTMLへ実装結果を追記
  ↓
必要に応じて design-pr-review
  ↓
レビュー結果をHTMLへ追記
  ↓
理解確認クイズ
```

設計説明と実装後のレビューは、同じ学習記録HTMLに記録する。理解確認クイズへの回答を確認してから、次の学習ステップへ進む。

## Herdrによる開発オーケストレーション

- Herdrを使う場合はHerdrの通常shell paneからrepository rootへ移動し、`./scripts/herdr-dev "実装タスク"`を起動する。
- このscriptはHerdr環境と現在pane IDを照合した後、独立paneにworkspace-writeの指揮役Codexを起動し、初期タスクを渡すlauncherである。指揮役は`/tmp`へreview reportを保存できる。repositoryの実装編集はimplementerに任せる運用とする。RAGアプリの実行経路には含めない。
- 指揮役paneで追加指示や設計調整を行う。指揮役はCodexの共有daemonがpane環境を混同する問題を避けるため`--no-daemon`で起動する。
- 指揮役はHerdr応答からpane IDを取得し、別pane・別sessionのimplementerとreviewerを逐次指揮する。各Codexは`--no-daemon`で起動し、reviewerもread-only sandboxにする。paneを閉じない。
- 作業単位の学習記録HTMLはimplementerが担当する。実装前に設計説明を作成し、重要な判断の確認が済むまでソースコードを変更しない。実装後は`$design-pr-review` skillでローカル差分を自己レビューし、同じHTMLに結果・自己レビュー・検証・理解確認を追記する。
- 指揮役は設計HTMLを確認して人に判断を尋ね、回答をimplementerへ伝える。指揮役自身はrepositoryのファイルを変更しない運用とするが、workspace-write sandboxのため技術的には変更可能。reviewerも`$design-pr-review` skillを明示して使い、実装と学習記録の整合性をread-onlyで確認する。
- 指揮役がreviewerの出力を一意な`/tmp/herdr-review-<id>-round-N.md`へ保存し、review指摘をimplementerへ伝える。最大3 roundsでPASSまたは上限到達時に止める。
- Herdr CLI操作でCodex sandboxが許可を求めた場合は、人が指揮役paneで確認する。指揮役は`workspace-write`と`--add-dir /tmp`で起動し、review reportを`/tmp`へ保存する。blocked、timeout、状態不明では自動応答や同一promptの再送をしない。
- 処理の詳細と現在の制約は`docs/learning/herdr-orchestration.html`を参照する。
