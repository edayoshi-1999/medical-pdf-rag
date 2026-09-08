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
