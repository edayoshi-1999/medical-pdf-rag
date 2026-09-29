# Python本体を含む軽量なOSイメージ。依存ライブラリはあとからuv.lockに従って追加する。
FROM python:3.12-slim

# uvを別イメージからコピーし、このDockerfile内でuvコマンドを使えるようにする。
COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /uvx /bin/

# 以降の命令とアプリの実行場所を/appに統一する。
WORKDIR /app

# uvのビルド成果物を有効化し、Python出力をログへすぐ流す設定。
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# 依存定義だけを先にコピーする。ソース変更時も依存インストール層を再利用できる。
COPY pyproject.toml uv.lock README.md ./
# src/をまだコピーしていないため、外部ライブラリだけをlock通りに同期する。
RUN uv sync --frozen --no-dev --no-install-project

# PythonパッケージとStreamlitの起動ファイルをイメージへ追加する。
COPY src ./src
COPY app.py ./app.py
# src/が揃った後に、このリポジトリ自体を仮想環境へインストールする。
RUN uv sync --frozen --no-dev

# 実行専用ユーザーを作り、依存環境を含む/appを読み書きできるようにする。
RUN useradd --create-home app && chown -R app:app /app
# rootではなく上のユーザーで以降のアプリプロセスを実行する。
USER app

# uvが作った仮想環境内のstreamlitをコマンド名で呼べるようPATHへ追加する。
ENV PATH="/app/.venv/bin:$PATH"
# このイメージが使うポートの目安。実際の待受ポートは下のCMDがPORTから読む。
EXPOSE 8501

# RailwayのPORT（ローカルでは8501）で、コンテナ外から届く0.0.0.0へStreamlitをbindする。
# shell形式にしてPORTを展開し、execでStreamlitへ終了シグナルを直接届ける。
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
