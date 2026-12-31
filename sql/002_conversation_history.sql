-- Day 6Bの会話履歴。既存のPDF・Chunkとは独立して適用できる。
BEGIN;

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS messages (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_id UUID NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    UNIQUE (conversation_id, turn_id, role)
);

CREATE TABLE IF NOT EXISTS message_sources (
    message_id BIGINT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position > 0),
    source_kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    -- 本文出典の詳細。検索時の情報を写し、PDF・Chunkの削除後も表示できる。
    document_id BIGINT,
    chunk_index INTEGER CHECK (chunk_index >= 0),
    excerpt TEXT,
    token_count INTEGER CHECK (token_count > 0),
    distance DOUBLE PRECISION,
    PRIMARY KEY (message_id, position),
    -- 画像対応時は種別ごとの制約を追加し、共通の出典情報と表示順を再利用する。
    CONSTRAINT message_sources_details_check CHECK (
        source_kind = 'text' AND document_id IS NOT NULL AND chunk_index IS NOT NULL
        AND excerpt IS NOT NULL AND token_count IS NOT NULL AND distance IS NOT NULL
    )
);

COMMIT;
