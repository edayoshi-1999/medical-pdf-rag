-- Figureの索引と履歴の出典を追加する。先に001と002を適用する。
BEGIN;

ALTER TABLE documents ADD COLUMN IF NOT EXISTS figures_indexed_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS figures (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    figure_index INTEGER NOT NULL CHECK (figure_index > 0),
    label TEXT NOT NULL,
    image_bytes BYTEA NOT NULL CHECK (octet_length(image_bytes) BETWEEN 1 AND 2097152),
    image_mime_type TEXT NOT NULL DEFAULT 'image/jpeg' CHECK (image_mime_type = 'image/jpeg'),
    caption TEXT NOT NULL,
    nearby_text TEXT NOT NULL,
    search_text TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    UNIQUE (document_id, page_number, figure_index)
);

-- Figureの削除後も履歴のキャプションと表示順を保持する。
ALTER TABLE message_sources
    ADD COLUMN IF NOT EXISTS figure_id BIGINT REFERENCES figures(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS figure_label TEXT,
    ADD COLUMN IF NOT EXISTS figure_caption TEXT;
CREATE INDEX IF NOT EXISTS message_sources_figure_id_idx ON message_sources (figure_id)
    WHERE figure_id IS NOT NULL;

ALTER TABLE message_sources DROP CONSTRAINT IF EXISTS message_sources_details_check;
ALTER TABLE message_sources ADD CONSTRAINT message_sources_details_check CHECK (
    (source_kind = 'text' AND document_id IS NOT NULL AND chunk_index IS NOT NULL
     AND excerpt IS NOT NULL AND token_count IS NOT NULL AND distance IS NOT NULL
     AND figure_id IS NULL AND figure_label IS NULL AND figure_caption IS NULL)
    OR
    (source_kind = 'figure' AND document_id IS NULL AND chunk_index IS NULL
     AND excerpt IS NULL AND token_count IS NULL AND distance IS NOT NULL
     AND figure_label IS NOT NULL AND figure_caption IS NOT NULL)
);

COMMIT;
