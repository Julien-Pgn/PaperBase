-- The curated Sprint 1 corpus: one row per selected paper. Kept apart from topic_subset because
-- scripts/search_topic.py deletes and rewrites that table on every run.
-- fulltext_status: todo -> html | ar5iv | ocr_pending -> ocr_done (set by the Phase 3 acquisition).

CREATE TABLE IF NOT EXISTS corpus (
    arxiv_id        VARCHAR PRIMARY KEY,
    subtopic        VARCHAR NOT NULL,
    fulltext_status VARCHAR NOT NULL DEFAULT 'todo'
        CHECK (fulltext_status IN ('todo', 'html', 'ar5iv', 'ocr_pending', 'ocr_done')),
    added_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
