-- Baseline: the schema of data/arxiv_metadata.duckdb as of 2026-11-29, captured from the
-- live database (not from notebooks/db_build.ipynb). IF NOT EXISTS makes this a no-op on
-- that database and a full rebuild on an empty one.

CREATE SEQUENCE IF NOT EXISTS seq_run_id START 1;
CREATE SEQUENCE IF NOT EXISTS seq_topic_run_id START 1;

CREATE TABLE IF NOT EXISTS papers (
    arxiv_id         VARCHAR PRIMARY KEY,
    title            VARCHAR,
    abstract         VARCHAR,
    submitted_date   DATE,
    updated_date     DATE,
    primary_category VARCHAR,
    doi              VARCHAR,
    "comments"       VARCHAR,
    license          VARCHAR,
    version_count    BIGINT,
    github_url       VARCHAR,
    has_code         BOOLEAN
);

CREATE TABLE IF NOT EXISTS authors (
    author_id       BIGINT PRIMARY KEY,
    name_raw        VARCHAR,
    name_normalized VARCHAR UNIQUE
);

CREATE TABLE IF NOT EXISTS paper_authors (
    arxiv_id   VARCHAR,
    author_id  BIGINT,
    "position" INTEGER,
    PRIMARY KEY (arxiv_id, "position")
);

CREATE TABLE IF NOT EXISTS paper_categories (
    arxiv_id   VARCHAR,
    category   VARCHAR,
    is_primary BOOLEAN,
    PRIMARY KEY (arxiv_id, category)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id       INTEGER DEFAULT nextval('seq_run_id') PRIMARY KEY,
    "source"     VARCHAR,
    started_at   TIMESTAMP,
    completed_at TIMESTAMP,
    n_papers     INTEGER,
    n_files      INTEGER,
    watermark    DATE,
    status       VARCHAR,
    notes        VARCHAR
);

CREATE TABLE IF NOT EXISTS benchmark_subset (
    arxiv_id         VARCHAR,
    title            VARCHAR,
    primary_category VARCHAR,
    submitted_date   DATE,
    has_code         BOOLEAN,
    github_url       VARCHAR
);

CREATE TABLE IF NOT EXISTS genai_subset (
    arxiv_id         VARCHAR,
    title            VARCHAR,
    primary_category VARCHAR,
    submitted_date   DATE,
    has_code         BOOLEAN,
    github_url       VARCHAR
);

CREATE TABLE IF NOT EXISTS paper_local (
    arxiv_id          VARCHAR PRIMARY KEY,
    pdf_path          VARCHAR,
    latex_source_path VARCHAR,
    latex_extracted   BOOLEAN,
    ocr_model         VARCHAR,
    ocr_date          TIMESTAMP,
    ocr_path          VARCHAR,
    keyword_for_ocr   VARCHAR,
    nb_pages_pdf      INTEGER,
    nb_pages_ocr      INTEGER,
    ocr_done          BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS ocr_stats (
    arxiv_id VARCHAR,
    page     INTEGER,
    n_tokens INTEGER,
    n_chars  INTEGER,
    n_images INTEGER,
    "error"  VARCHAR
);

CREATE TABLE IF NOT EXISTS abstract_embeddings (
    arxiv_id       VARCHAR PRIMARY KEY,
    dense_vec      FLOAT[1024],
    sparse_weights MAP(INTEGER, FLOAT),
    embed_model    VARCHAR,
    embed_date     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS topic_subset (
    topic        VARCHAR,
    arxiv_id     VARCHAR,
    hybrid_score DOUBLE,
    llm_verdict  BOOLEAN,
    rank         INTEGER,
    run_id       INTEGER,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (topic, arxiv_id)
);

-- Empty Phase 1 stub, kept as-is here; it does not match docs/CONTRACT.md (integer chunk_id,
-- one chunker version per paper) and will be replaced by a later migration.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    BIGINT PRIMARY KEY,
    arxiv_id    VARCHAR,
    chunk_index INTEGER,
    char_start  INTEGER,
    char_end    INTEGER,
    n_tokens    INTEGER,
    "text"      VARCHAR,
    section     VARCHAR,
    embed_model VARCHAR,
    UNIQUE (arxiv_id, chunk_index)
);
