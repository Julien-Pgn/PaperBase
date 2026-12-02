import duckdb
import pytest

from paperbase.db.migrate import MIGRATIONS_DIR, apply_migrations

BASELINE_TABLES = {
    "papers",
    "authors",
    "paper_authors",
    "paper_categories",
    "ingestion_runs",
    "benchmark_subset",
    "genai_subset",
    "paper_local",
    "ocr_stats",
    "abstract_embeddings",
    "topic_subset",
    "chunks",
}


def table_names(conn: duckdb.DuckDBPyConnection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT table_name FROM duckdb_tables()").fetchall()}


def test_empty_db_is_rebuilt_from_migrations():
    conn = duckdb.connect(":memory:")
    applied = apply_migrations(conn)
    assert applied == sorted(path.name for path in MIGRATIONS_DIR.glob("*.sql"))
    assert BASELINE_TABLES | {"schema_migrations"} <= table_names(conn)


def test_rerun_is_a_noop():
    conn = duckdb.connect(":memory:")
    apply_migrations(conn)
    assert apply_migrations(conn) == []
    n_rows = conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0]
    assert n_rows == len(list(MIGRATIONS_DIR.glob("*.sql")))


def test_baseline_keeps_existing_data():
    # Simulates the live database: tables already exist and hold rows before the ledger does.
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE papers (arxiv_id VARCHAR PRIMARY KEY, title VARCHAR)")
    conn.execute("INSERT INTO papers VALUES ('2306.00978', 'AWQ')")
    apply_migrations(conn)
    assert conn.execute("SELECT title FROM papers").fetchall() == [("AWQ",)]


def test_failing_migration_is_rolled_back(tmp_path):
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE a (x INTEGER);")
    (tmp_path / "002_broken.sql").write_text("CREATE TABLE b (x INTEGER); SELECT * FROM missing;")
    conn = duckdb.connect(":memory:")
    with pytest.raises(duckdb.CatalogException):
        apply_migrations(conn, tmp_path)
    assert "a" in table_names(conn)
    assert "b" not in table_names(conn)
    assert conn.execute("SELECT version FROM schema_migrations").fetchall() == [("001_ok.sql",)]


def test_corpus_rejects_unknown_fulltext_status():
    conn = duckdb.connect(":memory:")
    apply_migrations(conn)
    conn.execute("INSERT INTO corpus (arxiv_id, subtopic) VALUES ('2306.00978', 'llm_weight_only')")
    assert conn.execute("SELECT fulltext_status FROM corpus").fetchall() == [("todo",)]
    with pytest.raises(duckdb.ConstraintException):
        conn.execute("UPDATE corpus SET fulltext_status = 'pdf'")
