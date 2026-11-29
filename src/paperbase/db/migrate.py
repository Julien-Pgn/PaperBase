"""Apply the numbered SQL files in migrations/ to a DuckDB database, each exactly once.

Applied files are recorded in schema_migrations, so rerunning is a no-op. Never edit a file
that has already been applied: add a new numbered file instead.

Usage:
    python -m paperbase.db.migrate --db data/arxiv_metadata.duckdb
"""

import argparse
from pathlib import Path

import duckdb

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def apply_migrations(
    conn: duckdb.DuckDBPyConnection, migrations_dir: Path = MIGRATIONS_DIR
) -> list[str]:
    """Apply pending migrations in filename order; return the names of those applied now."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    VARCHAR PRIMARY KEY,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    newly_applied = []
    for sql_file in sorted(migrations_dir.glob("*.sql")):
        if sql_file.name in applied:
            continue
        # One transaction per file: a failing migration leaves neither tables nor ledger row.
        conn.begin()
        try:
            conn.execute(sql_file.read_text())
            conn.execute("INSERT INTO schema_migrations (version) VALUES (?)", [sql_file.name])
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        newly_applied.append(sql_file.name)
    return newly_applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply pending DuckDB schema migrations.")
    parser.add_argument("--db", type=Path, required=True, help="DuckDB database file.")
    args = parser.parse_args()

    conn = duckdb.connect(str(args.db))
    try:
        newly_applied = apply_migrations(conn)
    finally:
        conn.close()
    print(f"Applied {len(newly_applied)} migration(s): {newly_applied or 'none (up to date)'}")


if __name__ == "__main__":
    main()
