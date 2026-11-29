"""Rebuild `authors` and `paper_authors` from a Kaggle arXiv metadata snapshot.

Fixes two bugs of the original build in notebooks/db_build.ipynb:
- names were stored as "Last First" (Kaggle `authors_parsed` order) with the affiliation glued on;
  they are now "First Last Suffix";
- `position` came from ROW_NUMBER() without ORDER BY, which SQL does not guarantee to follow the
  list order (415k papers had misplaced authors); it is now the list index itself.

Authors are still deduplicated on lower(strip_accents(name)), so homonyms share one author_id
(known limitation, decision of 2026-04-30).

Usage:
    python -m paperbase.ingestion.authors --db data/arxiv_metadata.duckdb \
        --snapshot data/raw/arxiv-metadata-oai-snapshot.json
"""

import argparse
from pathlib import Path

import duckdb

# authors_parsed entries are [last, first, suffix, affiliation...]; only the first three are a name.
SNAPSHOT_AUTHORS_SQL = """
CREATE OR REPLACE TEMP TABLE snapshot_authors AS
WITH snap AS (
    SELECT id AS arxiv_id, authors_parsed
    FROM read_json($snapshot, format = 'newline_delimited',
                   columns = {'id': 'VARCHAR', 'authors_parsed': 'VARCHAR[][]', 'update_date': 'VARCHAR'})
    WHERE id IN (SELECT arxiv_id FROM papers)
    QUALIFY row_number() OVER (PARTITION BY id ORDER BY update_date DESC) = 1
),
exploded AS (
    SELECT arxiv_id, generate_subscripts(authors_parsed, 1) AS position, unnest(authors_parsed) AS parts
    FROM snap
),
named AS (
    SELECT arxiv_id, position,
           array_to_string(list_filter(list_transform([parts[2], parts[1], parts[3]],
                                                      lambda x: trim(coalesce(x, ''))),
                                       lambda x: x <> ''), ' ') AS name
    FROM exploded
)
SELECT arxiv_id, position, name, lower(strip_accents(name)) AS name_normalized
FROM named
WHERE name <> ''
"""


def rebuild_authors(conn: duckdb.DuckDBPyConnection, snapshot: Path) -> int:
    """Replace both tables from `snapshot`; return the number of paper_authors rows written.

    Refuses to run if some paper of `papers` is absent from the snapshot: rebuilding would
    silently drop its authors. Everything happens in one transaction.
    """
    conn.execute(SNAPSHOT_AUTHORS_SQL, {"snapshot": str(snapshot)})
    missing = "SELECT count(*) FROM papers ANTI JOIN snapshot_authors USING (arxiv_id)"
    n_missing = conn.execute(missing).fetchall()[0][0]
    if n_missing:
        raise ValueError(f"{n_missing} papers are missing from {snapshot}: use a newer snapshot.")

    conn.begin()
    try:
        conn.execute("DELETE FROM paper_authors")
        conn.execute("DELETE FROM authors")
        conn.execute("""
            INSERT INTO authors (author_id, name_raw, name_normalized)
            -- mode(): the most frequent spelling, so "Milojević" beats a stray "Milojevic"
            SELECT row_number() OVER (ORDER BY name_normalized), mode(name), name_normalized
            FROM snapshot_authors
            GROUP BY name_normalized
        """)
        conn.execute("""
            INSERT INTO paper_authors (arxiv_id, author_id, position)
            SELECT s.arxiv_id, a.author_id, s.position
            FROM snapshot_authors s JOIN authors a USING (name_normalized)
        """)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return conn.execute("SELECT count(*) FROM paper_authors").fetchall()[0][0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild authors/paper_authors from Kaggle.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True, help="Kaggle JSONL snapshot.")
    args = parser.parse_args()

    conn = duckdb.connect(str(args.db))
    try:
        n_rows = rebuild_authors(conn, args.snapshot)
    finally:
        conn.close()
    print(f"Rebuilt authors: {n_rows} paper_authors rows.")


if __name__ == "__main__":
    main()
