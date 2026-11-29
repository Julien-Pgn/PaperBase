import json

import duckdb
import pytest

from paperbase.db.migrate import apply_migrations
from paperbase.ingestion.authors import rebuild_authors

SNAPSHOT = [
    {"id": "2306.00978", "update_date": "2023-06-01", "authors_parsed": [["Old", "Version", ""]]},
    {
        "id": "2306.00978",
        "update_date": "2024-07-18",
        "authors_parsed": [["Lin", "Ji", ""], ["Han", "Song", ""], ["Smith", "John", "Jr", "MIT"]],
    },
    {
        "id": "1712.05877",
        "update_date": "2017-12-15",
        "authors_parsed": [["Han", "Song", ""], ["CMS Collaboration", "", ""]],
    },
    {"id": "9999.00001", "update_date": "2020-01-01", "authors_parsed": [["Not", "InDb", ""]]},
]


@pytest.fixture
def conn():
    conn = duckdb.connect(":memory:")
    apply_migrations(conn)
    conn.execute("INSERT INTO papers (arxiv_id) VALUES ('2306.00978'), ('1712.05877')")
    # Scrambled rows as left by the original build: they must all be replaced.
    conn.execute("INSERT INTO authors VALUES (1, 'Han Song', 'han song'), (2, 'Lin Ji', 'lin ji')")
    conn.execute("INSERT INTO paper_authors VALUES ('2306.00978', 1, 1), ('2306.00978', 2, 2)")
    return conn


def write_snapshot(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def authors_of(conn, arxiv_id):
    query = "SELECT a.name_raw FROM paper_authors pa JOIN authors a USING (author_id) WHERE pa.arxiv_id = ? ORDER BY pa.position"
    return [row[0] for row in conn.execute(query, [arxiv_id]).fetchall()]


def test_rebuild_fixes_order_name_format_and_affiliation(conn, tmp_path):
    n_rows = rebuild_authors(conn, write_snapshot(tmp_path / "snap.json", SNAPSHOT))
    assert n_rows == 5
    assert authors_of(conn, "2306.00978") == ["Ji Lin", "Song Han", "John Smith Jr"]
    assert authors_of(conn, "1712.05877") == ["Song Han", "CMS Collaboration"]


def test_rebuild_deduplicates_authors_and_ignores_papers_outside_the_db(conn, tmp_path):
    rebuild_authors(conn, write_snapshot(tmp_path / "snap.json", SNAPSHOT))
    names = [row[0] for row in conn.execute("SELECT name_normalized FROM authors").fetchall()]
    assert sorted(names) == ["cms collaboration", "ji lin", "john smith jr", "song han"]


def test_most_frequent_spelling_wins(conn, tmp_path):
    accented, plain = ["Milojević", "Aleksa", ""], ["Milojevic", "Aleksa", ""]
    records = [
        {"id": "2306.00978", "update_date": "2024-01-01", "authors_parsed": [accented]},
        {"id": "1712.05877", "update_date": "2024-01-01", "authors_parsed": [accented, plain]},
    ]
    rebuild_authors(conn, write_snapshot(tmp_path / "snap.json", records))
    assert authors_of(conn, "1712.05877") == ["Aleksa Milojević", "Aleksa Milojević"]


def test_rebuild_is_idempotent(conn, tmp_path):
    snapshot = write_snapshot(tmp_path / "snap.json", SNAPSHOT)
    rebuild_authors(conn, snapshot)
    assert rebuild_authors(conn, snapshot) == 5
    assert authors_of(conn, "2306.00978") == ["Ji Lin", "Song Han", "John Smith Jr"]


def test_incomplete_snapshot_is_refused_and_leaves_tables_untouched(conn, tmp_path):
    snapshot = write_snapshot(tmp_path / "snap.json", SNAPSHOT[2:])
    with pytest.raises(ValueError, match="1 papers are missing"):
        rebuild_authors(conn, snapshot)
    assert authors_of(conn, "2306.00978") == ["Han Song", "Lin Ji"]
