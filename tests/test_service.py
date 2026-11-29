from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest

from paperbase.config import Settings
from paperbase.contract import EnsureFulltextRequest, SearchPapersRequest
from paperbase.db.migrate import apply_migrations
from paperbase.service import AbstractCorpus, PaperbaseService

# (arxiv_id, title, submitted_date, version_count, primary_category); paper i <-> query "query i"
PAPERS = [
    ("2306.00978", "AWQ: Activation-aware\n  Weight Quantization", date(2023, 6, 1), 5, "cs.CL"),
    ("1712.05877", "Quantization and Training of NNs", date(2017, 12, 15), 1, "cs.LG"),
    ("cs/0101001", "An old-style identifier paper", date(2001, 1, 1), 2, "cs.LG"),
]
CATEGORIES = [
    ("2306.00978", "cs.CL", True),
    ("2306.00978", "cs.LG", False),
    ("1712.05877", "cs.LG", True),
    ("cs/0101001", "cs.LG", True),
    ("cs/0101001", "stat.ML", False),
]
AUTHORS = [(1, "Ji Lin", "ji lin"), (2, "Song Han", "song han"), (3, "Benoit Jacob", "b j")]
# Out of position order on purpose: position, not insertion order, must set the author order.
PAPER_AUTHORS = [("2306.00978", 2, 1), ("2306.00978", 1, 0), ("1712.05877", 3, 0)]


def unit(i: int) -> np.ndarray:
    vec = np.zeros(1024, dtype=np.float32)
    vec[i] = 1.0
    return vec


class FakeEncoder:
    """Query "query i" points at paper i in both channels: dense = e_i, sparse = token i."""

    def encode(self, sentences, return_dense, return_sparse):
        i = int(sentences[0].split()[-1])
        return {"dense_vecs": np.array([unit(i)]), "lexical_weights": [{str(i): 1.0}]}

    def compute_lexical_matching_score(self, lexical_weights_1, lexical_weights_2):
        return sum(w * lexical_weights_2.get(t, 0.0) for t, w in lexical_weights_1.items())


@pytest.fixture
def service():
    conn = duckdb.connect(":memory:")
    apply_migrations(conn)
    insert_papers = "INSERT INTO papers (arxiv_id, title, submitted_date, version_count, primary_category) VALUES (?, ?, ?, ?, ?)"
    conn.executemany(insert_papers, PAPERS)
    conn.execute("UPDATE papers SET abstract = '  Abstract of' || chr(10) || arxiv_id || '.'")
    conn.executemany("INSERT INTO paper_categories VALUES (?, ?, ?)", CATEGORIES)
    conn.executemany("INSERT INTO authors VALUES (?, ?, ?)", AUTHORS)
    conn.executemany("INSERT INTO paper_authors VALUES (?, ?, ?)", PAPER_AUTHORS)
    conn.execute("INSERT INTO paper_local (arxiv_id, ocr_done) VALUES ('2306.00978', TRUE)")
    embeddings = pd.DataFrame(  # noqa: F841 -- read by name in the SQL below
        {
            "arxiv_id": [p[0] for p in PAPERS],
            "dense_vec": [unit(i).tolist() for i in range(len(PAPERS))],
            "sparse_weights": [{i: 1.0} for i in range(len(PAPERS))],
        }
    )
    insert_embeddings = "INSERT INTO abstract_embeddings (arxiv_id, dense_vec, sparse_weights) SELECT * FROM embeddings"
    conn.execute(insert_embeddings)
    settings = Settings(search_categories=["cs.LG", "cs.CL"])
    corpus = AbstractCorpus.load(conn, settings.search_categories)
    return PaperbaseService(conn, settings, FakeEncoder(), corpus)


def search_ids(service, **kwargs) -> list[str]:
    return [hit.paper.arxiv_id for hit in service.search_papers(SearchPapersRequest(**kwargs))]


def test_get_paper_builds_a_full_reference(service):
    paper = service.get_paper("2306.00978")
    assert paper.title == "AWQ: Activation-aware Weight Quantization"
    assert paper.authors == ["Ji Lin", "Song Han"]
    assert paper.categories == ["cs.CL", "cs.LG"]
    assert paper.published == date(2023, 6, 1)
    assert paper.version == "v5"
    assert paper.abs_url == "https://arxiv.org/abs/2306.00978v5"


def test_get_paper_old_style_id_and_unknown_id(service):
    old = service.get_paper("cs/0101001")
    assert (old.categories, old.authors) == (["cs.LG", "stat.ML"], [])
    assert service.get_paper("9999.99999") is None


def test_search_ranks_the_matching_paper_first(service):
    hits = service.search_papers(SearchPapersRequest(query="query 1"))
    assert hits[0].paper.arxiv_id == "1712.05877"
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score > hits[1].score
    assert hits[0].abstract == "Abstract of 1712.05877."
    status = {h.paper.arxiv_id: h.fulltext_status for h in hits}
    assert (status["2306.00978"], status["1712.05877"]) == ("available", "none")


def test_search_top_k(service):
    assert len(search_ids(service, query="query 0", top_k=2)) == 2


def test_search_filters(service):
    assert search_ids(service, query="query 1", categories=["stat.ML"]) == ["cs/0101001"]
    assert search_ids(service, query="query 1", published_after=date(2020, 1, 1)) == ["2306.00978"]
    after, before = date(2002, 1, 1), date(2018, 1, 1)
    window = search_ids(service, query="query 0", published_after=after, published_before=before)
    assert window == ["1712.05877"]
    assert search_ids(service, query="query 0", categories=["q-bio.GN"]) == []


def test_health(service):
    health = service.health()
    assert (health.status, health.contract_version) == ("ok", "0.2")
    assert (health.n_papers_indexed, health.n_chunks_indexed) == (0, 0)
    assert (health.embed_model, health.chunker_version) == ("BAAI/bge-m3", "c1")


def test_fulltext_not_implemented_yet(service):
    with pytest.raises(NotImplementedError):
        service.ensure_fulltext(EnsureFulltextRequest(arxiv_ids=["2306.00978"]))
