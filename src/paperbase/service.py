"""PaperbaseService: the in-process implementation of contract.PaperbaseAPI.

Sprint 1 Phase 1 implements health, get_paper and search_papers; ensure_fulltext and
retrieve_chunks raise NotImplementedError until their phases.
"""

import threading
from dataclasses import dataclass, field
from typing import Protocol

import duckdb
import numpy as np

from paperbase.config import Settings
from paperbase.contract import (
    CONTRACT_VERSION,
    EnsureFulltextRequest,
    EnsureFulltextResult,
    EvidenceChunk,
    FulltextStatus,
    HealthResponse,
    PaperHit,
    PaperRef,
    RetrieveChunksRequest,
    SearchPapersRequest,
)
from paperbase.retrieval.embed import load_corpus_slice, load_model
from paperbase.retrieval.hybrid_search import dense_scores, rrf_fuse, sparse_scores

# The CTEs restrict paper_authors (14.7M rows) to the wanted ids before joining: a correlated
# subquery per paper scanned the whole table (~1 s per call vs ~30-130 ms).
PAPER_ROWS_SQL = """
WITH wanted AS (SELECT unnest($ids::VARCHAR[]) AS arxiv_id),
au AS (
    SELECT pa.arxiv_id, list(a.name_raw ORDER BY pa.position) AS authors
    FROM paper_authors pa JOIN authors a USING (author_id)
    WHERE pa.arxiv_id IN (SELECT arxiv_id FROM wanted)
    GROUP BY pa.arxiv_id
),
ca AS (
    SELECT arxiv_id, list(category ORDER BY is_primary DESC, category) AS categories
    FROM paper_categories
    WHERE arxiv_id IN (SELECT arxiv_id FROM wanted)
    GROUP BY arxiv_id
)
SELECT p.arxiv_id, p.title, p.abstract, p.submitted_date, p.version_count,
       coalesce(au.authors, []), coalesce(ca.categories, []), coalesce(pl.ocr_done, FALSE)
FROM papers p
LEFT JOIN au USING (arxiv_id)
LEFT JOIN ca USING (arxiv_id)
LEFT JOIN paper_local pl USING (arxiv_id)
WHERE p.arxiv_id IN (SELECT arxiv_id FROM wanted)
"""

FILTER_SQL = """
SELECT p.arxiv_id FROM papers p
WHERE ($after::DATE IS NULL OR p.submitted_date >= $after::DATE)
  AND ($before::DATE IS NULL OR p.submitted_date <= $before::DATE)
  AND ($categories::VARCHAR[] IS NULL OR EXISTS (
        SELECT 1 FROM paper_categories pc
        WHERE pc.arxiv_id = p.arxiv_id AND list_contains($categories::VARCHAR[], pc.category)))
"""


class QueryEncoder(Protocol):
    """The two BGEM3FlagModel methods the service uses (faked in tests)."""

    def encode(self, sentences: list[str], return_dense: bool, return_sparse: bool) -> dict: ...

    def compute_lexical_matching_score(
        self, lexical_weights_1: dict, lexical_weights_2: dict
    ) -> float: ...


@dataclass
class AbstractCorpus:
    """Abstract embeddings held in RAM for brute-force hybrid search over the whole slice."""

    arxiv_ids: list[str]
    dense: np.ndarray  # (n_papers, 1024) float32, L2-normalized by BGE-M3
    sparse: list[dict[int, float]]
    position: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.position = {arxiv_id: i for i, arxiv_id in enumerate(self.arxiv_ids)}

    @classmethod
    def load(cls, conn: duckdb.DuckDBPyConnection, categories: list[str]) -> "AbstractCorpus":
        df = load_corpus_slice(conn, categories)
        dense = np.array(df["dense_vec"].tolist(), dtype=np.float32)
        return cls(df["arxiv_id"].tolist(), dense, df["sparse_weights"].tolist())


@dataclass
class PaperRecord:
    ref: PaperRef
    abstract: str
    fulltext_status: FulltextStatus


class PaperbaseService:
    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        settings: Settings,
        encoder: QueryEncoder,
        corpus: AbstractCorpus,
    ) -> None:
        self._conn = conn
        self._settings = settings
        self._encoder = encoder
        self._corpus = corpus
        # FastAPI runs sync routes in a thread pool, but a DuckDB connection and the GPU
        # encoder must not be used by two threads at once.
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> "PaperbaseService":
        """Open the single read-write DuckDB connection, load abstracts (~90 s) and BGE-M3."""
        conn = duckdb.connect(str(settings.db_path))
        corpus = AbstractCorpus.load(conn, settings.search_categories)
        return cls(conn, settings, load_model(settings.embed_device), corpus)

    def close(self) -> None:
        self._conn.close()

    def health(self) -> HealthResponse:
        with self._lock:
            query = "SELECT count(DISTINCT arxiv_id), count(*) FROM chunks"
            n_papers, n_chunks = self._conn.execute(query).fetchall()[0]
        return HealthResponse(
            status="ok",
            contract_version=CONTRACT_VERSION,
            n_papers_indexed=n_papers,
            n_chunks_indexed=n_chunks,
            embed_model=self._settings.embed_model,
            chunker_version=self._settings.chunker_version,
        )

    def get_paper(self, arxiv_id: str) -> PaperRef | None:
        with self._lock:
            records = self._paper_records([arxiv_id])
        return records[arxiv_id].ref if arxiv_id in records else None

    def search_papers(self, req: SearchPapersRequest) -> list[PaperHit]:
        with self._lock:
            candidates = self._filtered_positions(req)
            if candidates is not None and len(candidates) == 0:
                return []
            corpus = self._corpus
            dense = corpus.dense if candidates is None else corpus.dense[candidates]
            sparse = corpus.sparse if candidates is None else [corpus.sparse[i] for i in candidates]

            out = self._encoder.encode([req.query], return_dense=True, return_sparse=True)
            d_scores = dense_scores(out["dense_vecs"][0], dense)
            s_scores = sparse_scores(
                out["lexical_weights"][0], sparse, self._encoder.compute_lexical_matching_score
            )
            fused = rrf_fuse(d_scores, s_scores, k=self._settings.rrf_k)

            top = np.argsort(-fused)[: req.top_k]
            positions = top if candidates is None else candidates[top]
            arxiv_ids = [corpus.arxiv_ids[p] for p in positions]
            records = self._paper_records(arxiv_ids)
        return [
            PaperHit(
                paper=records[arxiv_id].ref,
                abstract=records[arxiv_id].abstract,
                score=float(fused[i]),
                rank=rank,
                fulltext_status=records[arxiv_id].fulltext_status,
            )
            for rank, (arxiv_id, i) in enumerate(zip(arxiv_ids, top, strict=True), start=1)
        ]

    def ensure_fulltext(self, req: EnsureFulltextRequest) -> list[EnsureFulltextResult]:
        raise NotImplementedError("ensure_fulltext arrives in Sprint 1 Phase 3")

    def retrieve_chunks(self, req: RetrieveChunksRequest) -> list[EvidenceChunk]:
        raise NotImplementedError("retrieve_chunks arrives in Sprint 1 Phase 7")

    def _filtered_positions(self, req: SearchPapersRequest) -> np.ndarray | None:
        """Corpus positions passing the request filters, or None when there is no filter."""
        if not req.categories and req.published_after is None and req.published_before is None:
            return None
        params = {
            "after": req.published_after,
            "before": req.published_before,
            "categories": req.categories or None,
        }
        rows = self._conn.execute(FILTER_SQL, params).fetchall()
        position = self._corpus.position
        return np.array(sorted(position[r[0]] for r in rows if r[0] in position), dtype=np.int64)

    def _paper_records(self, arxiv_ids: list[str]) -> dict[str, PaperRecord]:
        rows = self._conn.execute(PAPER_ROWS_SQL, {"ids": arxiv_ids}).fetchall()
        records = {}
        for arxiv_id, title, abstract, submitted, n_versions, authors, categories, ocr_done in rows:
            # Latest version known in the Kaggle snapshot; the indexed text may carry its own.
            version = f"v{n_versions}" if n_versions else None
            ref = PaperRef(
                arxiv_id=arxiv_id,
                version=version,
                title=" ".join(title.split()),
                authors=authors,
                published=submitted,
                categories=categories,
                abs_url=f"https://arxiv.org/abs/{arxiv_id}{version or ''}",
            )
            # Until document_index_state exists (Phase 6), on-disk OCR is the only full text.
            status: FulltextStatus = "available" if ocr_done else "none"
            records[arxiv_id] = PaperRecord(ref, " ".join(abstract.split()), status)
        return records
