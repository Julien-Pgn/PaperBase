"""PaperBase <-> CoursePilot contract: exact copy of docs/CONTRACT.md section 2.

Do not edit here first: change docs/CONTRACT.md (with Jul's approval), then copy it.
tests/test_contract.py fails if the two drift apart.
"""

from datetime import date, datetime
from typing import Literal, Protocol
from pydantic import BaseModel, Field

CONTRACT_VERSION = "0.2"

ExtractionMethod = Literal["arxiv_html", "existing_ocr", "pdf_ocr", "pdf_text"]
FulltextStatus = Literal["none", "available", "chunked", "indexed", "failed"]
RetrievalMode = Literal["dense", "sparse", "hybrid"]


class PaperRef(BaseModel):
    """Everything needed to cite a paper and verify that it exists."""
    arxiv_id: str                    # without version, e.g. "2306.00978"
    version: str | None = None       # e.g. "v2"; None if unknown
    title: str
    authors: list[str]
    published: date                  # v1 submission date (arXiv versions[0].created)
    categories: list[str]
    abs_url: str                     # https://arxiv.org/abs/<id><version>


class PaperHit(BaseModel):
    paper: PaperRef
    abstract: str
    score: float                     # fused RRF score, only comparable within one query
    rank: int                        # 1 = best
    fulltext_status: FulltextStatus


class SearchPapersRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=100, ge=1, le=200)
    categories: list[str] | None = None
    published_after: date | None = None
    published_before: date | None = None


class EnsureFulltextRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1, max_length=100)
    allow_download: bool = True      # False = only reuse what is already cached
    max_new_papers: int = Field(default=20, ge=0, le=100)  # max papers newly processed per call


class EnsureFulltextResult(BaseModel):
    arxiv_id: str
    status: Literal["already_indexed", "indexed", "skipped_budget", "unavailable", "failed"]
    extraction_method: ExtractionMethod | None = None
    n_chunks: int = 0
    error: str | None = None


class EvidenceChunk(BaseModel):
    chunk_id: str                    # stable, see section 3 of CONTRACT.md
    paper: PaperRef
    section_path: list[str]          # e.g. ["3 Method", "3.2 Activation-aware scaling"]
    text: str
    char_start: int                  # offsets in the paper full text
    char_end: int
    extraction_method: ExtractionMethod
    score: float
    rank: int
    retrieval_mode: RetrievalMode
    source_url: str                  # arXiv HTML URL (with section anchor when possible) or PDF URL


class RetrieveChunksRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    arxiv_ids: list[str] | None = Field(default=None, max_length=200)  # restrict retrieval to these papers
    top_k: int = Field(default=20, ge=1, le=50)
    mode: RetrievalMode = "hybrid"


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    contract_version: str
    n_papers_indexed: int
    n_chunks_indexed: int
    embed_model: str
    chunker_version: str


class PaperbaseAPI(Protocol):
    def health(self) -> HealthResponse: ...
    def search_papers(self, req: SearchPapersRequest) -> list[PaperHit]: ...
    def ensure_fulltext(self, req: EnsureFulltextRequest) -> list[EnsureFulltextResult]: ...
    def retrieve_chunks(self, req: RetrieveChunksRequest) -> list[EvidenceChunk]: ...
    def get_paper(self, arxiv_id: str) -> PaperRef | None: ...   # None = the paper does not exist
