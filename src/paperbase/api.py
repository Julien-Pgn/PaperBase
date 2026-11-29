"""FastAPI transport for PaperbaseAPI: the routes of docs/CONTRACT.md section 4.

Run: uvicorn --factory paperbase.api:create_app --host 0.0.0.0 --port 8100
(or ./run_container.sh api). The server owns the only read-write DuckDB connection, so batch
scripts must not run while it is up.
"""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from paperbase.config import Settings
from paperbase.contract import (
    CONTRACT_VERSION,
    EnsureFulltextRequest,
    EnsureFulltextResult,
    EvidenceChunk,
    HealthResponse,
    PaperbaseAPI,
    PaperHit,
    PaperRef,
    RetrieveChunksRequest,
    SearchPapersRequest,
)
from paperbase.service import PaperbaseService

log = logging.getLogger(__name__)


def create_app(service_factory: Callable[[], PaperbaseAPI] | None = None) -> FastAPI:
    """Build the app; the service (real one by default, ~90 s) is created at startup."""
    build_service = service_factory or (lambda: PaperbaseService.from_settings(Settings()))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = None
        try:
            app.state.service = build_service()
        except duckdb.IOException:
            log.exception("DuckDB is held by another process: every route answers 503.")
        yield
        if isinstance(app.state.service, PaperbaseService):
            app.state.service.close()

    app = FastAPI(title="PaperBase", version=CONTRACT_VERSION, lifespan=lifespan)

    def get_service(request: Request) -> PaperbaseAPI:
        if request.app.state.service is None:
            raise HTTPException(503, "PaperBase is busy: a batch job holds the database. Retry.")
        return request.app.state.service

    Service = Annotated[PaperbaseAPI, Depends(get_service)]

    @app.exception_handler(NotImplementedError)
    async def not_implemented(request: Request, exc: NotImplementedError) -> JSONResponse:
        return JSONResponse(status_code=501, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        log.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/health")
    def health(service: Service) -> HealthResponse:
        return service.health()

    @app.post("/papers/search")
    def search_papers(req: SearchPapersRequest, service: Service) -> list[PaperHit]:
        return service.search_papers(req)

    @app.post("/papers/fulltext")
    def ensure_fulltext(req: EnsureFulltextRequest, service: Service) -> list[EnsureFulltextResult]:
        return service.ensure_fulltext(req)

    @app.post("/chunks/retrieve")
    def retrieve_chunks(req: RetrieveChunksRequest, service: Service) -> list[EvidenceChunk]:
        return service.retrieve_chunks(req)

    # ":path" because pre-2007 arXiv ids contain a slash (e.g. "hep-th/9901001").
    @app.get("/papers/{arxiv_id:path}")
    def get_paper(arxiv_id: str, service: Service) -> PaperRef:
        paper = service.get_paper(arxiv_id)
        if paper is None:
            raise HTTPException(404, f"Paper not found: {arxiv_id}")
        return paper

    return app
