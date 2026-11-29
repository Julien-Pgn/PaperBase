from datetime import date

import duckdb
from fastapi.testclient import TestClient

from paperbase.api import create_app
from paperbase.contract import CONTRACT_VERSION, HealthResponse, PaperHit, PaperRef

REF = PaperRef(
    arxiv_id="2306.00978",
    version="v5",
    title="AWQ",
    authors=["Ji Lin"],
    published=date(2023, 6, 1),
    categories=["cs.CL"],
    abs_url="https://arxiv.org/abs/2306.00978v5",
)


class FakeService:
    def health(self):
        return HealthResponse(
            status="ok",
            contract_version=CONTRACT_VERSION,
            n_papers_indexed=0,
            n_chunks_indexed=0,
            embed_model="fake",
            chunker_version="c1",
        )

    def search_papers(self, req):
        return [PaperHit(paper=REF, abstract="...", score=0.1, rank=1, fulltext_status="none")]

    def get_paper(self, arxiv_id):
        if arxiv_id == "boom":
            raise RuntimeError("unexpected")
        return REF.model_copy(update={"arxiv_id": arxiv_id}) if arxiv_id != "9999.99999" else None

    def ensure_fulltext(self, req):
        raise NotImplementedError("later phase")

    def retrieve_chunks(self, req):
        raise NotImplementedError("later phase")


def client(factory=FakeService) -> TestClient:
    return TestClient(create_app(factory), raise_server_exceptions=False)


def test_health_and_search():
    with client() as c:
        assert c.get("/health").json()["contract_version"] == CONTRACT_VERSION
        hits = c.post("/papers/search", json={"query": "quantization"}).json()
        assert hits[0]["paper"]["published"] == "2023-06-01"


def test_validation_error_is_a_422_with_a_pydantic_list():
    with client() as c:
        response = c.post("/papers/search", json={"query": "ab"})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "query"]


def test_get_paper_found_missing_and_old_style_id():
    with client() as c:
        assert c.get("/papers/2306.00978").json()["arxiv_id"] == "2306.00978"
        assert c.get("/papers/hep-th/9901001").json()["arxiv_id"] == "hep-th/9901001"
        missing = c.get("/papers/9999.99999")
        expected = {"detail": "Paper not found: 9999.99999"}
        assert (missing.status_code, missing.json()) == (404, expected)


def test_not_implemented_and_internal_error_are_json():
    with client() as c:
        response = c.post("/chunks/retrieve", json={"query": "quantization"})
        assert (response.status_code, response.json()) == (501, {"detail": "later phase"})
        crash = c.get("/papers/boom")
        assert (crash.status_code, crash.json()) == (500, {"detail": "Internal server error"})


def test_locked_database_gives_503():
    def locked():
        raise duckdb.IOException("Could not set lock on file")

    with client(locked) as c:
        response = c.get("/health")
        assert response.status_code == 503
        assert isinstance(response.json()["detail"], str)
