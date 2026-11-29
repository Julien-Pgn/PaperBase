import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from paperbase import contract
from paperbase.contract import (
    EnsureFulltextRequest,
    PaperHit,
    PaperRef,
    RetrieveChunksRequest,
    SearchPapersRequest,
)

REPO_ROOT = Path(__file__).parents[1]


def test_contract_py_is_an_exact_copy_of_contract_md():
    markdown = (REPO_ROOT / "docs" / "CONTRACT.md").read_text()
    block = re.search(r"## 2\..*?```python\n(.*?)```", markdown, re.S).group(1)
    assert block in Path(contract.__file__).read_text()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "ab"},
        {"query": "x" * 501},
        {"query": "quantization", "top_k": 0},
        {"query": "quantization", "top_k": 201},
    ],
)
def test_search_request_bounds(kwargs):
    with pytest.raises(ValidationError):
        SearchPapersRequest(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arxiv_ids": []},
        {"arxiv_ids": [f"2306.{i:05d}" for i in range(101)]},
        {"arxiv_ids": ["2306.00978"], "max_new_papers": 101},
        {"arxiv_ids": ["2306.00978"], "max_new_papers": -1},
    ],
)
def test_ensure_fulltext_request_bounds(kwargs):
    with pytest.raises(ValidationError):
        EnsureFulltextRequest(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "quantization", "mode": "bm25"},
        {"query": "quantization", "top_k": 51},
        {"query": "quantization", "arxiv_ids": [f"2306.{i:05d}" for i in range(201)]},
    ],
)
def test_retrieve_request_bounds(kwargs):
    with pytest.raises(ValidationError):
        RetrieveChunksRequest(**kwargs)


def test_request_defaults():
    assert SearchPapersRequest(query="quantization").top_k == 100
    fulltext = EnsureFulltextRequest(arxiv_ids=["2306.00978"])
    assert (fulltext.allow_download, fulltext.max_new_papers) == (True, 20)
    retrieve = RetrieveChunksRequest(query="quantization")
    assert (retrieve.top_k, retrieve.mode, retrieve.arxiv_ids) == (20, "hybrid", None)


def test_paper_hit_json_round_trip():
    ref = PaperRef(
        arxiv_id="2306.00978",
        version="v5",
        title="AWQ",
        authors=["Ji Lin"],
        published=date(2023, 6, 1),
        categories=["cs.CL"],
        abs_url="https://arxiv.org/abs/2306.00978v5",
    )
    hit = PaperHit(paper=ref, abstract="...", score=0.03, rank=1, fulltext_status="none")
    payload = hit.model_dump_json()
    assert '"published":"2023-06-01"' in payload
    assert PaperHit.model_validate_json(payload) == hit
