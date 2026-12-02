# REPO.md — map of the PaperBase repository

PaperBase builds and serves the knowledge databases (paper metadata, full text, chunks,
vectors) that CoursePilot queries through `docs/CONTRACT.md`. Agents (LangGraph) live in
CoursePilot, not here. Update this file whenever a file is added, moved or removed.

## Data flow

```
Kaggle arXiv dump ──> DuckDB papers/authors/categories        (notebooks/db_build.ipynb)
                          │
                          ├─> abstract_embeddings (BGE-M3)      (scripts/embed_abstracts.py)
                          │
                          └─> topic_subset: hybrid search + LLM  (scripts/search_topic.py)
                                  │
                                  └─> [planned] arXiv HTML -> chunks (DuckDB) -> vectors (Qdrant)

DuckDB + abstract embeddings ──> PaperbaseService ──> FastAPI on :8100 ──> CoursePilot
                                 (service.py)         (api.py)
```

## Structure

```
├── LICENSE.txt
├── README.md                          <- Public project description and container usage.
├── PROJECT.md                         <- Working state: current phase, dated decisions log, risks, open questions.
├── ROADMAP.md                         <- Phase list with scope and status.
├── REPO.md                            <- This map.
├── CLAUDE.md                          <- Rules the coding agent must follow in this repo.
├── pyproject.toml                     <- Package metadata and optional dependency groups (never redeclare NGC-provided packages).
├── uv.lock                            <- Exact dependency versions resolved by uv.
├── .env.example                       <- Template of the .env file (API tokens).
├── Dockerfile                         <- Dev image paperbase:dev on top of NGC PyTorch 26.01.
├── run_container.sh                   <- Starts the dev container (shell / exec / jupyter / api) on network paperbase-net; api serves PaperBase on :8100.
├── run_vllm.sh                        <- Starts the vLLM server serving Chandra-OCR-2 (OCR batch only, takes the GPU).
├── run_topic_pipeline.sh              <- Chains fetch -> vLLM up -> OCR -> vLLM down for one topic, with retries.
├── ngc-26.01-pip-freeze.txt           <- Packages of the NGC base image, to check what is already installed.
├── vllm-v0.17.0-freeze.txt            <- Packages of the vLLM base image, same purpose.
├── coverage.xml                       <- Last pytest coverage report.
│
├── .github
│   └── workflows
│       └── ci.yaml                    <- CI: ruff lint + format check, mypy (non-blocking), pytest.
│
├── docs
│   ├── CONTRACT.md                    <- PaperBase <-> CoursePilot interface (models, rules, HTTP routes, golden-set format). Changes need Jul's approval.
│   ├── AUDIT.md                       <- Sprint 1 Phase 0 audit: what exists, debts, risks, decisions.
│   └── math-journal                   <- Personal math study notes (not code).
│
├── src
│   └── paperbase                      <- The Python package.
│       ├── contract.py                <- Verbatim copy of docs/CONTRACT.md section 2: the Pydantic models and the PaperbaseAPI protocol.
│       ├── config.py                  <- Settings: paths, Qdrant URL, model names, limits, read from PAPERBASE_* environment variables.
│       ├── service.py                 <- PaperbaseService: implements the contract over DuckDB + in-RAM abstract embeddings (health, get_paper, search_papers so far).
│       ├── api.py                     <- FastAPI app exposing the service on the contract's HTTP routes (create_app factory).
│       │
│       ├── db
│       │   ├── migrate.py             <- Applies the numbered SQL files in migrations/ once each, recorded in schema_migrations.
│       │   └── migrations
│       │       └── 001_baseline.sql   <- The DuckDB schema as it exists in data/arxiv_metadata.duckdb (rebuilds an empty DB).
│       │
│       ├── retrieval
│       │   ├── hybrid_search.py       <- Pure scoring: dense dot product, sparse lexical score, RRF fusion, recall-based top-k.
│       │   ├── embed.py               <- BGE-M3 loading, batched embedding, and abstract-embedding reads/writes in DuckDB.
│       │   └── classify.py            <- Qwen2.5-7B relevance classifier: prompt building, model call, yes/no parsing.
│       │
│       ├── ingestion
│       │   ├── fetch_files.py         <- Downloads arXiv PDFs and LaTeX sources (polite User-Agent, 3 s pause, retries).
│       │   ├── authors.py             <- Rebuilds authors / paper_authors from a Kaggle snapshot (true author order, "First Last").
│       │   └── extract_latex.py       <- Safely extracts LaTeX source tarballs (no current downstream consumer).
│       │
│       ├── ocr
│       │   └── modern
│       │       └── pipeline.py        <- Chandra-2 OCR via vLLM: PDF -> page images -> markdown/HTML/figures, DB updates.
│       │
│       └── extraction, llm, rag, utils <- Empty placeholder packages.
│
├── scripts                            <- Command-line entry points.
│   ├── embed_abstracts.py             <- Embeds the abstracts of chosen categories with BGE-M3 into abstract_embeddings (idempotent).
│   ├── search_topic.py                <- Ranks a category slice by hybrid search for a query, classifies the top-k with the LLM, writes topic_subset.
│   └── run_ocr.py                     <- OCRs the PDFs fetched for one --keyword and writes data/processed/{arxiv_id}/.
│
├── tests
│   ├── test_contract.py               <- contract.py matches docs/CONTRACT.md; request bounds, defaults, JSON round-trip.
│   ├── test_service.py                <- get_paper and search_papers (ranking, filters, top_k) on a temp DuckDB with a fake encoder.
│   ├── test_api.py                    <- HTTP routes with a fake service: 200/404/422/501/500/503 and their JSON bodies.
│   ├── test_authors.py                <- Author rebuild: order, name format, affiliation, spelling choice, idempotence, incomplete snapshot refused.
│   ├── test_migrations.py             <- Empty-DB rebuild, rerun no-op, existing data kept, failed migration rolled back.
│   ├── test_hybrid_search.py          <- Dense/sparse scoring, RRF, recall-based top-k.
│   ├── test_embed.py                  <- Batching and DuckDB round-trip of embeddings with a fake encoder.
│   ├── test_classify.py               <- Prompt construction and verdict parsing.
│   ├── test_fetch_files.py            <- Pure logic of the download helpers.
│   ├── test_extract_latex.py          <- Pure logic of the LaTeX extraction helpers.
│   ├── test_ocr_pipeline.py           <- Pure logic of the OCR helpers.
│   └── test_smoke.py                  <- Package imports.
│
├── notebooks                          <- Prototypes (exploration history, not production code).
│   ├── db_build.ipynb                 <- Phase 1: builds DuckDB from the Kaggle dump (tables, normalization, subsets).
│   ├── file_fetcher_build.ipynb       <- Prototype of fetch_files.py.
│   ├── exploration_chandra2.ipynb     <- Comparison of open-source OCR models, Chandra-2 first tests.
│   ├── ocr.ipynb                      <- Same exploration, earlier version.
│   ├── ocr_V1.ipynb                   <- First iteration of the OCR script.
│   ├── ocr_V2_indev.ipynb             <- Work in progress of V2.
│   ├── ocr_V2.ipynb                   <- OCR script V2 (keeps figures and raw HTML).
│   └── topic_retrieval.ipynb          <- BGE-M3 dense+sparse search, golden set, LLM classifier evaluation.
│
└── data                               <- Git-ignored (too large for GitHub).
    ├── arxiv_metadata.duckdb          <- Source of truth: metadata, abstract embeddings, topic subsets, local file state. Single writer at a time.
    ├── quantization_rubric.txt        <- Rubric used by the LLM classifier for the "quantization" topic.
    ├── raw
    │   ├── pdfs                       <- Downloaded PDFs.
    │   ├── sources                    <- Downloaded LaTeX tarballs.
    │   └── kagglehub                  <- Kaggle arXiv metadata snapshots (version 314 = latest, used for the author rebuild).
    ├── interim                        <- Extracted LaTeX trees, golden sets (quantization_golden_set_v2.parquet).
    ├── processed
    │   └── {arxiv_id}                 <- OCR output: markdown, raw HTML, figure crops.
    └── logs                           <- Run logs of every script.
```
