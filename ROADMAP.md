# Roadmap

PaperBase builds and serves the knowledge databases (metadata, full text, chunks, vectors).
CoursePilot (separate repo, separate session) is the agent layer and consumes PaperBase only
through `docs/CONTRACT.md`. LangChain / LangGraph belong to CoursePilot, not here.

## History (before Sprint 1)

| Phase | Scope | Status |
| ----- | ----- | ------ |
| 0   | Environment, repo, CI (workflow under `.github/workflows/`, Python 3.12) | done |
| 1   | Ingestion (Kaggle dump -> DuckDB, arXiv fetcher, LaTeX extraction) | done |
| 2   | Pipeline state tables (`pipeline_runs`, `paper_stage_state`) | skipped: never created (see `docs/AUDIT.md`); replaced by `document_index_state` in Sprint 1 |
| 3   | OCR corpus: Chandra-2 via vLLM | done (2,137 papers on disk, only 863 flagged in DB) |
| 3.5 | Topic retrieval: BGE-M3 hybrid search + Qwen2.5-7B classifier, topic "quantization" | done; first truly hybrid run 2026-11-18 (earlier runs were dense-only, sparse key bug) |

## Sprint 1 — PaperBase service over a curated 100-paper corpus (started 2026-11-18)

Deliverable: a service implementing `PaperbaseAPI` (`docs/CONTRACT.md`) with hybrid full-text
retrieval and verifiable citations over 100 curated "quantization" papers, measured on a golden set.
Every phase ends with a report + 3 interview questions, then waits for Jul's "go".

| Phase | Scope | Done when | Status |
| ----- | ----- | --------- | ------ |
| 0 | Audit (`docs/AUDIT.md`), versioned DuckDB migrations (`src/paperbase/db/`), repo map (`REPO.md`), plan in ROADMAP/PROJECT | migrations rebuild an empty DB identical to the live schema; plan validated | done |
| 1 | `contract.py` (exact copy of CONTRACT §2), `config.py` (pydantic-settings, `PAPERBASE_` prefix), `PaperbaseService` with real `health`, `get_paper`, `search_papers` (others raise `NotImplementedError`), FastAPI `api.py` on :8100 (routes of CONTRACT §4, server owns the single DuckDB connection), `./run_container.sh api` | contract model tests, `get_paper` on a temp DuckDB, routes via `TestClient` + fake service, all green without GPU/network | done (2026-11-29) |
| 2 | Corpus selection: 6 sub-topic queries (PROJECT.md 2026-11-29) -> top 1000 each -> union -> reuse existing `topic_subset` verdicts, classify only new papers -> quotas per sub-topic -> 100 papers | canary list recall measured and beats the single-query baseline (5/10 canaries outside top 5000) | todo |
| 3 | Full-text acquisition (`ensure_fulltext`, CONTRACT v0.2 rule 2): existing cache (`data/processed/`) -> `arxiv.org/html/{id}{v}` -> ar5iv -> else `needs_ocr` (Chandra-2 in offline async batch only; no PyMuPDF text extraction). HTML parser -> common `Document(arxiv_id, version, extraction_method, sections, full_text)` with section anchors. Polite UA, 1 req / 3 s, tenacity retries, timeouts, `max_new_papers`, `allow_download=False`, dedup on `arxiv_id`+`version` | tests on recorded HTML (no network); the 100 papers acquired or queued `needs_ocr` | todo |
| 4 | Golden set `eval/golden/v1.jsonl` (CONTRACT §5): ~40 questions, >= 5 `unanswerable`, labels = exact quotes. Agent drafts with quotes, Jul validates one by one. `scripts/validate_golden.py` | validator passes: format, categories, every quote found in its source text | todo |
| 5 | Section chunker `chunking/chunker.py` (pure): split at headings, never inside a table or equation, 512-1024 tokens, title + section path prefix, `chunker_version="c1"`. Notebook prototype on 5 real papers first (show 3 chunks) | tests: tables/equations intact, `char_start/char_end` match source, deterministic `chunk_id` | todo |
| 6 | Incremental index: migrations for `document_index_state` and the new `chunks` table (`chunker_version`, `run_id`, `text_hash`); Qdrant collection (dense 1024 cosine + BGE-M3 sparse, minimal payload, point id from `chunk_id`); `scripts/index_papers.py` (idempotent, file + stderr log, summary banner). Index 50 papers, check, then the rest | rerunning twice creates no duplicate; one failing paper does not stop the batch | todo |
| 7 | `retrieve_chunks` (dense / sparse / hybrid with client-side RRF, optional `arxiv_ids` filter, full provenance); `scripts/eval_retrieval.py` (relevant chunks recomputed from quotes; Recall@5/10/20, Precision@K, MRR per mode; markdown + timestamped JSON in `eval/results/` with `chunker_version`, `embed_model`, git commit) | baseline numbers explained; no reranker unless the eval justifies it and Jul agrees | todo |
| 8 | Polish: structured per-call logs (duration, n results, errors), README quickstart (Qdrant, indexing, API, eval), PROJECT/ROADMAP/REPO update | a fresh reader can run the quickstart | todo |

Out of Sprint 1: LangGraph, generation LLM, cloud APIs, RAGAS, citation graph, Neo4j, bioRxiv,
course PDFs, reranker (unless the eval justifies it), any change to CoursePilot.

## Parked

- Agent layer (tools, local LLM, RAGAS) -> moved to CoursePilot.
- Weekly delta ingest + interest-profile digest; MCP server.
- OCR benchmark (OlmOCRBench, 5 engines), knowledge graph (Semantic Scholar), Streamlit demo.
- Polish: blog posts, architecture diagram, demo video (ongoing).
