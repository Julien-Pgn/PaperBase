"""Runtime configuration, read from PAPERBASE_* environment variables (e.g. PAPERBASE_DB_PATH).

List fields are given as JSON: PAPERBASE_SEARCH_CATEGORIES='["cs.LG", "cs.CL"]'.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PAPERBASE_")

    db_path: Path = Path("data/arxiv_metadata.duckdb")
    processed_dir: Path = Path("data/processed")
    log_dir: Path = Path("data/logs")
    qdrant_url: str = "http://paperbase-qdrant:6333"

    embed_model: str = "BAAI/bge-m3"
    embed_device: str = "cuda:0"
    embed_batch_size: int = 64
    chunker_version: str = "c1"

    # Abstract search covers only the categories embedded by scripts/embed_abstracts.py.
    search_categories: list[str] = ["cs.LG", "cs.CL", "cs.AI", "cs.CV"]
    rrf_k: int = 60

    max_new_papers: int = 20
    http_timeout_s: float = 60.0
    arxiv_request_interval_s: float = 3.0  # arXiv asks for >= 3 s between requests
