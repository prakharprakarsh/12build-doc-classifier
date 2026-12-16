"""Runtime configuration, read once from environment variables (Lambda-friendly)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_DEFAULT_MODEL = _PACKAGE_ROOT.parent.parent / "artifacts" / "model.joblib"


def _env_list(name: str, default: str) -> tuple[str, ...]:
    raw = os.environ.get(name, default)
    return tuple(h.strip().lower() for h in raw.split(",") if h.strip())


@dataclass(frozen=True)
class Settings:
    # Fetching
    docstore_mode: str = "http"  # "http" (real) | "mock" (local fixtures)
    allowed_hosts: tuple[str, ...] = ("docstore.example.com",)
    fetch_timeout_s: float = 10.0
    fetch_retries: int = 2
    max_document_bytes: int = 25 * 1024 * 1024
    mock_docstore_dir: str = "fixtures/docstore"

    # Extraction
    max_pages: int = 15
    max_text_chars: int = 20_000

    # Classification
    model_path: str = str(_DEFAULT_MODEL)
    review_threshold: float = 0.60
    llm_fallback_enabled: bool = False
    llm_model_id: str = "anthropic.claude-3-haiku-20240307-v1:0"

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            docstore_mode=os.environ.get("DOCSTORE_MODE", d.docstore_mode).lower(),
            allowed_hosts=_env_list("ALLOWED_DOCSTORE_HOSTS", ",".join(d.allowed_hosts)),
            fetch_timeout_s=float(os.environ.get("FETCH_TIMEOUT_S", d.fetch_timeout_s)),
            fetch_retries=int(os.environ.get("FETCH_RETRIES", d.fetch_retries)),
            max_document_bytes=int(os.environ.get("MAX_DOCUMENT_BYTES", d.max_document_bytes)),
            mock_docstore_dir=os.environ.get("MOCK_DOCSTORE_DIR", d.mock_docstore_dir),
            max_pages=int(os.environ.get("MAX_PAGES", d.max_pages)),
            max_text_chars=int(os.environ.get("MAX_TEXT_CHARS", d.max_text_chars)),
            model_path=os.environ.get("MODEL_PATH", d.model_path),
            review_threshold=float(os.environ.get("REVIEW_THRESHOLD", d.review_threshold)),
            llm_fallback_enabled=os.environ.get("LLM_FALLBACK_ENABLED", "false").lower() == "true",
            llm_model_id=os.environ.get("LLM_MODEL_ID", d.llm_model_id),
        )
