import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("DOCSTORE_MODE", "mock")
os.environ.setdefault("MOCK_DOCSTORE_DIR", str(ROOT / "fixtures" / "docstore"))
os.environ.setdefault("MODEL_PATH", str(ROOT / "artifacts" / "model.joblib"))


@pytest.fixture
def manifest():
    with open(ROOT / "fixtures" / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def sample_request(manifest):
    return next(m["request"] for m in manifest if m["label"] == "quote" and not m["scanned"])


@pytest.fixture
def handler_module():
    from doc_classifier import handler

    handler._service = None  # fresh service per test, built from env
    yield handler
    handler._service = None
