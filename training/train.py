"""Train the shipped model artifact.

    python -m training.train            -> artifacts/model.joblib + artifacts/model_card.json

The reported metrics (reports/) come from the same model configuration trained on the dev split
only. The shipped artifact is refit on ALL labelled data with identical hyper-parameters: the
held-out families contain styles (e.g. priced cost estimates) the production model must know.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn

from .common import SELECTED_MODEL, final_model, load_corpus, to_records


def main() -> None:
    corpus_path = Path("data/corpus.jsonl")
    docs = load_corpus(corpus_path)
    data_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()[:8]
    t0 = time.perf_counter()
    pipeline = final_model().fit(to_records(docs), [d["label"] for d in docs])
    fit_s = time.perf_counter() - t0

    threshold = 0.60
    metrics_path = Path("reports/metrics.json")
    if metrics_path.exists():
        threshold = json.loads(metrics_path.read_text())["chosen_threshold"]["threshold"]

    version = f"{SELECTED_MODEL}-{datetime.now(UTC):%Y%m%d}-{data_hash}"
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "version": version, "review_threshold": threshold},
                out / "model.joblib", compress=3)
    card = {
        "version": version,
        "model": SELECTED_MODEL,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_data": {"path": str(corpus_path), "sha256_prefix": data_hash, "n": len(docs),
                          "class_counts": dict(Counter(d["label"] for d in docs))},
        "review_threshold": threshold,
        "sklearn_version": sklearn.__version__,
        "fit_seconds": round(fit_s, 1),
        "artifact_bytes": (out / "model.joblib").stat().st_size,
        "intended_use": "Routing/tagging of construction documents; low-confidence results flagged needs_review.",
        "known_limitations": [
            "Trained on synthetic data only; must be re-validated on real, labelled 12Build documents.",
            "Learns shortcuts from training-data composition (e.g. 'prices => quote'); see README.",
            "No OCR: image-only documents are classified on file name + layout only (usually needs_review).",
        ],
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
