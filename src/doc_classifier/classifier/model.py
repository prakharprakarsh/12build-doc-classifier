"""Inference wrapper around the trained, versioned model artifact."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib

from .. import CATEGORIES
from .features import DocInput


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    scores: dict[str, float]


class ModelClassifier:
    """Loads a bundle written by `training/train.py`.

    The artifact is a pickle, so it must only ever come from our own build (baked into the
    container image / pulled from our own S3 bucket with a checksum), never from user input.
    """

    def __init__(self, model_path: str | Path):
        bundle = joblib.load(model_path)
        self._pipeline = bundle["pipeline"]
        self.version: str = bundle["version"]
        self.classes: list[str] = list(self._pipeline.classes_)
        unknown = set(self.classes) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"model artifact has unknown classes: {sorted(unknown)}")
        self.recommended_threshold: float | None = bundle.get("review_threshold")

    def predict(self, doc: DocInput) -> Prediction:
        proba = self._pipeline.predict_proba([doc.as_record()])[0]
        scores = {c: round(float(p), 4) for c, p in zip(self.classes, proba, strict=True)}
        best = max(scores, key=scores.get)
        return Prediction(category=best, confidence=scores[best], scores=scores)
