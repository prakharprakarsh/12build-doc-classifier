"""Shared training utilities: data loading, the fixed train/test split, candidate models, metrics."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from doc_classifier import CATEGORIES
from doc_classifier.classifier.features import build_features

from .baselines import KeywordRulesClassifier, MajorityClassifier

SEED = 7
LABELS = list(CATEGORIES)


def load_corpus(path: str | Path = "data/corpus.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_records(docs: list[dict]) -> list[dict]:
    return [
        {"text": d["text"], "file_name": d["file_name"], "page_count": d["page_count"], "detected_type": d["detected_type"]}
        for d in docs
    ]


def split(docs: list[dict], seed: int = SEED):
    """Fixed, documented split.

    test_unseen  : ALL documents of one held-out template family per class (seeded choice).
                   Approximates "a new supplier / architect / document style shows up".
    test_iid     : random 15% of the remaining documents (same families as training).
    dev          : the rest; used for model selection with leave-templates-out CV.
    """
    rng = random.Random(seed)
    families: dict[str, list[str]] = {}
    for d in docs:
        families.setdefault(d["label"], [])
        if d["template_id"] not in families[d["label"]]:
            families[d["label"]].append(d["template_id"])
    held_out = {rng.choice(sorted(f)) for f in families.values()}
    test_unseen = [d for d in docs if d["template_id"] in held_out]
    rest = [d for d in docs if d["template_id"] not in held_out]
    rng.shuffle(rest)
    n_iid = int(0.15 * len(rest))
    return rest[n_iid:], rest[:n_iid], test_unseen, sorted(held_out)


def candidate_models() -> dict:
    """Candidates compared in training/evaluate.py. Hyper-parameters come from training/sweep.py."""

    def lr(c: float = 1.0):
        return LogisticRegression(C=c, max_iter=3000, class_weight="balanced")

    return {
        "majority": lambda: MajorityClassifier(),
        "keyword_rules": lambda: KeywordRulesClassifier(),
        "lr_filename_only": lambda: Pipeline([("f", build_features(False, True, False)), ("clf", lr())]),
        "lr_text_only": lambda: Pipeline([("f", build_features(True, False, False)), ("clf", lr())]),
        "lr_lexicon_layout": lambda: Pipeline(
            [("f", build_features(False, False, True, True)), ("clf", lr())]
        ),
        "lr_ngrams": lambda: Pipeline([("f", build_features(True, True, True)), ("clf", lr())]),
        "nb_ngrams_lexicon": lambda: Pipeline(
            [("f", build_features(True, True, False, True)), ("clf", ComplementNB(alpha=0.3))]
        ),
        "svm_hybrid_calibrated": lambda: Pipeline(
            [
                ("f", build_features(True, True, True, True)),
                ("clf", CalibratedClassifierCV(LinearSVC(C=0.1, class_weight="balanced"), cv=3)),
            ]
        ),
        "lr_hybrid": lambda: Pipeline(
            [("f", build_features(True, True, True, True, lexicon_weight=2.0)), ("clf", lr(1.0))]
        ),
    }


SELECTED_MODEL = "lr_hybrid"


def final_model() -> Pipeline:
    return candidate_models()[SELECTED_MODEL]()


def expected_calibration_error(y_true, proba, classes, bins: int = 10) -> float:
    conf = proba.max(1)
    pred = np.asarray(classes)[proba.argmax(1)]
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def summarize(y_true, proba, classes) -> dict:
    classes = list(classes)
    pred = np.asarray(classes)[proba.argmax(1)]
    # sklearn's log_loss expects probability columns in *sorted* label order
    ordered = sorted(LABELS)
    full = np.zeros((len(y_true), len(ordered)))
    for j, c in enumerate(classes):
        full[:, ordered.index(c)] = proba[:, j]
    full = np.clip(full, 1e-9, 1)
    full /= full.sum(1, keepdims=True)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, full, labels=ordered)),
        "ece": expected_calibration_error(y_true, proba, classes),
    }
