"""Hyper-parameter / feature-set sweep, scored ONLY with leave-templates-out CV on dev.

    python -m training.sweep   -> reports/sweep.md
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from doc_classifier.classifier.features import build_features

from .common import load_corpus, split, summarize, to_records

warnings.filterwarnings("ignore")


def configs():
    for lex in (False, True):
        for c in (0.3, 1.0, 3.0):
            yield f"lr C={c} lexicon={lex}", lambda c=c, lex=lex: Pipeline(
                [("f", build_features(True, True, True, lex)),
                 ("clf", LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))])
        for a in (0.3, 1.0):
            yield f"nb alpha={a} lexicon={lex}", lambda a=a, lex=lex: Pipeline(
                [("f", build_features(True, True, False, lex)), ("clf", ComplementNB(alpha=a))])
        yield f"svm C=0.1 lexicon={lex}", lambda lex=lex: Pipeline(
            [("f", build_features(True, True, True, lex)),
             ("clf", CalibratedClassifierCV(LinearSVC(C=0.1, class_weight="balanced"), cv=3))])
    for w in (2.0, 4.0):
        yield f"lr C=1.0 lexicon=True weight={w}", lambda w=w: Pipeline(
            [("f", build_features(True, True, True, True, w)),
             ("clf", LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))])


def main():
    dev, _, _, _ = split(load_corpus())
    recs, y = to_records(dev), np.array([d["label"] for d in dev])
    groups = [d["template_id"] for d in dev]
    rows = []
    for name, make in configs():
        t0 = time.perf_counter()
        ms = []
        for tr, va in GroupKFold(n_splits=4).split(recs, y, groups):
            m = make().fit([recs[i] for i in tr], y[tr])
            ms.append(summarize(y[va], m.predict_proba([recs[i] for i in va]), m.classes_))
        row = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        rows.append((name, row, time.perf_counter() - t0))
        print(f"{name:40s} f1={row['macro_f1'][0]:.3f}±{row['macro_f1'][1]:.3f} acc={row['accuracy'][0]:.3f} "
              f"ll={row['log_loss'][0]:.2f} ece={row['ece'][0]:.3f}", flush=True)
    rows.sort(key=lambda r: -r[1]["macro_f1"][0])
    out = ["# Sweep (leave-templates-out CV on dev, 4 folds)", "",
           "| config | macro-F1 | accuracy | log loss | ECE |", "|---|---|---|---|---|"]
    for name, r, _ in rows:
        out.append(f"| {name} | {r['macro_f1'][0]:.3f} ± {r['macro_f1'][1]:.3f} | {r['accuracy'][0]:.3f} | "
                   f"{r['log_loss'][0]:.2f} | {r['ece'][0]:.3f} |")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/sweep.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
