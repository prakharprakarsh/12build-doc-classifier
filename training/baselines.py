"""Reference points the ML model has to beat. A model that does not clearly beat a keyword list
is not worth its maintenance cost."""

from __future__ import annotations

import numpy as np

from doc_classifier.classifier.features import normalize_filename, normalize_text
from doc_classifier.classifier.lexicon import CLASSES, lexicon_hits


class KeywordRulesClassifier:
    """Lexicon hits in text (+2x weight in file name); softmax over the scores."""

    def __init__(self):
        self.classes_ = np.array(CLASSES)

    def fit(self, records, y=None):
        return self

    def predict_proba(self, records):
        k = len(CLASSES)
        out = []
        for rec in records:
            h = lexicon_hits(normalize_text(rec["text"]), normalize_filename(rec["file_name"]))
            scores = np.array(h[:k]) + 2 * np.array(h[k:])
            if scores.sum() == 0:
                scores[CLASSES.index("other")] = 1.0
            e = np.exp(scores - scores.max())
            out.append(e / e.sum())
        return np.vstack(out)

    def predict(self, records):
        return self.classes_[self.predict_proba(records).argmax(1)]


class MajorityClassifier:
    def fit(self, records, y):
        values, counts = np.unique(y, return_counts=True)
        self.classes_ = values
        self._p = counts / counts.sum()
        return self

    def predict_proba(self, records):
        return np.tile(self._p, (len(records), 1))

    def predict(self, records):
        return self.classes_[self.predict_proba(records).argmax(1)]
