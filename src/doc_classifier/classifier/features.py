"""Feature engineering shared by training and inference.

Everything here is module-level (picklable) so the trained sklearn pipeline can be loaded in
Lambda without the training code. Three feature groups:

* body text  -> word 1-2 grams + char 3-5 grams (char n-grams handle Dutch compounds such as
                "kozijnenofferte" and OCR noise; digits are mapped to 0 so "1:50", STABU codes
                "21.11.10" and amounts "€ 1.234,56" become reusable *patterns*)
* file name  -> char 2-4 grams (often the single strongest hint, but also often useless:
                "scan_0042.pdf"; the model must not depend on it)
* layout     -> a few numeric signals (text density per page, digit ratio, currency density),
                which matter for drawings: lots of pages/area, very little text.
* lexicon    -> per-class domain-term hits (see lexicon.py): domain knowledge as features.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, StandardScaler

from .lexicon import lexicon_hits

_WS = re.compile(r"\s+")
_DIGIT = re.compile(r"\d")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_SEP = re.compile(r"[_\-.()\[\]]+")
_EXT = re.compile(r"\.(pdf|docx?|xlsx?|png|jpe?g|tiff?|txt|dwg)$", re.IGNORECASE)
_CURRENCY = re.compile(r"€|eur\b|euro|\$|£", re.IGNORECASE)

MAX_MODEL_CHARS = 8_000  # first ~3 pages carry the signal; also bounds inference latency


@dataclass(frozen=True)
class DocInput:
    text: str
    file_name: str
    page_count: int = 1
    detected_type: str = "pdf"

    def as_record(self) -> dict:
        return {
            "text": self.text or "",
            "file_name": self.file_name or "",
            "page_count": int(self.page_count or 1),
            "detected_type": self.detected_type or "pdf",
        }


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    text = _strip_accents(text[:MAX_MODEL_CHARS].lower())
    text = _DIGIT.sub("0", text)
    return _WS.sub(" ", text).strip()


def normalize_filename(name: str) -> str:
    name = _EXT.sub("", name or "")
    name = _CAMEL.sub(" ", name)
    name = _SEP.sub(" ", name)
    return _WS.sub(" ", _DIGIT.sub("0", _strip_accents(name.lower()))).strip()


def layout_vector(record: dict) -> list[float]:
    text = record["text"] or ""
    chars = len(text.strip())
    pages = max(int(record["page_count"]), 1)
    digits = len(_DIGIT.findall(text))
    words = max(len(text.split()), 1)
    return [
        math.log1p(chars),
        math.log1p(chars / pages),
        math.log1p(pages),
        digits / max(chars, 1),
        1000.0 * len(_CURRENCY.findall(text)) / max(chars, 1),
        sum(1 for w in text.split() if len(w) <= 3) / words,  # short tokens: labels, dims
        1.0 if record["detected_type"] in ("png", "jpeg", "tiff") else 0.0,
        1.0 if chars < 20 else 0.0,
    ]


# --- selectors (must be top-level functions to be picklable) ---------------------------
def select_text(records):
    return [normalize_text(r["text"]) for r in records]


def select_filename(records):
    return [normalize_filename(r["file_name"]) for r in records]


def select_layout(records):
    return np.asarray([layout_vector(r) for r in records], dtype=float)


def select_lexicon(records):
    rows = [lexicon_hits(normalize_text(r["text"]), normalize_filename(r["file_name"])) for r in records]
    return np.log1p(np.asarray(rows, dtype=float))


def build_features(
    use_text: bool = True,
    use_filename: bool = True,
    use_layout: bool = True,
    use_lexicon: bool = False,
    lexicon_weight: float = 1.0,
):
    parts = []
    if use_text:
        parts.append(
            (
                "text_words",
                Pipeline(
                    [
                        ("sel", FunctionTransformer(select_text)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2), min_df=2, max_features=40_000, sublinear_tf=True
                            ),
                        ),
                    ]
                ),
            )
        )
        parts.append(
            (
                "text_chars",
                Pipeline(
                    [
                        ("sel", FunctionTransformer(select_text)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=60_000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            )
        )
    if use_filename:
        parts.append(
            (
                "filename",
                Pipeline(
                    [
                        ("sel", FunctionTransformer(select_filename)),
                        (
                            "tfidf",
                            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
                        ),
                    ]
                ),
            )
        )
    if use_layout:
        parts.append(
            (
                "layout",
                Pipeline([("sel", FunctionTransformer(select_layout)), ("scale", StandardScaler())]),
            )
        )
    if use_lexicon:
        parts.append(
            (
                "lexicon",
                Pipeline([("sel", FunctionTransformer(select_lexicon)), ("scale", MaxAbsScaler())]),
            )
        )
    if not parts:
        raise ValueError("at least one feature group is required")
    weights = {"lexicon": lexicon_weight} if use_lexicon else None
    return FeatureUnion(parts, transformer_weights=weights)
