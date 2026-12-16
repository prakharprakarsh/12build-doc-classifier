"""Behavioural tests on the shipped artifact (CheckList-style).

These are not accuracy measurements; they pin down behaviour we rely on, so a retrained model
that breaks it fails CI before it reaches other teams: obvious documents, invariance to
irrelevant details, robustness to useless file names, and honest uncertainty when blind.
"""

import os

import pytest

from doc_classifier import CATEGORIES
from doc_classifier.classifier.features import (
    DocInput,
    layout_vector,
    normalize_filename,
    normalize_text,
)
from doc_classifier.classifier.model import ModelClassifier

QUOTE_NL = """Bouwbedrijf Peeters\nOFFERTE\nOffertenummer 2026-118\nGeachte heer Jansen,\nNaar aanleiding van uw
aanvraag bieden wij u vrijblijvend aan: kunststof kozijnen leveren en monteren € 12.450,00\nTotaal excl. BTW
€ 12.450,00\nDeze offerte is 30 dagen geldig.\nMet vriendelijke groet"""
CONTRACT_EN = """CONSTRUCTION CONTRACT\nBetween Acme Holding (the 'Employer') and Bouw BV (the 'Contractor').
Article 1 The Works. Article 2 Contract Sum: EUR 1,200,000 excluding VAT. The UAV 2012 general conditions apply.
Signed in duplicate."""
SPEC_NL = """BESTEK\nHOOFDSTUK 22 METSELWERK\n22.11.10-a METSELWERK VAN BAKSTEEN\n- Kwaliteit: conform NEN-EN 771-1
De aannemer dient de werkzaamheden uit te voeren volgens de voorschriften van de fabrikant."""
DRAWING = """Woonkamer 32.5 m2 Keuken 12.1 m2 3600 2400 Plattegrond begane grond Tekening nr. A-102 Schaal 1:50
Formaat A1 Getekend: JdV Rev. C Alle maten in mm"""


@pytest.fixture(scope="module")
def model():
    return ModelClassifier(os.environ["MODEL_PATH"])


def test_artifact_metadata(model):
    assert set(model.classes) == set(CATEGORIES)
    assert model.version.startswith("lr_hybrid")
    assert model.recommended_threshold is not None


@pytest.mark.parametrize("text,expected", [(QUOTE_NL, "quote"), (CONTRACT_EN, "contract"),
                                           (SPEC_NL, "specification"), (DRAWING, "drawing")])
def test_obvious_documents_with_neutral_names(model, text, expected):
    p = model.predict(DocInput(text, "scan_0042.pdf", 1, "pdf"))
    assert p.category == expected
    assert p.confidence >= 0.6


def test_invariant_to_names_and_amounts(model):
    a = model.predict(DocInput(QUOTE_NL, "document(3).pdf"))
    b = model.predict(DocInput(QUOTE_NL.replace("Peeters", "Van Dijk").replace("12.450,00", "8.999,95"),
                               "document(3).pdf"))
    assert a.category == b.category == "quote"
    assert abs(a.confidence - b.confidence) < 0.1


def test_content_beats_misleading_filename(model):
    assert model.predict(DocInput(SPEC_NL, "Offerte_kozijnen.pdf")).category == "specification"


def test_blind_document_is_uncertain(model):
    """No text, no useful name: the model must not pretend to know."""
    p = model.predict(DocInput("", "scan_0042.pdf", 1, "pdf"))
    assert p.confidence < 0.6


def test_scores_are_a_distribution(model):
    p = model.predict(DocInput(QUOTE_NL, "a.pdf"))
    assert set(p.scores) == set(CATEGORIES)
    assert abs(sum(p.scores.values()) - 1) < 1e-3


def test_feature_normalisation():
    assert normalize_text("Schaal 1:50 — €1.234,56  Ü") == "schaal 0:00 — €0.000,00 u"
    assert normalize_filename("OfferteKozijnen_fase-2(final).PDF") == "offerte kozijnen fase 0 final"
    assert len(layout_vector({"text": "", "page_count": 2, "detected_type": "png", "file_name": ""})) == 8
