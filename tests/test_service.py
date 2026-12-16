"""Service orchestration with fakes: decision logic, fallback behaviour, and what gets logged."""

import json
import logging
from dataclasses import dataclass

from doc_classifier.classifier.llm import BedrockLLMClassifier, parse_llm_answer
from doc_classifier.classifier.model import Prediction
from doc_classifier.config import Settings
from doc_classifier.docstore import FetchedDocument
from doc_classifier.schemas import ClassifyRequest
from doc_classifier.service import ClassificationService

REQ = ClassifyRequest.model_validate({
    "request_id": "r-1",
    "document_url": "https://docstore.example.com/f/x.txt?exp=1&sig=TOPSECRET",
    "metadata": {"document_id": "x", "tenant_id": "t-1", "file_name": "x.txt", "mime_type": "text/plain"},
})


class FakeFetcher:
    def fetch(self, url):
        return FetchedDocument(b"Some document text that is long enough to count.", "text/plain")


@dataclass
class FakeClassifier:
    confidence: float
    version: str = "test-1"

    def predict(self, doc):
        return Prediction("quote", self.confidence, {"quote": self.confidence, "other": 1 - self.confidence})


class FakeFallback:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def classify(self, doc):
        self.calls += 1
        return self.result


def service(conf, fallback=None, threshold=0.6):
    return ClassificationService(FakeFetcher(), FakeClassifier(conf), Settings(review_threshold=threshold), fallback)


def test_confident_prediction_is_auto_accepted():
    r = service(0.9).classify(REQ)
    assert (r.category, r.needs_review, r.signals.decided_by) == ("quote", False, "model")


def test_low_confidence_needs_review():
    assert service(0.4).classify(REQ).needs_review is True


def test_fallback_only_called_when_unsure():
    fb = FakeFallback(Prediction("contract", 0.8, {"contract": 0.8}))
    service(0.9, fb).classify(REQ)
    assert fb.calls == 0
    r = service(0.4, fb).classify(REQ)
    assert fb.calls == 1
    assert (r.category, r.signals.decided_by, r.needs_review) == ("contract", "llm_fallback", False)


def test_failed_fallback_keeps_model_answer():
    r = service(0.4, FakeFallback(None)).classify(REQ)
    assert (r.category, r.signals.decided_by, r.needs_review) == ("quote", "model", True)


def test_logs_have_context_but_no_signature_or_content(caplog, capsys):
    with caplog.at_level(logging.INFO):
        service(0.9).classify(REQ)
    logged = " ".join(json.dumps(getattr(rec, "fields", {})) + rec.getMessage() for rec in caplog.records)
    logged += capsys.readouterr().out  # EMF metrics go to stdout
    assert "t-1" in logged and "r-1" in logged
    assert "TOPSECRET" not in logged
    assert "long enough to count" not in logged


def test_llm_answer_parsing():
    assert parse_llm_answer('{"category": "drawing", "confidence": 0.9}').category == "drawing"
    assert parse_llm_answer('Sure! {"category": "Quote", "confidence": 2}').confidence == 1.0
    assert parse_llm_answer('{"category": "invoice"}') is None  # not a valid category
    assert parse_llm_answer("I think it is a quote") is None


def test_bedrock_classifier_is_best_effort():
    class Body:
        def read(self):
            return json.dumps({"content": [{"text": '{"category": "contract", "confidence": 0.7}'}]})

    class OkClient:
        def invoke_model(self, **kw):
            assert kw["modelId"] == "m"
            return {"body": Body()}

    class BrokenClient:
        def invoke_model(self, **kw):
            raise TimeoutError("bedrock slow")

    from doc_classifier.classifier.features import DocInput

    doc = DocInput("tekst", "a.pdf")
    assert BedrockLLMClassifier("m", OkClient()).classify(doc).category == "contract"
    assert BedrockLLMClassifier("m", BrokenClient()).classify(doc) is None
