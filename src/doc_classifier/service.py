"""Orchestration: fetch -> extract -> classify -> decide. Framework-free and dependency-injected,
so it is unit-testable without Lambda, HTTP or a real model."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from .classifier.features import DocInput
from .classifier.model import Prediction
from .config import Settings
from .docstore import DocumentFetcher, redact_url
from .extraction import extract
from .observability import emit_metrics
from .schemas import ClassifyRequest, ClassifyResponse, Signals

logger = logging.getLogger(__name__)


class Classifier(Protocol):
    version: str

    def predict(self, doc: DocInput) -> Prediction: ...


class FallbackClassifier(Protocol):
    def classify(self, doc: DocInput) -> Prediction | None: ...


class ClassificationService:
    def __init__(
        self,
        fetcher: DocumentFetcher,
        classifier: Classifier,
        settings: Settings,
        fallback: FallbackClassifier | None = None,
    ):
        self._fetcher = fetcher
        self._classifier = classifier
        self._settings = settings
        self._fallback = fallback

    def classify(self, request: ClassifyRequest) -> ClassifyResponse:
        started = time.perf_counter()
        meta = request.metadata
        url = str(request.document_url)

        fetched = self._fetcher.fetch(url)
        extracted = extract(
            fetched.content,
            mime_hint=meta.mime_type or fetched.content_type,
            file_name=meta.file_name,
            max_pages=self._settings.max_pages,
            max_chars=self._settings.max_text_chars,
        )
        doc = DocInput(
            text=extracted.text,
            file_name=meta.file_name or "",
            page_count=extracted.page_count,
            detected_type=extracted.detected_type,
        )

        prediction = self._classifier.predict(doc)
        decided_by = "model"
        threshold = self._settings.review_threshold
        if prediction.confidence < threshold and self._fallback is not None:
            llm_prediction = self._fallback.classify(doc)
            if llm_prediction is not None:
                prediction, decided_by = llm_prediction, "llm_fallback"

        needs_review = prediction.confidence < threshold
        latency_ms = int((time.perf_counter() - started) * 1000)

        response = ClassifyResponse(
            request_id=request.request_id,
            document_id=meta.document_id,
            category=prediction.category,
            confidence=round(prediction.confidence, 4),
            needs_review=needs_review,
            scores=prediction.scores,
            model_version=self._classifier.version,
            signals=Signals(
                detected_type=extracted.detected_type,
                page_count=extracted.page_count,
                text_chars=len(extracted.text),
                text_extracted=extracted.text_extracted,
                decided_by=decided_by,
            ),
            latency_ms=latency_ms,
        )

        logger.info(
            "classified",
            extra={
                "fields": {
                    "request_id": request.request_id,
                    "tenant_id": meta.tenant_id,
                    "document_id": meta.document_id,
                    "document_url": redact_url(url),
                    "category": response.category,
                    "confidence": response.confidence,
                    "needs_review": needs_review,
                    "decided_by": decided_by,
                    "detected_type": extracted.detected_type,
                    "latency_ms": latency_ms,
                    "model_version": response.model_version,
                }
            },
        )
        emit_metrics(
            {"Category": response.category, "ModelVersion": response.model_version},
            {
                "Latency": (latency_ms, "Milliseconds"),
                "Confidence": (response.confidence, "None"),
                "NeedsReview": (1.0 if needs_review else 0.0, "Count"),
                "NoTextExtracted": (0.0 if extracted.text_extracted else 1.0, "Count"),
            },
        )
        return response
