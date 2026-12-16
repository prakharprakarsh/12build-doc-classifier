"""Optional LLM fallback for documents the model is unsure about (disabled by default).

Design: the cheap local model handles the bulk; only low-confidence documents (a few %) are
escalated to an LLM on Amazon Bedrock. The fallback is strictly best-effort: any error, timeout
or unparseable answer returns None and the model's own prediction is used. It is off by default
because the case requires zero running cost, and it is not part of the evaluated system.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

from .. import CATEGORIES
from .features import DocInput
from .model import Prediction

logger = logging.getLogger(__name__)

_PROMPT = """You classify documents from Dutch/European construction projects (pre-construction phase).
Categories:
- quote: a supplier/contractor price offer (offerte) for work or materials
- drawing: a technical drawing (plattegrond, doorsnede, gevel, detail), mostly graphics + title block
- specification: technical requirements/specs (bestek, technische omschrijving, STABU)
- bill_of_quantities: list of work items with quantities and units (staat van hoeveelheden, begroting)
- contract: an agreement between parties (overeenkomst, aannemingsovereenkomst)
- other: anything else (invoices, minutes, letters, permits, planning, ...)

File name: {file_name}
Document text (truncated):
<document>
{text}
</document>

Answer with JSON only: {{"category": "<one category>", "confidence": <0..1>}}"""


class LLMClient(Protocol):
    def invoke_model(self, **kwargs: Any) -> dict: ...


class BedrockLLMClassifier:
    def __init__(self, model_id: str, client: LLMClient | None = None, max_chars: int = 4_000):
        self._model_id = model_id
        self._max_chars = max_chars
        self._client = client

    def _get_client(self) -> LLMClient:
        if self._client is None:
            import boto3  # optional dependency, only needed when the fallback is enabled

            self._client = boto3.client("bedrock-runtime")
        return self._client

    def classify(self, doc: DocInput) -> Prediction | None:
        prompt = _PROMPT.format(file_name=doc.file_name, text=doc.text[: self._max_chars])
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 50,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            resp = self._get_client().invoke_model(modelId=self._model_id, body=json.dumps(body))
            payload = json.loads(resp["body"].read())
            return parse_llm_answer(payload["content"][0]["text"])
        except Exception as exc:  # best effort by design
            logger.warning("llm fallback failed: %s", type(exc).__name__)
            return None


def parse_llm_answer(answer: str) -> Prediction | None:
    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        category = str(data["category"]).strip().lower()
        confidence = min(max(float(data.get("confidence", 0.5)), 0.0), 1.0)
    except (ValueError, KeyError, TypeError):
        return None
    if category not in CATEGORIES:
        return None
    return Prediction(category=category, confidence=round(confidence, 4), scores={category: confidence})
