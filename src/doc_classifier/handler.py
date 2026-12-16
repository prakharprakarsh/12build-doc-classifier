"""AWS Lambda entry point.

Accepts either a direct invocation (the request JSON is the event, e.g. from another Lambda,
Step Functions or an SQS/EventBridge consumer) or an API Gateway / Function URL proxy event
(request JSON in `body`). The heavy objects (model, HTTP session) are created once per
execution environment and reused across warm invocations.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

from pydantic import ValidationError

from .config import Settings
from .docstore import HttpDocumentFetcher, LocalDocumentFetcher
from .errors import InvalidRequestError, ServiceError
from .observability import configure_logging
from .schemas import ClassifyRequest, ErrorBody, ErrorResponse
from .service import ClassificationService

configure_logging()
logger = logging.getLogger(__name__)

_service: ClassificationService | None = None


def build_service(settings: Settings) -> ClassificationService:
    from .classifier.model import ModelClassifier

    if settings.docstore_mode == "mock":
        fetcher = LocalDocumentFetcher(
            settings.mock_docstore_dir, settings.allowed_hosts, settings.max_document_bytes
        )
    else:
        fetcher = HttpDocumentFetcher(
            settings.allowed_hosts,
            timeout_s=settings.fetch_timeout_s,
            max_bytes=settings.max_document_bytes,
            retries=settings.fetch_retries,
        )
    fallback = None
    if settings.llm_fallback_enabled:
        from .classifier.llm import BedrockLLMClassifier

        fallback = BedrockLLMClassifier(settings.llm_model_id)
    return ClassificationService(fetcher, ModelClassifier(settings.model_path), settings, fallback)


def get_service() -> ClassificationService:
    global _service
    if _service is None:
        _service = build_service(Settings.from_env())
    return _service


def _is_http_event(event: dict) -> bool:
    return "body" in event and ("requestContext" in event or "httpMethod" in event)


def _parse(event: dict) -> dict:
    if not _is_http_event(event):
        return event
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise InvalidRequestError("request body is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise InvalidRequestError("request body must be a JSON object")
    return parsed


def _error(request_id: str | None, err: ServiceError) -> tuple[int, dict]:
    body = ErrorResponse(
        request_id=request_id,
        error=ErrorBody(code=err.code, message=err.message, retryable=err.retryable),
    )
    return err.http_status, body.model_dump()


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict:
    is_http = isinstance(event, dict) and _is_http_event(event)
    request_id = None
    try:
        if not isinstance(event, dict):
            raise InvalidRequestError("event must be a JSON object")
        payload = _parse(event)
        request_id = payload.get("request_id") if isinstance(payload, dict) else None
        try:
            request = ClassifyRequest.model_validate(payload)
        except ValidationError as exc:
            fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
            raise InvalidRequestError(f"invalid request fields: {fields}") from exc
        status, body = 200, get_service().classify(request).model_dump()
    except ServiceError as err:
        logger.warning(
            "request failed",
            extra={"fields": {"request_id": request_id, "code": err.code, "reason": err.message}},
        )
        status, body = _error(request_id, err)
    except Exception:
        logger.exception("unhandled error", extra={"fields": {"request_id": request_id}})
        status, body = _error(request_id, ServiceError("internal error"))

    if is_http:
        return {
            "statusCode": status,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body),
        }
    return {"status_code": status, **body}
