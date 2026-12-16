"""Typed service errors. Each maps to a stable error code, an HTTP status and a retry hint,
so callers (other teams' services, Step Functions, SQS consumers) can react without parsing text."""

from __future__ import annotations


class ServiceError(Exception):
    code = "INTERNAL_ERROR"
    http_status = 500
    retryable = False

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRequestError(ServiceError):
    code = "INVALID_REQUEST"
    http_status = 400


class UrlNotAllowedError(ServiceError):
    code = "URL_NOT_ALLOWED"
    http_status = 400


class DocumentNotFoundError(ServiceError):
    code = "DOCUMENT_NOT_FOUND"
    http_status = 404


class DocumentAccessDeniedError(ServiceError):
    """Usually an expired signed URL: the caller must request a fresh URL, so not retryable as-is."""

    code = "DOCUMENT_ACCESS_DENIED"
    http_status = 403


class DocumentTooLargeError(ServiceError):
    code = "DOCUMENT_TOO_LARGE"
    http_status = 413


class UnsupportedDocumentError(ServiceError):
    code = "UNSUPPORTED_DOCUMENT_TYPE"
    http_status = 415


class ExtractionError(ServiceError):
    code = "EXTRACTION_FAILED"
    http_status = 422


class DocumentFetchError(ServiceError):
    """Transient upstream failure (timeouts, 5xx)."""

    code = "DOCUMENT_FETCH_FAILED"
    http_status = 502
    retryable = True
