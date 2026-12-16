"""Request / response contracts. The request mirrors the example in the case; the response
extends `{"category", "confidence"}` with what a dependent team needs to act safely."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

Category = Literal["quote", "drawing", "specification", "bill_of_quantities", "contract", "other"]


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")  # forward-compatible: unknown keys are tolerated

    document_id: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=128)
    file_name: str | None = Field(default=None, max_length=512)
    mime_type: str | None = Field(default=None, max_length=128)


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    request_id: str = Field(min_length=1, max_length=128)
    document_url: HttpUrl
    metadata: DocumentMetadata


class Signals(BaseModel):
    """What the decision was based on; useful for debugging and for downstream trust."""

    detected_type: str
    page_count: int
    text_chars: int
    text_extracted: bool
    decided_by: Literal["model", "llm_fallback"]


class ClassifyResponse(BaseModel):
    request_id: str
    document_id: str
    category: Category
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool
    scores: dict[str, float]
    model_version: str
    signals: Signals
    latency_ms: int


class ErrorBody(BaseModel):
    code: str
    message: str
    retryable: bool


class ErrorResponse(BaseModel):
    request_id: str | None
    error: ErrorBody
