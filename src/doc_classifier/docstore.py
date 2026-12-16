"""Retrieving documents from the (fictional) document store.

`HttpDocumentFetcher` is what runs in Lambda: https-only, host allow-list (SSRF guard), no
redirects, streamed download with a hard size cap, timeouts and bounded retries on transient
errors. `LocalDocumentFetcher` serves files from a directory so the service runs offline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import requests

from .errors import (
    DocumentAccessDeniedError,
    DocumentFetchError,
    DocumentNotFoundError,
    DocumentTooLargeError,
    UrlNotAllowedError,
)


@dataclass(frozen=True)
class FetchedDocument:
    content: bytes
    content_type: str | None


class DocumentFetcher(Protocol):
    def fetch(self, url: str) -> FetchedDocument: ...


def redact_url(url: str) -> str:
    """Drop the query string (it carries the signature) before anything is logged."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def validate_url(url: str, allowed_hosts: tuple[str, ...]) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise UrlNotAllowedError("document_url must use https")
    host = (parts.hostname or "").lower()
    if host not in allowed_hosts:
        raise UrlNotAllowedError(f"host '{host}' is not an allowed document store")
    if parts.username or parts.password:
        raise UrlNotAllowedError("credentials in document_url are not allowed")


class HttpDocumentFetcher:
    def __init__(
        self,
        allowed_hosts: tuple[str, ...],
        timeout_s: float = 10.0,
        max_bytes: int = 25 * 1024 * 1024,
        retries: int = 2,
        session: requests.Session | None = None,
    ):
        self._allowed_hosts = allowed_hosts
        self._timeout_s = timeout_s
        self._max_bytes = max_bytes
        self._retries = retries
        self._session = session or requests.Session()  # reused across warm invocations

    def fetch(self, url: str) -> FetchedDocument:
        validate_url(url, self._allowed_hosts)
        last_error: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                return self._fetch_once(url)
            except DocumentFetchError as exc:
                last_error = exc
                if attempt < self._retries:
                    time.sleep(0.2 * 2**attempt)
        assert last_error is not None
        raise last_error

    def _fetch_once(self, url: str) -> FetchedDocument:
        try:
            with self._session.get(
                url, stream=True, timeout=self._timeout_s, allow_redirects=False
            ) as resp:
                if resp.status_code == 404:
                    raise DocumentNotFoundError("document not found in document store")
                if resp.status_code in (401, 403):
                    raise DocumentAccessDeniedError("access denied (signed URL expired or invalid?)")
                if 300 <= resp.status_code < 400:
                    raise UrlNotAllowedError("redirects are not followed")
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise DocumentFetchError(f"document store returned {resp.status_code}")
                if resp.status_code != 200:
                    raise DocumentFetchError(f"unexpected status {resp.status_code}")

                declared = resp.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > self._max_bytes:
                    raise DocumentTooLargeError(f"document exceeds {self._max_bytes} bytes")

                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    buf.extend(chunk)
                    if len(buf) > self._max_bytes:
                        raise DocumentTooLargeError(f"document exceeds {self._max_bytes} bytes")
                return FetchedDocument(bytes(buf), resp.headers.get("Content-Type"))
        except (requests.Timeout, requests.ConnectionError) as exc:
            raise DocumentFetchError(f"could not reach document store: {type(exc).__name__}") from exc


class LocalDocumentFetcher:
    """Mock store: https://<allowed-host>/f/<name> -> <root>/<name>. Applies the same URL rules."""

    def __init__(self, root: str | Path, allowed_hosts: tuple[str, ...], max_bytes: int):
        self._root = Path(root).resolve()
        self._allowed_hosts = allowed_hosts
        self._max_bytes = max_bytes

    def fetch(self, url: str) -> FetchedDocument:
        validate_url(url, self._allowed_hosts)
        name = Path(urlsplit(url).path).name
        path = (self._root / name).resolve()
        if path.parent != self._root or not path.is_file():
            raise DocumentNotFoundError("document not found in document store")
        if path.stat().st_size > self._max_bytes:
            raise DocumentTooLargeError(f"document exceeds {self._max_bytes} bytes")
        return FetchedDocument(path.read_bytes(), None)
