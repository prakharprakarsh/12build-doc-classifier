import pytest
import requests

from doc_classifier.docstore import HttpDocumentFetcher, redact_url, validate_url
from doc_classifier.errors import (
    DocumentAccessDeniedError,
    DocumentFetchError,
    DocumentNotFoundError,
    DocumentTooLargeError,
    UrlNotAllowedError,
)

HOSTS = ("docstore.example.com",)
URL = "https://docstore.example.com/f/abc.pdf?exp=1&sig=SECRET"


class FakeResponse:
    def __init__(self, status=200, body=b"%PDF-1.4 hi", headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def iter_content(self, chunk_size):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def fetcher(responses, **kw):
    session = FakeSession(responses)
    return HttpDocumentFetcher(HOSTS, session=session, **kw), session


def test_ok_and_no_redirects_followed():
    f, s = fetcher([FakeResponse(headers={"Content-Type": "application/pdf"})])
    doc = f.fetch(URL)
    assert doc.content.startswith(b"%PDF")
    assert doc.content_type == "application/pdf"
    assert s.calls[0]["allow_redirects"] is False
    assert s.calls[0]["timeout"] > 0


@pytest.mark.parametrize("status,exc", [(404, DocumentNotFoundError), (403, DocumentAccessDeniedError),
                                        (302, UrlNotAllowedError)])
def test_status_mapping_not_retried(status, exc):
    f, s = fetcher([FakeResponse(status=status)])
    with pytest.raises(exc):
        f.fetch(URL)
    assert len(s.calls) == 1


def test_transient_errors_are_retried_then_succeed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    f, s = fetcher([FakeResponse(status=503), requests.Timeout(), FakeResponse()], retries=2)
    assert f.fetch(URL).content.startswith(b"%PDF")
    assert len(s.calls) == 3


def test_transient_errors_exhaust_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    f, _ = fetcher([FakeResponse(status=500)] * 3, retries=2)
    with pytest.raises(DocumentFetchError) as e:
        f.fetch(URL)
    assert e.value.retryable


def test_size_cap_from_header_and_stream():
    f, _ = fetcher([FakeResponse(headers={"Content-Length": "999999"})], max_bytes=100)
    with pytest.raises(DocumentTooLargeError):
        f.fetch(URL)
    f, _ = fetcher([FakeResponse(body=b"x" * 500)], max_bytes=100)  # lying / missing header
    with pytest.raises(DocumentTooLargeError):
        f.fetch(URL)


@pytest.mark.parametrize("url", ["http://docstore.example.com/f/a.pdf", "https://evil.com/f/a.pdf",
                                 "https://user:pw@docstore.example.com/f/a.pdf", "file:///etc/passwd"])
def test_url_validation(url):
    with pytest.raises(UrlNotAllowedError):
        validate_url(url, HOSTS)


def test_redact_url_drops_signature():
    assert "SECRET" not in redact_url(URL)
    assert redact_url(URL) == "https://docstore.example.com/f/abc.pdf"
