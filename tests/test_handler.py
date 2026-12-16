"""Contract tests for the Lambda entry point (direct invoke + API Gateway)."""

import copy
import json

from doc_classifier import CATEGORIES


def test_direct_invoke_returns_classification(handler_module, sample_request):
    resp = handler_module.lambda_handler(sample_request, None)
    assert resp["status_code"] == 200
    assert resp["request_id"] == sample_request["request_id"]
    assert resp["document_id"] == sample_request["metadata"]["document_id"]
    assert resp["category"] in CATEGORIES
    assert 0.0 <= resp["confidence"] <= 1.0
    assert abs(sum(resp["scores"].values()) - 1.0) < 1e-3
    assert resp["model_version"].startswith("lr_hybrid")
    assert resp["signals"]["decided_by"] == "model"


def test_api_gateway_event(handler_module, sample_request):
    event = {"requestContext": {"http": {"method": "POST"}}, "isBase64Encoded": False,
             "body": json.dumps(sample_request)}
    resp = handler_module.lambda_handler(event, None)
    assert resp["statusCode"] == 200
    assert resp["headers"]["Content-Type"] == "application/json"
    assert json.loads(resp["body"])["category"] in CATEGORIES


def test_api_gateway_invalid_json(handler_module):
    resp = handler_module.lambda_handler({"requestContext": {}, "body": "{not json"}, None)
    assert resp["statusCode"] == 400
    assert json.loads(resp["body"])["error"]["code"] == "INVALID_REQUEST"


def test_missing_fields_is_400(handler_module, sample_request):
    bad = copy.deepcopy(sample_request)
    del bad["metadata"]["tenant_id"]
    resp = handler_module.lambda_handler(bad, None)
    assert resp["status_code"] == 400
    assert resp["error"]["code"] == "INVALID_REQUEST"
    assert "tenant_id" in resp["error"]["message"]
    assert resp["request_id"] == sample_request["request_id"]


def test_unknown_metadata_fields_are_tolerated(handler_module, sample_request):
    req = copy.deepcopy(sample_request)
    req["metadata"]["project_id"] = "p-1"
    req["unexpected_top_level"] = True
    assert handler_module.lambda_handler(req, None)["status_code"] == 200


def test_foreign_host_is_rejected(handler_module, sample_request):
    req = copy.deepcopy(sample_request)
    req["document_url"] = "https://169.254.169.254/latest/meta-data/"
    resp = handler_module.lambda_handler(req, None)
    assert resp["status_code"] == 400
    assert resp["error"]["code"] == "URL_NOT_ALLOWED"


def test_plain_http_is_rejected(handler_module, sample_request):
    req = copy.deepcopy(sample_request)
    req["document_url"] = req["document_url"].replace("https://", "http://")
    assert handler_module.lambda_handler(req, None)["error"]["code"] == "URL_NOT_ALLOWED"


def test_missing_document_is_404(handler_module, sample_request):
    req = copy.deepcopy(sample_request)
    req["document_url"] = "https://docstore.example.com/f/does-not-exist.pdf?sig=x"
    resp = handler_module.lambda_handler(req, None)
    assert resp["status_code"] == 404
    assert resp["error"] == {"code": "DOCUMENT_NOT_FOUND", "message": "document not found in document store",
                             "retryable": False}


def test_path_traversal_is_contained(handler_module, sample_request):
    req = copy.deepcopy(sample_request)
    req["document_url"] = "https://docstore.example.com/f/../../artifacts/model.joblib"
    assert handler_module.lambda_handler(req, None)["status_code"] in (404, 415)


def test_unexpected_error_does_not_leak_details(handler_module, sample_request, monkeypatch):
    class Boom:
        def classify(self, request):
            raise RuntimeError("secret internal detail")

    monkeypatch.setattr(handler_module, "get_service", lambda: Boom())
    resp = handler_module.lambda_handler(sample_request, None)
    assert resp["status_code"] == 500
    assert resp["error"]["code"] == "INTERNAL_ERROR"
    assert "secret" not in json.dumps(resp)


def test_non_dict_event(handler_module):
    assert handler_module.lambda_handler(["not", "a", "dict"], None)["status_code"] == 400


def test_every_fixture_is_handled(handler_module, manifest):
    """All rendered PDFs / DOCX / images go through the real pipeline without errors."""
    for m in manifest:
        resp = handler_module.lambda_handler(m["request"], None)
        assert resp["status_code"] == 200, (m["request"]["document_url"], resp)
        if m["scanned"]:
            assert resp["signals"]["text_extracted"] is False


def test_exact_example_from_the_case(handler_module):
    """The request printed in the case PDF, unchanged (events/case_example_event.json)."""
    from conftest import ROOT

    event = json.loads((ROOT / "events" / "case_example_event.json").read_text())
    resp = handler_module.lambda_handler(event, None)
    assert resp["status_code"] == 200
    assert resp["category"] == "quote"
    assert resp["needs_review"] is False


def test_metrics_have_service_dimension_for_alarms(capsys):
    from doc_classifier.observability import emit_metrics

    emit_metrics({"Category": "quote", "ModelVersion": "v"}, {"NeedsReview": (1.0, "Count")})
    doc = json.loads(capsys.readouterr().out)
    assert ["Service"] in doc["_aws"]["CloudWatchMetrics"][0]["Dimensions"]
    assert doc["Service"] == "doc-classifier"
