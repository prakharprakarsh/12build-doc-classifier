# Document classification service

This repository contains an AWS Lambda function, written in Python, that classifies construction
documents. It receives a document URL with metadata, retrieves the document and returns one of six
categories: `quote`, `drawing`, `specification`, `bill_of_quantities`, `contract` or `other`. Each
response includes a confidence score and a `needs_review` flag for low-confidence results.

Classification is done by a trained model: logistic regression over TF-IDF features, a Dutch/English
construction lexicon and a few layout signals. The model is 1.4 MB, runs in about 3 ms per document on
CPU and has no running cost. An optional LLM fallback (Amazon Bedrock) is included for low-confidence
documents. It is disabled by default to stay within the no-cost requirement of the case.

## Summary of results

| Metric | Result |
|---|---|
| Accuracy on known document styles (random split) | 96.7% (macro-F1 0.962) |
| Accuracy on unseen document styles (held-out template families) | 77.4% (macro-F1 0.717); 90.3% excluding one failure mode, described under Evaluation |
| Auto-accepted at threshold 0.60, known styles | 95.6% of documents, of which 99.1% correct |
| Latency | 2.8 ms (model, p50); 6 ms p50 / 11 ms p95 per request including PDF parsing; cold start approx. 0.2 s |
| Automated tests | 51 |

The difference between the first two rows is the main finding of the evaluation and is explained in
detail below.

## Getting started

Requirements: Python 3.11 or later.

```bash
pip install -r requirements-dev.txt
make all       # generate data, evaluate, train, render fixtures, end-to-end check, lint, tests (~2 min)
make invoke    # run the Lambda locally with the example request from the case
make sweep     # optional: hyper-parameter sweep used for model selection (~2.5 min)
```

All steps are seeded, so a rebuild produces the same data (`data/corpus.jsonl`, hash prefix
`615b627a`), the same model and the same reports.

## API

### Request

The request follows the example in the case. Unknown fields are accepted and ignored, so callers can
add fields without breaking the service.

```json
{
  "request_id": "b7e4d2a0-1c3f-4e9b-8f62-5a0d9c7e1b34",
  "document_url": "https://docstore.example.com/f/9f1c2e7a.pdf?exp=1761663129&sig=7d1e9c42",
  "metadata": {
    "document_id": "9f1c2e7a",
    "tenant_id": "contractor-1042",
    "file_name": "Offerte_kozijnen_fase2.pdf",
    "mime_type": "application/pdf"
  }
}
```

### Response

```json
{
  "status_code": 200,
  "request_id": "b7e4d2a0-1c3f-4e9b-8f62-5a0d9c7e1b34",
  "document_id": "9f1c2e7a",
  "category": "quote",
  "confidence": 0.9996,
  "needs_review": false,
  "scores": {"quote": 0.9996, "bill_of_quantities": 0.0003, "contract": 0.0, "drawing": 0.0, "other": 0.0, "specification": 0.0},
  "model_version": "lr_hybrid-20261216-615b627a",
  "signals": {"detected_type": "pdf", "page_count": 1, "text_chars": 1026, "text_extracted": true, "decided_by": "model"},
  "latency_ms": 6
}
```

The case's example response (`category`, `confidence`) is extended with the fields a consuming team
needs:

- `needs_review` is true when confidence is below the review threshold (0.60, see Evaluation). How a
  review is handled is up to the consumer. Low-confidence results are not mapped to `other`, because
  that would hide uncertainty inside a real category.
- `scores` contains the full probability distribution, so consumers can apply their own thresholds.
- `model_version` and `signals` support debugging, auditing and controlled model roll-outs.

### Errors

Errors use a stable code and indicate whether a retry makes sense.

| Code | HTTP | Retryable | Cause |
|---|---|---|---|
| `INVALID_REQUEST` | 400 | No | Schema violation or invalid JSON; the message lists the fields |
| `URL_NOT_ALLOWED` | 400 | No | Not HTTPS, host not on the allow-list, credentials in the URL, or a redirect |
| `DOCUMENT_ACCESS_DENIED` | 403 | No | Expired or invalid signed URL; the caller needs a new URL |
| `DOCUMENT_NOT_FOUND` | 404 | No | Document does not exist |
| `DOCUMENT_TOO_LARGE` | 413 | No | Larger than 25 MB (checked on the header and while streaming) |
| `UNSUPPORTED_DOCUMENT_TYPE` | 415 | No | Not PDF, DOCX, plain text, PNG, JPEG or TIFF (detected from file content) |
| `EXTRACTION_FAILED` | 422 | No | Corrupt or password-protected file |
| `DOCUMENT_FETCH_FAILED` | 502 | Yes | Timeout, 5xx or 429 from the document store after two retries |
| `INTERNAL_ERROR` | 500 | No | Unexpected error; details are logged but not returned |

The handler supports direct invocation (the event is the request, as used by other Lambdas, Step
Functions or queue consumers) and API Gateway / Function URL events (the request is in `body` and
real HTTP status codes are returned).

## Design

A request goes through the following steps:

1. Validate the request (pydantic).
2. Fetch the document over HTTPS from an allow-listed host, without following redirects, with a
   timeout, two retries for transient errors and a 25 MB limit enforced while streaming.
3. Detect the file type from its content rather than the supplied MIME type, and extract text
   (PDF up to 15 pages, DOCX including tables). Images return no text.
4. Build features from the text, the file name, the lexicon and layout signals.
5. Predict with the model and apply the review threshold. If enabled, low-confidence documents are
   sent to the LLM fallback.
6. Return the response, write a structured log line and publish CloudWatch metrics (EMF).

| Module | Responsibility |
|---|---|
| `handler.py` | Lambda entry point: event parsing, error mapping, one service instance per warm container |
| `service.py` | Orchestration; dependencies are injected so it can be unit-tested with fakes |
| `docstore.py` | HTTP fetcher for production and a local fetcher for the mock store, with the same URL rules |
| `extraction.py` | File type detection and bounded text extraction |
| `classifier/features.py`, `classifier/lexicon.py` | Feature extraction, shared between training and inference |
| `classifier/model.py` | Loads the versioned model artifact and returns predictions |
| `classifier/llm.py` | Optional Bedrock fallback; failures never fail the request |
| `observability.py` | Structured logs (no document content or URL signatures) and EMF metrics |

## Choice of classifier

| Option | Advantages | Disadvantages | Decision |
|---|---|---|---|
| Keyword rules | Transparent, no training data needed | Brittle, manual maintenance, no meaningful confidence | Used as a baseline and as model features |
| Own model (TF-IDF + lexicon + logistic regression) | Fast, small, no cost, deterministic, explainable, retrains in seconds, data stays in the account | Needs labelled data; limited by the training distribution | Selected |
| LLM, zero-shot (Bedrock) | No labels needed, handles new styles well | Cost per document, 0.5 to 2 s latency, non-deterministic, data handling review | Fallback for uncertain documents only, disabled by default |
| Fine-tuned transformer | Highest accuracy with enough real data | Requires GPU or a large Lambda image, slower cold starts | Candidate once real labelled data is available |

Model selection was based only on cross-validation grouped by template family (see
`reports/sweep.md` and section 1 of `reports/evaluation_results.md`). Logistic regression and a
calibrated linear SVM performed equally well within the margin of error (macro-F1 0.796 and 0.801,
standard deviation around 0.14). Logistic regression was chosen because it is better calibrated
(ECE 0.043 versus 0.078), provides probabilities without an additional calibration step, and its
coefficients are easy to inspect.

Adding the lexicon as model features gave the largest improvement, raising cross-validated macro-F1
on unseen styles from 0.704 to 0.796.

## Evaluation

### Data

No labelled data was provided, so `training/generate_data.py` generates a synthetic corpus of 3,000
Dutch and English documents. The generator is designed to make the task realistic rather than easy:

- 33 template families, 5 to 8 per category. For example, a formal quote letter, a supplier price
  list, a subcontractor e-mail and a tender form are all labelled `quote`.
- Difficult negatives: invoices versus quotes, priced cost estimates versus quotes, drawings with
  specification notes, contracts that contain amounts, and cover e-mails that refer to a quote.
- File names are informative in 50% of cases, neutral in 38% (for example `scan_0042.pdf`) and
  misleading in 12%.
- OCR noise (30% of documents), truncation (20%), shared company footers and image-only scans
  without any text (7%).

### Method

The data is split into three fixed sets (`training/common.py`, function `split`):

| Set | Content | Purpose |
|---|---|---|
| dev (2,081) | 27 template families | Model selection with cross-validation grouped by template family, so each validation fold only contains styles the model has not seen |
| test_iid (367) | Random 15% of the same 27 families | Conventional random-split result |
| test_unseen (552) | All documents of 6 held-out families, one per category | Simulates a new supplier, architect or document style |

In addition to accuracy, the evaluation measures calibration (expected calibration error and a
reliability plot) and the trade-off between coverage and accuracy. Because other teams will act on
the confidence score, its reliability matters as much as accuracy.

### Results

Full results are in `reports/evaluation_results.md`.

| Evaluation set | Macro-F1 | Accuracy | Keyword rules accuracy | ECE | Auto-accepted at 0.60 | Accuracy of auto-accepted |
|---|---|---|---|---|---|---|
| Cross-validation (dev) | 0.796 ± 0.147 | 0.866 | 0.803 | 0.043 | 82.4% | 95.3% |
| test_iid | 0.962 | 0.967 | 0.831 | 0.032 | 95.6% | 99.1% |
| test_unseen | 0.717 | 0.774 | 0.913 | 0.156 | 90.4% | 80.6% |

![Coverage versus accuracy](reports/risk_coverage.png)

### Conclusions

1. A random split overestimates performance. Accuracy is 96.7% on known styles and 77.4% on unseen
   styles. The grouped cross-validation result (86.6%) is the more realistic estimate, and it is the
   one used for model selection.
2. The model learned a shortcut: documents with amounts in euros are classified as quotes. All
   bill-of-quantities families in the training data are unpriced, while the held-out family is a
   priced cost estimate (begroting). 78 of its 80 documents were classified as `quote` with
   confidence around 0.999, as were 22 invoices (`reports/confusion_test_unseen.png`). Excluding
   this family, accuracy on unseen styles is 90.3%. This is a data issue rather than a modelling
   issue. The delivered model is trained on all families, including priced estimates, and the
   plan for real data below addresses it directly.
3. Confidence scores do not protect against new document types. Calibration is good on known
   styles (ECE 0.03) but poor on unseen styles (0.16). The review threshold handles ambiguous
   documents; new document types need monitoring (see the alarm on the review rate) and a feedback
   loop.
4. File names alone are not sufficient (macro-F1 0.51) and can be misleading. On test_iid, accuracy
   is 98.9%, 95.0% and 92.1% for informative, neutral and misleading file names respectively.
5. Scans without a text layer are mostly flagged for review (64%). In the end-to-end check, 1 of
   16 image-only files was accepted with a wrong label. OCR would address this (see below).
6. The processing pipeline preserves the model's decisions. Test documents rendered as real PDF,
   DOCX and image files and processed through the Lambda handler (`reports/e2e.md`) produce the
   same predictions as the model on the source text in all 56 cases, and all 72 files return
   HTTP 200.

### Limitations

- The data is synthetic, so the absolute scores do not predict performance on real 12Build
  documents. The evaluation method and the failure analysis do carry over.
- The keyword rules score higher than the model on test_unseen (91% versus 77%) but lower in
  cross-validation over 27 families (80% versus 87%). The held-out test contains only one family
  per category and therefore has high variance. In addition, the lexicon and the data generator
  were written together, which favours the rules.
- The test_unseen set was evaluated twice. The first run used a plain n-gram model (macro-F1 0.55
  on test_unseen). All subsequent changes were selected on cross-validation only
  (`reports/sweep.md`); test results were not used for any decision.
- The end-to-end check measures pipeline correctness, not accuracy, because the delivered model has
  seen those documents during training.

### Next steps with real data

1. Labelling: use existing folder or category metadata in the platform as weak labels, verify a
   sample of 500 to 1,000 documents stratified by tenant and category, and use LLM-assisted
   pre-labelling with human review.
2. Evaluate per tenant and over time (train on earlier months, test on later months), in line with
   the template-family split used here.
3. Benchmark zero-shot LLM classification on the same labelled set, comparing accuracy, cost and
   latency, in particular on unseen document styles.
4. Use the review queue and user corrections as training data and retrain on a regular schedule.

## Deployment on AWS

The service is ready to deploy with AWS SAM (`template.yaml` and `Dockerfile`):
`sam build && sam deploy --guided`.

Packaging. The function is deployed as a container image because numpy, scipy and scikit-learn
together take about 266 MB, above the 250 MB limit for zip packages. It runs on arm64 with 1,024 MB
of memory, which also provides the CPU needed for PDF parsing. The model artifact is included in the
image, so each image digest identifies both the code and the model version. Library versions are
pinned because the artifact is a pickle. The image contents were verified in a clean virtual
environment with only `requirements.txt` installed; the Docker build itself was not run in my
build environment.

Invocation. For synchronous use (user interface, other services) the function is available through a
Function URL with IAM authentication or through API Gateway. For processing at scale, the
recommended pattern is event-driven: a document upload event is sent through EventBridge to an SQS
queue, which invokes the Lambda in batches with partial-batch failure handling and a dead-letter
queue. The result is published as a `DocumentClassified` event and/or stored in DynamoDB. Requests
are made idempotent on `(document_id, model_version)` using Powertools and DynamoDB.

Scaling and cost. The function is stateless and scales horizontally. Reserved concurrency (50)
protects the document store. At roughly 0.3 s and 1 GB per document, compute cost is about $5 per
million documents per month on arm64, excluding Textract and LLM usage (based on current public
pricing).

OCR. When no text can be extracted, Amazon Textract can be called (asynchronous API for multi-page
documents) before classification. This only applies to scans (about 7% of documents), which keeps
the cost limited.

LLM fallback. Setting `LLM_FALLBACK_ENABLED=true` sends only low-confidence documents (5% to 18%,
depending on how familiar the document styles are) to Bedrock. Timeouts or invalid answers fall
back to the model's prediction.

Model lifecycle. A training job (CodeBuild or SageMaker Processing) produces the artifact and
`model_card.json`. Before deployment, CI runs the behavioural tests in
`tests/test_model_behaviour.py` and checks minimum metrics on a fixed, real evaluation set. New
versions are released behind a Lambda alias using weighted canary or shadow traffic. Because every
response and log line contains `model_version`, versions can be compared and rolled back easily.

Monitoring. Logs are structured JSON and include request, tenant and document IDs, but never
document content or URL signatures. Metrics (latency, confidence, review rate, missing text) are
published per category and model version. Alarms are defined for errors and for an increase in
the review rate, which is the main early indicator of new document types (conclusion 3). X-Ray
tracing is enabled.

Security. URLs must use HTTPS and an allow-listed host, redirects are not followed, document size
is limited, URL signatures are removed from logs, file types are detected from content, the model
artifact only comes from the build itself, and IAM permissions are minimal. In production the
allow-list would contain the real document store, or the function would read directly from S3
with tenant-scoped permissions.

## Assumptions

- The document store returns the file on a GET request to a pre-signed HTTPS URL. The signature is
  confidential and an expired URL returns 403. The store is mocked by `LocalDocumentFetcher`
  (`DOCSTORE_MODE=mock`, files in `fixtures/docstore/`), which applies the same URL rules as the
  HTTP fetcher.
- Documents are mostly PDF, with some DOCX files and scanned images. DWG, IFC and XLSX files are
  out of scope and return 415.
- Each document belongs to one category. Combined documents (for example a quote with an attached
  drawing) are assigned their main category; multi-label output is a possible extension.
- The first 15 pages and 20,000 characters contain enough information for classification.
- Documents are mainly in Dutch, some in English. The model itself is language-independent; the
  lexicon covers Dutch and English.
- "No costs" is interpreted as no paid services in the default configuration. The LLM fallback is
  optional.

## Repository structure

```
src/doc_classifier/   Lambda code (only this folder and artifacts/ are deployed)
training/             Data generation, sweep, evaluation, training, fixtures, end-to-end check
artifacts/            Model artifact and model card
reports/              Evaluation results, sweep, end-to-end check, figures
fixtures/docstore/    73 PDF, DOCX and image files for the mock store, including 9f1c2e7a.pdf
                      from the case example
events/               The case's example request and sample direct and API Gateway events
tests/                51 tests
template.yaml         SAM template
Dockerfile            Lambda container image
Makefile              Build and evaluation commands
```

## Use of AI tools

The service itself uses AI: a trained classifier (TF-IDF, domain lexicon and logistic regression),
with an optional LLM fallback on Amazon Bedrock for low-confidence documents.

To build it I used Claude (Anthropic) as a pair programmer. I set the direction (a self-trained
classification model rather than an LLM-only solution) and the constraints from the case: no
running cost, ready for Lambda, and Dutch construction documents. I used Claude to speed up
implementation: it produced most of the code, tests, synthetic data templates and deployment
files, which I then reviewed, ran (`make all`) and validated against the case requirements. I can
explain and justify each design decision in this repository.
