"""Structured JSON logs + CloudWatch Embedded Metric Format (EMF).

EMF lets us emit metrics (latency, confidence, needs_review rate per category) by just printing
a JSON line; CloudWatch extracts them, no PutMetricData calls or extra latency needed.
Document content and signed URLs are never logged.
"""

from __future__ import annotations

import json
import logging
import sys
import time

NAMESPACE = "DocClassifier"
SERVICE = "doc-classifier"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "time": round(record.created, 3),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level)
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        for h in list(root.handlers):  # Lambda pre-installs a plain-text handler
            root.removeHandler(h)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)


def emit_metrics(dimensions: dict[str, str], metrics: dict[str, tuple[float, str]]) -> None:
    """metrics: name -> (value, unit). Printed to stdout as one EMF document."""
    doc = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": NAMESPACE,
                    # per-dimension detail + one service-wide series (what the alarms watch)
                    "Dimensions": [list(dimensions.keys()), ["Service"]],
                    "Metrics": [{"Name": n, "Unit": u} for n, (_, u) in metrics.items()],
                }
            ],
        },
        **dimensions,
        "Service": SERVICE,
        **{n: v for n, (v, _) in metrics.items()},
    }
    print(json.dumps(doc), flush=True)
