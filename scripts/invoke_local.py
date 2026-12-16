"""Invoke the handler locally against the mock document store.

    DOCSTORE_MODE=mock python scripts/invoke_local.py events/sample_event.json
"""

import json
import os
import sys

os.environ.setdefault("DOCSTORE_MODE", "mock")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from doc_classifier.handler import lambda_handler  # noqa: E402

event = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "events/sample_event.json"))
print(json.dumps(lambda_handler(event, None), indent=2))
