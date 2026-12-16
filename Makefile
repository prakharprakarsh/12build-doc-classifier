PY := PYTHONPATH=src:. python3

.PHONY: install data sweep evaluate train fixtures e2e test lint all docker invoke

install:      ## dev dependencies
	pip install -r requirements-dev.txt

data:         ## synthetic corpus -> data/corpus.jsonl
	$(PY) -m training.generate_data

sweep:        ## hyper-parameter sweep (leave-templates-out CV) -> reports/sweep.md
	$(PY) -m training.sweep

evaluate:     ## model selection + test evaluation -> reports/
	$(PY) -m training.evaluate

train:        ## shipped artifact -> artifacts/model.joblib
	$(PY) -m training.train

fixtures:     ## render test docs to PDF/DOCX/images for the mock store
	$(PY) -m training.render_fixtures

e2e:          ## run fixtures through the real handler -> reports/e2e.md
	DOCSTORE_MODE=mock $(PY) -m training.e2e_check

test:
	python3 -m pytest -q

lint:
	ruff check src training tests scripts

all: data evaluate train fixtures e2e lint test

invoke:
	DOCSTORE_MODE=mock python3 scripts/invoke_local.py events/case_example_event.json

docker:
	docker build -t doc-classifier .
