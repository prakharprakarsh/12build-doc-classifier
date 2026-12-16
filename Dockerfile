# Lambda container image (zip packages are capped at 250 MB unzipped; numpy+scipy+sklearn make
# images the simpler, more reproducible choice). Build: docker build -t doc-classifier .
FROM public.ecr.aws/lambda/python:3.13

COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY src/doc_classifier ${LAMBDA_TASK_ROOT}/doc_classifier
COPY artifacts/model.joblib artifacts/model_card.json ${LAMBDA_TASK_ROOT}/artifacts/

ENV MODEL_PATH=${LAMBDA_TASK_ROOT}/artifacts/model.joblib \
    DOCSTORE_MODE=http \
    PYTHONDONTWRITEBYTECODE=1

CMD ["doc_classifier.handler.lambda_handler"]
