# AWS Lambda container image for the rag-patterns API.
FROM public.ecr.aws/lambda/python:3.12

COPY pyproject.toml README.md ${LAMBDA_TASK_ROOT}/
COPY ragpat ${LAMBDA_TASK_ROOT}/ragpat
RUN pip install --no-cache-dir "${LAMBDA_TASK_ROOT}[api]"

# Artefacts are downloaded from S3 at cold start; nothing model-related is baked in.
CMD ["ragpat.api.handler"]
