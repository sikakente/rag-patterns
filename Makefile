REGION    ?= us-east-1
IMAGE_TAG ?= $(shell git rev-parse --short HEAD)
TF        := terraform -chdir=infra/terraform
TF_VARS   := -var region=$(REGION) -var image_tag=$(IMAGE_TAG)
INPUT_PRICE  ?= 0
OUTPUT_PRICE ?= 0

.PHONY: help install lint test infra-init infra-base image deploy index ask eval report destroy

help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1

install:
	pip install -e ".[api,dev]"

lint:
	ruff check . && ruff format --check .
	$(TF) fmt -check -recursive

test:
	pytest -q

infra-init:
	$(TF) init

# The Lambda needs an image in ECR before it can be created, so create the registry and bucket first.
infra-base: infra-init
	$(TF) apply $(TF_VARS) -target=aws_ecr_repository.api -target=aws_s3_bucket.artefacts

image:
	$(eval REPO := $(shell $(TF) output -raw ecr_repository_url))
	aws ecr get-login-password --region $(REGION) | docker login --username AWS --password-stdin $(firstword $(subst /, ,$(REPO)))
	docker build --platform linux/amd64 --provenance=false -t $(REPO):$(IMAGE_TAG) .
	docker push $(REPO):$(IMAGE_TAG)

deploy: image
	$(TF) apply $(TF_VARS)

# Build the index with Bedrock (one extraction call per chunk) and upload it to the bucket.
index:
	ARTEFACT_BUCKET=$(shell $(TF) output -raw artefact_bucket) AWS_REGION=$(REGION) ragpat build-index --upload

ask:
	curl -s -X POST "$(shell $(TF) output -raw api_url)/ask" -H 'content-type: application/json' \
	  -d '{"question": "When is the contract renewal for the map data vendor used by Project Heron?", "pattern": "$(or $(PATTERN),agentic)"}' | python3 -m json.tool

eval:
	AWS_REGION=$(REGION) ragpat eval --pattern all --input-price $(INPUT_PRICE) --output-price $(OUTPUT_PRICE)

report:
	ragpat report

destroy:
	$(TF) destroy $(TF_VARS)
