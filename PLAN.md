# Build plan

This file is the source of truth for what is done and what comes next. Work happens in small milestones; each milestone ends with a commit and a push, and its box is ticked here **in the same commit**. Anyone (or any automated session) resuming work should:

1. Pull `main`.
2. Find the first unticked milestone below.
3. Build only that milestone and meet its acceptance checks (`ruff check .`, `ruff format --check .`, `pytest -q` must pass).
4. Tick the box, add a one-line dated note under "Log", commit with a message starting `Mn:` followed by an imperative summary (for example `M2: Add BM25 retriever`), and push.
5. Repeat until all milestones are ticked or the session runs out.

Rules: never commit credentials; tests must run offline with fake models (no AWS calls); never invent evaluation numbers (results come only from real runs written by `ragpat/report.py`).

## Decisions

- **Frameworks:** LangChain for models, documents, retrievers and chains; LangGraph for the agentic pattern.
- **Models:** Amazon Bedrock (chat model and Titan embeddings) via `langchain-aws`, configured by environment variables.
- **Storage:** chunks, a FAISS index and the knowledge graph are built offline, stored as artefacts in S3, and loaded into the Lambda at cold start. No always-on database.
- **Hosting:** FastAPI app in a container image on AWS Lambda behind an API Gateway HTTP API (Mangum adapter).
- **Infrastructure:** Terraform.

## Milestones

- [x] **M1: Skeleton.** README outline, PLAN.md, pyproject, licence, gitignore.
- [x] **M2: Core.** Settings from environment, Bedrock chat and embedding factories, a usage tracker callback (tokens, model calls, latency), markdown loading and chunking into LangChain documents, BM25, FAISS and hybrid (reciprocal rank fusion) retrievers. Fake models for tests. Unit tests.
- [x] **M3: Dataset.** A fictional corpus (so models cannot answer from pre-training) of interlinked documents, plus a golden set of single-hop, multi-hop and aggregation questions with answers, aliases and supporting documents. A test checks every supporting document exists and every answer is stated in its supporting documents.
- [x] **M4: Simple RAG.** LCEL chain: hybrid retrieval, prompt, Bedrock model, answer with cited sources. Tests with fakes.
- [x] **M5: GraphRAG.** LLM triple extraction into a networkx entity graph with chunk provenance, saved as JSON; question entity linking, k-hop neighbourhood retrieval, answer from triples plus source chunks. Tests with fakes.
- [x] **M6: Agentic RAG.** LangGraph agent with tools to search chunks and explore graph neighbours, a step limit and a recorded trace of tool calls and sources. Tests with fakes.
- [x] **M7: Eval harness.** Run any pattern over the golden set; score answer correctness (normalised match against answer and aliases), retrieval recall against supporting documents, tokens, cost (prices passed in) and latency; write JSON; `report.py` renders a comparison table into the README by pattern and question type. Tests.
- [x] **M8: Index build and API.** CLI that builds artefacts (chunks, FAISS, graph) and uploads them to S3; FastAPI app with `POST /ask` and `GET /health`, loading artefacts from S3 at cold start; Mangum Lambda handler; Dockerfile on the AWS Lambda Python base image. API tests with fakes.
- [x] **M9: Infrastructure.** Terraform: S3 artefact bucket, ECR repository, Lambda from a container image, least-privilege IAM (Bedrock invoke on the configured models, read on the artefact bucket), API Gateway HTTP API, CloudWatch log retention. Makefile for build, push, deploy.
- [x] **M10: CI and docs.** GitHub Actions (ruff, pytest, terraform fmt and validate, docker build), README with illustrative diagrams of each pattern, the evaluation pipeline and the AWS architecture, plus a quickstart.
- [x] **M11: Fix CI.** First CI run on GitHub: fix whatever fails (Terraform and the Docker build could not run in the build environment). Done when the workflow is green.
- [ ] **M12: First real run (needs Kenneth).** Enable Bedrock model access, deploy, build the index, run all three patterns over the golden set, commit `results/` and the generated README table. Automated sessions must stop here and leave a note, because this needs AWS credentials and spends money.

## Log

- 2026-12-17 M1: skeleton.
- 2026-12-17 Re-planned for AWS (Bedrock, S3 artefacts, Lambda + API Gateway, Terraform) with LangChain and LangGraph.
- 2026-12-17 M2: LangChain core (settings, Bedrock factories, usage tracker, splitting, BM25/FAISS/hybrid). FAISS index is rebuilt from JSON vectors, never unpickled from S3. Follow-up: move FAISS off the sunset langchain-community package to a standalone integration once approved.
- 2026-12-17 M3: Kestrel Freight corpus (11 docs) and 24 golden questions (8 single-hop, 10 multi-hop, 6 aggregation); tests check every answer is stated in its supporting docs.
- 2026-12-17 M4: simple RAG as an LCEL chain that keeps retrieved docs for scoring.
- 2026-12-17 M5: GraphRAG with triple extraction, entity linking and k-hop expansion; graph saved as node-link JSON. Tests show 2 hops reach a fact 1 hop cannot.
- 2026-12-17 M6: LangGraph agent (search + graph tools, content_and_artifact for source tracking, hard step limit that forces a final answer).
- 2026-12-17 M7: eval harness (correctness, recall, tokens, cost, latency), report generator that refuses --fake results, `ragpat eval|report` CLI, local artefact save/load. Smoke-ran all three patterns offline.
- 2026-12-17 M8: build-index CLI with S3 upload, FastAPI /ask and /health, Mangum Lambda handler (tested with an HTTP API v2 event), Dockerfile on the Lambda Python base image. Docker build not run locally; CI covers it.
- 2026-12-17 M9: Terraform (S3 with SSE, versioning and public access block; ECR with scanning and lifecycle; Lambda image; least-privilege IAM; HTTP API with throttling; log retention) and Makefile. terraform validate not run locally; CI covers it.
- 2026-12-17 M10: CI (python, terraform, docker build + handler import) and full README with diagrams (test set, each pattern, graph walk, LangGraph loop, eval pipeline, AWS architecture).
- 2026-12-17 M11: first CI run green (ruff, 40 tests, terraform validate, docker build with handler import).
