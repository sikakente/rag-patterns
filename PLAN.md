# Build plan

This file is the source of truth for what is done and what comes next. Work happens in small milestones; each milestone ends with a commit and a push, and its box is ticked here **in the same commit**. Anyone (or any automated session) resuming work should:

1. Pull `main`.
2. Find the first unticked milestone below.
3. Build only that milestone and meet its acceptance checks (`ruff check .`, `ruff format --check .`, `pytest -q` must pass).
4. Tick the box, add a one-line dated note under "Log", commit with a message starting `Mn:` followed by an imperative summary (for example `M2: Add BM25 retriever`), and push.
5. Repeat until all milestones are ticked or the session runs out.

Rules: never commit API keys; tests must run offline with the fake LLM; never invent evaluation numbers (results come only from real runs written by `ragpat/report.py`).

## Milestones

- [x] **M1: Skeleton.** README outline, PLAN.md, pyproject, licence, gitignore.
- [ ] **M2: Core.** OpenAI-compatible chat/embeddings client with token and latency metering, a deterministic fake LLM for tests, document loading and chunking, BM25 and embedding retrievers. Unit tests.
- [ ] **M3: Dataset.** A fictional corpus (so models cannot answer from pre-training) of interlinked documents, plus a golden set of single-hop, multi-hop and aggregation questions with answers, aliases and supporting documents. A test checks every supporting document exists and every answer is stated in its supporting documents.
- [ ] **M4: Simple RAG.** Retrieve top-k chunks, answer from them with citations. Tests with the fake LLM.
- [ ] **M5: GraphRAG.** LLM triple extraction into an entity graph with chunk provenance (cached to disk), question entity linking, k-hop neighbourhood retrieval, answer from triples plus source chunks. Tests with the fake LLM.
- [ ] **M6: Agentic RAG.** Tool-calling loop (search chunks, explore graph neighbours, finish) with a step limit and a recorded trace. Tests with the fake LLM.
- [ ] **M7: Eval harness.** Run any pattern over the golden set; score answer correctness (normalised match against answer and aliases), retrieval recall against supporting documents, tokens, cost (prices passed in) and latency; write JSON; `report.py` renders a comparison table into the README by pattern and question type. Tests.
- [ ] **M8: CI and docs.** GitHub Actions (ruff, pytest), README with illustrative diagrams of each pattern and the evaluation pipeline, quickstart.
- [ ] **M9: First real run (needs Kenneth).** Run all three patterns against a real model with an API key, commit `results/` and the generated README table. Automated sessions must stop here and leave a note, because this needs a key and spends money.

## Log

- 2026-12-17 M1: skeleton.
