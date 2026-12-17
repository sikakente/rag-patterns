# rag-patterns

Three ways to answer questions over your own documents, built side by side and scored by the same evaluation harness:

- **Simple RAG**: retrieve the most relevant chunks, answer from them.
- **GraphRAG**: extract an entity graph from the documents, answer from the neighbourhood of the entities a question mentions.
- **Agentic RAG**: give the model search and graph tools and let it decide what to look up, step by step.

Each pattern runs on the same fictional corpus and the same golden questions, so the comparison shows where each one wins and what it costs.

Built with LangChain and LangGraph on AWS: Amazon Bedrock for the models, artefacts in S3, and a FastAPI service on Lambda behind API Gateway, provisioned with Terraform.

> **Status:** work in progress. See [PLAN.md](PLAN.md).

## Results

<!-- RESULTS:START -->
_No evaluation run published yet. This table is written by `ragpat/report.py` from the JSON in `results/`; nothing in it is typed by hand._
<!-- RESULTS:END -->

## Licence

MIT
