# rag-patterns

Three ways to answer questions over your own documents, built side by side with **LangChain** and **LangGraph**, deployed on **AWS**, and scored by one evaluation harness:

| Pattern | Idea | Model calls per question |
|---|---|---|
| **Simple RAG** | Retrieve the most relevant chunks, answer from them | 1 |
| **GraphRAG** | Extract an entity graph, answer from the neighbourhood of the entities the question mentions | 2 |
| **Agentic RAG** | A LangGraph agent searches, reads, refines and follows relationships until it can answer | 2 to 7 |

All three run on the same fictional corpus and the same golden questions, so the comparison shows where each one wins and what that costs in tokens and latency.

> **Status:** code, tests, infrastructure and CI are in place; the results table below is filled in only from a real run against Bedrock. See [PLAN.md](PLAN.md).

## Results

<!-- RESULTS:START -->
_No evaluation run published yet. This table is written by `ragpat report` from the JSON in `results/`; nothing in it is typed by hand._
<!-- RESULTS:END -->

## The test set

The corpus describes **Kestrel Freight**, a fictional logistics company: 11 short documents covering leadership, teams, projects, vendors, offices, an incident report and policies. It is fictional on purpose, so a model cannot answer from what it memorised in training; every correct answer has to come from retrieval.

The [golden set](data/golden.jsonl) has 24 questions in three kinds:

```mermaid
flowchart LR
    subgraph S["Single-hop (8)"]
        S1["How many trucks are in<br/>the Road fleet?"] --> D1["road-division"]
    end
    subgraph M["Multi-hop (10)"]
        M1["When does the map vendor<br/>used by Heron renew?"] --> D2["project-heron:<br/>Heron uses Cartolabs"]
        D2 --> D3["vendors:<br/>Cartolabs renews 30 June 2025"]
    end
    subgraph A["Aggregation (6)"]
        A1["How many staff across<br/>all offices?"] --> D4["offices:<br/>220 + 85 + 40"]
    end
```

Multi-hop questions are the interesting ones: the second lookup depends on the answer to the first, and the question rarely shares words with the document that holds the final fact. A test checks that every expected answer is actually stated in the documents the question cites.

## How each pattern works

### Simple RAG

One hybrid retrieval, one model call. BM25 catches exact names; FAISS embeddings catch paraphrases; reciprocal rank fusion merges the two lists.

```mermaid
flowchart LR
    Q["Question"] --> BM["BM25<br/>exact terms"]
    Q --> VEC["FAISS<br/>Titan embeddings"]
    BM --> RRF["Reciprocal rank fusion<br/>top k chunks"]
    VEC --> RRF
    RRF --> P["Prompt: rules + chunks<br/>tagged with doc ids"]
    P --> LLM["Bedrock chat model"]
    LLM --> ANS["Answer + cited sources"]
```

Strong on single-hop questions. Weak when the fact needed is two documents away from anything that matches the question.

### GraphRAG

At build time the model reads every chunk and extracts facts as triples. Each edge remembers the chunk it came from. At question time the pattern links the question's entities to graph nodes, walks two hops out, and answers from those facts plus the source passages behind them.

```mermaid
flowchart TB
    subgraph build["Build once (ragpat build-index)"]
        C["Chunks"] --> X["Bedrock: extract<br/>subject / relation / object"]
        X --> G[("Entity graph<br/>networkx, saved as JSON")]
    end
    subgraph query["Each question"]
        Q["Question"] --> L["Bedrock: which entities<br/>does it mention?"]
        L --> N["Link to graph nodes"]
        G --> N
        N --> H["Expand 2 hops"]
        H --> F["Facts + source passages"]
        F --> LLM["Bedrock: answer"]
    end
```

The two-hop walk is what joins documents. For "when does the map vendor used by Heron renew?", one hop from `Project Heron` reaches `Cartolabs`, and the second reaches `30 June 2025`:

```mermaid
flowchart TB
    H["Project Heron"] -- "uses vendor" --> C["Cartolabs"]
    C -- "contract renewal" --> D["30 June 2025"]
    C -- "based in" --> L["Lyon"]
    S["Sofia Marchetti"] -- "lead engineer of" --> H
```

### Agentic RAG

A LangGraph state machine. The agent node calls the model with two tools; if the model asks for a tool, the tool node runs it and the result goes back to the agent. The loop ends when the model answers without calling a tool, or when the step limit forces a final answer.

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: model requests a tool
    tools --> agent: tool result added to messages
    agent --> [*]: model answers
    agent --> final: step limit reached
    final --> [*]
    state tools {
        search_documents: search_documents(query)<br/>hybrid retrieval
        graph_neighbours: graph_neighbours(entity)<br/>one hop in the graph
    }
```

On the Heron question the agent searches "Project Heron map data vendor", reads that the vendor is Cartolabs, then searches "Cartolabs contract renewal". The tests run exactly this sequence. The flexibility costs extra model calls, which the results table makes visible.

## How the evaluation works

```mermaid
flowchart LR
    GS["Golden set<br/>24 questions"] --> RUN["Run pattern<br/>with usage tracker"]
    RUN --> SC["Score each answer"]
    SC --> C1["Correct: contains every<br/>required fact; 'I don't know'<br/>never counts"]
    SC --> C2["Recall: share of supporting<br/>documents retrieved"]
    SC --> C3["Tokens, model calls,<br/>cost, latency"]
    C1 --> J["results/pattern.json"]
    C2 --> J
    C3 --> J
    J --> REP["ragpat report<br/>README table"]
```

Cost uses the per-million-token prices you pass in, because they vary by model and region. Runs with fake models write to `results/fake/`, and the report refuses to publish them.

## AWS architecture

```mermaid
flowchart LR
    U["Client"] -->|"POST /ask"| APIGW["API Gateway<br/>HTTP API, throttled"]
    APIGW --> L["Lambda<br/>container image<br/>FastAPI + Mangum"]
    L -->|"cold start: GetObject"| S3[("S3<br/>chunks, vectors, graph<br/>as JSON")]
    L -->|"InvokeModel"| BR["Amazon Bedrock<br/>chat + Titan embeddings"]
    L --> CW["CloudWatch Logs"]
    ECR["ECR"] -.->|image| L
    DEV["ragpat build-index"] -->|"upload"| S3
    DEV -->|"extract + embed"| BR
```

- **Nothing idles at a cost.** The index is built once, stored in S3 as JSON and loaded into the Lambda at cold start. There is no always-on vector database or graph database; Lambda, API Gateway and Bedrock all bill per request.
- **No pickled artefacts.** The FAISS index is rebuilt from stored JSON vectors rather than unpickled from S3, so a tampered artefact cannot execute code.
- **Least-privilege IAM.** The Lambda can write its own logs, read only the index prefix, and invoke only the configured Bedrock models.
- **Public endpoint, bounded spend.** API Gateway throttling caps requests per second, which caps Bedrock cost.
- **One trade-off:** HTTP APIs time out at 30 seconds, which bounds the agent's step budget.

## Quickstart

Offline, no AWS account needed:

```bash
pip install -e ".[api,dev]"
pytest -q                                   # 40 tests, fake models
ragpat eval --pattern all --fake --limit 3  # smoke test; results/fake/ only
```

On AWS (Bedrock model access enabled for your chat and embedding models in the region):

```bash
make infra-base REGION=us-east-1     # ECR repository and S3 bucket
make deploy     REGION=us-east-1     # build and push the image, then Lambda + API Gateway
make index      REGION=us-east-1     # extract the graph and embeddings with Bedrock, upload to S3
make ask PATTERN=agentic             # try it

make eval INPUT_PRICE=<usd per 1M input tokens> OUTPUT_PRICE=<usd per 1M output tokens>
make report                          # writes the table above
make destroy                         # remove everything
```

Models are set with `BEDROCK_CHAT_MODEL` and `BEDROCK_EMBED_MODEL` (and the matching Terraform variables). For cross-region inference profiles, also set `bedrock_model_arns` so IAM allows the profile and its underlying models.

## Repository layout

```
ragpat/
  corpus.py, retrieval.py     loading, chunking, BM25 / FAISS / hybrid retrievers
  patterns/simple.py          LCEL chain
  patterns/graph.py           triple extraction, entity linking, k-hop expansion
  patterns/agentic.py         LangGraph agent with search and graph tools
  evaluate.py, report.py      scoring and the README table
  index.py, api.py, cli.py    artefacts and S3, FastAPI + Lambda handler, command line
  testing.py                  fake chat model and embeddings for offline tests
data/corpus/, data/golden.jsonl
infra/terraform/              S3, ECR, Lambda, IAM, API Gateway
```

## Licence

MIT
