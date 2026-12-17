from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ragpat.api import create_app
from ragpat.config import Settings
from ragpat.index import download_artefacts, upload_artefacts
from ragpat.pipeline import build_components
from ragpat.testing import FakeChatModel, fake_embeddings, last_human


def fake_components():
    llm = FakeChatModel(
        rules=[(lambda m: "310 trucks" in last_human(m), lambda m: AIMessage(content="310 trucks [road-division]"))]
    )
    return build_components(Settings(corpus_dir="data/corpus", agent_max_steps=2), llm, fake_embeddings())


client = TestClient(create_app(fake_components))


def test_health_before_and_after_loading():
    assert client.get("/health").json()["status"] == "ok"


def test_ask_simple_returns_answer_sources_and_usage():
    r = client.post("/ask", json={"question": "How many trucks are in the Road division's fleet?", "pattern": "simple"})
    assert r.status_code == 200
    body = r.json()
    assert "310" in body["answer"] and "road-division" in body["sources"]
    assert body["model_calls"] == 1 and body["input_tokens"] > 0
    assert client.get("/health").json()["loaded"] is True


def test_ask_every_pattern():
    for pattern in ("simple", "graph", "agentic"):
        assert (
            client.post("/ask", json={"question": "Who leads the Platform team?", "pattern": pattern}).status_code
            == 200
        )


def test_ask_validates_input():
    assert client.post("/ask", json={"question": "hi", "pattern": "simple"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "pattern": "magic"}).status_code == 422


class FakeS3:
    def __init__(self):
        self.store = {}

    def upload_file(self, filename, bucket, key):
        self.store[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket, key, filename):
        Path(filename).write_bytes(self.store[(bucket, key)])


def test_artefacts_round_trip_through_s3(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("chunks.jsonl", "vectors.json", "graph.json"):
        (src / name).write_text(name)
    s3 = FakeS3()
    keys = upload_artefacts(s3, "bucket", "rag/index/", src)
    assert keys == ["rag/index/chunks.jsonl", "rag/index/vectors.json", "rag/index/graph.json"]
    out = download_artefacts(s3, "bucket", "rag/index", tmp_path / "dst")
    assert (out / "graph.json").read_text() == "graph.json"


def test_lambda_adapter_handles_an_api_gateway_http_event():
    import json

    from mangum import Mangum

    handler = Mangum(create_app(fake_components), lifespan="off")
    event = {
        "version": "2.0",
        "routeKey": "POST /ask",
        "rawPath": "/ask",
        "rawQueryString": "",
        "headers": {"content-type": "application/json"},
        "requestContext": {
            "http": {"method": "POST", "path": "/ask", "protocol": "HTTP/1.1", "sourceIp": "1.2.3.4", "userAgent": "t"},
            "requestId": "r",
            "stage": "$default",
        },
        "body": json.dumps({"question": "How many trucks are in the Road division's fleet?", "pattern": "simple"}),
        "isBase64Encoded": False,
    }
    resp = handler(event, None)
    assert resp["statusCode"] == 200
    assert "310" in json.loads(resp["body"])["answer"]
