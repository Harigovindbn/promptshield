import json

import httpx
from fastapi.testclient import TestClient

from promptshield.gateway import create_app, create_mock_llm

PROMPT = "Draft a reply to Fatima Al Hashimi (fatima.h@company.ae, +971 50 123 4567) about her refund."


def make(tmp_path, policy=None):
    mock = create_mock_llm()
    app = create_app("http://mock-llm", policy, str(tmp_path / "audit.jsonl"),
                     transport=httpx.ASGITransport(app=mock))
    return TestClient(app), mock, tmp_path / "audit.jsonl"


def test_chat_redacts_before_upstream_and_restores_after(tmp_path):
    client, mock, audit = make(tmp_path)
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": PROMPT}]}, headers={"authorization": "Bearer test"})
    assert r.status_code == 200
    sent = json.dumps(mock.state.received[0])
    for secret in ("Fatima", "fatima.h@company.ae", "123 4567"):
        assert secret not in sent
    assert "<PERSON_1>" in sent and "<EMAIL_1>" in sent
    reply = r.json()["choices"][0]["message"]["content"]
    assert reply == "I received: " + PROMPT          # placeholders restored
    assert int(r.headers["x-promptshield-redactions"]) == 3
    log = audit.read_text()
    for secret in ("Fatima", "fatima.h@company.ae", "123 4567"):
        assert secret not in log                     # audit never stores raw values
    rec = json.loads(log.splitlines()[-1])
    assert rec["counts"] == {"PERSON": 1, "EMAIL": 1, "PHONE": 1}


def test_blocked_prompt_never_reaches_upstream(tmp_path):
    client, mock, _ = make(tmp_path)
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [
        {"role": "user", "content": "why does sk-proj-" + "Ab3" * 16 + " fail?"}]})
    assert r.status_code == 422
    assert r.json()["error"]["entity_types"] == ["API_KEY"]
    assert mock.state.received == []


def test_content_parts_are_redacted(tmp_path):
    client, mock, _ = make(tmp_path)
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "card 4111 1111 1111 1111"},
                                     {"type": "image_url", "image_url": {"url": "data:x"}}]}]})
    assert r.status_code == 200
    assert "4111" not in json.dumps(mock.state.received[0])


def test_redact_endpoint_and_health(tmp_path):
    client, _, _ = make(tmp_path, policy={"API_KEY": "mask"})
    assert client.get("/health").json()["policy"]["API_KEY"] == "mask"
    r = client.post("/v1/redact", json={"text": "call 050-123-4567"}).json()
    assert r["redacted"] == "call <PHONE_1>" and not r["blocked"]


def test_stream_not_supported(tmp_path):
    client, mock, _ = make(tmp_path)
    r = client.post("/v1/chat/completions", json={"model": "x", "stream": True,
                                                  "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and mock.state.received == []
