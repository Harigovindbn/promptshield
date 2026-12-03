"""FastAPI gateway that sits between your apps and an OpenAI-compatible LLM API.

    your app  --->  PromptShield  --->  LLM API (OpenAI, Azure OpenAI, a local model ...)
              <---  (restored)    <---  (sees placeholders only)

Endpoints
    POST /v1/chat/completions   OpenAI-compatible; redacts every message, forwards,
                                restores placeholders in the reply
    POST /v1/redact             redact text only (no upstream call), for testing a policy
    GET  /health
"""
from __future__ import annotations

import copy
import json
import os
import time
import uuid

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .audit import AuditLog, audit_record
from .redactor import Redactor, Session


def _redact_content(content, redactor: Redactor, session: Session, results: list):
    """Message content is either a string or a list of parts ({"type": "text", "text": ...})."""
    if isinstance(content, str):
        res = redactor.redact(content, session)
        results.append(res)
        return res.text
    if isinstance(content, list):
        new = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                part = dict(part)
                res = redactor.redact(part["text"], session)
                results.append(res)
                part["text"] = res.text
            new.append(part)
        return new
    return content


def create_app(upstream_url: str | None = None, policy: dict | None = None,
               audit_path: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
               redactor: Redactor | None = None) -> FastAPI:
    upstream_url = (upstream_url or os.environ.get("PROMPTSHIELD_UPSTREAM", "https://api.openai.com")).rstrip("/")
    if policy is None and os.environ.get("PROMPTSHIELD_POLICY"):
        with open(os.environ["PROMPTSHIELD_POLICY"], encoding="utf-8") as fh:
            policy = json.load(fh)
    key = os.environ.get("PROMPTSHIELD_FINGERPRINT_KEY", "promptshield-demo-key").encode()
    redactor = redactor or Redactor(policy, fingerprint_key=key)
    audit = AuditLog(audit_path or os.environ.get("PROMPTSHIELD_AUDIT_LOG", "promptshield-audit.jsonl"))
    app = FastAPI(title="PromptShield", version="0.1.0")
    app.state.redactor = redactor

    @app.get("/health")
    def health():
        return {"status": "ok", "upstream": upstream_url, "policy": redactor.policy}

    @app.post("/v1/redact")
    async def redact(payload: dict):
        text = payload.get("text", "")
        t0 = time.perf_counter()
        res = redactor.redact(text)
        ms = (time.perf_counter() - t0) * 1000
        rec = audit_record([res], route="/v1/redact")
        audit.write(rec)
        return {
            "redacted": res.text,
            "blocked": res.blocked,
            "blocked_types": res.blocked_types,
            "findings": [{"type": f.type, "action": f.action, "placeholder": f.placeholder,
                          "start": f.start, "end": f.end, "detector": f.source} for f in res.findings],
            "latency_ms": round(ms, 3),
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:16]
        session, results = Session(), []
        t0 = time.perf_counter()
        out_body = copy.deepcopy(body)
        for msg in out_body.get("messages", []):
            if "content" in msg:
                msg["content"] = _redact_content(msg["content"], redactor, session, results)
        redact_ms = (time.perf_counter() - t0) * 1000

        if any(r.blocked for r in results):
            types = sorted({t for r in results for t in r.blocked_types})
            audit.write(audit_record(results, request_id, "/v1/chat/completions", None))
            return JSONResponse(status_code=422, content={"error": {
                "type": "blocked_by_policy",
                "message": f"Prompt not sent: it contains {', '.join(types)}, which the policy blocks.",
                "entity_types": types, "request_id": request_id}})

        if out_body.get("stream"):
            return JSONResponse(status_code=400, content={"error": {
                "type": "unsupported", "message": "stream=true is not supported yet; send stream=false."}})

        headers = {"content-type": "application/json"}
        if "authorization" in request.headers:
            headers["authorization"] = request.headers["authorization"]
        async with httpx.AsyncClient(transport=transport, timeout=120) as client:
            up = await client.post(f"{upstream_url}/v1/chat/completions", json=out_body, headers=headers)
        t1 = time.perf_counter()
        try:
            data = up.json()
        except ValueError:
            data = {"error": {"type": "upstream_error", "message": up.text[:500]}}
        for choice in data.get("choices", []) if isinstance(data, dict) else []:
            m = choice.get("message") or {}
            if isinstance(m.get("content"), str):
                m["content"] = session.restore(m["content"])
        restore_ms = (time.perf_counter() - t1) * 1000
        audit.write(audit_record(results, request_id, "/v1/chat/completions", up.status_code))
        n = sum(1 for r in results for f in r.findings if f.action != "allow")
        return JSONResponse(status_code=up.status_code, content=data, headers={
            "x-promptshield-request-id": request_id,
            "x-promptshield-redactions": str(n),
            "x-promptshield-overhead-ms": f"{redact_ms + restore_ms:.2f}",
        })

    return app


def create_mock_llm() -> FastAPI:
    """A stand-in LLM for demos and tests: replies by quoting the prompt it received,
    so you can see exactly what would have left your network."""
    mock = FastAPI(title="mock-llm")
    mock.state.received = []

    @mock.post("/v1/chat/completions")
    async def complete(body: dict):
        mock.state.received.append(body)
        last = body["messages"][-1]["content"]
        if isinstance(last, list):
            last = " ".join(p.get("text", "") for p in last if isinstance(p, dict))
        return {"id": "mock-1", "object": "chat.completion", "model": body.get("model", "mock"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": f"I received: {last}"}}]}

    return mock
