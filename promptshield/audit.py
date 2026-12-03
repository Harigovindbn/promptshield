"""Append-only audit log (JSON Lines).

Each line records WHAT was found and WHAT was done, never the value itself:
entity type, position, action, detector and a keyed fingerprint (HMAC-SHA256,
first 12 hex chars). The fingerprint lets a security team see that the same
email address was sent 40 times this week without the log ever containing it.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .redactor import RedactionResult


def audit_record(results: list[RedactionResult], request_id: str | None = None,
                 route: str = "", upstream_status: int | None = None) -> dict:
    findings = []
    for msg_index, res in enumerate(results):
        for f in res.findings:
            findings.append({
                "message": msg_index, "type": f.type, "start": f.start, "end": f.end,
                "action": f.action, "placeholder": f.placeholder, "detector": f.source,
                "fingerprint": f.fingerprint,
            })
    counts: dict[str, int] = {}
    for f in findings:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "request_id": request_id or uuid.uuid4().hex[:16],
        "route": route,
        "blocked": any(r.blocked for r in results),
        "counts": counts,
        "findings": findings,
        "upstream_status": upstream_status,
    }


class AuditLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
