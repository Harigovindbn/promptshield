"""Redaction engine: detect -> apply policy -> replace with placeholders -> restore.

    >>> r = Redactor()
    >>> res = r.redact("Email Sara Khan at sara.khan@example.com")
    >>> res.text
    'Email <PERSON_1> at <EMAIL_1>'
    >>> res.restore("I wrote to <PERSON_1> (<EMAIL_1>).")
    'I wrote to Sara Khan (sara.khan@example.com).'

The placeholder -> original value map lives only in memory for one request
(or one conversation, if the caller reuses a Session). It is never logged.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field

from .ner import PersonTagger
from .rules import ENTITY_TYPES, Span, find_rule_spans, resolve_overlaps

ACTIONS = ("mask", "block", "allow")
DEFAULT_POLICY = {
    "PERSON": "mask",
    "EMAIL": "mask",
    "PHONE": "mask",
    "CARD": "mask",
    "NATIONAL_ID": "mask",
    "API_KEY": "block",   # a leaked secret must never reach a third party
}
PLACEHOLDER_RE = re.compile(r"<(" + "|".join(ENTITY_TYPES) + r")_(\d+)>")


def validate_policy(policy: dict) -> dict:
    merged = dict(DEFAULT_POLICY)
    for k, v in (policy or {}).items():
        if k not in ENTITY_TYPES:
            raise ValueError(f"unknown entity type in policy: {k}")
        if v not in ACTIONS:
            raise ValueError(f"policy action for {k} must be one of {ACTIONS}, got {v!r}")
        merged[k] = v
    return merged


@dataclass
class Session:
    """Placeholder map shared across the messages of one request."""
    forward: dict[tuple[str, str], str] = field(default_factory=dict)   # (type, value) -> placeholder
    reverse: dict[str, str] = field(default_factory=dict)               # placeholder -> value
    counters: dict[str, int] = field(default_factory=dict)

    def placeholder_for(self, etype: str, value: str) -> str:
        key = (etype, value)
        if key not in self.forward:
            n = self.counters.get(etype, 0) + 1
            self.counters[etype] = n
            ph = f"<{etype}_{n}>"
            self.forward[key] = ph
            self.reverse[ph] = value
        return self.forward[key]

    def restore(self, text: str) -> str:
        return PLACEHOLDER_RE.sub(lambda m: self.reverse.get(m.group(0), m.group(0)), text)


@dataclass
class Finding:
    type: str
    start: int
    end: int
    action: str
    placeholder: str | None
    source: str
    fingerprint: str   # keyed hash of the value: lets you correlate, never reveals it


@dataclass
class RedactionResult:
    text: str
    findings: list[Finding]
    blocked: bool
    session: Session

    def restore(self, text: str) -> str:
        return self.session.restore(text)

    @property
    def blocked_types(self) -> list[str]:
        return sorted({f.type for f in self.findings if f.action == "block"})


class Redactor:
    def __init__(self, policy: dict | None = None, tagger: PersonTagger | None = None,
                 use_ner: bool = True, fingerprint_key: bytes = b"promptshield-demo-key"):
        self.policy = validate_policy(policy or {})
        self.use_ner = use_ner
        self.tagger = tagger if tagger is not None else (PersonTagger.load() if use_ner else None)
        self._key = fingerprint_key

    def detect(self, text: str) -> list[Span]:
        spans = find_rule_spans(text)
        if self.use_ner and self.tagger is not None:
            spans.extend(self.tagger.find_spans(text))
        return resolve_overlaps(spans)

    def fingerprint(self, value: str) -> str:
        return hmac.new(self._key, value.encode(), hashlib.sha256).hexdigest()[:12]

    def redact(self, text: str, session: Session | None = None) -> RedactionResult:
        session = session or Session()
        spans = self.detect(text)
        out, pos, findings, blocked = [], 0, [], False
        for sp in spans:
            value = text[sp.start:sp.end]
            action = self.policy[sp.type]
            ph = None
            if action == "allow":
                pass
            else:
                if action == "block":
                    blocked = True
                ph = session.placeholder_for(sp.type, value)
                out.append(text[pos:sp.start])
                out.append(ph)
                pos = sp.end
            findings.append(Finding(sp.type, sp.start, sp.end, action, ph, sp.source, self.fingerprint(value)))
        out.append(text[pos:])
        return RedactionResult("".join(out), findings, blocked, session)
