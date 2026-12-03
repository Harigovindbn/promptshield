"""Measure detection quality and added latency on a labelled JSONL file.

Metrics (per entity type and overall)
    precision  of the things we redacted, how many were really that entity
    recall     of the real entities, how many we found (exact span and type)
    F1         harmonic mean of the two
    leak rate  share of real entities whose original text is still readable
               in the redacted prompt (the number a security reviewer cares
               about: a name redacted as the wrong type is not a leak)
    false redactions on look-alikes: invoice numbers, order numbers that fail
               the card checksum, git hashes, UUIDs, dates, amounts ...
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .redactor import Redactor
from .rules import ENTITY_TYPES


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(rows: list[dict], redactor: Redactor | None = None, repeat_latency: int = 3) -> dict:
    redactor = redactor or Redactor(policy={t: "mask" for t in ENTITY_TYPES})
    stats = {t: {"tp": 0, "fp": 0, "fn": 0} for t in ENTITY_TYPES}
    leaks, total_gold, misses, false_pos = 0, 0, [], []
    leaks_by_type = dict.fromkeys(ENTITY_TYPES, 0)
    leaked_examples = []
    roundtrip_ok = 0
    for row in rows:
        text = row["text"]
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        res = redactor.redact(text)
        pred = {(f.start, f.end, f.type) for f in res.findings}
        for t in ENTITY_TYPES:
            g = {x for x in gold if x[2] == t}
            p = {x for x in pred if x[2] == t}
            stats[t]["tp"] += len(g & p)
            stats[t]["fp"] += len(p - g)
            stats[t]["fn"] += len(g - p)
        for s, e, t in sorted(gold - pred):
            misses.append({"id": row["id"], "type": t, "text": text[s:e],
                           "context": text[max(0, s - 30):e + 30]})
        for s, e, t in sorted(pred - gold):
            false_pos.append({"id": row["id"], "type": t, "text": text[s:e],
                              "context": text[max(0, s - 30):e + 30]})
        # leak: the gold span is not fully covered by redacted spans
        covered = [(f.start, f.end) for f in res.findings if f.action != "allow"]
        for s, e, t in gold:
            total_gold += 1
            if not any(cs <= s and e <= ce for cs, ce in covered):
                # partly covered still counts as a leak unless every char is covered
                chars = set(range(s, e))
                for cs, ce in covered:
                    chars -= set(range(cs, ce))
                if chars:
                    leaks += 1
                    leaks_by_type[t] += 1
                    leaked_examples.append({"id": row["id"], "type": t, "text": text[s:e],
                                            "context": text[max(0, s - 30):e + 30]})
        if res.restore(res.text) == text:
            roundtrip_ok += 1

    per_type = {}
    for t, s in stats.items():
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else None
        r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        per_type[t] = {**s, "support": s["tp"] + s["fn"],
                       "precision": _r(p), "recall": _r(r), "f1": _r(f1)}
    TP = sum(s["tp"] for s in stats.values())
    FP = sum(s["fp"] for s in stats.values())
    FN = sum(s["fn"] for s in stats.values())
    P, R = TP / (TP + FP) if TP + FP else 0, TP / (TP + FN) if TP + FN else 0

    # latency: redact + restore per prompt, best of `repeat_latency` passes to reduce noise
    lat = []
    for row in rows:
        best = None
        for _ in range(repeat_latency):
            t0 = time.perf_counter()
            res = redactor.redact(row["text"])
            res.restore(res.text)
            dt = (time.perf_counter() - t0) * 1000
            best = dt if best is None else min(best, dt)
        lat.append(best)
    lat.sort()
    return {
        "prompts": len(rows),
        "entities": total_gold,
        "overall": {"tp": TP, "fp": FP, "fn": FN, "precision": _r(P), "recall": _r(R),
                    "f1": _r(2 * P * R / (P + R) if P + R else 0)},
        "leak_rate": _r(leaks / total_gold if total_gold else 0),
        "leaked_entities": leaks,
        "leaks_by_type": leaks_by_type,
        "leaked_examples": leaked_examples,
        "roundtrip_exact": f"{roundtrip_ok}/{len(rows)}",
        "per_type": per_type,
        "latency_ms": {"median": round(statistics.median(lat), 3),
                       "p95": round(lat[int(0.95 * (len(lat) - 1))], 3),
                       "max": round(lat[-1], 3)},
        "misses": misses,
        "false_positives": false_pos,
    }


def _r(x):
    return None if x is None else round(x, 4)
