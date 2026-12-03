"""Break down the held-out errors WITHOUT changing anything.

Re-runs the frozen system on data/holdout.jsonl (deterministic, so it gives the
same predictions as the first run) and writes eval/holdout_analysis.json:
which held-out entities really leaked, and which were redacted but with a
slightly wrong boundary (e.g. "Reem's" instead of "Reem").
The first-run numbers stay in eval/holdout_first_run.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from promptshield.evaluate import evaluate, load_jsonl  # noqa: E402

first = json.loads((ROOT / "eval/holdout_first_run.json").read_text())
rep = evaluate(load_jsonl(ROOT / "data/holdout.jsonl"))
assert rep["overall"] == first["overall"], "predictions differ from the first run"
leaked_keys = {(x["id"], x["text"]) for x in rep["leaked_examples"]}
boundary = [m for m in rep["misses"] if (m["id"], m["text"]) not in leaked_keys]
out = {
    "entities": rep["entities"],
    "leaked": rep["leaked_entities"],
    "leak_rate": rep["leak_rate"],
    "leaks_by_type": rep["leaks_by_type"],
    "missed_but_still_redacted": len(boundary),
    "leaked_examples": rep["leaked_examples"],
}
(ROOT / "eval/holdout_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "leaked_examples"}, indent=2))
