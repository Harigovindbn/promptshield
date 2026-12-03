"""Command line.

    python -m promptshield redact "Email Sara Khan at sara@x.com"
    python -m promptshield redact --file prompt.txt --policy policy.json
    python -m promptshield eval data/dev.jsonl --out eval/dev_results.json
    python -m promptshield train data/train.jsonl
    python -m promptshield serve --upstream https://api.openai.com --port 8080
    python -m promptshield serve --mock          # stand-in LLM, no API key needed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="promptshield")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("redact", help="redact one prompt and print the result")
    r.add_argument("text", nargs="?")
    r.add_argument("--file")
    r.add_argument("--policy", help="JSON file: {\"PERSON\": \"mask\", \"API_KEY\": \"block\", ...}")
    r.add_argument("--json", action="store_true", help="print findings as JSON")

    e = sub.add_parser("eval", help="score detection on a labelled JSONL file")
    e.add_argument("data")
    e.add_argument("--out")

    t = sub.add_parser("train", help="retrain the person-name tagger")
    t.add_argument("data")
    t.add_argument("--epochs", type=int, default=8)

    s = sub.add_parser("serve", help="run the gateway")
    s.add_argument("--upstream", default=None)
    s.add_argument("--mock", action="store_true", help="use the built-in mock LLM as upstream")
    s.add_argument("--policy")
    s.add_argument("--audit-log", default="promptshield-audit.jsonl")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)

    a = ap.parse_args(argv)

    if a.cmd == "redact":
        from .redactor import Redactor
        text = Path(a.file).read_text(encoding="utf-8") if a.file else (a.text if a.text is not None else sys.stdin.read())
        policy = json.loads(Path(a.policy).read_text()) if a.policy else None
        res = Redactor(policy).redact(text)
        if a.json:
            print(json.dumps({"redacted": res.text, "blocked": res.blocked,
                              "findings": [f.__dict__ for f in res.findings]}, indent=2))
        else:
            print(res.text)
            if res.blocked:
                print(f"\n[BLOCKED by policy: {', '.join(res.blocked_types)}]", file=sys.stderr)
        return 2 if res.blocked else 0

    if a.cmd == "eval":
        from .evaluate import evaluate, load_jsonl
        rep = evaluate(load_jsonl(a.data))
        print(f"{rep['prompts']} prompts, {rep['entities']} entities")
        print(f"{'type':<12} {'support':>7} {'prec':>6} {'recall':>6} {'f1':>6}")
        for k, v in rep["per_type"].items():
            fmt = lambda x: "  n/a" if x is None else f"{x:.3f}"
            print(f"{k:<12} {v['support']:>7} {fmt(v['precision']):>6} {fmt(v['recall']):>6} {fmt(v['f1']):>6}")
        o = rep["overall"]
        print(f"{'OVERALL':<12} {rep['entities']:>7} {o['precision']:.3f}  {o['recall']:.3f}  {o['f1']:.3f}")
        print(f"leak rate {rep['leak_rate']:.4f} ({rep['leaked_entities']} entities), "
              f"latency median {rep['latency_ms']['median']} ms, p95 {rep['latency_ms']['p95']} ms")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if a.cmd == "train":
        from .evaluate import load_jsonl
        from .ner import MODEL_PATH, PersonTagger, spans_to_bio
        rows = load_jsonl(a.data)
        ex = [spans_to_bio(r["text"], [(e["start"], e["end"]) for e in r["entities"] if e["type"] == "PERSON"])
              for r in rows]
        model = PersonTagger.train(ex, epochs=a.epochs)
        model.save()
        print(f"trained on {len(ex)} prompts, {len(model.weights)} features -> {MODEL_PATH}")
        return 0

    if a.cmd == "serve":
        import uvicorn

        from .gateway import create_app, create_mock_llm
        policy = json.loads(Path(a.policy).read_text()) if a.policy else None
        transport, upstream = None, a.upstream
        if a.mock:
            import httpx
            transport, upstream = httpx.ASGITransport(app=create_mock_llm()), "http://mock-llm"
        app = create_app(upstream, policy, a.audit_log, transport=transport)
        uvicorn.run(app, host=a.host, port=a.port)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
