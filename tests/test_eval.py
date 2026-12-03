"""The numbers in the README come from these files; these tests prove they reproduce."""
import hashlib
import json
from pathlib import Path

from promptshield.evaluate import evaluate, load_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _check(data, results):
    stored = json.loads((ROOT / results).read_text())
    rep = evaluate(load_jsonl(ROOT / data), repeat_latency=1)
    assert rep["overall"] == stored["overall"]
    assert rep["per_type"] == stored["per_type"]
    assert rep["leaked_entities"] == stored["leaked_entities"]


def test_dev_numbers_reproduce():
    _check("data/dev.jsonl", "eval/dev_results.json")


def test_holdout_first_run_reproduces():
    _check("data/holdout.jsonl", "eval/holdout_first_run.json")


def test_frozen_files_unchanged_since_holdout():
    frozen = json.loads((ROOT / "eval/FROZEN.json").read_text())["sha256"]
    for f, h in frozen.items():
        data = (ROOT / f).read_bytes().replace(b"\r\n", b"\n")   # Windows checkouts may use CRLF
        assert hashlib.sha256(data).hexdigest() == h, f"{f} changed after freezing"


def test_datasets_match_the_ones_that_were_scored(tmp_path):
    """Regenerating the data gives exactly the files the stored results came from."""
    import make_data
    import make_holdout
    make_data.main()
    make_holdout.main()
    stored = json.loads((ROOT / "eval/data_sha256.json").read_text())["sha256"]
    for rel, h in stored.items():
        data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == h, f"{rel} is not reproducible"
    ho = json.loads((ROOT / "eval/holdout_first_run.json").read_text())["holdout_data_sha256"]
    assert stored["data/holdout.jsonl"] == ho


def test_no_name_overlap_between_holdout_and_training():
    import make_data
    import make_holdout
    assert not (set(make_holdout.FIRST) | set(make_holdout.LAST)) & (set(make_data.FIRST) | set(make_data.LAST))
