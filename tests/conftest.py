import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def pytest_sessionstart(session):
    """The datasets are generated, not committed: build them once if missing."""
    data = ROOT / "data"
    if not all((data / f).exists() for f in ("train.jsonl", "dev.jsonl", "holdout.jsonl")):
        import make_data
        import make_holdout
        make_data.main()
        make_holdout.main()
