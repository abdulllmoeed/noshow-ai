"""Group I - evaluation harness."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(out):
    subprocess.run(
        [sys.executable, "eval/evaluate.py", "--seed", "42", "--rows", "6000", "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return json.loads(Path(out).read_text())


def test_tc38_and_tc39_same_test_set_and_reproducible(tmp_path):
    first = _run(tmp_path / "a" / "e.json")
    second = _run(tmp_path / "b" / "e.json")
    overall = first["main"]["overall"]
    for method in ("baseline", "ai_tuned"):
        assert {"f1", "recall", "roc_auc"} <= set(overall[method])
    # TC-39: identical metrics with the same seed and versions
    assert first["main"]["overall"] == second["main"]["overall"]
    assert first["main"]["by_group"] == second["main"]["by_group"]
