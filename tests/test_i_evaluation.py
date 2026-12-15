"""Group I - evaluation harness and deployment gate."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from training.gate import evaluate_gate
from tests.conftest import ROOT

RAW = ROOT / "data/raw/noshowappointments-kagglev2-may-2016.csv"


@pytest.mark.skipif(not RAW.exists(), reason="python -m scripts.get_data first")
def test_tc38_tc39_same_cases_and_reproducible(tmp_path):
    outs = []
    for name in ("a", "b"):
        out = tmp_path / f"{name}.json"
        subprocess.run(
            [sys.executable, "-m", "eval.evaluate", "--quick", "--out", str(out)],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        outs.append(json.loads(out.read_text()))
    a, b = outs
    methods = a["a1_split"]["methods"]
    assert {"rule_v1_uncapped", "rule_v1_budget", "logistic_regression", "gb_quota"} <= set(methods)
    assert len({m["n"] for m in methods.values()}) == 1  # all on the same cases
    assert a["a1_split"] == b["a1_split"]


def test_ai02_gate_blocks_unfair_or_weak_model():
    rng = np.random.default_rng(0)
    n = 2000
    test = pd.DataFrame(
        {
            "appointment_id": range(n),
            "appt_day": ["2016-06-01"] * n,
            "age": rng.integers(0, 90, n),
            "lead_days": rng.integers(0, 40, n),
            "prior_appts": 3,
            "prior_noshows": 0,
        }
    )
    test["no_show"] = (rng.random(n) < 0.2).astype(int)
    # a model that only ever scores the young highly -> 65+ almost never listed
    unfair = np.where(test.age < 40, 0.5, 0.01) + test.no_show * 0.2 * (test.age < 40)
    gate = evaluate_gate(test, unfair.to_numpy(), quota=False)
    assert gate["gate_status"] == "FAILED" and not gate["checks"]["min_group_ratio>=0.5"]
    # a degraded model (AUC much lower than production) is blocked too
    noise = rng.random(n)
    weak = evaluate_gate(test, noise, quota=True, production_auc=0.73)
    assert not weak["checks"]["auc_drop<=0.03"] and weak["gate_status"] == "FAILED"
