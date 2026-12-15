"""Train the gradient-boosting model, run the gate, write the registry.

usage: python -m training.train [--quota/--no-quota] [--label gb-2026-12]

Hyper-parameters are the ones fixed in Assignment 1 (300 iterations,
learning rate 0.06, 31 leaves, random_state 42). Training data: appointment
days up to 2016-05-24; gate data: 2016-05-25 .. 2016-06-08.
"""

import argparse
import json
from pathlib import Path

import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from noshow.ai.gb_predictor import sha256_of
from noshow.features.feature_builder import FEATURE_ORDER
from training.data_prep import (
    CATEGORICAL,
    EXPECTED_MD5,
    RAW,
    TRAIN_END,
    file_md5,
    load,
    temporal_split,
)
from training.gate import evaluate_gate

ROOT = Path(__file__).resolve().parent.parent
PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=42)


def make_model(features):
    cats = [features.index(c) for c in CATEGORICAL if c in features]
    return HistGradientBoostingClassifier(categorical_features=cats or None, **PARAMS)


def lifecycle(gate):
    """PASSED -> ACTIVE. Failing ONLY calibration -> PILOT: the model may rank the
    call list but the worklist must hide its percentage. Anything else -> CANDIDATE."""
    if gate["gate_status"] == "PASSED":
        return "ACTIVE"
    failed = [name for name, ok in gate["checks"].items() if not ok]
    return "PILOT" if failed == ["calibration_gap<=0.05"] else "CANDIDATE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="gb-2026-12")
    ap.add_argument("--no-quota", action="store_true")
    args = ap.parse_args()

    if file_md5(RAW) != EXPECTED_MD5:  # not an assert: asserts vanish under python -O
        raise SystemExit("dataset checksum changed - run python -m scripts.get_data")
    df = load()
    train, test = temporal_split(df)
    model = make_model(FEATURE_ORDER).fit(train[FEATURE_ORDER], train.no_show)
    probs = model.predict_proba(test[FEATURE_ORDER])[:, 1]
    gate = evaluate_gate(test, probs, quota=not args.no_quota)

    out = ROOT / "models" / f"{args.label}.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "version": args.label,
            "features": FEATURE_ORDER,
            "sklearn": sklearn.__version__,
        },
        out,
    )
    registry = [
        {
            "version_label": "rule-v1",
            "algorithm": "rule",
            "lifecycle_status": "ACTIVE",
            "gate_status": "PASSED",
            "artifact_uri": None,
            "artifact_sha256": None,
        },
        {
            "version_label": args.label,
            "algorithm": "HistGradientBoostingClassifier",
            "artifact_uri": f"models/{out.name}",
            "artifact_sha256": sha256_of(out),
            "trained_from": str(train.appt_day.min().date()),
            "trained_to": TRAIN_END,
            "roc_auc": gate["roc_auc"],
            "recall_at_budget": gate["recall_at_budget"],
            "min_group_recall_ratio": gate["min_group_recall_ratio"],
            "gate_status": gate["gate_status"],
            "lifecycle_status": lifecycle(gate),
        },
    ]
    (ROOT / "models/registry.json").write_text(json.dumps(registry, indent=2))
    summary = {
        "train_rows": len(train),
        "gate_rows": len(test),
        "features": FEATURE_ORDER,
        "params": PARAMS,
        "sklearn": sklearn.__version__,
        "gate": gate,
    }
    (ROOT / "eval/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval/results/training_and_gate.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
