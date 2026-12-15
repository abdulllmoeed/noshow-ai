"""Train the logistic-regression no-show model.

Split: 60% train / 20% validation / 20% test, stratified, fixed seed.
Only the training part is used to fit. The validation part was used to pick
the regularisation strength C. The test part is never touched here.

usage: python scripts/train_model.py --data data/appointments.csv --seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.ai.interface import FEATURES  # noqa: E402

import pandas as pd  # noqa: E402


def split(df, seed):
    train, rest = train_test_split(df, test_size=0.4, random_state=seed, stratify=df.no_show)
    val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest.no_show)
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/appointments.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models/noshow_lr.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    train, val, _test = split(df, args.seed)

    best_c, best_auc, scores = None, -1.0, {}
    for c in (0.01, 0.1, 1.0, 10.0):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        model.fit(train[list(FEATURES)].values, train.no_show)
        auc = roc_auc_score(val.no_show, model.predict_proba(val[list(FEATURES)].values)[:, 1])
        scores[c] = round(auc, 4)
        if auc > best_auc:
            best_c, best_auc = c, auc

    model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000))
    model.fit(train[list(FEATURES)].values, train.no_show)
    version = f"lr-v1-C{best_c}-seed{args.seed}-sk{sklearn.__version__}"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "version": version}, args.out)

    summary = {
        "rows": {"train": len(train), "validation": len(val), "test": len(_test)},
        "validation_auc_by_C": scores,
        "chosen_C": best_c,
        "model_version": version,
        "coefficients": dict(
            zip(FEATURES, [round(float(x), 3) for x in model[-1].coef_[0]])
        ),
    }
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path("eval/results/training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
