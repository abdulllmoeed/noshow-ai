"""Full-scale evaluation: traditional checklist vs. AI model on the same test set.

Everything is seeded. Running this twice with the same seed and package
versions gives identical numbers (see TC-38 / TC-39).

usage: python eval/evaluate.py --seed 42 [--repeat-seeds 42 43 44 45 46]
"""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ai.interface import FEATURES  # noqa: E402
from app.rules.baseline import baseline_points  # noqa: E402
from scripts.generate_data import generate  # noqa: E402

CONF_THRESHOLD = 0.70
COLS = list(FEATURES)


def baseline_scores(df):
    return np.array([baseline_points(r) for r in df[COLS].to_dict("records")]) / 5


def metrics(y, score, flag):
    return {
        "recall": round(recall_score(y, flag), 4),
        "precision": round(precision_score(y, flag, zero_division=0), 4),
        "f1": round(f1_score(y, flag), 4),
        "roc_auc": round(roc_auc_score(y, score), 4),
        "pr_auc": round(average_precision_score(y, score), 4),
        "brier": round(brier_score_loss(y, np.clip(score, 0, 1)), 4),
        "flag_rate": round(float(np.mean(flag)), 4),
    }


def groups(df):
    return {
        "all": np.ones(len(df), bool),
        "common: adults 31-64": ((df.age >= 31) & (df.age <= 64)).values,
        "young 15-30": ((df.age >= 15) & (df.age <= 30)).values,
        "elderly 65+": (df.age >= 65).values,
        "rare: lead time > 60 days": (df.lead_time_days > 60).values,
        "rare: new patient (no history)": (df.prior_appointments == 0).values,
        "rare: 3+ past no-shows": (df.prior_no_shows >= 3).values,
    }


def run_once(seed, rows):
    df = generate(rows, seed)
    train, rest = train_test_split(df, test_size=0.4, random_state=seed, stratify=df.no_show)
    val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest.no_show)

    # same C selection as scripts/train_model.py, so we evaluate what we deploy
    best_c, best_auc = None, -1.0
    for c in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        m.fit(train[COLS].values, train.no_show)
        auc = roc_auc_score(val.no_show, m.predict_proba(val[COLS].values)[:, 1])
        if auc > best_auc:
            best_c, best_auc = c, auc
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000))
    t0 = time.perf_counter()
    model.fit(train[COLS].values, train.no_show)
    train_s = time.perf_counter() - t0

    # decision threshold picked on VALIDATION data only (best F1)
    val_p = model.predict_proba(val[COLS].values)[:, 1]
    cands = np.arange(0.15, 0.71, 0.01)
    best_t = float(max(cands, key=lambda t: f1_score(val.no_show, val_p >= t)))

    y = test.no_show.values
    ai_p = model.predict_proba(test[COLS].values)[:, 1]
    base_s = baseline_scores(test)
    base_flag = base_s >= 0.4  # 2+ points, the clinic's current rule

    # hybrid = what the deployed system does: new patients go to the checklist
    new = test.prior_appointments.values == 0
    hyb_p = np.where(new, base_s, ai_p)
    hyb_flag = np.where(new, base_flag, ai_p >= best_t)

    by_group = {}
    for name, mask in groups(test).items():
        if mask.sum() < 30 or len(set(y[mask])) < 2:
            by_group[name] = {"n": int(mask.sum()), "note": "too few cases"}
            continue
        by_group[name] = {
            "n": int(mask.sum()),
            "no_show_rate": round(float(y[mask].mean()), 3),
            "baseline": metrics(y[mask], base_s[mask], base_flag[mask]),
            "ai": metrics(y[mask], ai_p[mask], ai_p[mask] >= best_t),
        }

    conf = np.maximum(ai_p, 1 - ai_p)
    return {
        "seed": seed,
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "test_no_show_rate": round(float(y.mean()), 4),
        "ai_threshold_from_validation": round(best_t, 2),
        "chosen_C": best_c,
        "train_seconds": round(train_s, 3),
        "overall": {
            "baseline": metrics(y, base_s, base_flag),
            "ai_at_0.5": metrics(y, ai_p, ai_p >= 0.5),
            "ai_tuned": metrics(y, ai_p, ai_p >= best_t),
            "hybrid_system": metrics(y, hyb_p, hyb_flag),
        },
        "share_sent_to_human_review": round(float(np.mean(conf < CONF_THRESHOLD)), 4),
        "by_group": by_group,
        "_test": test.assign(ai_p=ai_p, base_s=base_s),
        "_threshold": best_t,
    }


def latency(rows=2000, seed=42):
    df = generate(rows, seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(df[COLS].values, df.no_show)
    recs = df[COLS].to_dict("records")
    ai_t, base_t = [], []
    for r in recs[:1000]:
        t = time.perf_counter()
        model.predict_proba(np.array([[r[c] for c in COLS]]))
        ai_t.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        baseline_points(r)
        base_t.append((time.perf_counter() - t) * 1000)
    q = lambda a, p: round(float(np.percentile(a, p)), 4)  # noqa: E731
    return {
        "requests": 1000,
        "ai_ms": {"median": q(ai_t, 50), "p95": q(ai_t, 95)},
        "baseline_ms": {"median": q(base_t, 50), "p95": q(base_t, 95)},
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "api_cost": "0 (model runs locally)",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=30000)
    parser.add_argument("--repeat-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--out", default="eval/results/evaluation.json")
    args = parser.parse_args()

    main_run = run_once(args.seed, args.rows)
    test, t = main_run.pop("_test"), main_run.pop("_threshold")
    errors = test[(test.ai_p >= t) != (test.no_show == 1)].copy()
    errors["error_type"] = np.where(errors.no_show == 1, "missed no-show (FN)", "false alarm (FP)")
    errors.head(0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(Path(args.out).with_name("ai_errors.csv"), index=False)

    report = {
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "main": main_run,
        "latency": latency(),
    }
    if args.repeat_seeds:
        reps = []
        for s in args.repeat_seeds:
            r = run_once(s, args.rows)
            reps.append(
                {
                    "seed": s,
                    "baseline_f1": r["overall"]["baseline"]["f1"],
                    "ai_f1": r["overall"]["ai_tuned"]["f1"],
                    "baseline_auc": r["overall"]["baseline"]["roc_auc"],
                    "ai_auc": r["overall"]["ai_tuned"]["roc_auc"],
                    "baseline_recall": r["overall"]["baseline"]["recall"],
                    "ai_recall": r["overall"]["ai_tuned"]["recall"],
                }
            )
        report["repeat_runs"] = reps
        for key in ("baseline_f1", "ai_f1", "baseline_auc", "ai_auc"):
            vals = [r[key] for r in reps]
            report.setdefault("repeat_summary", {})[key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
