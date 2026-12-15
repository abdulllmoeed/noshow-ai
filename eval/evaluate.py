"""Full-scale evaluation for Assignment 3 (Q4).

1. A1 split   - same temporal split as the Assignment 1 pilot, every method on
                exactly the same 39,152 test appointments.
2. Rolling    - larger and more varied: five weekly folds; each week is predicted
                by a model trained only on the days before it (rolling origin).
3. Groups     - recall at the 20% budget by age band, sex, history, lead time.
4. Resources  - latency per prediction, training time, model size.
5. Errors     - every miss / false alarm of the deployed method, saved to CSV.

The call list is produced by the REAL OutreachPolicy (training/policy_eval.py).
Everything is seeded; re-running gives identical numbers except wall-clock times.

usage: python -m eval.evaluate [--quick] [--out eval/results/evaluation.json]
"""

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from noshow.features.feature_builder import FEATURE_ORDER, FeatureVector
from training.data_prep import (
    FULL_FEATURES,
    TEST_START,
    TRAIN_END,
    age_band,
    file_md5,
    load,
    temporal_split,
)
from training.gate import calibration_gap
from training.policy_eval import select
from training.train import make_model

ROOT = Path(__file__).resolve().parent.parent
BUDGET = 20.0
SEED = 42
FOLDS = [
    ("2016-05-09", "2016-05-15"),
    ("2016-05-16", "2016-05-22"),
    ("2016-05-23", "2016-05-29"),
    ("2016-05-30", "2016-06-05"),
    ("2016-06-06", "2016-06-08"),
]


def make_lr():
    num = [f for f in FEATURE_ORDER if f != "facility_id"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("fac", OneHotEncoder(handle_unknown="ignore"), ["facility_id"]),
        ]
    )
    return make_pipeline(pre, LogisticRegression(max_iter=2000))


def at_budget(y, chosen):
    return {
        "recall": round(float(y[chosen].sum() / y.sum()), 4),
        "precision": round(float(y[chosen].mean()), 4) if chosen.any() else 0.0,
        "flagged": round(float(chosen.mean()), 4),
        "reached": int(y[chosen].sum()),
    }


def prob_metrics(y, p):
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "calibration_gap": round(calibration_gap(y, np.asarray(p)), 4),
    }


def run_methods(train, test, with_full=True):
    """Every method on the same test rows. Returns (methods, chosen_masks, probs)."""
    y = test.no_show.to_numpy()
    out, masks, probs = {}, {}, {}

    masks["rule_v1_uncapped"] = select(test, method="rule_uncapped")
    masks["rule_v1_budget"] = select(test, budget_pct=BUDGET, quota=False, method="rule")
    rng = np.random.default_rng(SEED)
    masks["random_budget"] = np.zeros(len(test), bool)
    for day in test.appt_day.unique():
        idx = np.flatnonzero((test.appt_day == day).to_numpy())
        masks["random_budget"][rng.choice(idx, int(BUDGET / 100 * len(idx)), replace=False)] = True

    t0 = time.perf_counter()
    lr = make_lr().fit(train[FEATURE_ORDER], train.no_show)
    lr_s = time.perf_counter() - t0
    probs["logistic_regression"] = lr.predict_proba(test[FEATURE_ORDER])[:, 1]
    masks["logistic_regression"] = select(test, probs["logistic_regression"], BUDGET, quota=False)
    probs["logistic_regression_quota"] = probs["logistic_regression"]
    masks["logistic_regression_quota"] = select(
        test, probs["logistic_regression"], BUDGET, quota=True
    )

    t0 = time.perf_counter()
    gb = make_model(FEATURE_ORDER).fit(train[FEATURE_ORDER], train.no_show)
    gb_s = time.perf_counter() - t0
    probs["gb_plain"] = probs["gb_quota"] = gb.predict_proba(test[FEATURE_ORDER])[:, 1]
    masks["gb_plain"] = select(test, probs["gb_plain"], BUDGET, quota=False)
    masks["gb_quota"] = select(test, probs["gb_quota"], BUDGET, quota=True)

    if with_full:
        full = make_model(FULL_FEATURES).fit(train[FULL_FEATURES], train.no_show)
        probs["gb_a1_14_features"] = full.predict_proba(test[FULL_FEATURES])[:, 1]
        masks["gb_a1_14_features"] = select(test, probs["gb_a1_14_features"], BUDGET, quota=False)

    for name, mask in masks.items():
        out[name] = {"n": int(len(test)), **at_budget(y, mask)}
        if name in probs:
            out[name].update(prob_metrics(y, probs[name]))
    out["logistic_regression"]["train_seconds"] = round(lr_s, 2)
    out["gb_quota"]["train_seconds"] = round(gb_s, 2)
    return out, masks, probs, gb


def groups(test):
    bands = age_band(test.age)
    g = {f"age {b}": bands == b for b in ["0-17", "18-39", "40-64", "65+"]}
    g["sex F"] = (test.sex_m == 0).to_numpy()
    g["sex M"] = (test.sex_m == 1).to_numpy()
    g["returning (has history)"] = (test.prior_appts > 0).to_numpy()
    g["new (no history)"] = (test.prior_appts == 0).to_numpy()
    g["same-day booking"] = (test.lead_days == 0).to_numpy()
    g["booked 1-14 days ahead"] = test.lead_days.between(1, 14).to_numpy()
    g["booked 15+ days ahead"] = (test.lead_days >= 15).to_numpy()
    g["missed before"] = (test.prior_noshows > 0).to_numpy()
    return g


def group_table(test, masks):
    y = test.no_show.to_numpy()
    table = {}
    for name, mask in groups(test).items():
        row = {"n": int(mask.sum()), "no_show_rate": round(float(y[mask].mean()), 4)}
        for method in (
            "rule_v1_budget",
            "logistic_regression",
            "logistic_regression_quota",
            "gb_plain",
            "gb_quota",
        ):
            row[method] = round(float(y[mask & masks[method]].sum() / max(y[mask].sum(), 1)), 4)
        table[name] = row
    return table


def min_age_ratio(test, mask):
    y = test.no_show.to_numpy()
    bands = age_band(test.age)
    overall = y[mask].sum() / y.sum()
    return round(
        float(
            min(y[mask & (bands == b)].sum() / y[bands == b].sum() for b in np.unique(bands))
            / overall
        ),
        3,
    )


def bootstrap_difference(test, a, b, reps=1000):
    """95% CI for recall(a) - recall(b), resampling whole appointment days."""
    rng = np.random.default_rng(SEED)
    y = test.no_show.to_numpy()
    days = test.appt_day.to_numpy()
    unique = np.unique(days)
    by_day = {d: np.flatnonzero(days == d) for d in unique}
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([by_day[d] for d in rng.choice(unique, len(unique))])
        yy = y[idx]
        diffs.append(yy[a[idx]].sum() / yy.sum() - yy[b[idx]].sum() / yy.sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(diffs)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def latency(model, test, n=1000):
    from noshow.ai.rule_predictor import RulePredictor

    rows = test[["appointment_id"] + FEATURE_ORDER].head(n).itertuples(index=False)
    vectors = [FeatureVector(*map(int, r)) for r in rows]
    import pandas as pd

    single, rule_t = [], []
    rule = RulePredictor()
    for v in vectors:
        frame = pd.DataFrame([v.as_row()], columns=FEATURE_ORDER)
        t = time.perf_counter()
        model.predict_proba(frame)
        single.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        rule.predict(v)
        rule_t.append((time.perf_counter() - t) * 1000)
    frame = pd.DataFrame([v.as_row() for v in vectors], columns=FEATURE_ORDER)
    t = time.perf_counter()
    model.predict_proba(frame)
    batch = (time.perf_counter() - t) * 1000 / len(vectors)
    q = lambda a, p: round(float(np.percentile(a, p)), 3)  # noqa: E731
    return {
        "model_single_ms": {"p50": q(single, 50), "p95": q(single, 95)},
        "model_batch_ms_per_row": round(batch, 4),
        "rule_ms": {"p50": q(rule_t, 50), "p95": q(rule_t, 95)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="A1 split only (used by TC-38/39)")
    ap.add_argument("--out", default=str(ROOT / "eval/results/evaluation.json"))
    args = ap.parse_args()

    df = load()
    train, test = temporal_split(df)
    methods, masks, probs, gb = run_methods(train, test, with_full=not args.quick)
    for m in methods.values():
        m.pop("train_seconds", None) if args.quick else None
    report = {
        "dataset_md5": file_md5(ROOT / "data/raw/noshowappointments-kagglev2-may-2016.csv"),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "a1_split": {
            "train": [str(train.appt_day.min().date()), TRAIN_END, len(train)],
            "test": [TEST_START, str(test.appt_day.max().date()), len(test)],
            "test_no_shows": int(test.no_show.sum()),
            "methods": methods,
        },
    }
    if not args.quick:
        report["a1_split"]["groups"] = group_table(test, masks)
        report["a1_split"]["min_age_group_recall_ratio"] = {
            k: min_age_ratio(test, masks[k]) for k in masks if k != "rule_v1_uncapped"
        }
        report["a1_split"]["bootstrap_gb_quota_minus_lr_quota"] = bootstrap_difference(
            test, masks["gb_quota"], masks["logistic_regression_quota"]
        )
        report["a1_split"]["bootstrap_gb_quota_minus_rule_budget"] = bootstrap_difference(
            test, masks["gb_quota"], masks["rule_v1_budget"]
        )
        report["a1_split"]["bootstrap_gb_quota_minus_gb_plain"] = bootstrap_difference(
            test, masks["gb_quota"], masks["gb_plain"]
        )
        y, p = test.no_show.to_numpy(), probs["gb_quota"]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        report["a1_split"]["calibration_deciles"] = [
            [round(float(p[idx == b].mean()), 3), round(float(y[idx == b].mean()), 3)]
            for b in range(10)
        ]

        folds, pooled = [], {
            k: []
            for k in (
                "y",
                "rule_v1_budget",
                "gb_plain",
                "gb_quota",
                "logistic_regression",
                "logistic_regression_quota",
                "rule_v1_uncapped",
            )
        }
        for start, end in FOLDS:
            tr = df[df.appt_day < start]
            te = df[(df.appt_day >= start) & (df.appt_day <= end)].reset_index(drop=True)
            m, mk, _, _ = run_methods(tr, te, with_full=False)
            folds.append(
                {
                    "week": f"{start}..{end}",
                    "train_rows": len(tr),
                    "test_rows": len(te),
                    "no_show_rate": round(float(te.no_show.mean()), 4),
                    **{
                        k: {kk: m[k][kk] for kk in ("recall", "precision", "roc_auc") if kk in m[k]}
                        for k in m
                    },
                }
            )
            pooled["y"].append(te.no_show.to_numpy())
            for k in pooled:
                if k != "y":
                    pooled[k].append(mk[k])
        y_all = np.concatenate(pooled["y"])
        report["rolling"] = {
            "folds": folds,
            "total_test_rows": int(len(y_all)),
            "pooled": {
                k: at_budget(y_all, np.concatenate(v)) for k, v in pooled.items() if k != "y"
            },
            "recall_mean_sd": {
                k: [
                    round(float(np.mean([f[k]["recall"] for f in folds])), 4),
                    round(float(np.std([f[k]["recall"] for f in folds])), 4),
                ]
                for k in (
                    "rule_v1_budget",
                    "gb_plain",
                    "gb_quota",
                    "logistic_regression",
                    "logistic_regression_quota",
                )
            },
        }
        model_file = ROOT / "models/gb-2026-12.joblib"
        report["resources"] = {
            **latency(gb, test),
            "gb_train_seconds": methods["gb_quota"].get("train_seconds"),
            "lr_train_seconds": methods["logistic_regression"].get("train_seconds"),
            "model_file_kb": (
                round(model_file.stat().st_size / 1024, 1) if model_file.exists() else None
            ),
            "api_cost": 0,
        }
        errors = test.assign(
            p=probs["gb_quota"],
            listed=masks["gb_quota"],
            rule_listed=masks["rule_v1_budget"],
            band=age_band(test.age),
        )
        errors = errors[errors.listed != (errors.no_show == 1)]
        errors["error_type"] = np.where(errors.no_show == 1, "missed", "false_alarm")
        errors.drop(columns=["booked_at"]).to_csv(
            ROOT / "eval/results/gb_quota_errors.csv", index=False
        )
        joblib.dump({"probs": probs["gb_quota"]}, ROOT / "eval/results/test_probs.joblib")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:6000])


if __name__ == "__main__":
    main()
