"""Deployment gate (requirements NFR-03 and AI-02 from Assignment 1).

A candidate model may become ACTIVE only if, on held-out data and through the
real OutreachPolicy at the configured budget:
  * ROC-AUC >= 0.70                                         (NFR-03)
  * recall at budget >= 0.30 (1.5 x random at 20%)          (NFR-03)
  * calibration gap <= 0.05 in every probability decile     (NFR-03)
  * AUC no more than 0.03 below the current production model (AI-02)
  * every age band's recall >= 50% of overall recall         (AI-02)
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from training.data_prep import age_band
from training.policy_eval import select

MIN_AUC, MIN_RECALL, MAX_CAL_GAP, MAX_AUC_DROP, MIN_GROUP_RATIO = 0.70, 0.30, 0.05, 0.03, 0.5


def calibration_gap(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(
        max(abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any())
    )


def evaluate_gate(test, probs, budget_pct=20.0, quota=True, production_auc=None):
    y = test.no_show.to_numpy()
    chosen = select(test, probs, budget_pct, quota)
    recall = float(y[chosen].sum() / y.sum())
    bands = age_band(test.age)
    ratios = {
        b: float(y[chosen & (bands == b)].sum() / y[bands == b].sum()) / recall
        for b in sorted(set(bands))
    }
    auc = float(roc_auc_score(y, probs))
    gap = calibration_gap(y, np.asarray(probs))
    checks = {
        "roc_auc>=0.70": auc >= MIN_AUC,
        "recall_at_budget>=0.30": recall >= MIN_RECALL,
        "calibration_gap<=0.05": gap <= MAX_CAL_GAP,
        "auc_drop<=0.03": production_auc is None or production_auc - auc <= MAX_AUC_DROP,
        "min_group_ratio>=0.5": min(ratios.values()) >= MIN_GROUP_RATIO,
    }
    return {
        "roc_auc": round(auc, 4),
        "recall_at_budget": round(recall, 4),
        "calibration_gap": round(gap, 4),
        "group_recall_ratio": {b: round(r, 3) for b, r in ratios.items()},
        "min_group_recall_ratio": round(min(ratios.values()), 3),
        "checks": checks,
        "gate_status": "PASSED" if all(checks.values()) else "FAILED",
    }
