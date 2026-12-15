"""Run the REAL OutreachPolicy over a table of appointments.

The evaluation and the deployment gate use the same policy code as the live
system, so there is no second copy of the business rules that could drift.
"""

from types import SimpleNamespace

import numpy as np

from noshow.ai.predictor import RiskScore
from noshow.ai.rule_predictor import RulePredictor
from noshow.rules.outreach_policy import Item, OutreachPolicy

_RULE = RulePredictor()


def _vector(row):
    return SimpleNamespace(pc_eid=int(row.appointment_id), age=int(row.age),
                           lead_days=int(row.lead_days), prior_appts=int(row.prior_appts),
                           prior_noshows=int(row.prior_noshows))


def select(df, probs=None, budget_pct=20.0, quota=True, method="model"):
    """Boolean array: which rows end up on the call list (HIGH or FLAGGED).

    method: "model" (needs probs), "rule" (rule-v1 ranked, capped at budget),
            "rule_uncapped" (rule-v1 flags everyone it flags - Assignment 1 R1).
    """
    df = df.reset_index(drop=True)
    if method == "rule_uncapped":
        return ((df.lead_days >= 7) | (df.prior_noshows >= 1)).to_numpy()
    policy = OutreachPolicy(budget_pct, 0.05, use_quota=quota, rank_rule=RulePredictor.rank_key)
    chosen = np.zeros(len(df), dtype=bool)
    position = {int(a): i for i, a in enumerate(df.appointment_id)}
    for _, day in df.groupby("appt_day"):
        items = []
        for row in day.itertuples():
            v = _vector(row)
            if method == "model":
                s = RiskScore(float(probs[position[v.pc_eid]]), False, "MODEL", "eval")
            else:
                s = _RULE.predict(v)
            items.append(Item(v, s, True))
        for d in policy.decide_day(items, lambda v: []):
            if d.risk_band in ("HIGH", "FLAGGED"):
                chosen[position[d.pc_eid]] = True
    return chosen
