"""OutreachPolicy: every business rule that decides what happens with a score.

Deterministic. Knows nothing about which model produced the score.

Rules (Assignments 1 and 2, plus the fairness quota added in this assignment):
  R-GUARD   cancelled appointments and patients whose hipaa_voice is not 'YES'
            never go on the call list, whatever their score (FR-06).
  R-VALID   a model score must be a number in 0..1, otherwise the row is
            treated as unscored and rule-v1 decides it (output validation).
  R-BUDGET  at most floor(budget% x active appointments that day) rows are put
            on the call list (FR-02).
  R-QUOTA   the budget is shared between age bands in proportion to how many
            of the day's appointments each band has (largest remainder).
            Added because the plain top-k list failed gate AI-02 for 65+.
  R-REVIEW  a model row whose probability is strictly within `review_margin` of
            its band's cut-off (midway between the last listed row and the next
            row in line) is marked needs_review (Needs review tab).
  R-RULE    rule-scored rows (fallback) are ranked by rule-v1 and take list
            places before model rows, because they cannot be compared by
            probability.
"""

import math
from dataclasses import dataclass, field

AGE_BANDS = (("0-17", 0, 17), ("18-39", 18, 39), ("40-64", 40, 64), ("65+", 65, 200))


def age_band(age: int) -> str:
    # plain comparisons: this runs for every appointment of the day on each save
    if age <= 17:
        return "0-17"
    if age <= 39:
        return "18-39"
    return "40-64" if age <= 64 else "65+"


def valid_probability(value) -> bool:
    return (
        isinstance(value, float)
        and not isinstance(value, bool)
        and not math.isnan(value)
        and 0.0 <= value <= 1.0
    )


@dataclass
class Item:
    vector: object
    score: object  # RiskScore
    eligible: bool  # passed R-GUARD
    exclusion: str = ""


@dataclass
class Decision:
    pc_eid: int
    source: str
    probability: object
    model_version: str
    risk_band: str
    needs_review: bool
    on_list: bool
    reason_codes: list = field(default_factory=list)


def allocate(budget: int, counts: dict) -> dict:
    """Largest-remainder split of `budget` slots over bands by count."""
    total = sum(counts.values())
    if total == 0 or budget <= 0:
        return {b: 0 for b in counts}
    exact = {b: budget * n / total for b, n in counts.items()}
    slots = {b: int(v) for b, v in exact.items()}
    left = budget - sum(slots.values())
    for b in sorted(exact, key=lambda b: exact[b] - slots[b], reverse=True)[:left]:
        slots[b] += 1
    return slots


class OutreachPolicy:
    def __init__(self, budget_pct=20.0, review_margin=0.05, use_quota=True, rank_rule=None):
        self.budget_pct = budget_pct
        self.review_margin = review_margin
        self.use_quota = use_quota
        self.rank_rule = rank_rule  # RulePredictor.rank_key

    def budget_for(self, active_count: int) -> int:
        return int(self.budget_pct / 100 * active_count)

    def decide_day(self, items, reason_fn):
        """Return one Decision per item for a single appointment day."""
        budget = self.budget_for(len(items))
        eligible = [i for i in items if i.eligible]
        rule_rows = [i for i in eligible if i.score.source == "RULE"]
        model_rows = [i for i in eligible if i.score.source == "MODEL"]

        chosen = set()
        flagged = sorted(
            (i for i in rule_rows if i.score.flagged),
            key=lambda i: self.rank_rule(i.vector),
            reverse=True,
        )
        for item in flagged[:budget]:  # R-RULE
            chosen.add(item.vector.pc_eid)
        remaining = budget - len(chosen)

        cutoffs = self._pick_model_rows(model_rows, remaining, chosen)
        return [self._decision(i, chosen, cutoffs, reason_fn) for i in items]

    def _pick_model_rows(self, rows, slots, chosen):
        bands = {}
        for item in rows:
            bands.setdefault(age_band(item.vector.age), []).append(item)
        for group in bands.values():
            group.sort(key=lambda i: i.score.probability, reverse=True)
        if self.use_quota:
            quota = allocate(slots, {b: len(g) for b, g in bands.items()})
        else:
            ranked = sorted(rows, key=lambda i: i.score.probability, reverse=True)[:slots]
            quota = {}
            for item in ranked:
                band = age_band(item.vector.age)
                quota[band] = quota.get(band, 0) + 1
        cutoffs = {}
        for band, group in bands.items():
            n = quota.get(band, 0)
            picked, rest = group[:n], group[n:]
            chosen.update(i.vector.pc_eid for i in picked)
            # D-05: the cut-off is the boundary BETWEEN the last listed row and the
            # next one in line. (It used to be the last listed row's own value,
            # which put that row in Needs review every single time.)
            if picked and rest:
                cutoffs[band] = (picked[-1].score.probability + rest[0].score.probability) / 2
        return cutoffs

    def _decision(self, item, chosen, cutoffs, reason_fn):
        s, v = item.score, item.vector
        on_list = item.eligible and v.pc_eid in chosen
        reasons = reason_fn(v)
        if not item.eligible:
            reasons = [{"code": item.exclusion, "text": "Not eligible for a call"}]
            return Decision(
                v.pc_eid, s.source, s.probability, s.model_version, "LOW", False, False, reasons
            )
        if s.source == "RULE":
            band = "FLAGGED" if on_list else "LOW"
            return Decision(
                v.pc_eid, s.source, None, s.model_version, band, False, on_list, reasons
            )
        cutoff = cutoffs.get(age_band(v.age))
        near = cutoff is not None and abs(s.probability - cutoff) < self.review_margin
        band = "HIGH" if on_list else ("MEDIUM" if near else "LOW")
        return Decision(
            v.pc_eid, s.source, s.probability, s.model_version, band, near, on_list or near, reasons
        )
