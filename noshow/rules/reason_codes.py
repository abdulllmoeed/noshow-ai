"""ReasonCodeGenerator: plain-language reasons built by rules from the features.

They are never produced by the model, so every reason is always true for the
appointment it is shown on (requirement FR-03).
"""

MAX_REASONS = 3


def reason_codes(vector) -> list:
    reasons = []
    if vector.prior_noshows >= 1:
        reasons.append(
            {
                "code": "MISSED_BEFORE",
                "text": f"Missed {vector.prior_noshows} of last {vector.prior_appts}",
            }
        )
    if vector.lead_days >= 7:
        reasons.append({"code": "BOOKED_EARLY", "text": f"Booked {vector.lead_days} days ago"})
    if vector.prior_appts == 0:
        reasons.append({"code": "NO_HISTORY", "text": "No earlier visits on record"})
    if 18 <= vector.age <= 39:
        reasons.append({"code": "AGE_18_39", "text": "Age group with higher no-show rate"})
    return reasons[:MAX_REASONS]


def reason_is_true(code: str, vector) -> bool:
    checks = {
        "MISSED_BEFORE": vector.prior_noshows >= 1,
        "BOOKED_EARLY": vector.lead_days >= 7,
        "NO_HISTORY": vector.prior_appts == 0,
        "AGE_18_39": 18 <= vector.age <= 39,
    }
    return checks.get(code, False)
