"""The traditional method: the points checklist the front desk uses today.

This is also the fallback whenever the AI is off, slow, broken or unsure.
"""

MAX_POINTS = 5


def baseline_points(features: dict) -> int:
    points = 0
    if features["prior_no_shows"] >= 2:
        points += 2
    if features["lead_time_days"] > 14:
        points += 1
    if not features["sms_opt_in"]:
        points += 1
    if features["age"] < 25:
        points += 1
    return points


def baseline_predict(features: dict) -> dict:
    points = baseline_points(features)
    score = points / MAX_POINTS
    return {
        "prediction": "no_show" if points >= 2 else "attend",
        # a pseudo-probability so the same business rules can be reused
        "no_show_probability": score,
        "points": points,
        "model_version": "baseline-checklist-v1",
    }
