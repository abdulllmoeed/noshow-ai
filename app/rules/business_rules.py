"""Deterministic clinic rules. These never live inside the model.

The AI only gives a probability. What the clinic actually does with that
probability (which reminder, whether a slot can be double-booked) is decided
here, the same way every time.
"""

HIGH_RISK = 0.60
MEDIUM_RISK = 0.35
MAX_OVERBOOK_PER_SLOT = 1


def risk_tier(probability: float) -> str:
    if probability >= HIGH_RISK:
        return "high"
    if probability >= MEDIUM_RISK:
        return "medium"
    return "low"


def reminder_action(tier: str, sms_opt_in: int) -> str:
    """Which reminder the front desk sends.

    Rule from the clinic: SMS can only go to patients who opted in;
    everyone else gets a phone call when a reminder is needed.
    """
    if tier == "high":
        return "phone_call_and_sms" if sms_opt_in else "phone_call"
    if tier == "medium":
        return "sms_reminder" if sms_opt_in else "phone_call"
    return "standard_reminder"


def can_overbook(tier: str, current_overbooks_in_slot: int) -> bool:
    """A slot can be double-booked once, and only for a high-risk patient."""
    return tier == "high" and current_overbooks_in_slot < MAX_OVERBOOK_PER_SLOT


def apply_rules(probability: float, sms_opt_in: int, overbooks_in_slot: int) -> dict:
    tier = risk_tier(probability)
    return {
        "risk_tier": tier,
        "reminder_action": reminder_action(tier, sms_opt_in),
        "overbook_allowed": can_overbook(tier, overbooks_in_slot),
        # the system never cancels an appointment on its own
        "auto_cancel": False,
    }
