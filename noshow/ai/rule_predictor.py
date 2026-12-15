"""rule-v1: the traditional method and the fallback.

"Flag if booked 7 or more days ahead OR the patient has missed before" -
rule R1 from Assignment 1, built from the two strongest predictors in the
literature. It needs no data and cannot fail, which is why it is the fallback.
"""

from noshow.ai.predictor import RiskPredictor, RiskScore

RULE_VERSION = "rule-v1"
LEAD_DAYS_THRESHOLD = 7


class RulePredictor(RiskPredictor):
    def predict(self, vector) -> RiskScore:
        flagged = vector.lead_days >= LEAD_DAYS_THRESHOLD or vector.prior_noshows >= 1
        return RiskScore(probability=None, flagged=flagged, source="RULE",
                         model_version=RULE_VERSION)

    def version(self) -> str:
        return RULE_VERSION

    @staticmethod
    def rank_key(vector) -> tuple:
        """How rule-flagged rows are ordered on the worklist (no probability)."""
        return (vector.prior_noshows, vector.lead_days)
