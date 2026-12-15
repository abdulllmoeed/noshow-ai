"""Group B - deterministic business rules (OutreachPolicy, rule-v1)."""

from types import SimpleNamespace

from noshow.ai.mock_predictor import MockPredictor
from noshow.ai.predictor import RiskScore
from noshow.ai.rule_predictor import RulePredictor
from noshow.rules.outreach_policy import Item, OutreachPolicy, allocate
from noshow.rules.reason_codes import reason_codes, reason_is_true
from tests.conftest import DAY, read_log, scores_by_eid


def _items(n=40, age=lambda i: 20 + i, p=lambda i: i / 50):
    return [
        Item(
            SimpleNamespace(
                pc_eid=i, age=age(i), lead_days=i % 15, prior_appts=3, prior_noshows=i % 2
            ),
            RiskScore(p(i), False, "MODEL", "m"),
            True,
        )
        for i in range(n)
    ]


def test_tc06_policy_same_output_every_time():
    policy = OutreachPolicy(20, 0.05, rank_rule=RulePredictor.rank_key)
    outputs = {str([vars(d) for d in policy.decide_day(_items(), reason_codes)]) for _ in range(10)}
    assert len(outputs) == 1


def test_fr02_budget_cap_and_quota():
    policy = OutreachPolicy(20, 0.05, rank_rule=RulePredictor.rank_key)
    decisions = policy.decide_day(_items(40), reason_codes)
    listed = [d for d in decisions if d.risk_band == "HIGH"]
    assert len(listed) == 8  # 20% of 40
    assert allocate(8, {"18-39": 20, "40-64": 20}) == {"18-39": 4, "40-64": 4}
    assert sum(allocate(7, {"a": 3, "b": 3, "c": 3}).values()) == 7
    # without the quota the 8 highest probabilities win regardless of age
    plain = OutreachPolicy(20, 0.05, use_quota=False, rank_rule=RulePredictor.rank_key)
    top = sorted(
        d.pc_eid for d in plain.decide_day(_items(40), reason_codes) if d.risk_band == "HIGH"
    )
    assert top == list(range(32, 40))


def test_fr03_reason_codes_are_true():
    for i in range(40):
        v = SimpleNamespace(
            pc_eid=i, age=i * 3, lead_days=i, prior_appts=i % 5, prior_noshows=min(i % 3, i % 5)
        )
        for r in reason_codes(v):
            assert reason_is_true(r["code"], v)


def test_tc07_rule_breaking_ai_output_blocked(clinic):
    scoring, _ = clinic["service"](MockPredictor(mode="out_of_range"))
    result = scoring.score_appointment(2)
    assert scores_by_eid(result)[2]["source"] == "RULE"
    assert "invalid_output" in read_log(clinic["settings"])


def test_fr06_cancelled_and_no_consent_never_listed(clinic):
    scoring, work = clinic["service"](MockPredictor(probability=0.99))
    scoring.nightly_rescore(clinic["day"])
    listed = {r["pc_eid"] for r in work.worklist(2, clinic["day"], 1)["call_list"]}
    assert 1 not in listed  # hipaa_voice = NO
    assert 9 not in listed  # cancelled 'x' - not even scored
    assert clinic["store"].current_scores([9]) == []


def test_tc08_workflow_without_ai(clinic):
    clinic["globals"].set("noshow_predictor", "rule")
    mock = MockPredictor()
    scoring, work = clinic["service"](mock)
    before = clinic["reader"].reminders_due(DAY)
    result = scoring.nightly_rescore(clinic["day"])
    assert mock.calls == [] and result["scored"] == 8
    assert {d["source"] for d in result["decisions"]} == {"RULE"}
    assert work.worklist(2, clinic["day"], 1)["state"]["mode"] == "RULE_ONLY"
    assert clinic["reader"].reminders_due(DAY) == before  # FR-04: reminders unaffected


def test_fr06_appointment_cancelled_after_scoring_leaves_the_list(clinic):
    scoring, work = clinic["service"](MockPredictor(probability=0.99))
    scoring.nightly_rescore(clinic["day"])
    listed = {r["pc_eid"] for r in work.worklist(2, clinic["day"], 1)["call_list"]}
    victim = sorted(listed)[0]
    clinic["appts"].update_status(victim, "x")  # patient cancels by phone afterwards
    data = work.worklist(2, clinic["day"], 1)
    assert victim not in {r["pc_eid"] for r in data["call_list"] + data["needs_review"]}
