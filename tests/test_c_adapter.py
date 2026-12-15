"""Group C - AI component, adapter and factory."""

from dataclasses import replace

import pytest

from noshow.ai.factory import build_predictor
from noshow.ai.gb_predictor import GradientBoostingPredictor
from noshow.ai.mock_predictor import MockPredictor
from noshow.ai.predictor import RiskScore
from noshow.features.feature_builder import FeatureBuilder
from tests.conftest import needs_model, read_log, scores_by_eid


@needs_model
def test_tc09_adapter_returns_standard_result(clinic):
    predictor = build_predictor(clinic["settings"])
    assert isinstance(predictor, GradientBoostingPredictor)
    score = predictor.predict(FeatureBuilder(clinic["reader"]).build(2))
    assert isinstance(score, RiskScore) and 0 <= score.probability <= 1
    assert score.model_version == "gb-2026-12" and score.latency_ms > 0


@needs_model
def test_tc10_provider_swapped_by_configuration(clinic):
    for name, expected in (("mock", "mock-1"), ("gb", "gb-2026-12")):
        predictor = build_predictor(replace(clinic["settings"], predictor=name))
        scoring, _ = clinic["service"](predictor)
        assert scores_by_eid(scoring.score_appointment(3))[3]["model_version"] == expected
    log = read_log(clinic["settings"])
    assert '"model_version": "mock-1"' in log and '"model_version": "gb-2026-12"' in log
    with pytest.raises(ValueError):  # AI-03: no external provider exists
        build_predictor(replace(clinic["settings"], predictor="openai"))


def test_tc11_malformed_model_response(clinic):
    scoring, _ = clinic["service"](MockPredictor(mode="malformed"))
    result = scoring.score_appointment(4)
    assert scores_by_eid(result)[4]["source"] == "RULE"


def _near_far(clinic, p_target):
    # patient 4 gets p_target, everyone else is spread out well away from it
    fn = lambda v: p_target if v.pc_eid == 4 else 0.10 + v.pc_eid * 0.01  # noqa: E731
    scoring, work = clinic["service"](MockPredictor(mode="by_vector", fn=fn))
    scoring.nightly_rescore(clinic["day"])
    return work.worklist(2, clinic["day"], 1)


def test_tc12_clear_result_listed_without_review(clinic):
    data = _near_far(clinic, 0.90)
    row = next(r for r in data["call_list"] if r["pc_eid"] == 4)
    assert row["risk_band"] == "HIGH" and not row["needs_review"]


def test_tc13_close_to_cutoff_goes_to_review(clinic):
    data = _near_far(clinic, 0.90)
    # 4 is listed, 5 is next in line: cut-off = 0.895, both within the 0.01 margin
    scoring, work = clinic["service"](
        MockPredictor(mode="by_vector", fn=lambda v: {4: 0.90, 5: 0.89}.get(v.pc_eid, 0.1))
    )
    scoring.nightly_rescore(clinic["day"])
    review = {r["pc_eid"] for r in work.worklist(2, clinic["day"], 1)["needs_review"]}
    assert 5 in review and data["call_list"]


def test_tc14_timeout_triggers_fallback(clinic):
    scoring, _ = clinic["service"](MockPredictor(delay=1.5), timeout_seconds=0.2)
    import time

    start = time.perf_counter()
    result = scoring.score_appointment(2)
    assert time.perf_counter() - start < 1.0
    assert scores_by_eid(result)[2]["source"] == "RULE"
    assert '"reason": "timeout"' in read_log(clinic["settings"])
