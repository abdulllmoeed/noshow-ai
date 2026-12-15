"""Group F - AI-specific behaviour, against the real trained model."""

from dataclasses import replace

import pytest

from noshow.ai.factory import build_predictor
from noshow.ai.mock_predictor import MockPredictor
from noshow.features.feature_builder import FeatureVector
from tests.conftest import FRONT_DESK, needs_model

BASE = FeatureVector(1, 10, 34, 9, 2, 3, 4, 1)


@pytest.fixture
def model(clinic):
    return build_predictor(clinic["settings"])


@needs_model
def test_tc26_consistency_over_10_runs(model):
    assert len({model.predict(BASE).probability for _ in range(10)}) == 1


@needs_model
def test_tc27_small_input_changes(model):
    base = model.predict(BASE).probability
    nudged = model.predict(replace(BASE, lead_days=11)).probability
    hour = model.predict(replace(BASE, booking_hour=10)).probability
    assert abs(nudged - base) < 0.03 and abs(hour - base) < 0.05


@needs_model
@pytest.mark.parametrize(
    "vector",
    [
        FeatureVector(1, 0, 0, 0, 0, 0, 0, 0),
        FeatureVector(2, 365, 120, 23, 6, 80, 5000, 5000),
        FeatureVector(3, 179, 115, 6, 5, 9999, 0, 0),  # facility id never seen in training
    ],
)
def test_tc28_boundary_and_rare_inputs(model, vector):
    p = model.predict(vector).probability
    assert 0.0 <= p <= 1.0


def test_tc29_exactly_at_review_margin(clinic):
    # one list place; 4 is listed (0.625), 5 is next in line (0.375) -> cut-off 0.5.
    # Both are exactly 0.125 away; values chosen to be exact in binary floating point.
    clinic["globals"].set("noshow_review_margin", "0.125")
    fn = lambda v: {4: 0.625, 5: 0.375}.get(v.pc_eid, 0.1)  # noqa: E731
    results = set()
    for _ in range(5):
        scoring, work = clinic["service"](MockPredictor(mode="by_vector", fn=fn))
        scoring.nightly_rescore(clinic["day"])
        review = {r["pc_eid"] for r in work.worklist(FRONT_DESK, clinic["day"], 1)["needs_review"]}
        results.add(frozenset(review & {4, 5}))
    assert results == {frozenset()}  # documented rule: |p - cutoff| < margin (strict)
    clinic["globals"].set("noshow_review_margin", "0.30")  # just inside -> both reviewed
    scoring, work = clinic["service"](MockPredictor(mode="by_vector", fn=fn))
    scoring.nightly_rescore(clinic["day"])
    review = {r["pc_eid"] for r in work.worklist(FRONT_DESK, clinic["day"], 1)["needs_review"]}
    assert {4, 5} <= review


def test_tc30_not_enough_history_uses_rule(clinic):
    clinic["globals"].set("noshow_min_history", "5000")
    mock = MockPredictor()
    scoring, work = clinic["service"](mock)
    result = scoring.nightly_rescore(clinic["day"])
    assert mock.calls == [] and {d["source"] for d in result["decisions"]} == {"RULE"}
    state = work.worklist(FRONT_DESK, clinic["day"], 1)["state"]
    assert state["mode"] == "EMPTY" and state["detail"] == {"have": 7, "need": 5000}
