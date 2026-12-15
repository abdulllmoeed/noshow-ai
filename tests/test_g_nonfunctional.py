"""Group G - non-functional and security."""

import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from noshow.ai.mock_predictor import MockPredictor
from noshow.services.worklist_service import AccessDenied, ActionRejected
from tests.conftest import ADMIN, BILLING, FRONT_DESK, ROOT, needs_model

SIM_DB = ROOT / "data/openemr_sim.db"


@needs_model
@pytest.mark.skipif(not SIM_DB.exists(), reason="run python -m scripts.load_openemr_sim")
def test_tc31_on_save_latency_realistic_day(tmp_path):
    """NFR-01: scoring one appointment <= 200 ms (p95) on a real-size clinic day."""
    import shutil

    from noshow.ai.factory import build_predictor
    from noshow.config import load_settings
    from noshow.data.repository import NoShowStore, OpenEMRReader
    from noshow.services.logging_setup import get_logger
    from noshow.services.scoring_service import ScoringService

    db = tmp_path / "sim.db"
    shutil.copy(SIM_DB, db)
    s = replace(load_settings(), db_path=db, log_path=tmp_path / "l.log")
    reader, store = OpenEMRReader(db), NoShowStore(db)
    scoring = ScoringService(s, reader, store, build_predictor(s), get_logger(s.log_path))
    ids = reader.active_appointment_ids("2016-05-30", "2016-05-30")[:40]
    times = []
    for eid in ids:
        start = time.perf_counter()
        scoring.score_appointment(eid)
        times.append((time.perf_counter() - start) * 1000)
    p95 = statistics.quantiles(times, n=20)[18]
    (ROOT / "eval/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval/results/tc31_latency.json").write_text(
        json.dumps(
            {
                "appointments_that_day": len(
                    reader.active_appointment_ids("2016-05-30", "2016-05-30")
                ),
                "n": len(times),
                "median_ms": round(statistics.median(times), 1),
                "p95_ms": round(p95, 1),
                "max_ms": round(max(times), 1),
            }
        )
    )
    reader.close()
    store.close()
    assert p95 <= 200


def test_tc32_concurrent_saves(clinic):
    scoring, _ = clinic["service"](MockPredictor(probability=0.6))
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(scoring.score_appointment, [2, 3, 4, 5, 6, 7, 8] * 5))
    assert all(e["code"] == "E_NO_DOB" for r in results for e in r["errors"])
    current = clinic["store"].current_scores([2, 3, 4, 5, 6, 7, 8])
    assert sorted(r["pc_eid"] for r in current) == [2, 3, 4, 5, 6, 7, 8]  # one each


def test_tc33_no_secrets_in_repository():
    out = subprocess.run(
        [
            "detect-secrets",
            "scan",
            "--exclude-files",
            r"(\.git/|data/|models/|eval/results/|logs/)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout)["results"] == {}


def test_tc34_access_control(clinic):
    scoring, work = clinic["service"]()
    with pytest.raises(AccessDenied):
        work.worklist(BILLING, clinic["day"])
    with pytest.raises(AccessDenied):
        work.monitoring(FRONT_DESK)
    with pytest.raises(AccessDenied):
        work.set_config(FRONT_DESK, "noshow_predictor", "rule")
    with pytest.raises(AccessDenied):
        work.read_log(FRONT_DESK, clinic["settings"].log_path)
    work.set_config(ADMIN, "noshow_budget_pct", "25")
    with pytest.raises(ActionRejected):
        work.set_config(ADMIN, "noshow_predictor", "openai")
    denied = [a for a in clinic["store"].audit_entries() if not a["success"]]
    assert len(denied) == 4 and {a["user"] for a in denied} == {"billing1", "frontdesk1"}
