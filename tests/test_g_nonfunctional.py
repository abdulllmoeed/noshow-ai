"""Group G - non-functional and security."""

import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.ai.sklearn_adapter import SklearnNoShowPredictor
from app.web.app import create_app

ROOT = Path(__file__).resolve().parent.parent
TARGET_MS = 200


@pytest.fixture
def model(settings):
    if not settings.model_path.exists():
        pytest.skip("train the model first")
    return SklearnNoShowPredictor(settings.model_path)


def test_tc31_response_time(model, make_service, valid_request):
    svc = make_service(model, ai_timeout_seconds=2.0)
    times = []
    for i in range(200):
        valid_request["appointment_id"] = 1000 + i
        t = time.perf_counter()
        svc.predict(valid_request)
        times.append((time.perf_counter() - t) * 1000)
    p95 = statistics.quantiles(times, n=20)[18]
    Path(ROOT / "eval/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval/results/tc31_latency.json").write_text(
        json.dumps(
            {
                "n": len(times),
                "median_ms": round(statistics.median(times), 2),
                "p95_ms": round(p95, 2),
                "max_ms": round(max(times), 2),
            }
        )
    )
    assert p95 < TARGET_MS


def test_tc32_concurrent_requests(model, make_service, valid_request):
    svc = make_service(model, ai_timeout_seconds=2.0)

    def one(i):
        req = dict(valid_request, appointment_id=5000 + i)
        return svc.predict(req)

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(one, range(100)))
    ids = [r["prediction_id"] for r in results]
    assert all(r["ok"] for r in results)
    assert len(set(ids)) == 100  # nothing lost, nothing duplicated
    errors = [r for r in results if r["reason"] not in ("", "low_confidence")]
    assert len(errors) / 100 <= 0.01


def test_tc33_no_secrets_in_repository():
    out = subprocess.run(
        ["detect-secrets", "scan", "--exclude-files", r"(\.git/|tests/|data/|models/)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    found = json.loads(out.stdout)["results"]
    assert found == {}, found


def test_tc34_access_control(make_service, valid_request):
    svc = make_service()
    pid = svc.predict(valid_request)["prediction_id"]
    client = create_app(svc).test_client()
    headers = {"X-Role": "front_desk", "X-User": "desk1"}
    assert client.get("/reviews", headers=headers).status_code == 403
    resp = client.post(f"/review/{pid}", json={"decision": "accept"}, headers=headers)
    assert resp.status_code == 403
    with pytest.raises(PermissionError):
        svc.read_logs("desk1", "front_desk")
    denied = [a for a in svc.repo.audit_entries() if not a["allowed"]]
    assert len(denied) >= 2


def test_tc32b_fallback_under_load_recovers(make_service, valid_request):
    """A burst of slow model calls must not block healthy calls afterwards."""
    from app.ai.mock_adapter import MockNoShowPredictor

    mock = MockNoShowPredictor(probability=0.9, delay_seconds=1.0)
    svc = make_service(mock, ai_timeout_seconds=0.2)

    def one(i):
        return svc.predict(dict(valid_request, appointment_id=7000 + i))

    with ThreadPoolExecutor(max_workers=16) as pool:
        burst = list(pool.map(one, range(16)))
    assert all(r["source"] == "baseline" for r in burst)  # fallback under load
    time.sleep(1.2)  # the model has recovered and in-flight calls are done
    mock.delay_seconds = 0
    after = svc.predict(dict(valid_request, appointment_id=7100))
    assert after["source"] == "ai", after["reason"]
