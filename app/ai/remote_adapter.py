"""Skeleton adapter for a hosted model API (provider B).

Not used in our evaluation - it exists to show that a second provider plugs
in through the same interface. The API key comes from the environment and is
never written to logs or error messages.
"""

import json
import urllib.request

from app.ai.interface import AIComponentError, NoShowPredictor, PredictionResult


class RemoteNoShowPredictor(NoShowPredictor):
    def __init__(self, url: str, api_key: str, timeout: float = 2.0):
        if not url:
            raise AIComponentError("remote provider selected but NOSHOW_REMOTE_URL empty")
        if not api_key:
            raise AIComponentError("remote provider selected but API key missing")
        self._url = url
        self._key = api_key
        self._timeout = timeout
        self.model_version = "remote-unknown"

    def predict(self, features: dict) -> PredictionResult:
        body = json.dumps({"features": features}).encode()
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # nosec
                data = json.loads(resp.read())
        except Exception as exc:  # network, HTTP or JSON problem
            # deliberately do not include the request (it carries the key)
            raise AIComponentError(f"remote call failed: {type(exc).__name__}") from exc
        p = float(data["probability"])
        self.model_version = data.get("model_version", "remote-unknown")
        return PredictionResult(
            prediction="no_show" if p >= 0.5 else "attend",
            no_show_probability=p,
            confidence=max(p, 1 - p),
            model_version=self.model_version,
        )
