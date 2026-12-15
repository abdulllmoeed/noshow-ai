"""Minimal web front end for the front desk and reviewers.

Login is not built in this prototype; the role comes from the X-Role header
(front_desk, reviewer, admin). In OpenEMR this would come from the ACL.
"""

from flask import Flask, abort, jsonify, render_template_string, request

from app.ai.interface import AIComponentError
from app.ai.factory import build_predictor
from app.data.repository import Repository
from app.services.logging_setup import get_ai_logger
from app.services.prediction_service import PredictionService
from config.settings import load_settings

PAGE = """<!doctype html><title>No-show risk</title>
<h2>Appointment no-show risk</h2>
<form method=post action="/predict">
{% for f in fields %}<label>{{f}} <input name="{{f}}"></label><br>{% endfor %}
<button>Check risk</button></form>
{% if r %}<hr>
 {% if not r.ok %}<p class=error>Please fix: {{ r.errors|join(', ') }}</p>
 {% else %}
  {% if r.source == 'ai' %}
   <p><b>AI prediction</b> (model {{r.model_version}}, confidence {{r.confidence}})</p>
  {% else %}
   <p class=notice><b>Standard checklist used</b> - the AI was not used ({{r.reason}}).
   You can carry on as normal.</p>
  {% endif %}
  <p>Risk: {{r.risk_tier}} | Action: {{r.reminder_action}} | Status: {{r.status}}</p>
 {% endif %}
{% endif %}"""

FIELDS = [
    "appointment_id",
    "patient_id",
    "age",
    "lead_time_days",
    "prior_appointments",
    "prior_no_shows",
    "sms_opt_in",
    "day_of_week",
    "appt_hour",
]


def create_app(service=None):
    app = Flask(__name__)
    if service is None:
        settings = load_settings()
        try:
            predictor = build_predictor(settings)
        except AIComponentError:
            predictor = None  # app still works with the checklist
        service = PredictionService(
            settings,
            predictor,
            Repository(settings.db_path),
            get_ai_logger(settings.log_path),
        )
    app.config["service"] = service

    @app.get("/")
    def index():
        return render_template_string(PAGE, fields=FIELDS, r=None)

    @app.post("/predict")
    def predict():
        data = request.get_json(silent=True) or request.form.to_dict()
        result = service.predict(data)
        if request.is_json:
            return jsonify(result), (200 if result["ok"] else 400)
        return render_template_string(PAGE, fields=FIELDS, r=result)

    @app.get("/reviews")
    def reviews():
        role = request.headers.get("X-Role", "front_desk")
        if role not in ("reviewer", "admin"):
            service.repo.audit(request.headers.get("X-User", "?"), "view_reviews", False)
            abort(403)
        return jsonify(service.repo.pending_reviews())

    @app.post("/review/<int:prediction_id>")
    def review(prediction_id):
        body = request.get_json(force=True)
        try:
            row = service.review(
                prediction_id,
                request.headers.get("X-User", "?"),
                request.headers.get("X-Role", "front_desk"),
                body.get("decision"),
                body.get("corrected_tier"),
            )
        except PermissionError:
            abort(403)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(row)

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
