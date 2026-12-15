"""Small Flask front end: Outreach Worklist, Record Call Outcome, configuration,
model monitoring, and the hook OpenEMR calls after an appointment is saved.

Login is outside the prototype: the user id comes from the X-User header and
the role is looked up in `users.acl_role` (stand-in for OpenEMR's ACL).
"""

from datetime import date

from flask import Flask, abort, jsonify, render_template_string, request

from noshow.services.worklist_service import AccessDenied, ActionRejected

PAGE = """<!doctype html><meta charset="utf-8"><title>Outreach Worklist</title>
<style>body{font-family:Arial;margin:20px}.banner{padding:8px;margin:8px 0}
.fallback{background:#fde8e8;border:1px solid #b42318}.empty{background:#eef}
.review{background:#fff6dc}.chip{border-radius:9px;padding:1px 7px;font-size:12px}
.ai{background:#ebecfa;color:#4b4fb8}.rule{background:#eceff2;color:#5d6670}
td,th{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}</style>
<h2>Outreach Worklist &ndash; {{ day }}</h2>
{% if state.mode == 'FALLBACK' %}<div class="banner fallback"><b>Model unavailable
({{ state.detail }}).</b> Bookings and reminders still work. This list is rule-based.</div>
{% elif state.mode == 'EMPTY' %}<div class="banner empty">Not enough history for the AI yet
({{ state.detail.have }} of {{ state.detail.need }} finished appointments).
Showing the rule-based list.</div>
{% elif state.mode == 'RULE_ONLY' %}<div class="banner empty">Scoring method set to
Rule only by the administrator.</div>{% endif %}
<h3>Call list ({{ call_list|length }})</h3>{{ table(call_list) }}
<h3>Needs review ({{ needs_review|length }})</h3>
<p>Close to the cut-off: a person decides whether to call.</p>{{ table(needs_review, True) }}
"""
TABLE = """{% macro table(rows, review=False) %}<table><tr><th>Date</th><th>Time</th>
<th>Patient</th><th>PID / DOB</th><th>Band</th><th>Estimate</th><th>Reasons</th>
<th>Source</th><th>Status</th></tr>{% for r in rows %}
<tr class="{{ 'review' if review }}"><td>{{ r.pc_eventDate }}</td><td>{{ r.pc_startTime }}</td>
<td>{{ r.fname }} {{ r.lname }}</td><td>{{ r.pid }} / {{ r.DOB }}</td>
<td>{{ r.risk_band }}</td><td>{% if r.shown_estimate is not none %}
{{ '%.0f' % (r.shown_estimate*100) }}% (model estimate){% else %}&ndash;{% endif %}</td>
<td>{{ r.reasons|map(attribute='text')|join('; ') }}</td>
<td><span class="chip {{ 'ai' if r.source == 'MODEL' else 'rule' }}">{{ r.chip }}</span></td>
<td>{{ r.pc_apptstatus }}</td></tr>{% endfor %}</table>{% endmacro %}"""


def create_app(scoring, worklist):
    app = Flask(__name__)

    def user_id():
        try:
            return int(request.headers.get("X-User", "0"))
        except ValueError:
            return 0

    @app.errorhandler(AccessDenied)
    def denied(_exc):
        return jsonify({"error": "access denied"}), 403

    @app.errorhandler(ActionRejected)
    def rejected(exc):
        return jsonify({"error": str(exc)}), 400

    @app.post("/hooks/appointment-saved/<int:pc_eid>")
    def appointment_saved(pc_eid):
        """Called by OpenEMR after InsertEvent() has committed (never before)."""
        result = scoring.score_appointment(pc_eid)
        return jsonify({k: v for k, v in result.items() if k != "decisions"}
                       | {"decision": next((d for d in result["decisions"]
                                            if d["pc_eid"] == pc_eid), None)})

    @app.post("/jobs/nightly")
    def nightly():
        worklist._require(user_id(), {"admin"}, "run_nightly")
        day = date.fromisoformat(request.args.get("day", date.today().isoformat()))
        result = scoring.nightly_rescore(day)
        return jsonify({k: v for k, v in result.items() if k != "decisions"})

    @app.get("/worklist")
    def show_worklist():
        day = date.fromisoformat(request.args.get("day", date.today().isoformat()))
        data = worklist.worklist(user_id(), day, int(request.args.get("days", 1)))
        if request.args.get("format") == "json":
            return jsonify(data)
        return render_template_string(TABLE + PAGE, day=day, **data)

    @app.post("/worklist/<int:score_id>/outcome")
    def outcome(score_id):
        body = request.get_json(force=True)
        action_id = worklist.record_outcome(user_id(), score_id, body.get("outcome"),
                                            body.get("flag_useful"), body.get("note"))
        return jsonify({"action_id": action_id})

    @app.post("/worklist/<int:score_id>/dismiss")
    def dismiss(score_id):
        body = request.get_json(force=True)
        return jsonify({"action_id": worklist.dismiss(user_id(), score_id,
                                                      body.get("reason"), body.get("note"))})

    @app.post("/config")
    def config():
        body = request.get_json(force=True)
        worklist.set_config(user_id(), body.get("name"), body.get("value"))
        return jsonify({"ok": True})

    @app.get("/monitoring")
    def monitoring():
        return jsonify(worklist.monitoring(user_id()))

    @app.get("/health")
    def health():
        return jsonify(scoring.mode())

    return app


def build_from_settings():
    """Production wiring from config (used by `python -m noshow.web.app`)."""
    from noshow.ai.factory import build_predictor
    from noshow.ai.predictor import AIComponentError
    from noshow.config import load_settings
    from noshow.data.repository import (AppointmentService, GlobalsService, NoShowStore,
                                        OpenEMRReader)
    from noshow.services.logging_setup import get_logger
    from noshow.services.scoring_service import ScoringService
    from noshow.services.worklist_service import WorklistService

    settings = load_settings()
    reader = OpenEMRReader(settings.db_path)
    settings = settings.with_globals(reader.globals())
    try:
        predictor = build_predictor(settings)
    except AIComponentError:
        predictor = None  # ScoringService opens the circuit and uses rule-v1
    store = NoShowStore(settings.db_path)
    scoring = ScoringService(settings, reader, store, predictor, get_logger(settings.log_path))
    work = WorklistService(reader, store, AppointmentService(settings.db_path), scoring,
                           GlobalsService(settings.db_path))
    return create_app(scoring, work)


if __name__ == "__main__":
    build_from_settings().run(port=5000)
