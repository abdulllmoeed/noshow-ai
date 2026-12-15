-- Simulation of the OpenEMR tables used by the workflow (columns as in
-- sql/database.sql at commit cdddf9e, only the ones we need) plus the four
-- new noshow_ tables designed in Assignment 2 (Table 3.1).

PRAGMA foreign_keys = ON;

-- ---------- existing OpenEMR tables (unchanged design) ----------
CREATE TABLE IF NOT EXISTS patient_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pid INTEGER UNIQUE NOT NULL,
    fname TEXT, lname TEXT, DOB TEXT, sex TEXT,
    phone_cell TEXT, email TEXT,
    hipaa_voice TEXT DEFAULT 'YES', hipaa_allowsms TEXT DEFAULT 'YES'
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE, fname TEXT, lname TEXT,
    facility_id INTEGER, calendar INTEGER DEFAULT 0,
    acl_role TEXT DEFAULT 'front_desk'      -- simplified stand-in for OpenEMR's ACL
);
CREATE TABLE IF NOT EXISTS facility (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS openemr_postcalendar_categories (
    pc_catid INTEGER PRIMARY KEY, pc_catname TEXT, pc_duration INTEGER
);
CREATE TABLE IF NOT EXISTS openemr_postcalendar_events (
    pc_eid INTEGER PRIMARY KEY,
    pc_pid TEXT,                 -- VARCHAR(11) in OpenEMR, joined to patient_data.pid
    pc_aid TEXT,                 -- provider (users.id)
    pc_catid INTEGER, pc_facility INTEGER,
    pc_eventDate TEXT, pc_startTime TEXT,
    pc_time TEXT,                -- moment of booking
    pc_apptstatus TEXT DEFAULT '-',
    pc_hometext TEXT
);
CREATE INDEX IF NOT EXISTS idx_evt_pid_date ON openemr_postcalendar_events(pc_pid, pc_eventDate);
CREATE INDEX IF NOT EXISTS idx_evt_date ON openemr_postcalendar_events(pc_eventDate);
CREATE TABLE IF NOT EXISTS list_options (
    list_id TEXT, option_id TEXT, title TEXT, notes TEXT,
    PRIMARY KEY (list_id, option_id)
);
CREATE TABLE IF NOT EXISTS globals (
    gl_name TEXT, gl_index INTEGER DEFAULT 0, gl_value TEXT,
    PRIMARY KEY (gl_name, gl_index)
);
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, event TEXT, category TEXT,
    user TEXT, comments TEXT, patient_id INTEGER, success INTEGER
);

-- ---------- new tables (Assignment 2) ----------
CREATE TABLE IF NOT EXISTS noshow_model_version (
    model_version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_label TEXT UNIQUE NOT NULL,
    algorithm TEXT, artifact_uri TEXT, artifact_sha256 TEXT,
    training_snapshot_uri TEXT, trained_from TEXT, trained_to TEXT,
    roc_auc REAL, recall_at_budget REAL, min_group_recall_ratio REAL,
    gate_status TEXT CHECK (gate_status IN ('PASSED','FAILED','PENDING')),
    lifecycle_status TEXT CHECK (lifecycle_status IN ('CANDIDATE','PILOT','ACTIVE','RETIRED')),
    approved_by INTEGER REFERENCES users(id),
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS noshow_job_run (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version_id INTEGER REFERENCES noshow_model_version(model_version_id) ON DELETE RESTRICT,
    run_type TEXT CHECK (run_type IN ('ON_SAVE','NIGHTLY','RETRAIN')),
    started_at TEXT, finished_at TEXT,
    scored_count INTEGER DEFAULT 0, fallback_count INTEGER DEFAULT 0, error_count INTEGER DEFAULT 0,
    run_status TEXT CHECK (run_status IN ('OK','PARTIAL','FAILED')),
    error_codes TEXT
);
CREATE TABLE IF NOT EXISTS noshow_risk_score (
    score_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pc_eid INTEGER NOT NULL REFERENCES openemr_postcalendar_events(pc_eid),
    model_version_id INTEGER REFERENCES noshow_model_version(model_version_id) ON DELETE RESTRICT,
    run_id INTEGER REFERENCES noshow_job_run(run_id),
    source TEXT CHECK (source IN ('MODEL','RULE')),
    probability REAL CHECK (probability IS NULL OR (probability >= 0 AND probability <= 1)),
    risk_band TEXT CHECK (risk_band IN ('HIGH','MEDIUM','LOW','FLAGGED')),
    needs_review INTEGER DEFAULT 0,
    reason_codes TEXT,           -- JSON list
    is_current INTEGER DEFAULT 1,
    scored_at TEXT, expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_score_current ON noshow_risk_score(is_current, pc_eid);
CREATE TABLE IF NOT EXISTS noshow_outreach_action (
    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
    score_id INTEGER NOT NULL REFERENCES noshow_risk_score(score_id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id),
    action_type TEXT CHECK (action_type IN ('CALL_OUTCOME','DISMISS')),
    outcome_option_id TEXT, dismiss_reason_id TEXT, status_written TEXT,
    flag_useful TEXT CHECK (flag_useful IS NULL OR flag_useful IN ('YES','NO','UNSURE')),
    note TEXT CHECK (note IS NULL OR length(note) <= 255),
    created_at TEXT
);
