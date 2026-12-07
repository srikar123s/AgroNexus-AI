BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS cultivation_photo_checks (
    check_id TEXT PRIMARY KEY,
    cultivation_id TEXT NOT NULL REFERENCES cultivations(cultivation_id) ON DELETE CASCADE,
    result_json TEXT NOT NULL,
    checked_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cultivation_photo_checks
    ON cultivation_photo_checks(cultivation_id, checked_at DESC);

CREATE TABLE IF NOT EXISTS cultivation_care_decisions (
    decision_id TEXT PRIMARY KEY REFERENCES decisions(decision_id),
    cultivation_id TEXT NOT NULL REFERENCES cultivations(cultivation_id) ON DELETE CASCADE,
    request_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    observation_event_id TEXT REFERENCES cultivation_events(event_id),
    photo_check_id TEXT REFERENCES cultivation_photo_checks(check_id),
    work_event_id TEXT UNIQUE REFERENCES cultivation_events(event_id),
    outcome_event_id TEXT UNIQUE REFERENCES cultivation_events(event_id),
    outcome_request_key TEXT,
    outcome_request_digest TEXT,
    outcome_json TEXT,
    UNIQUE (cultivation_id, request_key)
);

INSERT OR IGNORE INTO schema_migrations(version) VALUES (4);
COMMIT;
