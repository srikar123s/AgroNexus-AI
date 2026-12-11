-- Migration 006: Persistent Crop Selection Decision, Cultivation Execution Link, Harvest ACER & Adaptive ERP Profiles

CREATE TABLE IF NOT EXISTS crop_selection_profiles (
    owner_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    parent_version INTEGER,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (owner_id, version)
);

CREATE INDEX IF NOT EXISTS idx_crop_sel_profiles_active
    ON crop_selection_profiles(owner_id, is_active);

CREATE TABLE IF NOT EXISTS crop_selection_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN (
        'decision_batch',
        'cultivation_link',
        'harvest_outcome',
        'acer_record',
        'priority_proposal',
        'req_decision',
        'req_harvest'
    )),
    id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (owner_id, kind, id)
);

CREATE INDEX IF NOT EXISTS idx_crop_sel_events_owner_kind_seq
    ON crop_selection_events(owner_id, kind, seq);

INSERT OR IGNORE INTO schema_migrations(version) VALUES (6);
