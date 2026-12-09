BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS field_advisor_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (length(trim(kind)) > 0),
    id TEXT NOT NULL CHECK (length(trim(id)) > 0),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (owner_id, kind, id)
);

CREATE INDEX IF NOT EXISTS idx_field_advisor_owner_kind_seq
    ON field_advisor_events(owner_id, kind, seq);

CREATE TABLE IF NOT EXISTS field_advisor_profiles (
    owner_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    focus TEXT NOT NULL CHECK (length(trim(focus)) > 0),
    version INTEGER NOT NULL CHECK (version >= 1),
    parent_version INTEGER,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (owner_id, focus, version),
    FOREIGN KEY (owner_id, focus, parent_version)
        REFERENCES field_advisor_profiles(owner_id, focus, version)
);

CREATE TRIGGER IF NOT EXISTS field_advisor_events_no_update BEFORE UPDATE ON field_advisor_events
BEGIN SELECT RAISE(ABORT, 'immutable field advisor event'); END;

CREATE TRIGGER IF NOT EXISTS field_advisor_events_no_delete BEFORE DELETE ON field_advisor_events
BEGIN SELECT RAISE(ABORT, 'immutable field advisor event'); END;

INSERT OR IGNORE INTO schema_migrations(version) VALUES (5);
COMMIT;
