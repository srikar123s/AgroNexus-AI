-- SQLite persistence for the isolated patent workflow. No legacy tables are read.
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS patent_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL CHECK (length(trim(scope)) > 0),
    kind TEXT NOT NULL CHECK (length(trim(kind)) > 0),
    id TEXT NOT NULL CHECK (length(trim(id)) > 0),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    UNIQUE (scope, kind, id)
);
CREATE INDEX IF NOT EXISTS patent_events_scope_sequence
    ON patent_events(scope, seq);
CREATE INDEX IF NOT EXISTS patent_events_replay
    ON patent_events(scope, kind, seq);

CREATE TABLE IF NOT EXISTS patent_event_links (
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,
    id TEXT NOT NULL,
    parent_kind TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    PRIMARY KEY (scope, kind, id, parent_kind, parent_id),
    FOREIGN KEY (scope, kind, id) REFERENCES patent_events(scope, kind, id),
    FOREIGN KEY (scope, parent_kind, parent_id) REFERENCES patent_events(scope, kind, id),
    CHECK (kind <> parent_kind OR id <> parent_id)
);

CREATE TABLE IF NOT EXISTS patent_profile_versions (
    scope TEXT NOT NULL CHECK (length(trim(scope)) > 0),
    profile TEXT NOT NULL CHECK (length(trim(profile)) > 0),
    version INTEGER NOT NULL CHECK (version >= 1),
    parent_version INTEGER,
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
    PRIMARY KEY (scope, profile, version),
    FOREIGN KEY (scope, profile, parent_version)
        REFERENCES patent_profile_versions(scope, profile, version),
    CHECK ((version = 1 AND parent_version IS NULL)
        OR (version > 1 AND parent_version IS NOT NULL AND parent_version = version - 1))
);
CREATE TABLE IF NOT EXISTS patent_active_profiles (
    scope TEXT NOT NULL,
    profile TEXT NOT NULL,
    version INTEGER NOT NULL,
    PRIMARY KEY (scope, profile),
    FOREIGN KEY (scope, profile, version)
        REFERENCES patent_profile_versions(scope, profile, version)
);

CREATE TRIGGER IF NOT EXISTS patent_event_no_update BEFORE UPDATE ON patent_events
BEGIN SELECT RAISE(ABORT, 'immutable event'); END;
CREATE TRIGGER IF NOT EXISTS patent_event_no_delete BEFORE DELETE ON patent_events
BEGIN SELECT RAISE(ABORT, 'immutable event'); END;
CREATE TRIGGER IF NOT EXISTS patent_links_require_earlier_parent BEFORE INSERT ON patent_event_links
WHEN (SELECT seq FROM patent_events
      WHERE scope=NEW.scope AND kind=NEW.parent_kind AND id=NEW.parent_id) >=
     (SELECT seq FROM patent_events WHERE scope=NEW.scope AND kind=NEW.kind AND id=NEW.id)
BEGIN SELECT RAISE(ABORT, 'linked parent must precede event'); END;
CREATE TRIGGER IF NOT EXISTS patent_links_no_update BEFORE UPDATE ON patent_event_links
BEGIN SELECT RAISE(ABORT, 'immutable event link'); END;
CREATE TRIGGER IF NOT EXISTS patent_links_no_delete BEFORE DELETE ON patent_event_links
BEGIN SELECT RAISE(ABORT, 'immutable event link'); END;
CREATE TRIGGER IF NOT EXISTS patent_versions_no_update BEFORE UPDATE ON patent_profile_versions
BEGIN SELECT RAISE(ABORT, 'immutable profile version'); END;
CREATE TRIGGER IF NOT EXISTS patent_versions_no_delete BEFORE DELETE ON patent_profile_versions
BEGIN SELECT RAISE(ABORT, 'immutable profile version'); END;
CREATE TRIGGER IF NOT EXISTS patent_profile_check_initial BEFORE INSERT ON patent_active_profiles
WHEN NEW.version <> 1
BEGIN SELECT RAISE(ABORT, 'initial profile must start at version one'); END;
CREATE TRIGGER IF NOT EXISTS patent_profile_check_advance BEFORE UPDATE ON patent_active_profiles
WHEN NEW.scope <> OLD.scope OR NEW.profile <> OLD.profile OR NEW.version <> OLD.version + 1
BEGIN SELECT RAISE(ABORT, 'profile can only advance one version'); END;
CREATE TRIGGER IF NOT EXISTS patent_active_no_delete BEFORE DELETE ON patent_active_profiles
BEGIN SELECT RAISE(ABORT, 'active profile cannot be removed'); END;
COMMIT;
