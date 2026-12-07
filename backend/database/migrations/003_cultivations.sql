BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS cultivations (
    cultivation_id TEXT PRIMARY KEY,
    field_id TEXT NOT NULL REFERENCES fields(field_id) ON DELETE CASCADE,
    created_by TEXT NOT NULL REFERENCES users(user_id),
    crop_id TEXT NOT NULL,
    crop_name TEXT NOT NULL,
    start_date TEXT NOT NULL,
    planting_basis TEXT NOT NULL CHECK (planting_basis IN ('sowing', 'transplanting')),
    timezone TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'finished')),
    template_version TEXT,
    guidance_json TEXT,
    create_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (created_by, create_key)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cultivations_active_field
    ON cultivations(field_id) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS cultivation_tasks (
    cultivation_id TEXT NOT NULL REFERENCES cultivations(cultivation_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    label TEXT NOT NULL,
    earliest_date TEXT,
    latest_date TEXT,
    position INTEGER NOT NULL,
    PRIMARY KEY (cultivation_id, task_id)
);

CREATE TABLE IF NOT EXISTS cultivation_events (
    event_id TEXT PRIMARY KEY,
    cultivation_id TEXT NOT NULL REFERENCES cultivations(cultivation_id) ON DELETE CASCADE,
    created_by TEXT NOT NULL REFERENCES users(user_id),
    kind TEXT NOT NULL CHECK (kind IN ('stage', 'task', 'observation', 'intervention', 'outcome', 'harvest', 'finish')),
    happened_on TEXT NOT NULL,
    memo TEXT NOT NULL,
    stage TEXT,
    task_id TEXT,
    related_event_id TEXT REFERENCES cultivation_events(event_id),
    event_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (cultivation_id, task_id) REFERENCES cultivation_tasks(cultivation_id, task_id),
    UNIQUE (cultivation_id, event_key)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cultivation_task_completion
    ON cultivation_events(cultivation_id, task_id) WHERE kind = 'task';

CREATE INDEX IF NOT EXISTS idx_cultivation_events_history
    ON cultivation_events(cultivation_id, happened_on);

INSERT OR IGNORE INTO schema_migrations(version) VALUES (3);
COMMIT;
