"""SQLite database initialization and connection helpers for AgroNexus AI."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

if __package__ == "backend.database":
    from ..config import sqlite_path
elif __package__:
    from config import sqlite_path
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import sqlite_path

DATABASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATABASE_PATH = DATABASE_DIR / "agronexus.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"
CULTIVATION_MIGRATION = DATABASE_DIR / "migrations" / "003_cultivations.sql"
CROP_CARE_MIGRATION = DATABASE_DIR / "migrations" / "004_crop_care.sql"
FIELD_ADVISOR_MIGRATION = DATABASE_DIR / "migrations" / "005_field_advisory.sql"
CROP_PATENT_MIGRATION = DATABASE_DIR / "migrations" / "006_crop_patent_lifecycle.sql"


def connect(database_path: str | Path | None = None) -> sqlite3.Connection:
    """Return a SQLite connection configured for referential integrity."""
    target = database_path if database_path is not None else sqlite_path()
    connection = sqlite3.connect(target, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 5000")
    if str(target) != ":memory:":
        connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: str | Path | None = None) -> Path:
    """Create every AgroNexus table and index if it does not already exist."""
    destination = Path(database_path) if database_path is not None else sqlite_path()
    destination.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect(destination)) as connection, connection:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        # Idempotent additive migrations keep existing local demo databases usable.
        for statement in (
            "ALTER TABLE farms ADD COLUMN owner_id TEXT REFERENCES users(user_id)",
            "ALTER TABLE farms ADD COLUMN block_name TEXT",
            "ALTER TABLE users ADD COLUMN username TEXT",
            "ALTER TABLE users ADD COLUMN phone TEXT",
            "ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE google_login_handoffs ADD COLUMN link_subject TEXT",
        ):
            try:
                connection.execute(statement)
            except sqlite3.OperationalError as error:
                if "duplicate column" not in str(error).lower():
                    raise
        connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version) VALUES (2)"
        )
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username) WHERE username IS NOT NULL"
        )
        connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_phone ON users(phone) WHERE phone IS NOT NULL"
        )
        for version, migration in (
            (3, CULTIVATION_MIGRATION),
            (4, CROP_CARE_MIGRATION),
            (5, FIELD_ADVISOR_MIGRATION),
            (6, CROP_PATENT_MIGRATION),
        ):
            if not connection.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (version,)).fetchone():
                connection.commit()
                connection.executescript(migration.read_text(encoding="utf-8"))

    return destination


if __name__ == "__main__":
    created_database = initialize_database()
    print(f"Initialized AgroNexus database at {created_database}")
