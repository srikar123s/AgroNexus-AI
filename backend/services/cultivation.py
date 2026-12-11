"""Owned cultivation plans and farmer-reported diary events."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

TEMPLATE_FILE = Path(__file__).resolve().parents[1] / "data" / "cultivation_templates.json"


class CultivationError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def resolve_template(crop_id: str, state: str | None) -> dict | None:
    templates = json.loads(TEMPLATE_FILE.read_text(encoding="utf-8"))
    for template in templates:
        if template["crop_id"] == crop_id and template["state"].casefold() == (state or "").strip().casefold():
            return template
    return None


def _identity(crop_name: str) -> tuple[str, str]:
    name = " ".join(unicodedata.normalize("NFKC", crop_name).split())
    crop_id = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    if not crop_id:
        raise CultivationError(422, "Select a valid crop name.")
    return crop_id, name


def _timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise CultivationError(422, "Use a valid IANA timezone.") from error


def _digest(*values: str | None) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def _owned_field(db: sqlite3.Connection, field_id: str, owner: str) -> sqlite3.Row:
    field = db.execute(
        """SELECT fields.field_id, fields.active, farms.state_name
           FROM fields JOIN farms USING (farm_id)
           WHERE fields.field_id = ? AND farms.owner_id = ?""",
        (field_id, owner),
    ).fetchone()
    if field is None:
        raise CultivationError(404, "Field not found.")
    return field


def _owned_cultivation(db: sqlite3.Connection, cultivation_id: str, owner: str) -> sqlite3.Row:
    row = db.execute(
        """SELECT c.* FROM cultivations c
           JOIN fields f ON f.field_id = c.field_id JOIN farms USING (farm_id)
           WHERE c.cultivation_id = ? AND farms.owner_id = ?""",
        (cultivation_id, owner),
    ).fetchone()
    if row is None:
        raise CultivationError(404, "Cultivation not found.")
    return row


def _plan(db: sqlite3.Connection, row: sqlite3.Row) -> dict:
    cultivation_id = row["cultivation_id"]
    tasks = db.execute(
        """SELECT t.task_id, t.stage, t.label, t.earliest_date, t.latest_date,
                  e.happened_on AS completed_on
           FROM cultivation_tasks t LEFT JOIN cultivation_events e
             ON t.cultivation_id = e.cultivation_id AND t.task_id = e.task_id AND e.kind = 'task'
           WHERE t.cultivation_id = ? ORDER BY t.position""",
        (cultivation_id,),
    ).fetchall()
    events = db.execute(
        """SELECT event_id, kind, happened_on, memo, stage, task_id, related_event_id
           FROM cultivation_events WHERE cultivation_id = ? ORDER BY happened_on DESC, rowid DESC""",
        (cultivation_id,),
    ).fetchall()
    decision_link = None
    try:
        link_row = db.execute(
            "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'cultivation_link' AND id = ?",
            (row["created_by"], cultivation_id),
        ).fetchone()
        if link_row is not None:
            decision_link = json.loads(link_row["payload_json"])
    except sqlite3.OperationalError:
        decision_link = None
    return {
        "id": cultivation_id,
        **{key: row[key] for key in ("field_id", "crop_id", "crop_name", "start_date", "planting_basis", "timezone", "status", "template_version")},
        "plan_status": "available" if row["template_version"] else "unavailable",
        "guidance": json.loads(row["guidance_json"]) if row["guidance_json"] else None,
        "stage": next((e["stage"] for e in events if e["kind"] == "stage"), None),
        "tasks": [dict(task) for task in tasks],
        "events": [dict(event) for event in events],
        "decision_link": decision_link,
    }


def get_plan(db: sqlite3.Connection, cultivation_id: str, owner: str) -> dict:
    db.execute("BEGIN")
    return _plan(db, _owned_cultivation(db, cultivation_id, owner))


def get_active_plan(db: sqlite3.Connection, field_id: str, owner: str) -> dict | None:
    db.execute("BEGIN")
    _owned_field(db, field_id, owner)
    row = db.execute(
        "SELECT * FROM cultivations WHERE field_id = ? AND status = 'active'", (field_id,)
    ).fetchone()
    return _plan(db, row) if row is not None else None


def list_cultivations(db: sqlite3.Connection, field_id: str, owner: str) -> list[dict]:
    db.execute("BEGIN")
    _owned_field(db, field_id, owner)
    return [
        dict(row) for row in db.execute(
            """SELECT cultivation_id AS id, crop_name, start_date, status FROM cultivations
               WHERE field_id = ? ORDER BY start_date DESC, rowid DESC""",
            (field_id,),
        )
    ]


def create_cultivation(
    db: sqlite3.Connection, *, owner: str, key: str, field_id: str, crop_name: str,
    start_date: date, planting_basis: str, timezone: str,
) -> dict:
    crop_id, crop_name = _identity(crop_name)
    zone = _timezone(timezone)
    if start_date > datetime.now(zone).date():
        raise CultivationError(422, "Planting date cannot be in the future.")
    digest = _digest(field_id, crop_id, crop_name, start_date.isoformat(), planting_basis, timezone)
    db.execute("BEGIN IMMEDIATE")
    field = _owned_field(db, field_id, owner)
    previous = db.execute(
        "SELECT * FROM cultivations WHERE created_by = ? AND create_key = ?", (owner, key)
    ).fetchone()
    if previous is not None:
        if previous["request_digest"] != digest:
            raise CultivationError(409, "That request key was already used for another planting.")
        return _plan(db, previous)
    if not field["active"]:
        raise CultivationError(409, "This field is inactive.")
    if db.execute("SELECT 1 FROM cultivations WHERE field_id = ? AND status = 'active'", (field_id,)).fetchone():
        raise CultivationError(409, "This field already has an active cultivation.")

    template = resolve_template(crop_id, field["state_name"])
    guidance = {k: template[k] for k in ("state", "sections", "stages", "sources")} if template else None
    cultivation_id = str(uuid4())
    db.execute(
        """INSERT INTO cultivations
             (cultivation_id, field_id, created_by, crop_id, crop_name, start_date, planting_basis,
              timezone, template_version, guidance_json, create_key, request_digest)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (cultivation_id, field_id, owner, crop_id, crop_name, start_date.isoformat(), planting_basis, timezone,
         template["version"] if template else None, json.dumps(guidance) if guidance else None, key, digest),
    )
    for position, task in enumerate(template["tasks"] if template else []):
        window = task.get("offsets")
        dates = [(start_date + timedelta(days=offset)).isoformat() for offset in window] if window else [None, None]
        db.execute(
            "INSERT INTO cultivation_tasks VALUES (?, ?, ?, ?, ?, ?, ?)",
            (cultivation_id, task["id"], task["stage"], task["label"], *dates, position),
        )
    return _plan(db, _owned_cultivation(db, cultivation_id, owner))


def add_event(
    db: sqlite3.Connection, *, owner: str, cultivation_id: str, key: str, kind: str,
    happened_on: date, memo: str, stage: str | None, task_id: str | None, related_event_id: str | None,
    begin_transaction: bool = True,
) -> dict:
    memo = memo.strip()
    digest = _digest(kind, happened_on.isoformat(), memo, stage, task_id, related_event_id)
    if begin_transaction:
        db.execute("BEGIN IMMEDIATE")
    row = _owned_cultivation(db, cultivation_id, owner)
    previous = db.execute(
        "SELECT request_digest FROM cultivation_events WHERE cultivation_id = ? AND event_key = ?",
        (cultivation_id, key),
    ).fetchone()
    if previous is not None:
        if previous["request_digest"] != digest:
            raise CultivationError(409, "That request key was already used for a different diary entry.")
        return _plan(db, row)
    if row["status"] != "active":
        raise CultivationError(409, "This cultivation has finished.")
    if not date.fromisoformat(row["start_date"]) <= happened_on <= datetime.now(_timezone(row["timezone"])).date():
        raise CultivationError(422, "The entry date must be between planting day and today.")
    if (stage is not None and kind != "stage") or (task_id is not None and kind != "task") or (
        related_event_id is not None and kind != "outcome"
    ):
        raise CultivationError(422, "This entry contains a field for a different diary event.")
    if kind == "stage":
        guidance = json.loads(row["guidance_json"]) if row["guidance_json"] else {}
        if not any(item["id"] == stage for item in guidance.get("stages", [])):
            raise CultivationError(422, "Select a stage from this cultivation plan.")
    elif kind == "task":
        if not db.execute(
            "SELECT 1 FROM cultivation_tasks WHERE cultivation_id = ? AND task_id = ?", (cultivation_id, task_id)
        ).fetchone():
            raise CultivationError(422, "Select a task from this cultivation plan.")
        if db.execute(
            "SELECT 1 FROM cultivation_events WHERE cultivation_id = ? AND task_id = ? AND kind = 'task'",
            (cultivation_id, task_id),
        ).fetchone():
            raise CultivationError(409, "This task is already complete. Reload the plan to see the entry.")
    elif kind == "outcome":
        intervention = db.execute(
            """SELECT happened_on FROM cultivation_events
               WHERE event_id = ? AND cultivation_id = ? AND kind = 'intervention'""",
            (related_event_id, cultivation_id),
        ).fetchone()
        if intervention is None or happened_on.isoformat() < intervention["happened_on"]:
            raise CultivationError(422, "Select an intervention from this cultivation on or before the outcome date.")
    if kind in {"observation", "intervention", "outcome", "harvest", "finish"} and not memo:
        raise CultivationError(422, "Add a brief description of what happened.")
    if kind == "finish":
        latest = db.execute("SELECT MAX(happened_on) FROM cultivation_events WHERE cultivation_id = ?", (cultivation_id,)).fetchone()[0]
        if latest and happened_on.isoformat() < latest:
            raise CultivationError(422, "Finish date cannot be earlier than a saved diary entry.")
        db.execute("UPDATE cultivations SET status = 'finished' WHERE cultivation_id = ?", (cultivation_id,))

    db.execute(
        """INSERT INTO cultivation_events
             (event_id, cultivation_id, created_by, kind, happened_on, memo, stage, task_id, related_event_id, event_key, request_digest)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (str(uuid4()), cultivation_id, owner, kind, happened_on.isoformat(), memo, stage, task_id, related_event_id, key, digest),
    )
    return _plan(db, _owned_cultivation(db, cultivation_id, owner))
