import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from backend.database import database as db_mod
from backend import main
from backend.main import app, _rate_buckets
from services import cultivation


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'cultivation.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as client:
        yield client
    _rate_buckets.clear()


def seed_owner(client, name):
    response = client.post("/api/auth/register", json={
        "email": f"{name}@example.test", "password": "test-password", "username": name,
    })
    assert response.status_code == 201, response.text
    user = response.json()
    # Skip network-backed enrichment for deterministic cultivation tests.
    with closing(db_mod.connect()) as db, db:
        db.execute("INSERT INTO farms (farm_id, name, owner_id, state_name) VALUES (?, ?, ?, 'Kerala')",
                   (name, name, user["user_id"]))
        db.execute("INSERT INTO fields (field_id, farm_id, name) VALUES (?, ?, 'Plot')", (name, name))
    return {"Authorization": f"Bearer {user['access_token']}"}


def planting(field_id, crop="Tomato"):
    return {
        "field_id": field_id,
        "crop_name": crop,
        "start_date": (datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=10)).isoformat(),
        "planting_basis": "transplanting",
        "timezone": "Asia/Kolkata",
    }


def keyed(owner, key):
    return {**owner, "Idempotency-Key": key}


def test_persists_retry_and_owner_boundary(client, monkeypatch, tmp_path):
    owner = seed_owner(client, "first")
    outsider = seed_owner(client, "second")
    template = cultivation.resolve_template("tomato", "Kerala")
    assert template
    # A synthetic date window tests the scheduling mechanism without prescribing timing.
    template["tasks"][0]["offsets"] = [3, 5]
    fixture = tmp_path / "templates.json"
    fixture.write_text(json.dumps([template]), encoding="utf-8")
    monkeypatch.setattr(cultivation, "TEMPLATE_FILE", fixture)
    body = planting("first")
    assert client.get("/api/fields/first/active-cultivation", headers=owner).json() == {"cultivation": None}
    assert client.post("/api/cultivations", json=body, headers=keyed({}, "try")).status_code == 401
    response = client.post("/api/cultivations", json=body, headers=keyed(owner, "try"))
    assert response.status_code == 201, response.text
    plan = response.json()
    plan_url = f"/api/cultivations/{plan['id']}/plan"
    assert plan["plan_status"] == "available"
    assert plan["stage"] is None
    assert plan["tasks"][0]["earliest_date"] == (
        datetime.fromisoformat(body["start_date"]).date() + timedelta(days=3)
    ).isoformat()

    # Editing the catalog should not mutate a saved cultivation.
    fixture.write_text("[]", encoding="utf-8")
    again = client.post("/api/cultivations", json=body, headers=keyed(owner, "try"))
    assert again.status_code == 201 and again.json() == plan
    assert client.post("/api/cultivations", json={**body, "crop_name": "Rice"},
                       headers=keyed(owner, "try")).status_code == 409
    assert client.post("/api/cultivations", json=body, headers=keyed(owner, "other-key")).status_code == 409
    assert client.get(plan_url, headers=outsider).status_code == 404
    assert client.get("/api/fields/first/active-cultivation", headers=outsider).status_code == 404
    assert client.get("/api/fields/first/cultivations", headers=outsider).status_code == 404
    assert client.post("/api/cultivations", json=body, headers=keyed(outsider, "try")).status_code == 404
    assert client.post(f"/api/cultivations/{plan['id']}/events", headers=keyed(outsider, "try"),
                       json={"kind": "observation", "memo": "Example", "happened_on": body["start_date"]}).status_code == 404
    assert [f["farm_id"] for f in client.get("/api/farms?owned=true", headers=owner).json()] == ["first"]
    with TestClient(app) as restarted:
        assert restarted.get(plan_url, headers=owner).json() == plan
        assert restarted.get("/api/fields/first/active-cultivation", headers=owner).json() == {"cultivation": plan}


def test_unavailable_plan_and_diary(client):
    owner = seed_owner(client, "farmer")
    body = planting("farmer", "Rice")
    assert client.post("/api/cultivations", json={**body, "timezone": "MadeUp/Zone"},
                       headers=keyed(owner, "invalid")).status_code == 422
    creation = client.post("/api/cultivations", json=body, headers=keyed(owner, "rice"))
    assert creation.status_code == 201, creation.text
    plan = creation.json()
    assert plan["plan_status"] == "unavailable" and plan["guidance"] is None and not plan["tasks"]
    event_url = f"/api/cultivations/{plan['id']}/events"

    def log(kind, **fields):
        return client.post(event_url, headers=keyed(owner, kind),
                           json={"kind": kind, "happened_on": body["start_date"], "memo": kind, **fields})

    intervention = log("intervention")
    assert intervention.status_code == 201, intervention.text
    event = intervention.json()["events"][0]
    assert log("intervention").json() == intervention.json()
    assert log("outcome", related_event_id="unknown").status_code == 422
    outcome = log("outcome", related_event_id=event["event_id"])
    assert outcome.status_code == 201, outcome.text
    assert outcome.json()["events"][0]["related_event_id"] == event["event_id"]
    assert log("harvest").status_code == 201
    finished = log("finish")
    assert finished.status_code == 201 and finished.json()["status"] == "finished"
    assert log("finish").json() == finished.json()
    assert log("observation").status_code == 409
    assert client.get("/api/fields/farmer/active-cultivation", headers=owner).json() == {"cultivation": None}
    assert client.get("/api/fields/farmer/cultivations", headers=owner).json()[0]["id"] == plan["id"]
    with closing(db_mod.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM acer_records").fetchone()[0] == 0
    assert client.post("/api/cultivations", json=body, headers=keyed(owner, "next")).status_code == 201


def test_stage_task_and_concurrent_creation(client):
    owner = seed_owner(client, "concurrent")
    body = planting("concurrent")

    def start(key):
        with TestClient(app) as request:
            return request.post("/api/cultivations", json=body, headers=keyed(owner, key))

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(start, ["one", "two"]))
    assert sorted(result.status_code for result in responses) == [201, 409]
    plan = next(result.json() for result in responses if result.status_code == 201)
    assert len(plan["tasks"]) == len(cultivation.resolve_template("tomato", "Kerala")["tasks"])
    url = f"/api/cultivations/{plan['id']}/events"
    for kind, details in [("stage", {"stage": "flowering"}), ("task", {"task_id": plan["tasks"][0]["task_id"]})]:
        response = client.post(url, headers=keyed(owner, kind),
                               json={"kind": kind, "happened_on": body["start_date"], **details})
        assert response.status_code == 201, response.text
    assert response.json()["stage"] == "flowering"
    assert response.json()["tasks"][0]["completed_on"] == body["start_date"]


def test_migration_keeps_existing_records(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy.db"
    empty_migration = tmp_path / "no_migration.sql"
    empty_migration.write_text("SELECT 1;", encoding="utf-8")
    with monkeypatch.context() as old:
        old.setattr(db_mod, "CULTIVATION_MIGRATION", empty_migration)
        db_mod.initialize_database(db_path)
    with closing(db_mod.connect(db_path)) as db, db:
        db.execute("INSERT INTO farms (farm_id, name) VALUES ('old', 'Old farm')")
        db.execute("INSERT INTO fields(field_id, farm_id, name) VALUES ('old-field', 'old', 'Old field')")
        db.execute("""INSERT INTO decision_types(decision_type, display_name, description, sufficiency_threshold)
                      VALUES ('old-type', 'Old type', 'Pre-migration type', .6)""")
        db.execute("""INSERT INTO erp_profiles(erp_profile_id, decision_type, version, sufficiency_threshold, inclusion_floor)
                      VALUES ('old-erp', 'old-type', 1, .6, .05)""")
        db.execute("""INSERT INTO decisions(decision_id, farm_id, decision_type, erp_profile_id, status, context_json)
                      VALUES ('old-decision', 'old', 'old-type', 'old-erp', 'draft', '{}')""")
    db_mod.initialize_database(db_path)
    db_mod.initialize_database(db_path)
    with closing(db_mod.connect(db_path)) as db:
        assert db.execute("SELECT name FROM fields WHERE field_id = 'old-field'").fetchone()[0] == "Old field"
        assert db.execute("SELECT status FROM decisions WHERE decision_id = 'old-decision'").fetchone()[0] == "draft"
        assert db.execute("SELECT COUNT(*) FROM schema_migrations WHERE version = 3").fetchone()[0] == 1
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_plan_preflight_does_not_consume_rate_limit(client, monkeypatch):
    owner = seed_owner(client, "cors")
    main._rate_buckets.clear()
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MINUTE", 1)
    origin = main.ALLOWED_ORIGINS[0]
    path = "/api/fields/cors/active-cultivation"
    response = client.options(path, headers={
        "Origin": origin, "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
    })
    assert response.status_code == 200
    headers = {**owner, "Origin": origin}
    assert client.get(path, headers=headers).status_code == 200
    limited = client.get(path, headers=headers)
    assert limited.status_code == 429
    assert limited.headers["Access-Control-Allow-Origin"] == origin


def test_failed_task_insert_rolls_back_planting_and_key(client, monkeypatch):
    owner = seed_owner(client, "rollback")
    template = cultivation.resolve_template("tomato", "Kerala")
    assert template and template["tasks"]
    conflicting = {**template, "tasks": [template["tasks"][0], template["tasks"][0]]}
    body = planting("rollback")
    headers = keyed(owner, "retry-after-rollback")
    with monkeypatch.context() as failed:
        failed.setattr(cultivation, "resolve_template", lambda *_: conflicting)
        with pytest.raises(sqlite3.IntegrityError, match="cultivation_tasks"):
            client.post("/api/cultivations", json=body, headers=headers)
    assert client.get("/api/fields/rollback/active-cultivation", headers=owner).json() == {"cultivation": None}
    with closing(db_mod.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM cultivation_tasks").fetchone()[0] == 0
    retried = client.post("/api/cultivations", json=body, headers=headers)
    assert retried.status_code == 201, retried.text
    assert len(retried.json()["tasks"]) == len(template["tasks"])


def test_failed_migration_rolls_back_schema_and_version(tmp_path, monkeypatch):
    db_path = tmp_path / "failed-migration.db"
    original = db_mod.CULTIVATION_MIGRATION.read_text(encoding="utf-8")
    assert original.rstrip().endswith("COMMIT;")
    failing_migration = tmp_path / "migration_with_failure.sql"
    # Fail after the migration version and all three tables have been written.
    failing_migration.write_text(original.replace("COMMIT;", "INSERT INTO nonexistent_table VALUES (1);\nCOMMIT;"),
                                 encoding="utf-8")
    with monkeypatch.context() as failed:
        failed.setattr(db_mod, "CULTIVATION_MIGRATION", failing_migration)
        with pytest.raises(sqlite3.OperationalError, match="nonexistent_table"):
            db_mod.initialize_database(db_path)
    with closing(db_mod.connect(db_path)) as db:
        assert db.execute("SELECT 1 FROM schema_migrations WHERE version = 3").fetchone() is None
        assert db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'cultivation%'").fetchall() == []
    db_mod.initialize_database(db_path)
    with closing(db_mod.connect(db_path)) as db:
        assert db.execute("SELECT COUNT(*) FROM schema_migrations WHERE version = 3").fetchone()[0] == 1
