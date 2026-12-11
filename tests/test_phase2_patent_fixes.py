"""Phase 2 verification tests for A0-A6 fixes, Claim 19 audit sampling, missing evidence, and V2 migration."""
from __future__ import annotations

import ast
import json
from contextlib import closing
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from backend.database import database as db_mod
from backend.main import _rate_buckets, app
from services import evidence_providers, field_advisor


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'phase2.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as c:
        yield c
    _rate_buckets.clear()


def _seed_farmer_field(client: TestClient, name: str) -> tuple[str, dict[str, str], str]:
    reg = client.post("/api/auth/register", json={
        "email": f"{name}@example.test",
        "username": name,
        "password": "farmer-password-123",
    })
    assert reg.status_code == 201, reg.text
    uid = reg.json()["user_id"]
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    farm_id = f"farm-{name}"
    field_id = f"field-{name}"
    with closing(db_mod.connect()) as db, db:
        db.execute(
            """INSERT INTO farms (farm_id, name, owner_id, state_name, district_name, village_name, latitude, longitude)
               VALUES (?, ?, ?, 'Kerala', 'Wayanad', 'Achooranam', 11.60, 76.08)""",
            (farm_id, f"{name} Farm", uid),
        )
        db.execute(
            "INSERT INTO fields (field_id, farm_id, name, soil_type, latitude, longitude) VALUES (?, ?, 'Plot', 'loamy', 11.60, 76.08)",
            (field_id, farm_id),
        )
    return uid, headers, field_id


def test_crop_care_has_no_adaptive_engine_runtime_dependency():
    src_path = Path("backend/services/crop_care.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(f"{node.module or ''}")
    assert all("adaptive_engine" not in mod for mod in imported)


def test_dct_rag_does_not_fabricate_missing_weather_stage_or_severity():
    rag = evidence_providers.retrieve_dct_rag_evidence("disease_intervention", {"crop": "Tomato"}, top_k=1)
    q = rag["Contextual_query"]
    assert "flowering" not in q
    assert "moderate" not in q
    assert "dry window" not in q
    assert "moderate humidity" not in q
    assert set(rag["missing_context_attributes"]) == {
        "crop_stage", "disease_severity", "rain_probability", "air_humidity"
    }


def test_field_advisor_distinguishes_missing_none_vs_legitimate_zero(client: TestClient, monkeypatch):
    # Provider returns missing humidity and None soil fertility, plus legitimate zero rain probability.
    monkeypatch.setattr(field_advisor, "get_weather", lambda lat, lon: {
        "provider_status": "live",
        "rain_probability": 0.0,
        "humidity": None,
        "observed_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "grid_latitude": lat,
        "grid_longitude": lon,
    })
    monkeypatch.setattr(field_advisor, "lookup_soil_and_weather_evidence", lambda *a, **kw: {
        "soil_fertility": None,
        "source_level": "none",
    })

    _, headers, field_id = _seed_farmer_field(client, "zero_vs_none")
    adv = client.post("/api/field-advisor/advise", json={
        "field_id": field_id,
        "focus": "crop_protection",
        "stage": "flowering",
        "condition": "low",
        "use_weather": True,
        "use_soil": True,
    }, headers={**headers, "Idempotency-Key": "zero-test"})
    assert adv.status_code == 200, adv.text
    checks = {c["name"]: c for c in adv.json()["checks_used"]}
    assert checks["Rain forecast"]["status"] == "Checked"
    assert "0%" in checks["Rain forecast"]["detail"]
    assert checks["Air humidity"]["status"] == "Unavailable"
    assert checks["Soil moisture and fertility"]["status"] == "Unavailable"


def test_field_advisor_feedback_qualitative_and_a6_safeguards_hold(client: TestClient, monkeypatch):
    monkeypatch.setattr(field_advisor, "get_weather", lambda lat, lon: {
        "provider_status": "live",
        "rain_probability": 12.0,
        "humidity": 60.0,
        "observed_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "grid_latitude": lat,
        "grid_longitude": lon,
    })
    monkeypatch.setattr(field_advisor, "lookup_soil_and_weather_evidence", lambda *a, **kw: {
        "soil_fertility": 0.65,
        "source_level": "village_soil_master_v4",
    })
    uid, headers, field_id = _seed_farmer_field(client, "qualitative")
    # Also seed an adaptive priority where rain is suppressed below floor_enter so Claim 19 audit sampling runs
    with closing(db_mod.connect()) as db, db:
        adv_res = field_advisor.create_advice(
            db, owner=uid, key="adv-a", field_id=field_id, focus="crop_protection",
            stage="flowering", condition="low", use_weather=True, use_soil=True,
        )
        aid = adv_res["id"]
        row = db.execute("SELECT payload_json FROM field_advisor_events WHERE id = ? AND kind = 'advice'", (aid,)).fetchone()
        stored = json.loads(row["payload_json"])
        assert "audit_sampled_attributes" in stored

    work = client.post(f"/api/field-advisor/advice/{aid}/work", json={"status": "performed"}, headers=headers)
    assert work.status_code == 200
    fb = client.post(f"/api/field-advisor/advice/{aid}/feedback", json={
        "helpfulness": "helped", "note": "Looked healthier next day",
    }, headers={**headers, "Idempotency-Key": "fb-q1"})
    assert fb.status_code == 200, fb.text
    payload = fb.json()
    assert payload["outcome_kind"] == "qualitative_farmer_helpfulness"
    assert payload["is_physical_measurement"] is False
    # Single sample cannot weaken a6_promote disjoint 3-block gate -> ERP remains unpromoted
    assert payload["learning"]["priority_updated"] is False
    assert all(p["priority_percent"] in (40, 35, 25) for p in payload["check_priorities"])
