"""Tests for farmer-friendly Field Advisor workflow and plain-language guarantees."""
from __future__ import annotations

import json
import re
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.database import database as db_mod
from backend.main import _rate_buckets, app

JARGON_PATTERN = re.compile(r"\b(A[0-6]|ERP|ADIE-?1?|ACER|CNDA|B00|B10|B01|B11)\b")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'advisor.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as c:
        yield c
    _rate_buckets.clear()


def _create_farmer_with_field(client: TestClient, name: str) -> tuple[dict[str, str], str]:
    reg = client.post("/api/auth/register", json={
        "email": f"{name}@example.test",
        "username": name,
        "password": "farmer-password-123",
    })
    assert reg.status_code == 201, reg.text
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    field_id = f"field-{name}"
    farm_id = f"farm-{name}"
    with closing(db_mod.connect()) as db, db:
        db.execute(
            """INSERT INTO farms (farm_id, name, owner_id, state_name, district_name, village_name, latitude, longitude)
               VALUES (?, ?, ?, 'Kerala', 'Wayanad', 'Achooranam', 11.60, 76.08)""",
            (farm_id, f"{name} Farm", reg.json()["user_id"]),
        )
        db.execute(
            "INSERT INTO fields (field_id, farm_id, name, soil_type, latitude, longitude) VALUES (?, ?, 'Home Plot', 'loamy', 11.60, 76.08)",
            (field_id, farm_id),
        )
    return headers, field_id


def test_field_advisor_end_to_end_and_jargon_free(client: TestClient, monkeypatch):
    monkeypatch.setattr("backend.services.field_advisor.get_weather", lambda lat, lon: {
        "provider_status": "live",
        "rain_probability": 15.0,
        "humidity": 62.0,
        "temperature": 27.5,
        "observed_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "grid_latitude": lat,
        "grid_longitude": lon,
    })
    monkeypatch.setattr("backend.services.field_advisor.lookup_soil_and_weather_evidence", lambda *a, **kw: {
        "soil_fertility": 0.65,
        "source_level": "village_soil_master_v4",
    })

    owner_headers, field_id = _create_farmer_with_field(client, "ravi")
    other_headers, _ = _create_farmer_with_field(client, "anita")

    # Ownership boundary
    assert client.get(f"/api/field-advisor/overview?field_id={field_id}", headers=other_headers).status_code == 404

    # Start an active cultivation so diary integration is exercised too
    start_date = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=8)).isoformat()
    plant = client.post("/api/cultivations", json={
        "field_id": field_id, "crop_name": "Tomato", "start_date": start_date,
        "planting_basis": "transplanting", "timezone": "Asia/Kolkata",
    }, headers={**owner_headers, "Idempotency-Key": "plant-1"})
    assert plant.status_code == 201, plant.text
    cultivation_id = plant.json()["id"]

    # Missing required details returns plain-language prompt
    incomplete = client.post("/api/field-advisor/advise", json={
        "field_id": field_id, "focus": "crop_protection", "use_weather": True, "use_soil": True,
    }, headers={**owner_headers, "Idempotency-Key": "adv-incomplete"})
    assert incomplete.status_code == 200, incomplete.text
    assert incomplete.json()["status"] == "needs_more_details"
    assert not JARGON_PATTERN.search(json.dumps(incomplete.json()))

    # Full advice request with required stage & condition
    advice_req = {
        "field_id": field_id,
        "focus": "crop_protection",
        "stage": "flowering",
        "condition": "low",
        "use_weather": True,
        "use_soil": True,
        "notes": "Mild spots on lower leaves",
    }
    advice = client.post("/api/field-advisor/advise", json=advice_req,
                         headers={**owner_headers, "Idempotency-Key": "adv-1"})
    assert advice.status_code == 200, advice.text
    body = advice.json()
    assert body["status"] == "ready"
    assert body["recommended_step"]["title"]
    assert not JARGON_PATTERN.search(json.dumps(body))

    # Idempotent replay matches; mismatch conflicts
    assert client.post("/api/field-advisor/advise", json=advice_req,
                       headers={**owner_headers, "Idempotency-Key": "adv-1"}).json() == body
    assert client.post("/api/field-advisor/advise", json={**advice_req, "condition": "high"},
                       headers={**owner_headers, "Idempotency-Key": "adv-1"}).status_code == 409

    # Feedback before work is rejected
    assert client.post(f"/api/field-advisor/advice/{body['id']}/feedback", json={
        "helpfulness": "helped", "note": "Good",
    }, headers={**owner_headers, "Idempotency-Key": "fb-early"}).status_code == 409

    # Record work -> writes intervention to cultivation diary
    work = client.post(f"/api/field-advisor/advice/{body['id']}/work", json={"status": "performed"},
                       headers=owner_headers)
    assert work.status_code == 200, work.text
    assert work.json()["diary_event_id"]

    # Record feedback -> writes outcome to cultivation diary & updates learning
    fb = client.post(f"/api/field-advisor/advice/{body['id']}/feedback", json={
        "helpfulness": "helped", "note": "Leaves cleared up",
    }, headers={**owner_headers, "Idempotency-Key": "fb-1"})
    assert fb.status_code == 200, fb.text
    fb_body = fb.json()
    assert fb_body["learning"]["saved_to_history"] is True
    assert not JARGON_PATTERN.search(json.dumps(fb_body))

    # Cultivation diary links intervention and outcome
    diary = client.get(f"/api/cultivations/{cultivation_id}/plan", headers=owner_headers).json()["events"]
    assert [e["kind"] for e in diary] == ["outcome", "intervention"]
    assert diary[0]["related_event_id"] == diary[1]["event_id"]

    # Overview also contains zero jargon
    ov = client.get(f"/api/field-advisor/overview?field_id={field_id}", headers=owner_headers).json()
    assert ov["priority_version"] >= 1
    assert not JARGON_PATTERN.search(json.dumps(ov))

    # Activity summary reflects the completed workflow without jargon
    act = client.get("/api/field-advisor/activity", headers=owner_headers).json()
    assert act["advisories_given"] == 2
    assert act["needs_more_details"] == 1
    assert act["steps_recorded"] == 1
    assert act["followups_completed"] == 1
    assert not JARGON_PATTERN.search(json.dumps(act))

    # Neighboring farmer in the same district pools anonymized outcomes when opted in,
    # and isolates strictly to own records when opted out.
    neighbor_headers, neighbor_field = _create_farmer_with_field(client, "meera")
    shared_adv = client.post("/api/field-advisor/advise", json={
        **advice_req, "field_id": neighbor_field, "share_district_learning": True,
    }, headers={**neighbor_headers, "Idempotency-Key": "meera-shared"})
    assert shared_adv.status_code == 200
    assert not JARGON_PATTERN.search(json.dumps(shared_adv.json()))

    private_adv = client.post("/api/field-advisor/advise", json={
        **advice_req, "field_id": neighbor_field, "share_district_learning": False,
    }, headers={**neighbor_headers, "Idempotency-Key": "meera-private"})
    assert private_adv.status_code == 200
    # Meera's private check has zero personal history yet, whereas Ravi's history is invisible to her private overview
    meera_ov = client.get(f"/api/field-advisor/overview?field_id={neighbor_field}", headers=neighbor_headers).json()
    assert all(a["id"] != body["id"] for a in meera_ov["advisories"])


def test_soil_test_crud_and_real_score_in_field_advisor(client: TestClient, monkeypatch):
    monkeypatch.setattr("backend.services.field_advisor.get_weather", lambda lat, lon: {
        "provider_status": "live",
        "rain_probability": 10.0,
        "humidity": 65.0,
        "observed_at": datetime.now(ZoneInfo("UTC")).isoformat(),
        "grid_latitude": lat,
        "grid_longitude": lon,
    })
    headers, field_id = _create_farmer_with_field(client, "anita")
    farm_id = "farm-anita"

    empty = client.get(f"/api/soil-tests?farm_id={farm_id}", headers=headers)
    assert empty.status_code == 200
    assert empty.json() == []

    saved = client.post("/api/soil-tests", json={
        "farm_id": farm_id,
        "ph": 6.8,
        "nitrogen": 420,
        "phosphorus": 26,
        "potassium": 260,
        "source": "Soil Health Card",
    }, headers=headers)
    assert saved.status_code == 201, saved.text

    listed = client.get(f"/api/soil-tests?farm_id={farm_id}", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["ph"] == 6.8

    ov = client.get(f"/api/field-advisor/overview?field_id={field_id}", headers=headers)
    assert ov.status_code == 200
    assert ov.json()["latest_soil_test"]["nitrogen"] == 420

    adv = client.post("/api/field-advisor/advise", json={
        "field_id": field_id,
        "focus": "crop_protection",
        "crop": "Tomato",
        "stage": "flowering",
        "condition": "moderate",
        "use_weather": True,
        "use_soil": True,
    }, headers={**headers, "Idempotency-Key": "anita-soil-1"})
    assert adv.status_code == 200, adv.text
    adv_body = adv.json()
    assert not JARGON_PATTERN.search(json.dumps(adv_body))
    soil_checks = [c for c in adv_body["checks_used"] if "Soil" in c["name"]]
    assert soil_checks
    assert "pH 6.8" in soil_checks[0]["detail"]
    assert "88%" in soil_checks[0]["detail"]

    low_soil = client.post("/api/soil-tests", json={
        "farm_id": farm_id,
        "ph": 5.0,
        "nitrogen": 120,
        "phosphorus": 6,
        "potassium": 80,
        "source": "Lab check",
    }, headers=headers)
    assert low_soil.status_code == 201
    low_adv = client.post("/api/field-advisor/advise", json={
        "field_id": field_id,
        "focus": "crop_protection",
        "crop": "Tomato",
        "stage": "flowering",
        "condition": "moderate",
        "use_weather": True,
        "use_soil": True,
    }, headers={**headers, "Idempotency-Key": "anita-soil-2"})
    assert low_adv.status_code == 200
    low_checks = [c for c in low_adv.json()["checks_used"] if "Soil" in c["name"]]
    assert low_checks
    assert "pH 5.0" in low_checks[0]["detail"]
    assert "44%" in low_checks[0]["detail"]


def test_weather_field_work_window_classifications():
    from backend.services import weather as weather_svc

    now = datetime(2026, 5, 10, 8, 15, tzinfo=datetime.now().astimezone().tzinfo).astimezone(ZoneInfo("UTC"))
    observed = now.replace(minute=0, second=0, microsecond=0)
    first_hour = observed + timedelta(hours=1)
    hours = [(first_hour + timedelta(hours=offset)).replace(tzinfo=None).isoformat() for offset in range(12)]
    base_payload = {
        "latitude": 11.6,
        "longitude": 76.08,
        "utc_offset_seconds": 0,
        "current": {
            "time": observed.replace(tzinfo=None).isoformat(),
            "interval": 900,
            "temperature_2m": 28.0,
            "relative_humidity_2m": 65.0,
            "precipitation": 0.0,
            "rain": 0.0,
            "wind_speed_10m": 8.0,
        },
        "current_units": {
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "precipitation": "mm",
            "rain": "mm",
            "wind_speed_10m": "km/h",
        },
        "hourly_units": {
            "precipitation_probability": "%",
            "wind_speed_10m": "km/h",
            "temperature_2m": "°C",
        },
        "hourly": {
            "time": hours,
            "precipitation_probability": [10] * 12,
            "wind_speed_10m": [8.0] * 12,
            "temperature_2m": [28.0] * 12,
        },
    }
    good = weather_svc.validate_weather(base_payload, 11.6, 76.08, now)
    assert good["field_work_window"]["status"] == "good"
    assert good["field_work_window"]["suitable_hours"] == 6

    wet_payload = json.loads(json.dumps(base_payload))
    wet_payload["hourly"]["precipitation_probability"] = [80] * 12
    wet_payload["hourly"]["wind_speed_10m"] = [22.0] * 12
    caution = weather_svc.validate_weather(wet_payload, 11.6, 76.08, now)
    assert caution["field_work_window"]["status"] == "caution"
    assert caution["field_work_window"]["suitable_hours"] == 0
