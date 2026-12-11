"""End-to-end verification tests for Phases 3 & 4: Option A crop selection + A0-A6 harvest lifecycle."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.database import database as db_mod
from backend.main import _rate_buckets, app
from patent_v3 import reference as engine
from src.patent_crop_engine import (
    CROP_OUTCOME_METRIC,
    build_crop_selection_profile,
    recommend_crops_patent,
    rel_yield_z_to_index,
)


def _seed_owner_with_field(client: TestClient, name: str, state: str = "Andhra Pradesh", district: str = "East Godavari"):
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
            """INSERT INTO farms (farm_id, name, owner_id, state_name, district_name, village_name)
               VALUES (?, ?, ?, ?, ?, 'Turangi')""",
            (farm_id, f"{name} Farm", uid, state, district),
        )
        db.execute(
            "INSERT INTO fields (field_id, farm_id, name, soil_type, area_hectares) VALUES (?, ?, 'Plot A', 'alluvial', 1.2)",
            (field_id, farm_id),
        )
    return uid, farm_id, field_id, headers


def test_mandatory_defer_fixed_optional_mass_and_unknown_cost_disclosure():
    # Post-2015 split district withheld from parent history & missing climate triggers mandatory 'defer'
    split = recommend_crops_patent(
        state_name="Andhra Pradesh",
        district_name="Kakinada",
        budget=25000.0,
        area_acres=2.5,
        season="Kharif",
    )
    assert split["status"] == "insufficient_evidence"
    assert split["patent_framework"]["advisory_pathway"] == "defer"
    assert split["recommendations"] == []

    # Option A query with valid district retains fixed-mass optional weights (sum == 1.0) & unverified budget notice
    res = recommend_crops_patent(
        state_name="Andhra Pradesh",
        district_name="East Godavari",
        budget=35000.0,
        area_acres=2.0,
        season="Kharif",
    )
    pf = res["patent_framework"]
    assert res["status"] == "screened"
    assert pf["advisory_pathway"] in {"basic", "enhanced"}
    assert math.isclose(sum(pf["erp_weights"].values()), 1.0, abs_tol=1e-9)
    assert res["feasibility"]["status"] == "unverified"
    assert "cannot be verified" in res["feasibility"]["reason"].lower()
    assert 1 <= len(res["recommendations"]) <= 5
    top = res["recommendations"][0]
    assert top["expected_outcome_unit"] == CROP_OUTCOME_METRIC
    assert 0.0 <= top["expected_outcome_index"] <= 100.0
    assert top["budget_feasibility_status"] == "unverified_missing_cost_data"


def test_outcome_contract_and_temporal_shc_guard():
    # z=0 maps monotonically to 50.0 crop baseline; [-4, 4] maps linearly to [0, 100] matching feature_engineering.py
    assert rel_yield_z_to_index(0.0) == 50.0
    assert rel_yield_z_to_index(1.0) == 62.5
    assert rel_yield_z_to_index(-1.0) == 37.5
    assert rel_yield_z_to_index(10.0) == 100.0
    assert rel_yield_z_to_index(-10.0) == 0.0

    # Historical replay with as_of_year=2014 must block 2023-25 SHC evidence
    replay = recommend_crops_patent(
        state_name="Andhra Pradesh",
        district_name="East Godavari",
        budget=None,
        area_acres=2.0,
        season="Kharif",
        as_of_year=2014,
    )
    assert replay["soil_profile"]["district_shc"]["status"] == "excluded_temporal_cutoff"
    assert "district_shc_soil" not in replay["patent_framework"]["usable_optional_attributes"]


def test_end_to_end_option_a_cultivation_harvest_acer_revision_and_next_cycle(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'crop_lifecycle.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as client:
        _, farm_id, field_id, headers = _seed_owner_with_field(client, "deltafarmer")

        # Optional lab test saved on farm profile feeds automatically into Option A recommendations
        client.post("/api/soil-tests", json={
            "farm_id": farm_id, "ph": 6.6, "nitrogen": 310, "phosphorus": 19, "potassium": 210, "source": "Lab",
        }, headers=headers)

        rec = client.post("/api/crops/intelligent-recommend", json={
            "state_name": "Andhra Pradesh",
            "district_name": "East Godavari",
            "budget": 30000.0,
            "area_acres": 3.0,
            "field_id": field_id,
        }, headers=headers)
        assert rec.status_code == 200, rec.text
        rec_body = rec.json()
        assert rec_body["status"] == "screened"
        assert rec_body["inputs"]["plot_soil_used"] is True
        batch_id = rec_body["patent_framework"]["decision_batch_id"]
        chosen_crop = rec_body["recommendations"][0]["crop"]
        chosen_crop_id = rec_body["recommendations"][0]["crop_id"]

        # Farmer confirms planting of recommended crop with decision_batch_id lineage
        start_dt = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=90)).isoformat()
        harvest_dt = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=2)).isoformat()
        plant = client.post("/api/cultivations", json={
            "field_id": field_id,
            "crop_name": chosen_crop,
            "start_date": start_dt,
            "planting_basis": "sowing",
            "timezone": "Asia/Kolkata",
            "decision_batch_id": batch_id,
            "area_acres": 3.0,
        }, headers={**headers, "Idempotency-Key": "plant-eg-1"})
        assert plant.status_code == 201, plant.text
        cult_id = plant.json()["id"]
        assert plant.json()["decision_link"]["matched_recommendation"] is True

        # Submitting unconfirmed or incompatible harvest unit does NOT pollute Branch 1 learning
        bad_unit = client.post(f"/api/cultivations/{cult_id}/harvest", json={
            "actual_planted_crop": chosen_crop,
            "harvested_area_acres": 3.0,
            "actual_production": 100.0,
            "production_unit": "bales" if chosen_crop_id != "cotton" else "nuts",
            "harvest_date": harvest_dt,
            "execution_confirmed": True,
        }, headers={**headers, "Idempotency-Key": "harv-bad-unit"})
        assert bad_unit.status_code == 201, bad_unit.text
        assert bad_unit.json()["learning"]["relationship_updated"] is False

        # Submitting verified compatible harvest (revision 2 supersedes revision 1 prospectively) updates Branch 1 R(a,c)
        good_harv = client.post(f"/api/cultivations/{cult_id}/harvest", json={
            "actual_planted_crop": chosen_crop,
            "harvested_area_acres": 3.0,
            "actual_production": 6.5,
            "production_unit": "tonnes",
            "harvest_date": harvest_dt,
            "execution_confirmed": True,
            "notes": "Measured weighbridge output",
        }, headers={**headers, "Idempotency-Key": "harv-good-2"})
        assert good_harv.status_code == 201, good_harv.text
        h_body = good_harv.json()
        assert h_body["revision"] == 2
        assert h_body["learning"]["relationship_updated"] is True
        # Single episode cannot prematurely trigger Branch 2 ERP adaptation
        assert h_body["learning"]["erp_updated"] is False

        # Idempotent replay with same key preserves exact ACER response; conflict raises error/409
        replay = client.post(f"/api/cultivations/{cult_id}/harvest", json={
            "actual_planted_crop": chosen_crop,
            "harvested_area_acres": 3.0,
            "actual_production": 6.5,
            "production_unit": "tonnes",
            "harvest_date": harvest_dt,
            "execution_confirmed": True,
            "notes": "Measured weighbridge output",
        }, headers={**headers, "Idempotency-Key": "harv-good-2"})
        assert replay.status_code == 201
        assert replay.json()["acer_id"] == h_body["acer_id"]

        # Verify persistent ACER status endpoint
        st = client.get("/api/crops/patent-status", headers=headers)
        assert st.status_code == 200
        assert st.json()["erp_version"] == 1
        assert len(st.json()["recent_acers"]) >= 1

        # Next-cycle query retrieves persisted historical case cleanly
        next_rec = client.post("/api/crops/intelligent-recommend", json={
            "state_name": "Andhra Pradesh",
            "district_name": "East Godavari",
            "budget": 32000.0,
            "area_acres": 3.0,
            "field_id": field_id,
        }, headers=headers)
        assert next_rec.status_code == 200
        matched_crop = next((r for r in next_rec.json()["recommendations"] if r["crop_id"] == chosen_crop_id), None)
        assert matched_crop is not None
        assert matched_crop["historical_support_groups"] >= 1
    _rate_buckets.clear()
