"""Automated tests for India-wide ML/Hybrid crop recommendation engine and API."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.database import database as db_mod
from backend.main import _rate_buckets, app
from src.hybrid_ranking import get_recommender
from src.preprocessing import resolve_district_scope
from src.soil_analysis import analyze_district_shc, analyze_farmer_soil_test


def test_soil_shc_provenance_and_leakage_gate():
    farmer = analyze_farmer_soil_test(ph=6.7, nitrogen=320, phosphorus=18, potassium=210)
    assert farmer["status"] == "available"
    assert farmer["is_farmer_measurement"] is True
    assert farmer["ph_category"] == "Neutral"

    shc = analyze_district_shc("Andhra Pradesh", "East Godavari")
    assert shc["status"] == "available"
    assert shc["value_is_concentration"] is False
    assert shc["nutrient_count"] >= 4

    # 2023-25 SHC must be blocked in historical <=2022 backtests
    gated = analyze_district_shc("Andhra Pradesh", "East Godavari", as_of_year=2015)
    assert gated["status"] == "excluded_temporal_cutoff"


def test_boundary_split_not_silently_borrowed():
    split = resolve_district_scope("Andhra Pradesh", "Kakinada")
    assert split["match_status"] == "boundary_review"
    assert split["district_candidates"] == ("kakinada",)

    renamed = resolve_district_scope("Uttar Pradesh", "Allahabad")
    assert renamed["match_status"] == "alias_matched"
    assert "prayagraj" in renamed["district_candidates"]


@pytest.mark.parametrize(
    ("state", "district", "season"),
    [
        ("Andhra Pradesh", "East Godavari", "Kharif"),
        ("Andhra Pradesh", "Krishna", "Rabi"),
        ("Telangana", "Karimnagar", "Kharif"),
        ("Tamil Nadu", "Thanjavur", "Kharif"),
        ("Karnataka", "Belagavi", "Kharif"),
        ("Maharashtra", "Pune", "Rabi"),
        ("Punjab", "Ludhiana", "Rabi"),
        ("Uttar Pradesh", "Prayagraj", "Zaid"),
    ],
)
def test_representative_indian_districts_seasons_and_explanations(state, district, season):
    rec = get_recommender()
    res = rec.recommend(
        state_name=state,
        district_name=district,
        season=season,
        irrigation_method="Canal",
        water_availability="Moderate",
        top_k=5,
    )
    assert res["status"] == "screened"
    assert res["model_info"]["score_is_probability"] is False
    assert 1 <= len(res["recommendations"]) <= 5
    top = res["recommendations"][0]
    assert top["rank"] == 1
    assert top["confidence"] in {"High", "Moderate", "Limited"}
    assert "soil" in top["explanation"]
    assert "climate" in top["explanation"]
    assert "historical_performance" in top["explanation"]
    assert "water_irrigation" in top["explanation"]
    assert "duration" in top["explanation"]


def test_missing_location_missing_soil_alias_and_extreme_climate():
    rec = get_recommender()

    # Unknown district returns insufficient evidence instead of borrowing another district
    missing = rec.recommend(state_name="Unknown State", district_name="Unknown District", season="Kharif")
    assert missing["status"] == "insufficient_evidence"
    assert missing["recommendations"] == []

    # Confidence drops cleanly when farmer soil test is absent compared to complete inputs
    full = rec.recommend(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif",
        soil_ph=6.7, nitrogen=320, phosphorus=18, potassium=210,
        irrigation_method="Canal", water_availability="High",
    )
    no_soil = rec.recommend(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif",
        irrigation_method="Canal", water_availability="High",
    )
    assert full["recommendations"][0]["confidence_score"] > no_soil["recommendations"][0]["confidence_score"]
    assert full["recommendations"][0]["soil_provenance"] == "farmer_soil_test"
    assert no_soil["recommendations"][0]["soil_provenance"] == "district_shc_context"

    # Extreme soil pH flags ineligibility and suppresses scores across crops
    extreme = rec.recommend(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif",
        soil_ph=2.5, irrigation_method="Rainfed", water_availability="Low",
    )
    assert all(item["final_score"] < 40.0 for item in extreme["recommendations"])
    assert any(item["eligible"] is False for item in extreme["recommendations"])
    assert any("acidic" in item["explanation"]["soil"] for item in extreme["recommendations"])


def test_api_intelligent_recommend_uses_saved_farm_soil_test(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'intel.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as client:
        reg = client.post("/api/auth/register", json={
            "email": "godavari@example.test",
            "username": "godavari",
            "password": "farmer-password-123",
        })
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        with closing(db_mod.connect()) as db, db:
            db.execute(
                "INSERT INTO farms (farm_id, name, owner_id, state_name, district_name) VALUES ('farm-eg', 'Delta Farm', ?, 'Andhra Pradesh', 'East Godavari')",
                (reg.json()["user_id"],),
            )
            db.execute(
                "INSERT INTO fields (field_id, farm_id, name, soil_type) VALUES ('field-eg', 'farm-eg', 'River Plot', 'alluvial')",
            )

        st = client.post("/api/soil-tests", json={
            "farm_id": "farm-eg", "ph": 6.8, "nitrogen": 310, "phosphorus": 19, "potassium": 205, "source": "Lab Report",
        }, headers=headers)
        assert st.status_code == 201

        res = client.post("/api/crops/intelligent-recommend", json={
            "state_name": "Andhra Pradesh",
            "district_name": "East Godavari",
            "field_id": "field-eg",
            "season": "Kharif",
            "irrigation_method": "Canal",
            "water_availability": "High",
        }, headers=headers)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["status"] == "screened"
        assert body["soil_profile"]["farmer_soil"]["ph"] == 6.8
        assert body["recommendations"][0]["soil_provenance"] == "farmer_soil_test"

        # Invalid soil pH returns 422
        bad = client.post("/api/crops/intelligent-recommend", json={
            "state_name": "Andhra Pradesh",
            "district_name": "East Godavari",
            "soil_ph": 16.0,
        }, headers=headers)
        assert bad.status_code == 422
    _rate_buckets.clear()
