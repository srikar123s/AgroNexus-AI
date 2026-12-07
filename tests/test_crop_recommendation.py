"""Regression checks for the recommendation evidence boundaries."""

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json

import pytest
from fastapi.testclient import TestClient

from backend.crop_recommendation.catalog import alias_index, catalog, catalog_summary
from backend.crop_recommendation.dataset_setup import missing_crop_datasets
from backend.crop_recommendation.india_recommender import nutrient_compatibility, recommend_crops
from backend.crop_recommendation.local_evidence import district_identity, historical_context, locations, soil_categories
from backend.database.database import connect, initialize_database
from backend.main import _india_season, app
from backend.services import weather
from scripts.evaluate_crop_history import _train, district_fold
from scripts.summarize_crop_audits import summarize


requires_local_data = pytest.mark.skipif(
    bool(missing_crop_datasets()), reason="Authorized local crop datasets are required"
)


@requires_local_data
def test_catalog_keeps_source_entries_and_collapses_reviewed_aliases():
    assert len(catalog()) == len({crop["catalog_entry_id"] for crop in catalog()}) == 79
    assert alias_index()["ricepaddy"] == alias_index()["rice"] == alias_index()["paddy"]
    rankable = [crop["crop_id"] for crop in catalog() if crop["rankable"]]
    assert len(set(rankable)) == len(rankable)
    assert catalog_summary()["checks"]["verified_npk_requirements"] == 0
    assert all(crop["nutrient_reference"]["unit"] is None for crop in catalog())


def test_npk_requires_matching_units_method_and_basis():
    measurement = {"value": 15, "unit": "mg/kg", "basis": "available_soil_nutrient", "method": "Olsen", "source": "test lab"}
    range_ = {**measurement, "min": 20, "optimal": 30, "max": 40, "status": "verified"}
    match = nutrient_compatibility({"P": measurement}, {"P": range_}, {})["P"]
    assert (match["status"], match["gap_to_min"], match["score"]) == ("below_range", 5, 75)
    for expectation in ({"unit": "kg/ha"}, {"method": "Bray"}, {"basis": "application_rate"}, {"source": ""}):
        skipped = nutrient_compatibility({"P": {**measurement, **expectation}}, {"P": range_}, {})["P"]
        assert skipped["score"] is None
    ordinal = nutrient_compatibility({}, {}, {"P": {"status": "Low"}})["P"]
    assert ordinal["score"] is None and ordinal["soil_health_card_category"] == "Low"


@requires_local_data
def test_documented_rename_and_boundary_changes_keep_separate_archive_coverage():
    renamed = district_identity("Uttar Pradesh", "Prayagraj", date(2025, 1, 1))
    assert renamed["district_names"] == ["Prayagraj", "Allahabad"]
    assert historical_context("Uttar Pradesh", renamed, "Rabi", 2013)["latest_year"] < 2013
    split = district_identity("Andhra Pradesh", "Kakinada", date(2025, 1, 1))
    assert split["archive_mapping_confidence"] == "ambiguous"
    assert split["district_names"] == ["Kakinada"]
    assert historical_context("Andhra Pradesh", split, "Kharif", 2025)["rows"] == 0
    assert district_identity("Uttar Pradesh", "Prayagraj", date(2015, 1, 1))["match_type"] == "name"


def test_village_hierarchy_cannot_escape_state_district_or_block():
    assert "Kalpetta" in locations("Kerala", "Wayanad")["blocks"]
    assert "Achooranam" in locations("Kerala", "Wayanad", "Kalpetta")["villages"]
    assert soil_categories("Kerala", "Wayanad", "Achooranam", "Kalpetta")["village_match"] == "exact"
    assert soil_categories("Kerala", "Wayanad", "Achooranam", "Unknown Block")["village_match"] == "unavailable"
    assert soil_categories("Andhra Pradesh", "East Godavari", "Turangi")["village_match"] == "unavailable"
    assert soil_categories("Andhra Pradesh", "Kakinada", "Turangi")["village_match"] == "exact"
    assert soil_categories("Unknown State", "Wayanad", "Achooranam")["status"] == "unavailable"


@requires_local_data
def test_rank_discloses_missing_signals_and_budget_has_separate_effect():
    options = {"state_name": "Kerala", "district_name": "Wayanad", "season": "Kharif"}
    first = recommend_crops(**options, budget=1000, area_hectares=1)
    second = recommend_crops(**options, budget=10000, area_hectares=40)
    assert first["recommendations"] == second["recommendations"]
    assert first["recommendations"][0]["historical_years"]
    assert first["evidence"]["climate"]["seasonal_temperature_years"] >= 5
    assert first["evidence"]["future_climate"]["status"] == "unavailable"
    assert not first["evidence"]["model"]["deployed"]
    assert all(row["base_npk_kg_ha"] is None and row["historical_median_yield_t_ha"] is None for row in first["recommendations"])
    missing = recommend_crops(state_name="Other", district_name="Other", season="Rabi", objective="profit")
    assert missing["status"] == "insufficient_evidence" and not missing["location"]["exact_match"]
    assert missing["objective"]["status"] == "fallback"
    assert all(row["suitability_score"] is None and "rank" not in row for row in missing["recommendations"])


def test_grouped_historical_benchmark_excludes_target_year_and_district():
    records = [
        ("state", "retained", "kharif", 2010, {"rice"}),
        ("state", "retained", "kharif", 2012, {"newcrop"}),
        ("state", "withheld", "kharif", 2010, {"cotton"}),
    ]
    fold = district_fold("state", "withheld")
    assert district_fold("state", "retained") != fold
    national, _, local = _train(records, 2012, fold, 5)
    assert national["kharif"] == ["rice"]
    assert ("state", "withheld", "kharif") not in local


def _weather_payload(now):
    first_hour = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return {
        "latitude": 11.5, "longitude": 76, "utc_offset_seconds": 0,
        "current": {"time": now.isoformat(), "interval": 900,
                    "temperature_2m": 25, "relative_humidity_2m": 80, "precipitation": 0, "rain": 0, "wind_speed_10m": 9},
        "current_units": {name: details[1] for name, details in weather.UNIT_MAP.items()},
        "hourly_units": {"precipitation_probability": "%"},
        "hourly": {"time": [(first_hour + timedelta(hours=offset)).isoformat() for offset in range(48)],
                   "precipitation_probability": [100] * 6 + [offset % 100 for offset in range(6, 48)]},
    }


def test_weather_uses_future_utc_hours_and_validates_grid_time_and_units():
    now = datetime(2025, 1, 5, 23, 15, tzinfo=timezone.utc)
    payload = _weather_payload(now)
    valid = weather.validate_weather(payload, 11.6, 76.08, now)
    assert valid["rain_probability"] == 30
    assert valid["rain_probability_window"]["start"].startswith("2025-01-06T00:")
    assert valid["provider_coordinates"] == {"latitude": 11.5, "longitude": 76}
    with pytest.raises(ValueError):
        weather.validate_weather(payload, 10, 73, now)
    with pytest.raises(ValueError):
        weather.validate_weather(payload, 11.6, 76.08, now + timedelta(hours=3))
    payload["current_units"]["temperature_2m"] = "°F"
    with pytest.raises(ValueError):
        weather.validate_weather(payload, 11.6, 76.08, now)


@requires_local_data
def test_api_audit_and_offline_weather_states(tmp_path, monkeypatch):
    db_path = tmp_path / "crop.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    initialize_database(db_path)

    def offline(*args, **kwargs):
        raise OSError("Offline fixture")

    monkeypatch.setattr(weather.urllib.request, "urlopen", offline)
    with TestClient(app) as client:
        assert client.get("/api/crops/catalog").json()["records"] == 79
        response = client.post("/api/evidence/recommend-crops", json={"objective": "short_duration", "soil_ph": 6})
        assert response.status_code == 200, response.text
        assert client.post("/api/evidence/recommend-crops", json={"objective": "unknown"}).status_code == 422
        assert client.post("/api/evidence/recommend-crops", json={"soil_ph": 15}).status_code == 422
        assert "Kalpetta" in client.get("/api/locations?state_name=Kerala&district_name=Wayanad").json()["blocks"]
        unavailable = client.get("/api/weather?latitude=11.6&longitude=76.08").json()
        assert unavailable["provider_status"] == "unavailable" and unavailable["temperature"] is None
    with closing(connect(db_path)) as db:
        audit = db.execute("SELECT payload FROM crop_recommendation_audits WHERE audit_id=?",
                           (response.json()["audit_id"],)).fetchone()
    snapshot = json.loads(audit["payload"])
    assert snapshot["inputs"]["soil"]["pH"] == 6
    assert snapshot["objective"]["applied"] == "short_duration"
    assert snapshot["recommendations"] == response.json()["recommendations"]
    summary = summarize([audit])
    assert summary["requests"] == 1
    assert summary["missing_signal_fraction"]["validated_model"] == 1


@requires_local_data
def test_farmer_crop_endpoint_requires_four_inputs_and_converts_acres(tmp_path, monkeypatch):
    db_path = tmp_path / "farmer.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    values = {"state_name": "Kerala", "district_name": "Wayanad", "budget": 0, "area_acres": 2}
    with TestClient(app) as client:
        response = client.post("/api/crops/recommendations", json=values)
        assert response.status_code == 200, response.text
        crop = response.json()
        assert crop["inputs"]["farmer_request"] == values
        assert crop["inputs"]["season_source"] == "agronexus_india_calendar_proxy"
        assert crop["location"]["village"] is None
        assert crop["feasibility"]["area_hectares"] == pytest.approx(0.80937128448)
        assert crop["feasibility"]["budget_inr"] == 0
        unknown_budget = client.post("/api/crops/recommendations", json={**values, "budget": None})
        assert unknown_budget.status_code == 200, unknown_budget.text
        assert unknown_budget.json()["recommendations"] == crop["recommendations"]
        assert unknown_budget.json()["feasibility"]["budget_inr"] is None
        for invalid in ({"area_acres": 0}, {"budget": -1}, {"soil_ph": 6.5}, {"district_name": "  "}):
            assert client.post("/api/crops/recommendations", json={**values, **invalid}).status_code == 422
        assert client.post("/api/crops/recommendations", json={k: v for k, v in values.items() if k != "budget"}).status_code == 422


def test_clean_checkout_reports_setup_error_without_invoking_ranker(tmp_path, monkeypatch):
    from crop_recommendation import dataset_setup

    monkeypatch.setattr(dataset_setup, "ROOT", tmp_path)
    for name in ("CATALOG_PATH", "CLIMATE_PATH", "HISTORY_PATH", "RAW_HISTORY_PATH"):
        path = getattr(dataset_setup, name)
        monkeypatch.setattr(dataset_setup, name, tmp_path / "data" / path.name)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'clean.db').as_posix()}")

    def fail_if_called(**_options):
        pytest.fail("Recommendations must not run when required files are missing")

    monkeypatch.setattr("backend.main.recommend_crops", fail_if_called)
    values = {"state_name": "Test State", "district_name": "Test District", "budget": 0, "area_acres": 2}
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()["components"]["schemas"]["FarmerCropRequest"]
        assert set(schema["required"]) == set(schema["properties"]) == set(values)
        assert schema["additionalProperties"] is False
        assert client.post("/api/crops/recommendations", json={**values, "soil_ph": 6}).status_code == 422
        for response in (
            client.post("/api/crops/recommendations", json=values),
            client.post("/api/evidence/recommend-crops", json={}),
            client.get("/api/crop-intelligence"),
        ):
            assert response.status_code == 503
            message = response.json()["detail"]
            assert "docs/DATASET_REGISTRY.md" in message
            assert all(getattr(dataset_setup, name).name in message for name in (
                "CATALOG_PATH", "CLIMATE_PATH", "HISTORY_PATH", "RAW_HISTORY_PATH",
            ))
        catalog_response = client.get("/api/crops/catalog")
        assert catalog_response.status_code == 503
        assert dataset_setup.CATALOG_PATH.name in catalog_response.json()["detail"]
        assert dataset_setup.CLIMATE_PATH.name not in catalog_response.json()["detail"]

    # Empty placeholders exercise path availability only.
    dataset_setup.CATALOG_PATH.parent.mkdir()
    for path in (dataset_setup.CATALOG_PATH, dataset_setup.CLIMATE_PATH, dataset_setup.RAW_HISTORY_PATH):
        path.touch()
    assert dataset_setup.missing_crop_datasets() == []


@pytest.mark.parametrize(("month", "season"), [(1, "Rabi"), (2, "Zaid"), (5, "Zaid"), (6, "Kharif"),
                                                (9, "Kharif"), (10, "Rabi")])
def test_india_season_uses_existing_agronexus_windows(month, season):
    assert _india_season(date(2026, month, 1)) == season


def test_stale_weather_cannot_reuse_rain_probability(tmp_path, monkeypatch):
    from io import BytesIO

    db_path = tmp_path / "weather.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setattr(weather, "WEATHER_PROVIDER_URL", "")
    initialize_database(db_path)
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(weather.urllib.request, "urlopen",
                        lambda *args, **kwargs: BytesIO(json.dumps(_weather_payload(now)).encode()))
    assert weather.get_weather(11.6, 76.08)["provider_status"] == "live"
    cached = weather.get_weather(11.6, 76.08)
    assert cached["provider_status"] in {"live", "cached"}
    with closing(connect(db_path)) as db, db:
        db.execute("UPDATE weather_cache SET fetched_at = fetched_at - 7200")

    def offline(*args, **kwargs):
        raise OSError("Offline fixture")

    monkeypatch.setattr(weather.urllib.request, "urlopen", offline)
    stale = weather.get_weather(11.6, 76.08)
    assert stale["provider_status"] == "stale"
    assert stale["rain_probability"] is None
    assert stale["observed_at"] is not None
