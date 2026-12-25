"""AgroNexus AI FastAPI Backend — Complete V2 Frozen Adaptive Decision API."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
import hashlib
import secrets
import time
from contextlib import asynccontextmanager, closing
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (BACKEND_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.hybrid_ranking import get_recommender
from src.patent_crop_engine import (
    get_crop_patent_status,
    record_cultivation_link,
    record_harvest_outcome,
    recommend_crops_patent,
    restore_crop_erp_version,
)
from src.v3_adie_adapter import enrich_patent_recommendations_v3

from database.database import connect, initialize_database
from patent_v3.api import app as patent_workflow
from crop_recommendation.catalog import catalog, catalog_summary
from crop_recommendation.dataset_setup import dataset_setup_message, missing_crop_datasets
from crop_recommendation.india_recommender import OBJECTIVES, recommend_crops
from crop_recommendation.local_evidence import locations, soil_categories
from services.seed import seed_database
from services import crop_care, cultivation, field_advisor
from ml import plant_health
from auth import current_user, create_token, hash_password, verify_password
from google_auth import GOOGLE_ONLY_PASSWORD, router as google_auth_router
from config import (
    ALLOWED_ORIGINS, AUTH_MODE, JWT_TTL_MINUTES, RATE_LIMIT_PER_MINUTE,
    RESET_TOKEN_TTL_MINUTES, sqlite_path,
)
from services.weather import get_weather

_rate_buckets: dict[str, list[float]] = {}


def rate_limit(request: Request):
    now = time.time()
    key = request.client.host if request.client else "unknown"
    calls = [stamp for stamp in _rate_buckets.get(key, []) if now - stamp < 60]
    if len(calls) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Too many requests; try again shortly")
    calls.append(now)
    _rate_buckets[key] = calls


class AuthRequest(BaseModel):
    email: str | None = Field(default=None, min_length=3, max_length=254)
    username: str | None = Field(default=None, min_length=3, max_length=40)
    phone: str | None = Field(default=None, min_length=7, max_length=20)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email", "username", "phone", mode="before")
    @classmethod
    def empty_optional_values_to_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value


class ResetRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class ResetConfirmRequest(BaseModel):
    token: str
    password: str = Field(min_length=8, max_length=128)


class SoilTestRequest(BaseModel):
    farm_id: str
    ph: float | None = Field(default=None, ge=0, le=14)
    nitrogen: float | None = Field(default=None, ge=0)
    phosphorus: float | None = Field(default=None, ge=0)
    potassium: float | None = Field(default=None, ge=0)
    source: str = Field(default="farmer_input", max_length=100)


class CultivationRequest(BaseModel):
    field_id: str = Field(min_length=1, max_length=100)
    crop_name: str = Field(min_length=1, max_length=100)
    start_date: date
    planting_basis: Literal["sowing", "transplanting"]
    timezone: str = Field(min_length=1, max_length=64)
    decision_batch_id: str | None = Field(default=None, max_length=100)
    area_acres: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class HarvestOutcomeRequest(BaseModel):
    actual_planted_crop: str = Field(min_length=1, max_length=100)
    harvested_area_acres: float = Field(gt=0, allow_inf_nan=False)
    actual_production: float = Field(ge=0, allow_inf_nan=False)
    production_unit: Literal["tonnes", "quintals", "kg", "nuts", "bales"] = "tonnes"
    harvest_date: date
    execution_confirmed: bool = True
    outcome_measure_quality: float = Field(default=0.90, gt=0, le=1, allow_inf_nan=False)
    notes: str = Field(default="", max_length=1500)


class CropRestoreRequest(BaseModel):
    target_version: int = Field(ge=1)
    reason: str = Field(default="Restored earlier check priorities", max_length=400)


class CultivationEventRequest(BaseModel):
    kind: Literal["stage", "task", "observation", "intervention", "outcome", "harvest", "finish"]
    happened_on: date
    memo: str = Field(default="", max_length=2000)
    stage: str | None = Field(default=None, max_length=80)
    task_id: str | None = Field(default=None, max_length=80)
    related_event_id: str | None = Field(default=None, max_length=100)


class CropAdviceRequest(BaseModel):
    observation_id: str | None = Field(default=None, max_length=100)
    photo_id: str | None = Field(default=None, max_length=100)
    symptom_trend: Literal["steady", "spreading", "unsure"]


class CropFollowupRequest(BaseModel):
    helpfulness: Literal["helped", "partly", "did_not_help"]
    note: str = Field(default="", max_length=1900)


class FieldAdviceRequest(BaseModel):
    field_id: str = Field(min_length=1, max_length=100)
    focus: Literal["crop_protection", "irrigation_timing", "nutrient_care"] = "crop_protection"
    crop: str | None = Field(default=None, max_length=80)
    stage: str | None = Field(default=None, max_length=80)
    condition: Literal["none", "low", "moderate", "high"] | None = None
    severity_percent: float | None = Field(default=None, ge=0, le=100)
    use_weather: bool = True
    use_soil: bool = True
    share_district_learning: bool = True
    notes: str = Field(default="", max_length=1500)


class FieldWorkRequest(BaseModel):
    status: Literal["performed", "not_performed", "unknown"] = "performed"
    actual_step_id: str | None = Field(default=None, max_length=100)


class FieldFeedbackRequest(BaseModel):
    helpfulness: Literal["helped", "partly", "did_not_help"]
    note: str = Field(default="", max_length=1900)


class RestorePrioritiesRequest(BaseModel):
    focus: Literal["crop_protection", "irrigation_timing", "nutrient_care"] = "crop_protection"
    target_version: int = Field(ge=1)
    reason: str = Field(default="Restored earlier check priorities", max_length=400)


def cultivation_owner(user: dict[str, Any] | None = Depends(current_user)) -> str:
    if user is None:
        raise HTTPException(status_code=401, detail="Log in to access cultivation plans.")
    return str(user["user_id"])


def cultivation_request_key(key: str = Header(alias="Idempotency-Key", min_length=1, max_length=128)) -> str:
    if not key.strip():
        raise HTTPException(status_code=422, detail="An idempotency key is required.")
    return key.strip()


def cultivation_operation(operation, **arguments):
    try:
        with closing(connect()) as db, db:
            return operation(db, **arguments)
    except cultivation.CultivationError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error


@asynccontextmanager
async def lifespan(_: FastAPI):
    research_db = os.getenv("AGRONEXUS_PATENT_DB")
    if research_db and research_db != ":memory:" and Path(research_db).resolve() == sqlite_path().resolve():
        raise RuntimeError("Use a different SQLite file for synthetic research and existing AgroNexus data")
    initialize_database()
    with connect() as connection:
        seed_database(connection)
    yield


app = FastAPI(
    title="AgroNexus AI API",
    version="3.1.0",
    description="Software-only agricultural decision support for crop planning, monitoring, recommendations, and outcome learning.",
    lifespan=lifespan,
)
app.include_router(google_auth_router)
PATENT_ENABLED = bool(os.getenv("AGRONEXUS_PATENT_DB") or os.getenv("AGRONEXUS_PATENT_TOKEN"))
if PATENT_ENABLED:
    app.include_router(patent_workflow.router)



async def _rate_dispatch(request: Request, call_next):
    if request.method != "OPTIONS" and request.url.path not in {"/api/health", "/docs", "/openapi.json"}:
        try:
            rate_limit(request)
        except HTTPException as error:
            return JSONResponse({"detail": error.detail}, status_code=error.status_code)
    return await call_next(request)


app.add_middleware(BaseHTTPMiddleware, dispatch=_rate_dispatch)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class FarmRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    state_name: str | None = None
    district_name: str | None = None
    block_name: str | None = None
    village_name: str | None = None
    field_name: str = Field(default="Main field", min_length=2, max_length=100)
    soil_type: str | None = "loamy"
    water_source: str | None = "Borewell & Rainfed"
    additional_constraints: str | None = ""
    area_hectares: float | None = Field(default=None, gt=0)
    budget: float | None = Field(default=50000.0, ge=0)
    season: str | None = "Kharif"
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    @model_validator(mode="after")
    def check_coordinate_pair(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Supply both field coordinates or leave both empty.")
        return self


class NutrientTestInput(BaseModel):
    value: float = Field(ge=0, allow_inf_nan=False)
    unit: str = Field(min_length=1, max_length=40)
    basis: str = Field(min_length=1, max_length=80)
    method: str = Field(min_length=1, max_length=80)
    source: str = Field(min_length=1, max_length=160)


class CropRecommendRequest(BaseModel):
    state_name: str | None = "Kerala"
    district_name: str | None = "Wayanad"
    block_name: str | None = None
    village_name: str | None = "Achooranam"
    soil_type: str = "loamy"
    water_source: str = "Borewell & Rainfed"
    area_hectares: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    selected_crop: str | None = None
    crop_stage: str = "flowering"
    budget: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    season: str = "Kharif"
    soil_ph: float | None = Field(default=None, ge=0, le=14)
    nitrogen: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    phosphorus: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    potassium: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    temperature: float | None = Field(default=None, ge=-10, le=60)
    rainfall: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    npk_tests: dict[Literal["N", "P", "K"], NutrientTestInput] = Field(default_factory=dict)
    objective: str = "balanced"


class FarmerCropRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    state_name: str = Field(min_length=1, max_length=120)
    district_name: str = Field(min_length=1, max_length=120)
    budget: float | None = Field(ge=0, allow_inf_nan=False)
    area_acres: float = Field(gt=0, allow_inf_nan=False)


class IntelligentCropRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    state_name: str = Field(min_length=1, max_length=120)
    district_name: str = Field(min_length=1, max_length=120)
    budget: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    area_acres: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    field_id: str | None = Field(default=None, max_length=100)
    season: Literal["Kharif", "Rabi", "Zaid"] | None = None
    irrigation_method: str | None = Field(default=None, max_length=60)
    water_availability: Literal["Low", "Moderate", "High"] | None = None
    soil_ph: float | None = Field(default=None, ge=0, le=14, allow_inf_nan=False)
    nitrogen: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    phosphorus: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    potassium: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class DecisionRequest(BaseModel):
    farm_id: str
    field_id: str | None = None
    decision_type: Literal[
        "disease_intervention",
        "fertilizer_recommendation",
        "irrigation_planning",
        "crop_selection",
    ] = "disease_intervention"
    crop: str = Field(default="Tomato", min_length=2, max_length=60)
    crop_stage: str = Field(default="flowering", min_length=2, max_length=60)
    disease_severity: Literal["none", "low", "moderate", "high"] = "moderate"
    rain_probability: float = Field(default=25.0, ge=0, le=100)
    air_humidity: float = Field(default=68.0, ge=0, le=100)
    temperature: float = Field(default=28.0, ge=-5, le=55)
    soil_fertility: float = Field(default=0.65, ge=0, le=1)
    budget: float = Field(default=500.0, ge=0)
    resources: str = "Labour and hand sprayer available"
    notes: str = ""
    region: str | None = None
    season: str | None = None
    scope: dict[str, Any] | None = None
    has_crop_image: bool = False
    weather_age_hours: float = Field(default=1.0, ge=0)
    weather_distance_km: float = Field(default=1.5, ge=0)
    enforce_inclusion_floor: bool = True


class OutcomeRequest(BaseModel):
    observed_outcome: float = Field(ge=0, le=100)
    outcome_status: Literal["improved", "unchanged", "worse", "unknown"]
    notes: str = ""
    outcome_measure_quality: float = Field(default=0.88, ge=0, le=1)
    feedback_completeness: float = Field(default=0.88, ge=0, le=1)


class ScoringConfigRequest(BaseModel):
    alpha_global: float | None = Field(default=None, ge=0, le=1)
    alpha_context: float | None = Field(default=None, ge=0, le=1)
    alpha_sufficiency: float | None = Field(default=None, ge=0, le=1)
    delta_risk: float | None = Field(default=None, ge=0, le=1)
    delta_cost: float | None = Field(default=None, ge=0, le=1)
    delta_uncertainty: float | None = Field(default=None, ge=0, le=1)
    shrinkage_lambda_0: float | None = Field(default=None, gt=0, le=50)
    kernel_sigma: float | None = Field(default=None, gt=0.05, le=2.0)


class BenchmarkRequest(BaseModel):
    cycles: int = Field(default=30, ge=10, le=100)
    seed: int = Field(default=42)


class ResearchBenchmarkRequest(BenchmarkRequest):
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


def _bad_request(error: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(error))


@app.post("/api/auth/register", status_code=201)
def register(payload: AuthRequest) -> dict[str, Any]:
    email = payload.email.strip().lower() if payload.email else None
    username = payload.username.strip().lower() if payload.username else None
    phone = payload.phone.strip() if payload.phone else None
    if not email:
        raise HTTPException(status_code=422, detail="Email is required when creating an account")
    if not username:
        username = email.split("@", 1)[0] if email else None
    user_id = str(uuid.uuid4())
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO users(user_id, email, username, phone, password_hash) VALUES (?, ?, ?, ?, ?)",
                (user_id, email, username, phone, hash_password(payload.password)),
            )
        return {
            "user_id": user_id,
            "email": email,
            "username": username,
            "phone": phone,
            "role": "farmer",
            "access_token": create_token(user_id, "farmer", JWT_TTL_MINUTES * 60),
        }
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email, username, or phone is already registered")


@app.post("/api/auth/login")
def login(payload: AuthRequest) -> dict[str, Any]:
    identifier = (payload.email or payload.username or payload.phone or "").strip().lower()
    if not identifier:
        raise HTTPException(status_code=422, detail="Enter your email, username, or phone")
    with connect() as db:
        user = db.execute(
            "SELECT * FROM users WHERE lower(email) = ? OR lower(username) = ? OR phone = ?",
            (identifier, identifier, identifier),
        ).fetchone()
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "username": user["username"],
        "phone": user["phone"],
        "role": user["role"],
        "access_token": create_token(
            user["user_id"], user["role"], JWT_TTL_MINUTES * 60, session_version=user["session_version"],
        ),
    }


@app.post("/api/auth/password-reset/request")
def request_password_reset(payload: ResetRequest) -> dict[str, Any]:
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        user = db.execute(
            "SELECT user_id FROM users WHERE email = ? AND password_hash != ?",
            (payload.email.strip().lower(), GOOGLE_ONLY_PASSWORD),
        ).fetchone()
        if not user:
            return {"status": "accepted"}
        raw = secrets.token_urlsafe(32)
        db.execute("INSERT INTO password_reset_tokens(token_hash, user_id, expires_at) VALUES (?, ?, ?)", (hashlib.sha256(raw.encode()).hexdigest(), user["user_id"], time.time() + RESET_TOKEN_TTL_MINUTES * 60))
    # Never send by email. Returning it is intentionally limited to local/demo mode.
    return {"status": "accepted", **({"reset_token": raw} if AUTH_MODE != "required" else {})}


@app.post("/api/auth/password-reset/confirm")
def confirm_password_reset(payload: ResetConfirmRequest) -> dict[str, str]:
    token_hash = hashlib.sha256(payload.token.encode()).hexdigest()
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM password_reset_tokens WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?", (token_hash, time.time())).fetchone()
        if not row:
            raise HTTPException(status_code=400, detail="Invalid or expired reset token")
        updated = db.execute(
            "UPDATE users SET password_hash = ? WHERE user_id = ? AND password_hash != ?",
            (hash_password(payload.password), row["user_id"], GOOGLE_ONLY_PASSWORD),
        )
        if not updated.rowcount:
            raise HTTPException(status_code=400, detail="Invalid or expired reset token")
        db.execute("UPDATE password_reset_tokens SET used_at = CURRENT_TIMESTAMP WHERE token_hash = ?", (token_hash,))
    return {"status": "password_updated"}


@app.get("/api/weather")
def weather(latitude: float = Query(..., ge=-90, le=90), longitude: float = Query(..., ge=-180, le=180)) -> dict[str, Any]:
    return get_weather(latitude, longitude)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok", "service": "AgroNexus AI API", "version": "3.1.0",
        "software_only": True, "adaptive_engine": "patent-a0-a6",
        "adaptive_mode": "synthetic_research" if PATENT_ENABLED else "not_configured",
        "legacy_adaptive_history": "read_only",
    }


@app.get("/api/config/scoring")
def read_scoring_config() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.put("/api/config/scoring")
def modify_scoring_config() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.get("/api/locations")
def get_locations(
    state_name: str | None = Query(default=None),
    district_name: str | None = Query(default=None),
    village_name: str | None = Query(default=None),
    block_name: str | None = Query(default=None),
) -> dict[str, Any]:
    loc_lists = locations(state_name, district_name, block_name)
    soil_evidence = soil_categories(state_name, district_name, village_name, block_name)
    return {
        **loc_lists,
        "soil_evidence": soil_evidence,
        "soil_preview": soil_evidence,
    }


@app.get("/api/crops/catalog")
def get_crop_catalog() -> dict[str, Any]:
    missing = missing_crop_datasets(catalog_only=True)
    if missing:
        raise HTTPException(status_code=503, detail=dataset_setup_message(missing))
    return {**catalog_summary(), "crops": catalog(), "objectives": OBJECTIVES}


def _crop_response(*, farmer_inputs=None, **options):
    if options.get("objective") not in OBJECTIVES:
        raise HTTPException(status_code=422, detail="Unsupported crop recommendation objective.")
    missing = missing_crop_datasets()
    if missing:
        raise HTTPException(status_code=503, detail=dataset_setup_message(missing))
    result = recommend_crops(**options)
    if farmer_inputs is not None:
        result["inputs"]["farmer_request"] = farmer_inputs
        result["inputs"]["season_source"] = "agronexus_india_calendar_proxy"
    audit_id = str(uuid.uuid4())
    with closing(connect()) as db, db:
        db.execute("INSERT INTO crop_recommendation_audits(audit_id, payload) VALUES (?, ?)",
                   (audit_id, json.dumps({name: value for name, value in result.items() if name != "top_crops"}, allow_nan=False)))
    return {**result, "audit_id": audit_id}


def _india_season(day: date) -> str:
    """Apply the existing AgroNexus national season window for district screening."""
    if 6 <= day.month <= 9:
        return "Kharif"
    return "Rabi" if day.month in (10, 11, 12, 1) else "Zaid"


@app.post("/api/crops/recommendations")
def post_farmer_crop_recommendations(
    payload: FarmerCropRequest,
    engine_version: str | None = Query(default=None),
) -> dict[str, Any]:
    missing = missing_crop_datasets()
    if missing:
        raise HTTPException(status_code=503, detail=dataset_setup_message(missing))
    season_auto = _india_season(datetime.now(ZoneInfo("Asia/Kolkata")).date())
    result = recommend_crops_patent(
        state_name=payload.state_name,
        district_name=payload.district_name,
        budget=payload.budget,
        area_acres=payload.area_acres,
        season=season_auto,
        top_k=5,
        engine_version=engine_version,
    )
    result = enrich_patent_recommendations_v3(
        result,
        state_name=payload.state_name,
        district_name=payload.district_name,
        budget=payload.budget,
        area_acres=payload.area_acres,
        season=season_auto,
        engine_version=engine_version,
    )
    result["location"]["village"] = None
    result["inputs"]["farmer_request"] = payload.model_dump()
    result["inputs"]["season_source"] = "agronexus_india_calendar_proxy"
    audit_id = str(uuid.uuid4())
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO crop_recommendation_audits(audit_id, payload) VALUES (?, ?)",
            (audit_id, json.dumps({name: value for name, value in result.items() if name != "top_crops"}, allow_nan=False)),
        )
    return {**result, "audit_id": audit_id}


@app.post("/api/crops/intelligent-recommend")
async def post_intelligent_crop_recommendations(
    payload: IntelligentCropRequest,
    engine_version: str | None = Query(default=None),
    user: dict[str, Any] | None = Depends(current_user),
) -> dict[str, Any]:
    missing = missing_crop_datasets()
    if missing:
        raise HTTPException(status_code=503, detail=dataset_setup_message(missing))

    soil_ph = payload.soil_ph
    nitrogen = payload.nitrogen
    phosphorus = payload.phosphorus
    potassium = payload.potassium
    soil_source = "Farmer input"
    resolved_area_acres = payload.area_acres

    if payload.field_id:
        with connect() as db:
            field_row = db.execute(
                """SELECT f.farm_id, f.owner_id, fld.area_hectares
                   FROM fields fld JOIN farms f ON f.farm_id = fld.farm_id
                   WHERE fld.field_id = ?""",
                (payload.field_id,),
            ).fetchone()
            if field_row and (not user or user["role"] != "farmer" or field_row["owner_id"] == user["user_id"]):
                if resolved_area_acres is None and field_row["area_hectares"] is not None:
                    resolved_area_acres = round(float(field_row["area_hectares"]) / 0.40468564224, 4)
                if all(v is None for v in (soil_ph, nitrogen, phosphorus, potassium)):
                    st = db.execute(
                        """SELECT ph, nitrogen, phosphorus, potassium, source
                           FROM soil_tests WHERE farm_id = ?
                           ORDER BY created_at DESC, rowid DESC LIMIT 1""",
                        (field_row["farm_id"],),
                    ).fetchone()
                    if st:
                        soil_ph = st["ph"]
                        nitrogen = st["nitrogen"]
                        phosphorus = st["phosphorus"]
                        potassium = st["potassium"]
                        soil_source = st["source"] or "Saved farm soil test"

    def _run_patent_rec() -> dict[str, Any]:
        if user is not None:
            with closing(connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                return recommend_crops_patent(
                    state_name=payload.state_name,
                    district_name=payload.district_name,
                    budget=payload.budget,
                    area_acres=resolved_area_acres,
                    field_id=payload.field_id,
                    season=payload.season,
                    irrigation_method=payload.irrigation_method,
                    water_availability=payload.water_availability,
                    soil_ph=soil_ph,
                    nitrogen=nitrogen,
                    phosphorus=phosphorus,
                    potassium=potassium,
                    soil_source=soil_source,
                    top_k=5,
                    db=db,
                    owner=str(user["user_id"]),
                    engine_version=engine_version,
                )
        return recommend_crops_patent(
            state_name=payload.state_name,
            district_name=payload.district_name,
            budget=payload.budget,
            area_acres=resolved_area_acres,
            field_id=payload.field_id,
            season=payload.season,
            irrigation_method=payload.irrigation_method,
            water_availability=payload.water_availability,
            soil_ph=soil_ph,
            nitrogen=nitrogen,
            phosphorus=phosphorus,
            potassium=potassium,
            soil_source=soil_source,
            top_k=5,
            engine_version=engine_version,
        )

    res_rec = await run_in_threadpool(_run_patent_rec)
    return enrich_patent_recommendations_v3(
        res_rec,
        state_name=payload.state_name,
        district_name=payload.district_name,
        budget=payload.budget,
        area_acres=float(resolved_area_acres or 1.0),
        season=payload.season or _india_season(datetime.now(ZoneInfo("Asia/Kolkata")).date()),
        engine_version=engine_version,
    )


@app.get("/api/crops/patent-status")
def read_crop_patent_status(owner: str = Depends(cultivation_owner)) -> dict[str, Any]:
    with closing(connect()) as db, db:
        return get_crop_patent_status(db, owner)


@app.post("/api/crops/priorities/restore")
def restore_crop_priorities(
    payload: CropRestoreRequest,
    owner: str = Depends(cultivation_owner),
) -> dict[str, Any]:
    try:
        with closing(connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return restore_crop_erp_version(db, owner, payload.target_version, payload.reason)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/crop-intelligence")
def get_crop_intelligence(
    state_name: str | None = Query(default="Kerala"),
    district_name: str | None = Query(default="Wayanad"),
    village_name: str | None = Query(default="Achooranam"),
    block_name: str | None = Query(default=None),
    water_source: str | None = Query(default=None),
    area_hectares: float | None = Query(default=None, gt=0, allow_inf_nan=False),
    budget: float | None = Query(default=None, ge=0, allow_inf_nan=False),
    season: str = Query(default="Kharif"),
    objective: str = Query(default="balanced"),
) -> dict[str, Any]:
    return _crop_response(
        state_name=state_name,
        district_name=district_name,
        village_name=village_name,
        block_name=block_name,
        water_source=water_source,
        area_hectares=area_hectares,
        budget=budget,
        season=season,
        objective=objective,
    )


@app.post("/api/evidence/recommend-crops")
def post_recommend_crops(payload: CropRecommendRequest) -> dict[str, Any]:
    return _crop_response(**payload.model_dump(exclude={"soil_type", "selected_crop", "crop_stage"}))


@app.get("/api/plant-health/crops")
def plant_health_crops(user: dict[str, Any] | None = Depends(current_user)) -> dict:
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to check a plant photo.")
    return {"crops": plant_health.available_crops(), "max_photo_bytes": plant_health.MAX_PHOTO_BYTES}


@app.post("/api/plant-health/check")
async def check_plant_health(
    request: Request,
    crop: str = Query(max_length=40),
    cultivation_id: str | None = Query(default=None, max_length=100),
    user: dict[str, Any] | None = Depends(current_user),
) -> dict:
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to check a plant photo.")
    if crop not in plant_health.MODELS:
        raise HTTPException(status_code=422, detail="Choose a crop that AgroNexus can check.")
    if cultivation_id:
        await run_in_threadpool(cultivation_operation, crop_care.check_photo_crop,
                                cultivation_id=cultivation_id, owner=user["user_id"], crop=crop)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > plant_health.MAX_PHOTO_BYTES:
            raise HTTPException(status_code=413, detail="Choose a photo smaller than 12 MB.")
        raw.extend(chunk)
    if not raw:
        raise HTTPException(status_code=422, detail="Take or choose a photo first.")
    try:
        result = await run_in_threadpool(plant_health.check_photo, crop, bytes(raw))
    except plant_health.InvalidPhoto as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except plant_health.PlantHealthUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if cultivation_id:
        return await run_in_threadpool(cultivation_operation, crop_care.save_photo,
                                       cultivation_id=cultivation_id, owner=user["user_id"], crop=crop, result=result)
    return result


@app.get("/api/farms")
def list_farms(owned: bool = False, user: dict[str, Any] | None = Depends(current_user)) -> list[dict[str, Any]]:
    with connect() as connection:
        if owned:
            if user is None:
                raise HTTPException(status_code=401, detail="Log in to access your fields.")
            farms = connection.execute("SELECT * FROM farms WHERE owner_id = ? ORDER BY created_at DESC", (user["user_id"],)).fetchall()
        elif user:
            farms = connection.execute("SELECT * FROM farms WHERE owner_id = ? OR ? IN ('admin', 'advisor') ORDER BY created_at DESC", (user["user_id"], user["role"])).fetchall()
        else:
            farms = connection.execute("SELECT * FROM farms ORDER BY created_at DESC").fetchall()
        out = []
        for f in farms:
            fields = connection.execute("SELECT * FROM fields WHERE farm_id = ?", (f["farm_id"],)).fetchall()
            out.append({**dict(f), "fields": [dict(fl) for fl in fields]})
        return out


@app.post("/api/farms", status_code=201)
def create_farm(payload: FarmRequest, user: dict[str, Any] | None = Depends(current_user)) -> dict[str, Any]:
    farm_id, field_id = str(uuid.uuid4()), str(uuid.uuid4())
    try:
        soil_info = soil_categories(payload.state_name, payload.district_name, payload.village_name, payload.block_name)
        with connect() as connection:
            seed_database(connection)
            connection.execute(
                """INSERT INTO farms
                   (farm_id, name, owner_id, state_name, district_name, block_name, village_name, latitude, longitude)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    farm_id,
                    payload.name,
                    user["user_id"] if user else None,
                    payload.state_name,
                    payload.district_name,
                    payload.block_name,
                    payload.village_name,
                    payload.latitude,
                    payload.longitude,
                ),
            )
            connection.execute(
                """INSERT INTO fields
                   (field_id, farm_id, name, soil_type, area_hectares, latitude, longitude)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    field_id,
                    farm_id,
                    payload.field_name,
                    payload.soil_type,
                    payload.area_hectares,
                    payload.latitude,
                    payload.longitude,
                ),
            )
        return {
            "farm_id": farm_id,
            "field_id": field_id,
            "budget": payload.budget,
            "season": payload.season,
            "soil_evidence": soil_info,
        }
    except sqlite3.Error as error:
        raise _bad_request(error) from error


@app.post("/api/cultivations", status_code=201)
def start_cultivation(
    payload: CultivationRequest,
    owner: str = Depends(cultivation_owner),
    key: str = Depends(cultivation_request_key),
) -> dict:
    def _create_and_link(db: sqlite3.Connection) -> dict:
        plan = cultivation.create_cultivation(
            db,
            owner=owner,
            key=key,
            field_id=payload.field_id,
            crop_name=payload.crop_name,
            start_date=payload.start_date,
            planting_basis=payload.planting_basis,
            timezone=payload.timezone,
        )
        link = record_cultivation_link(
            db,
            owner=owner,
            cultivation_id=plan["id"],
            decision_batch_id=payload.decision_batch_id,
            actual_planted_crop=plan["crop_name"],
            area_acres=payload.area_acres,
            planted_on=plan["start_date"],
        )
        return {**plan, "decision_link": link}

    return cultivation_operation(_create_and_link)


@app.post("/api/cultivations/{cultivation_id}/harvest", status_code=201)
def submit_cultivation_harvest(
    cultivation_id: str,
    payload: HarvestOutcomeRequest,
    owner: str = Depends(cultivation_owner),
    key: str = Depends(cultivation_request_key),
) -> dict:
    def _record(db: sqlite3.Connection) -> dict:
        db.execute("BEGIN IMMEDIATE")
        planting = cultivation._owned_cultivation(db, cultivation_id, owner)
        res = record_harvest_outcome(
            db,
            owner=owner,
            key=key,
            cultivation_id=cultivation_id,
            actual_planted_crop=payload.actual_planted_crop,
            harvested_area_acres=payload.harvested_area_acres,
            actual_production=payload.actual_production,
            production_unit=payload.production_unit,
            harvest_date=payload.harvest_date.isoformat(),
            execution_confirmed=payload.execution_confirmed,
            outcome_measure_quality=payload.outcome_measure_quality,
            notes=payload.notes,
        )
        if planting["status"] == "active":
            cultivation.add_event(
                db,
                owner=owner,
                cultivation_id=cultivation_id,
                key=f"harvest-diary-{key}",
                kind="harvest",
                happened_on=payload.harvest_date,
                memo=(
                    f"Harvested {payload.actual_production} {payload.production_unit} across "
                    f"{payload.harvested_area_acres} acres of {payload.actual_planted_crop}. {payload.notes.strip()}"
                ).strip(),
                stage=None,
                task_id=None,
                related_event_id=None,
                begin_transaction=False,
            )
        return res

    return cultivation_operation(_record)


@app.get("/api/fields/{field_id}/active-cultivation")
def read_active_cultivation(field_id: str, owner: str = Depends(cultivation_owner)) -> dict:
    return {"cultivation": cultivation_operation(cultivation.get_active_plan, field_id=field_id, owner=owner)}


@app.get("/api/fields/{field_id}/cultivations")
def read_cultivations(field_id: str, owner: str = Depends(cultivation_owner)) -> list[dict]:
    return cultivation_operation(cultivation.list_cultivations, field_id=field_id, owner=owner)


@app.get("/api/cultivations/{cultivation_id}/plan")
def read_cultivation_plan(cultivation_id: str, owner: str = Depends(cultivation_owner)) -> dict:
    return cultivation_operation(cultivation.get_plan, cultivation_id=cultivation_id, owner=owner)


@app.post("/api/cultivations/{cultivation_id}/events", status_code=201)
def log_cultivation_event(
    cultivation_id: str,
    payload: CultivationEventRequest,
    owner: str = Depends(cultivation_owner),
    key: str = Depends(cultivation_request_key),
) -> dict:
    return cultivation_operation(
        cultivation.add_event, cultivation_id=cultivation_id, owner=owner, key=key, **payload.model_dump()
    )


@app.get("/api/cultivations/{cultivation_id}/care")
def read_crop_care(cultivation_id: str, owner: str = Depends(cultivation_owner)) -> dict:
    return cultivation_operation(crop_care.get_care, cultivation_id=cultivation_id, owner=owner)


@app.post("/api/cultivations/{cultivation_id}/care")
def get_crop_advice(cultivation_id: str, payload: CropAdviceRequest,
                    owner: str = Depends(cultivation_owner), key: str = Depends(cultivation_request_key)) -> dict:
    return cultivation_operation(
        crop_care.request_advice, cultivation_id=cultivation_id, owner=owner, key=key, **payload.model_dump()
    )


@app.post("/api/cultivations/{cultivation_id}/care/{decision_id}/work")
def confirm_crop_care_work(cultivation_id: str, decision_id: str, owner: str = Depends(cultivation_owner)) -> dict:
    return cultivation_operation(
        crop_care.confirm_work, cultivation_id=cultivation_id, decision_id=decision_id, owner=owner
    )


@app.post("/api/cultivations/{cultivation_id}/care/{decision_id}/followup")
def record_crop_care_followup(cultivation_id: str, decision_id: str, payload: CropFollowupRequest,
                              owner: str = Depends(cultivation_owner), key: str = Depends(cultivation_request_key)) -> dict:
    return cultivation_operation(
        crop_care.save_feedback, cultivation_id=cultivation_id, decision_id=decision_id, owner=owner,
        key=key, **payload.model_dump(),
    )


def _compute_precision_advisory_for_cultivation(
    cultivation_id: str,
    owner: str,
    *,
    decision_date_str: str | None = None,
    soil_test_unit: str = "kg/ha",
) -> dict[str, Any]:
    from src.data_v3.precision_advisory import build_cultivation_precision_advisory
    from src.data_v2.weather.weather_inference import get_crop_weather_evidence

    with closing(connect()) as db:
        row = db.execute(
            """SELECT c.cultivation_id, c.field_id, c.crop_id, c.crop_name, c.start_date,
                      f.area_hectares, fa.farm_id, fa.state_name, fa.district_name
               FROM cultivations c
               JOIN fields f ON f.field_id = c.field_id
               JOIN farms fa ON fa.farm_id = f.farm_id
               WHERE c.cultivation_id = ? AND fa.owner_id = ?""",
            (cultivation_id, owner),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Cultivation not found.")

        soil_row = db.execute(
            """SELECT ph, nitrogen, phosphorus, potassium, source, created_at
               FROM soil_tests
               WHERE farm_id = ? AND (owner_id = ? OR owner_id IS NULL)
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (row["farm_id"], owner),
        ).fetchone()

        dt = date.fromisoformat(decision_date_str) if decision_date_str else date.today()
        overdue_row = db.execute(
            """SELECT COUNT(*) AS cnt
               FROM cultivation_tasks t
               LEFT JOIN cultivation_events e
                 ON t.cultivation_id = e.cultivation_id AND t.task_id = e.task_id AND e.kind = 'task'
               WHERE t.cultivation_id = ? AND e.event_id IS NULL AND t.latest_date < ?""",
            (cultivation_id, dt.isoformat()),
        ).fetchone()

    area_acres = (float(row["area_hectares"]) / 0.40468564224) if row["area_hectares"] else 1.0
    start_dt = date.fromisoformat(str(row["start_date"])[:10]) if row["start_date"] else None
    state_name = row["state_name"] or ""
    district_name = row["district_name"] or ""

    # Best-effort weather/ET0 lookup (graceful offline fallback)
    et0_7d = precip_7d = tmax_7d = tmin_7d = None
    wx_source = None
    try:
        wx = get_crop_weather_evidence(
            state=state_name,
            district=district_name,
            crop_id=row["crop_id"],
            decision_date=dt,
        )
        stf = wx.get("short_term_forecast") or {}
        et0_7d = stf.get("cumulative_et0_mm")
        precip_7d = stf.get("cumulative_precipitation_mm")
        tmax_7d = stf.get("max_temp_c") or stf.get("tmax_c")
        tmin_7d = stf.get("min_temp_c") or stf.get("tmin_c")
        wx_source = wx.get("weather_source")
    except Exception:
        pass

    return build_cultivation_precision_advisory(
        cultivation_id=cultivation_id,
        crop_name_or_id=row["crop_name"],
        state_name=state_name,
        district_name=district_name,
        area_acres=area_acres,
        planting_start=start_dt,
        decision_date=dt,
        plot_soil_test=dict(soil_row) if soil_row else None,
        et0_7d_mm=et0_7d,
        precip_7d_mm=precip_7d,
        tmax_7d_c=tmax_7d,
        tmin_7d_c=tmin_7d,
        weather_source=wx_source,
        overdue_tasks_count=int(overdue_row["cnt"]) if overdue_row else 0,
        soil_test_unit=soil_test_unit,
    )


@app.get("/api/cultivations/{cultivation_id}/precision-advisory")
def get_cultivation_precision_advisory(
    cultivation_id: str,
    decision_date: str | None = Query(default=None),
    soil_test_unit: str = Query(default="kg/ha", max_length=32),
    owner: str = Depends(cultivation_owner),
) -> dict[str, Any]:
    if decision_date is not None:
        try:
            date.fromisoformat(decision_date)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="decision_date must be YYYY-MM-DD.") from exc
    return _compute_precision_advisory_for_cultivation(
        cultivation_id,
        owner,
        decision_date_str=decision_date,
        soil_test_unit=soil_test_unit,
    )


@app.post("/api/cultivations/{cultivation_id}/precision-tasks/sync")
def sync_cultivation_precision_tasks(
    cultivation_id: str,
    owner: str = Depends(cultivation_owner),
) -> dict[str, Any]:
    advisory = _compute_precision_advisory_for_cultivation(cultivation_id, owner)
    candidates = advisory.get("recommended_tasks") or []
    added: list[dict[str, Any]] = []
    skipped = 0

    with closing(connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = {
            r["task_id"]
            for r in db.execute(
                "SELECT task_id FROM cultivation_tasks WHERE cultivation_id = ?",
                (cultivation_id,),
            ).fetchall()
        }
        max_pos_row = db.execute(
            "SELECT COALESCE(MAX(position), 0) AS m FROM cultivation_tasks WHERE cultivation_id = ?",
            (cultivation_id,),
        ).fetchone()
        next_pos = int(max_pos_row["m"]) + 1 if max_pos_row else 1

        for task in candidates:
            tid = task["task_id"]
            if tid in existing:
                skipped += 1
                continue
            db.execute(
                """INSERT INTO cultivation_tasks
                   (cultivation_id, task_id, stage, label, earliest_date, latest_date, position)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    cultivation_id,
                    tid,
                    task["stage"],
                    task["label"],
                    task["earliest_date"],
                    task["latest_date"],
                    next_pos,
                ),
            )
            existing.add(tid)
            added.append(task)
            next_pos += 1
        db.commit()

    return {
        "cultivation_id": cultivation_id,
        "added_count": len(added),
        "skipped_existing_count": skipped,
        "added_tasks": added,
    }


class AssistantAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=1000)
    language: Literal["en", "te", "hi", "ta"] = "en"
    cultivation_id: str | None = Field(default=None, max_length=100)


@app.get("/api/assistant/status")
def assistant_status() -> dict[str, Any]:
    from src.agro_agents import AGENT_CONTRACTS, get_shared_rag, get_shared_slm

    return {
        "slm": get_shared_slm().runtime_status(),
        "rag_documents_indexed": len(get_shared_rag().documents),
        "agents_count": len(AGENT_CONTRACTS),
        "agents": AGENT_CONTRACTS,
    }


@app.post("/api/assistant/ask")
def assistant_ask(
    payload: AssistantAskRequest,
    owner: str = Depends(cultivation_owner),
) -> dict[str, Any]:
    from src.agro_agents import MasterOrchestratorAgent

    owner_ctx: dict[str, Any] = {}
    if payload.cultivation_id:
        with closing(connect()) as db:
            row = db.execute(
                """SELECT c.cultivation_id, c.crop_id, c.crop_name, fa.state_name, fa.district_name
                   FROM cultivations c
                   JOIN fields f ON f.field_id = c.field_id
                   JOIN farms fa ON fa.farm_id = f.farm_id
                   WHERE c.cultivation_id = ? AND fa.owner_id = ?""",
                (payload.cultivation_id, owner),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Cultivation not found.")
        owner_ctx = {
            "cultivation_id": row["cultivation_id"],
            "crop_id": row["crop_id"],
            "crop_name": row["crop_name"],
            "state_name": row["state_name"],
            "district_name": row["district_name"],
            "precision_advisory": _compute_precision_advisory_for_cultivation(payload.cultivation_id, owner),
        }

    orchestrator = MasterOrchestratorAgent()
    return orchestrator.handle_query(
        question=payload.question,
        language=payload.language,
        owner_context=owner_ctx,
    )


@app.get("/api/crop-care/activity")
def get_crop_care_activity(owner: str = Depends(cultivation_owner)) -> dict:
    return cultivation_operation(crop_care.get_activity, owner=owner)


@app.get("/api/field-advisor/overview")
def get_field_advisor_overview(
    field_id: str = Query(min_length=1, max_length=100),
    focus: Literal["crop_protection", "irrigation_timing", "nutrient_care"] = "crop_protection",
    owner: str = Depends(cultivation_owner),
) -> dict:
    return cultivation_operation(field_advisor.get_overview, owner=owner, field_id=field_id, focus=focus)


@app.post("/api/field-advisor/advise")
def request_field_advice(
    payload: FieldAdviceRequest,
    owner: str = Depends(cultivation_owner),
    key: str = Depends(cultivation_request_key),
) -> dict:
    return cultivation_operation(field_advisor.create_advice, owner=owner, key=key, **payload.model_dump())


@app.post("/api/field-advisor/advice/{advice_id}/work")
def record_field_work(
    advice_id: str,
    payload: FieldWorkRequest,
    owner: str = Depends(cultivation_owner),
) -> dict:
    return cultivation_operation(field_advisor.record_work, owner=owner, advice_id=advice_id, **payload.model_dump())


@app.post("/api/field-advisor/advice/{advice_id}/feedback")
def submit_field_feedback(
    advice_id: str,
    payload: FieldFeedbackRequest,
    owner: str = Depends(cultivation_owner),
    key: str = Depends(cultivation_request_key),
) -> dict:
    return cultivation_operation(field_advisor.submit_feedback, owner=owner, key=key, advice_id=advice_id, **payload.model_dump())


@app.post("/api/field-advisor/priorities/restore")
def restore_field_priorities(
    payload: RestorePrioritiesRequest,
    owner: str = Depends(cultivation_owner),
) -> dict:
    return cultivation_operation(field_advisor.restore_priorities, owner=owner, **payload.model_dump())


@app.get("/api/field-advisor/activity")
def get_field_advisor_activity(owner: str = Depends(cultivation_owner)) -> dict:
    return cultivation_operation(field_advisor.get_activity_summary, owner=owner)


@app.get("/api/soil-tests")
def list_soil_tests(
    farm_id: str | None = Query(default=None),
    user: dict[str, Any] | None = Depends(current_user),
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if farm_id:
        clauses.append("st.farm_id = ?")
        params.append(farm_id)
    if user and user["role"] == "farmer":
        clauses.append("f.owner_id = ?")
        params.append(user["user_id"])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect() as db:
        rows = db.execute(
            f"""
            SELECT st.soil_test_id, st.farm_id, st.ph, st.nitrogen, st.phosphorus, st.potassium, st.source, st.created_at
            FROM soil_tests st
            JOIN farms f ON f.farm_id = st.farm_id
            {where}
            ORDER BY st.created_at DESC, st.rowid DESC
            LIMIT 25
            """,
            params,
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/soil-tests", status_code=201)
def create_soil_test(payload: SoilTestRequest, user: dict[str, Any] | None = Depends(current_user)) -> dict[str, Any]:
    with connect() as db:
        farm = db.execute("SELECT farm_id, owner_id FROM farms WHERE farm_id = ?", (payload.farm_id,)).fetchone()
        if not farm or (user and user["role"] == "farmer" and farm["owner_id"] != user["user_id"]):
            raise HTTPException(status_code=404, detail="Farm not found")
        soil_id = str(uuid.uuid4())
        db.execute("INSERT INTO soil_tests(soil_test_id, farm_id, owner_id, ph, nitrogen, phosphorus, potassium, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (soil_id, payload.farm_id, user["user_id"] if user else None, payload.ph, payload.nitrogen, payload.phosphorus, payload.potassium, payload.source))
    return {"soil_test_id": soil_id, **payload.model_dump()}


@app.get("/api/erp/{decision_type}")
def get_erp_details() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.post("/api/decisions", status_code=201)
def make_decision() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.get("/api/decisions")
def list_decisions(farm_id: str | None = Query(default=None), limit: int = Query(default=25, le=100)) -> list[dict[str, Any]]:
    with connect() as connection:
        if farm_id:
            rows = connection.execute(
                """SELECT d.*, a.name AS action_name
                   FROM decisions d
                   LEFT JOIN actions a ON d.selected_action_id = a.action_id
                   WHERE d.farm_id = ? AND d.decision_type <> ?
                   ORDER BY d.created_at DESC LIMIT ?""",
                (farm_id, crop_care.DECISION_TYPE, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT d.*, a.name AS action_name
                   FROM decisions d
                   LEFT JOIN actions a ON d.selected_action_id = a.action_id
                   WHERE d.decision_type <> ?
                   ORDER BY d.created_at DESC LIMIT ?""",
                (crop_care.DECISION_TYPE, limit),
            ).fetchall()
        return [dict(r) for r in rows]


@app.get("/api/decisions/{decision_id}")
def get_decision_detail(decision_id: str) -> dict[str, Any]:
    with connect() as connection:
        decision = connection.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
        if not decision or decision["decision_type"] == crop_care.DECISION_TYPE:
            raise HTTPException(status_code=404, detail="Decision not found.")
        candidates = connection.execute(
            """SELECT c.*, a.name, a.description
               FROM decision_candidates c
               JOIN actions a ON c.action_id = a.action_id
               WHERE c.decision_id = ?
               ORDER BY c.is_feasible DESC, c.final_score DESC""",
            (decision_id,),
        ).fetchall()
        acer = connection.execute("SELECT * FROM acer_records WHERE decision_id = ?", (decision_id,)).fetchone()
        cnda = []
        if acer:
            cnda_rows = connection.execute(
                "SELECT * FROM cnda_attributions WHERE acer_id = ? ORDER BY ABS(association_value) DESC",
                (acer["acer_id"],),
            ).fetchall()
            cnda = [dict(r) for r in cnda_rows]
        evidence_rows = connection.execute(
            """SELECT evidence_id, source_id, attribute_name, value_json, unit,
                      quality_score, reliability_score, normalized_score, captured_at,
                      provenance_json
               FROM evidence_items WHERE decision_id = ?
               ORDER BY attribute_name""",
            (decision_id,),
        ).fetchall()
        sufficiency = connection.execute(
            """SELECT s.*, d.attribute_name, d.evidence_score, d.minimum_score,
                      d.weighted_deficit, d.acquisition_priority
               FROM evidence_sufficiency_results s
               LEFT JOIN evidence_deficits d ON d.sufficiency_result_id = s.sufficiency_result_id
               WHERE s.decision_id = ?""",
            (decision_id,),
        ).fetchall()
        trace = json.loads(decision["decision_trace_json"] or "{}")
        return {
            "decision": dict(decision),
            "context": json.loads(decision["context_json"]),
            "trace": trace,
            "candidates": [dict(c) for c in candidates],
            "acer": dict(acer) if acer else None,
            "cnda_attributions": cnda,
            "explanation": trace.get("explanation", {}),
            "evidence_used": [dict(item) for item in evidence_rows],
            "evidence_sufficiency": [dict(item) for item in sufficiency],
        }


@app.post("/api/decisions/{decision_id}/outcome")
def submit_outcome() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.get("/api/acer")
def get_acer_ledger(decision_type: str = Query(default="disease_intervention")) -> dict[str, Any]:
    if decision_type == crop_care.DECISION_TYPE:
        raise HTTPException(status_code=404, detail="Ledger not found.")
    with connect() as connection:
        acers = connection.execute(
            """SELECT r.*, a.name AS action_name
               FROM acer_records r
               JOIN actions a ON r.action_id = a.action_id
               WHERE r.decision_type = ?
               ORDER BY r.created_at DESC LIMIT 50""",
            (decision_type,),
        ).fetchall()
        relationships = connection.execute(
            """SELECT rel.*, a.name AS action_name
               FROM action_context_relationships rel
               JOIN actions a ON rel.action_id = a.action_id
               WHERE rel.decision_type = ?
               ORDER BY rel.updated_at DESC""",
            (decision_type,),
        ).fetchall()
        r_logs = connection.execute(
            """SELECT l.*, rel.context_signature, a.name AS action_name
               FROM relationship_update_logs l
               JOIN action_context_relationships rel ON l.relationship_id = rel.relationship_id
               JOIN actions a ON rel.action_id = a.action_id
               WHERE rel.decision_type = ?
               ORDER BY l.created_at DESC LIMIT 40""",
            (decision_type,),
        ).fetchall()
        erp_logs = connection.execute(
            """SELECT l.*, req.attribute_name, p.version AS erp_version
               FROM erp_update_logs l
               JOIN erp_requirements req ON l.erp_requirement_id = req.erp_requirement_id
               JOIN erp_profiles p ON req.erp_profile_id = p.erp_profile_id
               WHERE p.decision_type = ?
               ORDER BY l.created_at DESC LIMIT 40""",
            (decision_type,),
        ).fetchall()
        return {
            "acer_records": [dict(x) for x in acers],
            "relationships": [dict(x) for x in relationships],
            "relationship_update_logs": [dict(x) for x in r_logs],
            "erp_update_logs": [dict(x) for x in erp_logs],
        }


@app.post("/api/demo/closed-loop")
def execute_closed_loop_demo() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.post("/api/benchmarks/run")
def execute_benchmarks() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")


@app.get("/api/research/status")
def research_status(user: dict[str, Any] | None = Depends(current_user)) -> dict[str, Any]:
    # The old client only understands the retired V2 benchmark result shape.
    return {"enabled": False, "patent_api_available": PATENT_ENABLED and user is not None,
            "mode": "synthetic_research", "docs": "/docs" if PATENT_ENABLED else None}


@app.post("/api/research/benchmarks")
def execute_research_benchmark() -> None:
    raise HTTPException(410, detail="V2 adaptive endpoint retired. See /docs for the configured A0–A6 research API.")
