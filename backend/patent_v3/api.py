"""Opt-in FastAPI entry point for AgroNexus's isolated patent backend."""

from contextlib import asynccontextmanager
from pathlib import Path
import os
import sqlite3
from contextlib import closing
from secrets import compare_digest
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import service
from .store import Store, active, get, records, versions, watermark

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._:-]+$")]
Time = Annotated[int, Field(ge=0, le=4_102_444_800)]
Ratio = Annotated[float, Field(ge=0, le=1)]
Score = Annotated[float, Field(ge=0, le=100)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Evidence(Payload):
    id: Identifier
    attribute: Identifier
    value: float | int | str | bool
    unit: Identifier
    source: Identifier
    source_version: Identifier
    tier: Literal["checked", "incomplete", "invalid"]
    scope: Identifier
    observed_at: Time
    available_at: Time
    distance_km: Annotated[float, Field(ge=0)] | None = None
    forecast_from: Time | None = None
    forecast_until: Time | None = None
    latitude: Annotated[float, Field(ge=-90, le=90)] | None = None
    longitude: Annotated[float, Field(ge=-180, le=180)] | None = None
    model_confidence: Ratio | None = None
    payload_bytes: Annotated[int, Field(ge=0)] = 0


class Delivery(Payload):
    id: Identifier
    gains: dict[Identifier, Ratio]
    cost: Annotated[float, Field(gt=0, le=1)]
    seconds: Annotated[int, Field(ge=0, le=3600)]
    evidence: list[Evidence] = Field(max_length=30)
    bytes_estimate: Annotated[int, Field(ge=0)] = 0
    cached: bool = False
    failed: bool = False


class Decision(Payload):
    field: Identifier
    zone: Identifier
    group: Identifier
    decided_at: Time
    evidence_cutoff: Time
    target_at: Time
    evidence: list[Evidence] = Field(max_length=150)
    deliveries: list[Delivery] = Field(default_factory=list, max_length=20)
    audit_evidence: list[Evidence] = Field(default_factory=list, max_length=150)
    initial_cost: Ratio = 0
    latitude: Annotated[float, Field(ge=-90, le=90)] | None = None
    longitude: Annotated[float, Field(ge=-180, le=180)] | None = None
    audit_sample_rate: Ratio = 0.25


class DevelopmentCase(Payload):
    id: Identifier
    group: Identifier
    action: Identifier
    context: dict[Identifier, float | str]
    outcome: Score


class Development(Payload):
    cases: list[DevelopmentCase] = Field(min_length=1, max_length=5000)


class Execution(Payload):
    decision_id: Identifier
    status: Literal["performed", "not_performed", "unknown"]
    action_id: Identifier
    action_version: Annotated[int, Field(gt=0)]
    executed_at: Time
    comparable: bool


class Outcome(Payload):
    id: Identifier
    execution_id: Identifier
    metric_version: Identifier
    revision: Annotated[int, Field(gt=0)]
    measured_at: Time
    y: Score | None
    unit: Literal["percent"]
    method: Identifier
    permission: bool
    quality: Ratio = 1
    available_at: Time
    q_meas: Ratio | None = None
    q_comp: Ratio | None = None
    q_exec: Ratio | None = None


class RollbackRequest(Payload):
    expected_parent: Annotated[int, Field(gt=0)]
    target_version: Annotated[int, Field(gt=0)]
    reason: str = Field(min_length=3, max_length=400)


class Attribution(Payload):
    anchor: Identifier
    discovery_start: Time
    discovery_end: Time


class ConfirmationPair(Payload):
    group: Identifier
    time: Time
    action_id: Identifier
    action_version: Annotated[int, Field(gt=0)]
    outcome: Score
    parent_prediction: Score
    candidate_prediction: Score
    parent_cost: Ratio
    candidate_cost: Ratio


class Evaluation(Payload):
    outcome: Score
    action_cost: Ratio
    evidence_cost: Ratio
    risk: Ratio
    available: bool
    prediction: Score | None = None
    hard_violations: Annotated[int, Field(ge=0)] = 0


class PromotionCase(Payload):
    group: Identifier
    time: Time
    parent: Evaluation
    candidate: Evaluation


class ERPShape(Payload):
    version: Annotated[int, Field(gt=0)]
    weights: list[list[Identifier | Ratio]] = Field(min_length=1, max_length=100)
    included: list[Identifier] = Field(max_length=100)
    spent: Ratio
    promotions: Annotated[int, Field(ge=0)]


class Promotion(Payload):
    attribution: Identifier
    tested_candidate: ERPShape
    confirmation: list[ConfirmationPair] = Field(min_length=1, max_length=5000)
    promotion: list[PromotionCase] = Field(min_length=1, max_length=5000)


def make_app(database_path: str | Path | None = None, token: str | None = None):
    @asynccontextmanager
    async def start(_host_app):
        secret = token or os.getenv("AGRONEXUS_PATENT_TOKEN")
        path = database_path or os.getenv("AGRONEXUS_PATENT_DB")
        if not secret or len(secret) < 24 or path is None:
            raise RuntimeError("Set AGRONEXUS_PATENT_TOKEN (at least 24 characters) and AGRONEXUS_PATENT_DB")
        if str(path) != ":memory:" and Path(path).name.lower() in {"agronexus.db", "agronexus.sqlite", "agronexus.sqlite3"}:
            raise RuntimeError("Use a separate database; do not point the research workflow at the live app DB")
        if str(path) != ":memory:" and Path(path).is_file():
            with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as inspect:
                tables = {row[0] for row in inspect.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )}
                if tables - {"patent_events", "patent_event_links", "patent_profile_versions", "patent_active_profiles"}:
                    raise RuntimeError("Refusing to initialize a research schema in a database with unrelated tables")
        with Store(path) as db:
            app.state.db = db
            app.state.token = secret.encode()
            yield

    app = FastAPI(title="AgroNexus patent workflow — synthetic research", lifespan=start)

    def require_token(request: Request, authorization: Annotated[str | None, Header()] = None):
        prefix, _, raw = (authorization or "").partition(" ")
        if prefix.lower() != "bearer" or not compare_digest(raw.encode(), app.state.token):
            raise HTTPException(401, "Invalid operator token")

    def store(request: Request, _: Annotated[None, Depends(require_token)]) -> Store:
        return app.state.db

    def run(func, db, scope, key, body):
        try:
            return func(db, scope, key, body.model_dump(mode="json"))
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            detail = str(exc)
            if "conflict" in detail or "already recorded" in detail or "stale_parent" in detail:
                raise HTTPException(409, detail) from None
            raise HTTPException(422, detail) from None

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": "simulation-only"}

    @app.get("/patent/v3/{scope}/profile")
    def get_profile(scope: Identifier, db: Store = Depends(store)):
        p = service.profile()
        with db.read() as cx:
            idx_rows = records(cx, scope, "index_snapshot")
            return {"configuration": p, "active": active(cx, scope, p["profile_id"]),
                    "versions": versions(cx, scope, p["profile_id"]), "watermark": watermark(cx, scope),
                    "latest_index": idx_rows[-1]["payload"] if idx_rows else None}

    @app.post("/patent/v3/{scope}/development")
    def seed(scope: Identifier, body: Development, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
             db: Store = Depends(store)):
        return run(service.seed_development, db, scope, key, body)

    @app.post("/patent/v3/{scope}/decisions")
    def decisions(scope: Identifier, body: Decision, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                  db: Store = Depends(store)):
        return run(service.decision, db, scope, key, body)

    @app.post("/patent/v3/{scope}/executions")
    def executions(scope: Identifier, body: Execution, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                   db: Store = Depends(store)):
        return run(service.execution, db, scope, key, body)

    @app.post("/patent/v3/{scope}/outcomes")
    def outcomes(scope: Identifier, body: Outcome, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                 db: Store = Depends(store)):
        return run(service.outcome, db, scope, key, body)

    @app.post("/patent/v3/{scope}/attributions")
    def attributions(scope: Identifier, body: Attribution, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                      db: Store = Depends(store)):
        return run(service.attribution, db, scope, key, body)

    @app.get("/patent/v3/{scope}/attributions/{attribution}/candidate")
    def candidate(scope: Identifier, attribution: Identifier, db: Store = Depends(store)):
        try:
            return service.candidate_erp(db, scope, attribution)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/patent/v3/{scope}/promotions")
    def promotions(scope: Identifier, body: Promotion, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                   db: Store = Depends(store)):
        return run(service.promotion, db, scope, key, body)

    @app.post("/patent/v3/{scope}/profile/rollback")
    def rollback(scope: Identifier, body: RollbackRequest, key: Annotated[Identifier, Header(alias="Idempotency-Key")],
                 db: Store = Depends(store)):
        return run(service.rollback_erp, db, scope, key, body)

    @app.get("/patent/v3/{scope}/history/{kind}")
    def history(scope: Identifier, kind: Literal["decision", "execution", "observation", "acer", "attribution", "promotion", "rollback", "index_snapshot"],
                db: Store = Depends(store), cutoff: int | None = None):
        if cutoff is not None and cutoff < 0:
            raise HTTPException(422, "Cutoff must be nonnegative")
        with db.read() as cx:
            return records(cx, scope, kind, cutoff)

    @app.get("/patent/v3/{scope}/history/{kind}/{ident}")
    def event(scope: Identifier, kind: Literal["decision", "execution", "observation", "acer", "attribution", "promotion", "rollback", "index_snapshot"],
              ident: Identifier, db: Store = Depends(store)):
        with db.read() as cx:
            result = get(cx, scope, kind, ident)
        if result is None:
            raise HTTPException(404, "Unknown event in this scope")
        return result

    return app


app = make_app()
