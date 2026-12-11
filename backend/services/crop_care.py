"""Farmer-owned plant checks, advice, and follow-up for a real cultivation powered by patent_v3 (A0–A5)."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from uuid import uuid4

from ml.plant_health import MODELS
from patent_v3 import reference as engine
from . import cultivation

DECISION_TYPE = "plant_health_followup"
PROFILE_ID = "plant_health_followup-v1"
OUTCOME_UNIT = "reported_helpfulness_0_50_100"
HELPFULNESS = {"helped": (100, "improved"), "partly": (50, "unchanged"), "did_not_help": (0, "worse")}

CASE_QUERY = """
    SELECT link.*, d.status, d.created_at, d.expected_outcome, d.decision_trace_json,
           a.name AS action_name, a.description AS action_description
    FROM cultivation_care_decisions link
    JOIN decisions d ON d.decision_id = link.decision_id
    LEFT JOIN actions a ON a.action_id = d.selected_action_id
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch_seconds(value: str | None, fallback: int) -> int:
    if not value:
        return fallback
    text = str(value).strip()
    try:
        if len(text) == 10 and text[4] == "-":
            return int(datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return fallback


def _build_crop_care_profile(crop: str) -> dict:
    crop_key = (crop or "tomato").strip().lower()
    return {
        "profile_id": PROFILE_ID,
        "scope": {
            "environment": "crop_care",
            "crop": crop_key,
            "metric": OUTCOME_UNIT,
            "grouping": "cultivation",
        },
        "metric": {
            "unit": OUTCOME_UNIT,
            "lower": 0,
            "upper": 100,
            "min_followup_seconds": 0,
            "max_followup_seconds": 365 * 86400,
            "method": "farmer_followup",
        },
        "sources": {
            "crop-care-note-v1": {"reliability": 0.85, "attributes": ["severity"], "scope_kind": "field"},
            "crop-care-photo-v1": {"reliability": 0.72, "attributes": ["severity", "photo_check"], "scope_kind": "field"},
            "crop-care-stage-v1": {"reliability": 0.90, "attributes": ["stage"], "scope_kind": "field"},
            "crop-care-safety-v1": {"reliability": 1.00, "attributes": ["protocol"], "scope_kind": "field"},
        },
        "quality_tiers": {"checked": 1.0, "incomplete": 0.5, "invalid": 0.0},
        "core": {
            "severity": {"weight": 0.80, "min_score": 0.45, "max_age": 30 * 86400},
            "protocol": {"weight": 0.20, "min_score": 0.80, "max_age": 30 * 86400},
        },
        "core_threshold": 0.65,
        "optional": {
            "photo_check": {"weight": 1.00, "max_age": 30 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        },
        "optional_threshold": 0.40,
        "optional_min_count": 1,
        "geometry": {
            "reference": ["severity"],
            "base_weights": {"severity": 0.70, "photo_check": 0.30},
            "eta": 0.35,
            "sigma": 0.35,
            "sigma_ref": 0.35,
            "radius": 0.80,
            "k": 30,
            "min_weight": 1.0,
            "min_groups": 3,
            "group_cap": 1.0,
            "prior_strength": 2.0,
            "min_prior_groups": 3,
            "illustrative_prior": 55.0,
        },
        "acquisition": {
            "budget": 0.15,
            "max_calls": 2,
            "deadline_seconds": 30,
            "cost_coefficient": 0.10,
            "floor_enter": 0.10,
            "floor_exit": 0.05,
        },
        "actions": [
            {
                "id": f"{DECISION_TYPE}-watch",
                "version": 1,
                "path": "basic",
                "name": "Check the same plant again",
                "description": (
                    "Take another look at the same plant and record whether the signs change. "
                    "Ask for local advice if they spread."
                ),
                "symptom_trends": ["steady"],
                "requires": [],
                "prior_score": 60.0,
                "risk": 0.0,
                "action_cost": 0.01,
            },
            {
                "id": f"{DECISION_TYPE}-ask",
                "version": 1,
                "path": "basic",
                "name": "Ask a local crop adviser",
                "description": (
                    "Show a local crop adviser your photo or notes and ask them to check the plant "
                    "before you choose a treatment."
                ),
                "symptom_trends": ["steady", "spreading", "uncertain"],
                "requires": [],
                "prior_score": 50.0,
                "risk": 0.0,
                "action_cost": 0.02,
            },
        ],
        "decision": {
            "reserve": 0.20,
            "action_cost_coefficient": 0.25,
            "risk_coefficient": 0.25,
            "uncertainty_coefficient": 0.05,
        },
        "cnda": {
            "pair": ["photo_check"],
            "candidates": ["photo_check"],
            "min_groups": 3,
            "min_weight": 1.5,
            "min_abs_rho": 0.35,
            "min_variance": 0.0001,
            "min_coverage": 0.75,
            "alpha_family": 0.05,
            "confirmation_comparisons": 1,
            "max_promotions_per_epoch": 2,
            "information_gain_margin": 0.01,
            "policy_gain_margin": 0.01,
            "outcome_noninferiority_margin": 0.03,
            "min_observations": 6,
        },
        "transfer": {
            "step": 0.04,
            "epoch_total_variation": 0.12,
            "lower": 0.10,
            "upper": 1.00,
        },
    }


def _register_profile(db: sqlite3.Connection) -> None:
    """Keep legacy metadata rows synchronized for relational foreign-key compatibility without runtime V2 logic."""
    profile = _build_crop_care_profile("tomato")
    db.execute(
        """INSERT OR IGNORE INTO decision_types
           (decision_type, display_name, description, sufficiency_threshold) VALUES (?, ?, ?, 0.65)""",
        (DECISION_TYPE, "Plant follow-up", "Choose a practical next step after a field observation."),
    )
    db.execute(
        """INSERT OR IGNORE INTO erp_profiles
           (erp_profile_id, decision_type, version, sufficiency_threshold, inclusion_floor, is_active, created_by)
           VALUES (?, ?, 1, 0.65, 0.10, 1, 'patent_v3')""",
        (PROFILE_ID, DECISION_TYPE),
    )
    for act in profile["actions"]:
        db.execute(
            """INSERT OR IGNORE INTO actions
               (action_id, decision_type, name, description, expected_global_outcome, default_risk, estimated_cost,
                applicability_rules_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                act["id"],
                DECISION_TYPE,
                act["name"],
                act["description"],
                act["prior_score"],
                act["risk"],
                act["action_cost"],
                json.dumps({"symptom_trends": act["symptom_trends"]}),
            ),
        )


def _active(db: sqlite3.Connection, cultivation_id: str, owner: str):
    row = cultivation._owned_cultivation(db, cultivation_id, owner)
    if row["status"] != "active":
        raise cultivation.CultivationError(409, "This season is closed.")
    return row


def check_photo_crop(db: sqlite3.Connection, *, cultivation_id: str, owner: str, crop: str):
    row = _active(db, cultivation_id, owner)
    name = row["crop_name"].strip().casefold()
    aliases = {"eggplant": "brinjal", "chili": "chilli"}
    if crop not in MODELS or (aliases.get(name, name) not in (crop, MODELS[crop][0].casefold())):
        raise cultivation.CultivationError(422, "Choose the crop recorded for this planting.")


def save_photo(db: sqlite3.Connection, *, cultivation_id: str, owner: str, crop: str, result: dict) -> dict:
    db.execute("BEGIN IMMEDIATE")
    check_photo_crop(db, cultivation_id=cultivation_id, owner=owner, crop=crop)
    check_id = str(uuid4())
    checked_at = _now_iso()
    db.execute(
        "INSERT INTO cultivation_photo_checks VALUES (?, ?, ?, ?)",
        (check_id, cultivation_id, json.dumps(result), checked_at),
    )
    return {**result, "check_id": check_id, "checked_at": checked_at}


def _case(row) -> dict:
    trace = json.loads(row["decision_trace_json"])
    return {
        "id": row["decision_id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "action": row["action_name"],
        "description": row["action_description"],
        "alternatives": [
            candidate["name"] for candidate in trace.get("candidates", [])
            if candidate["feasible"] and candidate["name"] != row["action_name"]
        ],
        "work_recorded": row["work_event_id"] is not None,
        "feedback": json.loads(row["outcome_json"]) if row["outcome_json"] else None,
    }


def get_care(db: sqlite3.Connection, *, cultivation_id: str, owner: str) -> dict:
    cultivation._owned_cultivation(db, cultivation_id, owner)
    return {
        "photo_checks": [
            {**json.loads(row["result_json"]), "check_id": row["check_id"], "checked_at": row["checked_at"]}
            for row in db.execute(
                """SELECT * FROM cultivation_photo_checks WHERE cultivation_id = ?
                   ORDER BY checked_at DESC LIMIT 20""", (cultivation_id,)
            )
        ],
        "decisions": [
            _case(row) for row in db.execute(
                CASE_QUERY + " WHERE link.cultivation_id = ? ORDER BY d.created_at DESC, d.rowid DESC LIMIT 20",
                (cultivation_id,),
            )
        ],
    }


def _build_evidence(
    db: sqlite3.Connection,
    cultivation_id: str,
    observation_id: str | None,
    photo_id: str | None,
    now_ts: int,
    watermark: int,
) -> tuple[list[engine.Evidence], float | None]:
    items: list[engine.Evidence] = [
        engine.Evidence(
            id=f"care-safety-{uuid4().hex[:8]}",
            attribute="protocol",
            value=True,
            unit="boolean",
            source="crop-care-safety-v1",
            source_version="1.0",
            tier="checked",
            scope=cultivation_id,
            observed_at=now_ts,
            available_at=now_ts,
            available_seq=watermark,
        )
    ]
    observed_severity: float | None = None

    if observation_id:
        row = db.execute(
            """SELECT memo, happened_on FROM cultivation_events
               WHERE event_id = ? AND cultivation_id = ? AND kind = 'observation'""",
            (observation_id, cultivation_id),
        ).fetchone()
        if row is None:
            raise cultivation.CultivationError(422, "Choose an observation saved for this planting.")
        obs_ts = min(_epoch_seconds(row["happened_on"], now_ts), now_ts)
        observed_severity = 50.0
        items.append(
            engine.Evidence(
                id=f"care-note-{uuid4().hex[:8]}",
                attribute="severity",
                value=observed_severity,
                unit="percent",
                source="crop-care-note-v1",
                source_version="1.0",
                tier="checked",
                scope=cultivation_id,
                observed_at=obs_ts,
                available_at=now_ts,
                available_seq=watermark,
            )
        )

    if photo_id:
        row = db.execute(
            "SELECT * FROM cultivation_photo_checks WHERE check_id = ? AND cultivation_id = ?",
            (photo_id, cultivation_id),
        ).fetchone()
        if row is None:
            raise cultivation.CultivationError(422, "Choose a photo check saved for this planting.")
        result = json.loads(row["result_json"])
        if result.get("status") != "unclear":
            photo_ts = min(_epoch_seconds(row["checked_at"], now_ts), now_ts)
            findings = result.get("findings") or []
            if result.get("status") == "healthy_appearance":
                sev_pct = 5.0
                conf = 0.90
            elif findings:
                top_score = float(findings[0].get("score", 0.70))
                sev_pct = round(min(95.0, max(25.0, top_score * 80.0)), 1)
                conf = min(1.0, max(0.50, top_score))
            else:
                sev_pct = 45.0
                conf = 0.75
            items.append(
                engine.Evidence(
                    id=f"care-photo-opt-{uuid4().hex[:8]}",
                    attribute="photo_check",
                    value=conf,
                    unit="fraction",
                    source="crop-care-photo-v1",
                    source_version="1.0",
                    tier="checked",
                    scope=cultivation_id,
                    observed_at=photo_ts,
                    available_at=now_ts,
                    available_seq=watermark,
                    model_confidence=conf,
                )
            )
            if not observation_id:
                observed_severity = sev_pct
                items.append(
                    engine.Evidence(
                        id=f"care-photo-sev-{uuid4().hex[:8]}",
                        attribute="severity",
                        value=sev_pct,
                        unit="percent",
                        source="crop-care-photo-v1",
                        source_version="1.0",
                        tier="checked",
                        scope=cultivation_id,
                        observed_at=photo_ts,
                        available_at=now_ts,
                        available_seq=watermark,
                        model_confidence=conf,
                    )
                )

    return items, observed_severity


def _historical_cases(db: sqlite3.Connection, owner: str, crop: str, profile: dict) -> tuple[engine.Case, ...]:
    rows = db.execute(
        """SELECT a.acer_id, a.decision_id, a.action_id, a.observed_outcome, a.deviation, a.outcome_confidence,
                  d.context_json, link.cultivation_id, a.rowid AS seq_id
           FROM acer_records a
           JOIN decisions d ON d.decision_id = a.decision_id
           JOIN cultivation_care_decisions link ON link.decision_id = d.decision_id
           JOIN cultivations c ON c.cultivation_id = link.cultivation_id
           JOIN fields f ON f.field_id = c.field_id
           JOIN farms fm ON fm.farm_id = f.farm_id
           WHERE d.decision_type = ? AND fm.owner_id = ?
           ORDER BY a.rowid ASC""",
        (DECISION_TYPE, owner),
    ).fetchall()
    cases: list[engine.Case] = []
    crop_key = crop.strip().lower()
    for row in rows:
        ctx_raw = json.loads(row["context_json"] or "{}")
        pt = (PROFILE_ID, owner, crop_key, row["action_id"], 1, OUTCOME_UNIT)
        cases.append(
            engine.Case(
                episode=row["decision_id"],
                revision=1,
                seq=int(row["seq_id"]),
                group=f"cult:{row['cultivation_id']}",
                partition=pt,
                context=tuple(sorted((str(k), v) for k, v in ctx_raw.get("a2_context", []))),
                y=float(row["observed_outcome"]),
                residual_ref=float(ctx_raw["deviation_ref"]) if ctx_raw.get("deviation_ref") is not None else float(row["deviation"]),
                eligible=row["observed_outcome"] is not None and float(row["outcome_confidence"] or 0.0) > 0,
                quality=float(row["outcome_confidence"] or 0.9),
            )
        )
    return tuple(cases)


def request_advice(db: sqlite3.Connection, *, cultivation_id: str, owner: str, key: str, observation_id, photo_id, symptom_trend: str) -> dict:
    db.execute("BEGIN IMMEDIATE")
    planting = _active(db, cultivation_id, owner) if cultivation._owned_cultivation(db, cultivation_id, owner)["status"] == "active" else cultivation._owned_cultivation(db, cultivation_id, owner)
    digest = cultivation._digest(observation_id, photo_id, symptom_trend)
    previous = db.execute(
        CASE_QUERY + " WHERE link.cultivation_id = ? AND link.request_key = ?", (cultivation_id, key)
    ).fetchone()
    if previous:
        if previous["request_digest"] != digest:
            raise cultivation.CultivationError(409, "That request was already used for different evidence.")
        return _case(previous)
    if planting["status"] != "active":
        raise cultivation.CultivationError(409, "This season is closed.")

    field = db.execute("SELECT farm_id FROM fields WHERE field_id = ?", (planting["field_id"],)).fetchone()
    stage_row = db.execute(
        """SELECT stage FROM cultivation_events WHERE cultivation_id = ? AND kind = 'stage'
           ORDER BY happened_on DESC, rowid DESC LIMIT 1""", (cultivation_id,)
    ).fetchone()

    _register_profile(db)
    profile = _build_crop_care_profile(planting["crop_name"])
    now_ts = int(time.time())
    seq_row = db.execute("SELECT COALESCE(MAX(rowid), 0) FROM decisions").fetchone()
    watermark = int(seq_row[0]) + 1

    scope_ctx = engine.EvidenceContext(
        field=cultivation_id,
        zone=planting["field_id"],
        cutoff=now_ts,
        watermark=watermark,
        target_at=now_ts,
    )
    weights = {k: float(v["weight"]) for k, v in profile["optional"].items()}
    erp = engine.ERP(1, tuple(sorted(weights.items())), frozenset(weights.keys()), 0.0, 0)

    evidence, _ = _build_evidence(db, cultivation_id, observation_id, photo_id, now_ts, watermark)
    trace = engine.a1_replay(tuple(evidence), (), scope_ctx, erp, 0.0, profile)
    facts = dict(trace.selected_facts)
    query_ctx = engine.a2_context(facts, trace.readiness, profile)

    history = _historical_cases(db, owner, planting["crop_name"], profile)
    decision_id = str(uuid4())
    candidates_trace: list[dict] = []
    ranked: list[tuple[float, float, float, str, float, float | None, float | None]] = []

    if trace.readiness.pathway != "defer" and query_ctx:
        core_ctx = tuple((name, dict(query_ctx)[name]) for name in profile["geometry"]["reference"])
        for action in profile["actions"]:
            feasible = symptom_trend in action["symptom_trends"]
            if not feasible:
                candidates_trace.append({
                    "action_id": action["id"],
                    "name": action["name"],
                    "feasible": False,
                    "reason": "symptom_trend_mismatch",
                })
                continue
            pt = (PROFILE_ID, owner, planting["crop_name"].strip().lower(), action["id"], action["version"], OUTCOME_UNIT)
            emp_prior = engine.a3_prior(history, watermark, pt, profile)
            prior_val = emp_prior if emp_prior is not None else float(action["prior_score"])
            est_live = engine.a3_estimate(query_ctx, history, watermark, pt, weights, prior_val, profile, mode="adie")
            est_ref = engine.a3_estimate(core_ctx, history, watermark, pt, {}, prior_val, profile, mode="reference")
            terms = engine.a3_candidate_score(action, est_live, profile)
            if terms is None or terms["score"] < profile["decision"]["reserve"]:
                candidates_trace.append({
                    "action_id": action["id"],
                    "name": action["name"],
                    "feasible": False,
                    "reason": "below_reserve_or_unestimated",
                })
                continue
            candidates_trace.append({
                "action_id": action["id"],
                "name": action["name"],
                "feasible": True,
                "score": terms["score"],
                "expected_live": est_live.mean,
                "expected_ref": est_ref.mean,
            })
            ranked.append((
                -terms["score"],
                action["risk"],
                action["action_cost"],
                action["id"],
                terms["score"],
                est_live.mean,
                est_ref.mean,
            ))

    chosen_row = min(ranked) if ranked else None
    status = "recommended" if chosen_row is not None else "insufficient_evidence"
    selected_action_id = chosen_row[3] if chosen_row is not None else None
    expected_live = float(chosen_row[5]) if chosen_row is not None and chosen_row[5] is not None else 0.0
    expected_ref = float(chosen_row[6]) if chosen_row is not None and chosen_row[6] is not None else None
    final_score = float(chosen_row[4]) if chosen_row is not None else 0.0

    context_payload = {
        "crop": planting["crop_name"],
        "cultivation_id": cultivation_id,
        "symptom_trend": symptom_trend,
        **({"crop_stage": stage_row["stage"]} if stage_row else {}),
        "a2_context": [[k, v] for k, v in query_ctx],
        "history_cutoff": watermark,
        "decided_at": now_ts,
        "expected_ref": expected_ref,
        "erp_version": erp.version,
        "engine": "patent_v3",
    }
    trace_payload = {
        "engine": "patent_v3",
        "pathway": trace.readiness.pathway,
        "core_score": trace.readiness.core_score,
        "optional_score": trace.readiness.optional_score,
        "missing_core": list(trace.readiness.missing_core),
        "candidates": candidates_trace,
        "expected_live": expected_live,
        "expected_ref": expected_ref,
    }
    created_at = _now_iso()
    db.execute(
        """INSERT INTO decisions
           (decision_id, farm_id, field_id, decision_type, erp_profile_id, status, context_json,
            constraints_json, evidence_sufficiency_score, required_evidence_satisfied, decision_ready,
            selected_action_id, expected_outcome, expected_outcome_unit, decision_trace_json,
            created_at, decided_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            decision_id,
            field["farm_id"],
            planting["field_id"],
            DECISION_TYPE,
            PROFILE_ID,
            status,
            json.dumps(context_payload, sort_keys=True),
            float(trace.readiness.core_score),
            1 if trace.readiness.pathway != "defer" else 0,
            1 if chosen_row is not None else 0,
            selected_action_id,
            expected_live,
            OUTCOME_UNIT,
            json.dumps(trace_payload, sort_keys=True),
            created_at,
            created_at if chosen_row is not None else None,
            created_at,
        ),
    )
    db.execute(
        """INSERT INTO cultivation_care_decisions
           (decision_id, cultivation_id, request_key, request_digest, observation_event_id, photo_check_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (decision_id, cultivation_id, key, digest, observation_id, photo_id),
    )
    return _case(db.execute(CASE_QUERY + " WHERE link.decision_id = ?", (decision_id,)).fetchone())


def _case_for_write(db: sqlite3.Connection, cultivation_id: str, owner: str, decision_id: str):
    planting = cultivation._owned_cultivation(db, cultivation_id, owner)
    row = db.execute(
        CASE_QUERY + " WHERE link.cultivation_id = ? AND link.decision_id = ?", (cultivation_id, decision_id)
    ).fetchone()
    if row is None:
        raise cultivation.CultivationError(404, "Advice was not found for this planting.")
    return planting, row


def _write_diary(db: sqlite3.Connection, owner: str, planting, kind: str, note: str, related=None):
    key = str(uuid4())
    cultivation.add_event(
        db, owner=owner, cultivation_id=planting["cultivation_id"], key=key, kind=kind,
        happened_on=datetime.now(cultivation._timezone(planting["timezone"])).date(),
        memo=note, stage=None, task_id=None, related_event_id=related, begin_transaction=False,
    )
    return db.execute(
        "SELECT event_id FROM cultivation_events WHERE cultivation_id = ? AND event_key = ?",
        (planting["cultivation_id"], key),
    ).fetchone()["event_id"]


def confirm_work(db: sqlite3.Connection, *, cultivation_id: str, owner: str, decision_id: str) -> dict:
    db.execute("BEGIN IMMEDIATE")
    planting, row = _case_for_write(db, cultivation_id, owner, decision_id)
    if row["work_event_id"]:
        return _case(row)
    if planting["status"] != "active":
        raise cultivation.CultivationError(409, "This season is closed.")
    if row["status"] != "recommended":
        raise cultivation.CultivationError(409, "There is no action to record for this advice.")
    event_id = _write_diary(db, owner, planting, "intervention", row["action_name"])
    db.execute("UPDATE cultivation_care_decisions SET work_event_id = ? WHERE decision_id = ?", (event_id, decision_id))
    return _case(db.execute(CASE_QUERY + " WHERE link.decision_id = ?", (decision_id,)).fetchone())


def save_feedback(db: sqlite3.Connection, *, cultivation_id: str, owner: str, decision_id: str, key: str, helpfulness: str, note: str) -> dict:
    db.execute("BEGIN IMMEDIATE")
    planting, row = _case_for_write(db, cultivation_id, owner, decision_id)
    digest = cultivation._digest(helpfulness, note)
    if row["outcome_event_id"]:
        if row["outcome_request_key"] == key and row["outcome_request_digest"] == digest:
            return _case(row)
        raise cultivation.CultivationError(409, "A follow-up has already been saved for this advice.")
    if planting["status"] != "active":
        raise cultivation.CultivationError(409, "This season is closed.")
    if not row["work_event_id"] or row["status"] != "recommended":
        raise cultivation.CultivationError(409, "Confirm you completed the suggested step first.")

    observed, obs_status = HELPFULNESS[helpfulness]
    label = {"helped": "The step helped.", "partly": "The step partly helped.", "did_not_help": "The step did not help."}[helpfulness]
    event_id = _write_diary(db, owner, planting, "outcome", f"{label} {note}".strip(), row["work_event_id"])

    dec_row = db.execute("SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)).fetchone()
    ctx_raw = json.loads(dec_row["context_json"] or "{}")
    profile = _build_crop_care_profile(planting["crop_name"])
    weights = {k: float(v["weight"]) for k, v in profile["optional"].items()}
    erp = engine.ERP(int(ctx_raw.get("erp_version", 1)), tuple(sorted(weights.items())), frozenset(weights.keys()), 0.0, 0)

    pt = (PROFILE_ID, owner, planting["crop_name"].strip().lower(), dec_row["selected_action_id"], 1, OUTCOME_UNIT)
    decided_ts = int(ctx_raw.get("decided_at", int(time.time())))
    now_ts = max(int(time.time()), decided_ts)
    dec_obj = engine.Decision(
        id=decision_id,
        partition=pt,
        scope=owner,
        group=f"cult:{cultivation_id}",
        context=tuple((str(k), v) for k, v in ctx_raw.get("a2_context", [])),
        history_cutoff=int(ctx_raw.get("history_cutoff", 0)),
        decided_at=decided_ts,
        erp_version=erp.version,
        metric_version=OUTCOME_UNIT,
        expected_live=float(dec_row["expected_outcome"]),
        expected_ref=float(ctx_raw["expected_ref"]) if ctx_raw.get("expected_ref") is not None else float(dec_row["expected_outcome"]),
    )
    exec_obj = engine.Execution(
        id=row["work_event_id"],
        decision_id=decision_id,
        status="performed",
        action_id=dec_row["selected_action_id"],
        action_version=1,
        executed_at=decided_ts,
        comparable=True,
    )
    out_obj = engine.Outcome(
        id=event_id,
        execution_id=row["work_event_id"],
        metric_version=OUTCOME_UNIT,
        revision=1,
        measured_at=now_ts,
        y=float(observed),
        unit=OUTCOME_UNIT,
        method="farmer_followup",
        permission=True,
        quality=0.90,
        q_meas=0.90,
        q_comp=1.0,
        q_exec=1.0,
    )
    ledger = engine.OfflineLedger()
    seq_now = max(dec_obj.history_cutoff + 1, int(db.execute("SELECT COALESCE(MAX(rowid), 0) + 1 FROM acer_records").fetchone()[0]))
    acer_obj = ledger.a4_record(key, dec_obj, exec_obj, out_obj, now_ts, seq_now, profile)

    cnda_status = "insufficient_sample_support"
    if acer_obj.eligible and acer_obj.deviation_ref is not None and query_ctx_present(dec_obj.context):
        all_cases = _historical_cases(db, owner, planting["crop_name"], profile)
        anchor = engine.Case(
            episode=exec_obj.id,
            revision=1,
            seq=seq_now,
            group=dec_obj.group,
            partition=pt,
            context=dec_obj.context,
            y=float(observed),
            residual_ref=acer_obj.deviation_ref,
            eligible=True,
            quality=out_obj.quality,
        )
        results, receiver, _, _ = engine.a5_screen_all(anchor, all_cases, erp, profile)
        if receiver and results[receiver].supported:
            cnda_status = "attributed_pending_confirmation"

    acer_id = str(uuid4())
    db.execute(
        """INSERT INTO acer_records
           (acer_id, decision_id, action_id, decision_type, context_json, expected_outcome,
            observed_outcome, deviation, outcome_unit, evidence_sufficiency_score,
            outcome_confidence, eligible_for_adaptation, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            acer_id,
            decision_id,
            dec_row["selected_action_id"],
            DECISION_TYPE,
            json.dumps({"a2_context": [list(x) for x in dec_obj.context], "status": obs_status, "note": note.strip()}, sort_keys=True),
            float(dec_row["expected_outcome"]),
            float(observed),
            float(acer_obj.deviation_live) if acer_obj.deviation_live is not None else float(observed) - float(dec_row["expected_outcome"]),
            OUTCOME_UNIT,
            float(dec_row["evidence_sufficiency_score"] or 0.8),
            out_obj.quality,
            1 if acer_obj.eligible else 0,
            _now_iso(),
        ),
    )

    summary = {
        "helpfulness": helpfulness,
        "outcome_kind": "qualitative_farmer_helpfulness",
        "is_physical_measurement": False,
        "relationship_updated": bool(acer_obj.eligible),
        "cnda_status": cnda_status,
    }
    db.execute(
        """UPDATE cultivation_care_decisions
           SET outcome_event_id = ?, outcome_request_key = ?, outcome_request_digest = ?, outcome_json = ?
           WHERE decision_id = ?""",
        (event_id, key, digest, json.dumps(summary), decision_id),
    )
    return _case(db.execute(CASE_QUERY + " WHERE link.decision_id = ?", (decision_id,)).fetchone())


def query_ctx_present(ctx: tuple) -> bool:
    return bool(ctx)


def get_activity(db: sqlite3.Connection, *, owner: str) -> dict:
    counts = db.execute(
        """SELECT COUNT(*) AS checks, COUNT(a.acer_id) AS followups,
                  COUNT(CASE WHEN d.status = 'insufficient_evidence' THEN 1 END) AS needs_more_information,
                  AVG(ABS(a.observed_outcome - a.expected_outcome)) AS prediction_error,
                  AVG(ABS(a.observed_outcome - action.expected_global_outcome)) AS fixed_prior_error
           FROM cultivation_care_decisions link
           JOIN cultivations c USING (cultivation_id) JOIN fields f USING (field_id) JOIN farms USING (farm_id)
           JOIN decisions d ON d.decision_id = link.decision_id
           LEFT JOIN acer_records a ON a.decision_id = d.decision_id
           LEFT JOIN actions action ON action.action_id = d.selected_action_id
           WHERE farms.owner_id = ?""", (owner,)
    ).fetchone()
    photos = db.execute(
        """SELECT COUNT(*) FROM cultivation_photo_checks
           JOIN cultivations USING (cultivation_id) JOIN fields USING (field_id) JOIN farms USING (farm_id)
           WHERE farms.owner_id = ?""", (owner,)
    ).fetchone()[0]
    return {**dict(counts), "photos": photos}
