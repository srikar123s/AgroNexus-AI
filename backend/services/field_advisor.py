"""Farmer-friendly adaptive Field Advisor powered by the verified evidence and outcome engine.

Connects live weather, soil, ML plant-health checks, local agronomic guidance, and
persistent cultivation records while presenting all explanations in plain language.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import sqlite3
import time
from uuid import uuid4

from patent_v3 import reference as engine
from services import cultivation
from services.evidence_providers import lookup_soil_and_weather_evidence, retrieve_dct_rag_evidence
from services.weather import get_weather, get_weather_for_location

FOCUS_LABELS = {
    "crop_protection": "Leaf and crop care",
    "irrigation_timing": "Watering timing",
    "nutrient_care": "Soil and nutrient care",
}

ATTRIBUTE_LABELS = {
    "stage": "Crop growth stage",
    "severity": "Plant condition",
    "protocol": "Field and crop safety check",
    "rain": "Rain forecast",
    "humidity": "Air humidity",
    "soil_moisture": "Soil moisture and fertility",
}

STAGE_MAP = {
    "preparation": "vegetative",
    "nursery": "vegetative",
    "seedling": "vegetative",
    "vegetative": "vegetative",
    "flowering": "flowering",
    "fruiting": "fruiting",
    "boll_formation": "fruiting",
    "panicle_initiation": "flowering",
    "bulb_formation": "fruiting",
    "pegging": "fruiting",
    "maturity": "fruiting",
    "harvest": "fruiting",
}

SEVERITY_TO_PERCENT = {
    "none": 5.0,
    "low": 20.0,
    "moderate": 50.0,
    "medium": 50.0,
    "high": 85.0,
    "severe": 95.0,
}

ACTION_DETAILS = {
    "crop_protection": [
        {
            "id": "watch_and_recheck",
            "version": 1,
            "path": "basic",
            "title": "Keep watching the crop",
            "summary": "Check the same plants again in 2 to 3 days and note whether the spots or signs spread.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": [],
            "max_severity": 0.65,
            "action_cost": 0.02,
            "risk": 0.0,
            "prior_score": 62.0,
        },
        {
            "id": "dry_window_leaf_care",
            "version": 1,
            "path": "enhanced",
            "title": "Apply recommended leaf care in a dry spell",
            "summary": "Local rain risk is low, so protective leaf care can stay on the leaves instead of washing off.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["rain"],
            "max_rain": 0.35,
            "action_cost": 0.08,
            "risk": 0.03,
            "prior_score": 76.0,
        },
        {
            "id": "airflow_and_leaf_sanitation",
            "version": 1,
            "path": "enhanced",
            "title": "Clear badly affected leaves and improve airflow",
            "summary": "Damp or humid weather makes sprays wash off or spread spores; removing heavily spotted leaves helps slow spread.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["humidity"],
            "action_cost": 0.05,
            "risk": 0.01,
            "prior_score": 72.0,
        },
        {
            "id": "ask_local_adviser",
            "version": 1,
            "path": "basic",
            "title": "Show photos and notes to a local crop adviser",
            "summary": "Share your close-up photos and recent field notes with a local extension adviser before choosing a treatment.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": [],
            "action_cost": 0.03,
            "risk": 0.0,
            "prior_score": 58.0,
        },
    ],
    "irrigation_timing": [
        {
            "id": "hold_watering_for_rain",
            "version": 1,
            "path": "enhanced",
            "title": "Hold watering until after expected rain",
            "summary": "Rain is likely soon, so waiting avoids waterlogging around the roots and saves water.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["rain"],
            "action_cost": 0.01,
            "risk": 0.01,
            "prior_score": 74.0,
        },
        {
            "id": "light_root_zone_watering",
            "version": 1,
            "path": "enhanced",
            "title": "Give a light root-zone watering",
            "summary": "Low rain chance and drier soil favor a measured watering directly around the root zone.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["soil_moisture"],
            "max_soil_moisture": 0.65,
            "action_cost": 0.06,
            "risk": 0.02,
            "prior_score": 75.0,
        },
        {
            "id": "check_soil_by_hand",
            "version": 1,
            "path": "basic",
            "title": "Check root-zone moisture by hand before watering",
            "summary": "Check 5 to 8 cm below the surface near the roots before running irrigation.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": [],
            "action_cost": 0.02,
            "risk": 0.0,
            "prior_score": 64.0,
        },
    ],
    "nutrient_care": [
        {
            "id": "split_nutrient_in_dry_window",
            "version": 1,
            "path": "enhanced",
            "title": "Apply a split nutrient dose while rain risk is low",
            "summary": "With low chance of heavy runoff, a split application near the root zone is less likely to wash away.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["rain", "soil_moisture"],
            "max_rain": 0.35,
            "action_cost": 0.08,
            "risk": 0.02,
            "prior_score": 74.0,
        },
        {
            "id": "hold_fertilizer_before_rain",
            "version": 1,
            "path": "enhanced",
            "title": "Wait to apply fertilizer until rain passes",
            "summary": "Applying nutrients just before rain can wash them past the roots.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": ["rain"],
            "action_cost": 0.01,
            "risk": 0.01,
            "prior_score": 70.0,
        },
        {
            "id": "confirm_with_plot_soil_test",
            "version": 1,
            "path": "basic",
            "title": "Confirm nutrient needs with a plot soil test",
            "summary": "Use a soil sample from this field before changing fertilizer amounts.",
            "stages": ["vegetative", "flowering", "fruiting"],
            "requires": [],
            "action_cost": 0.03,
            "risk": 0.0,
            "prior_score": 61.0,
        },
    ],
}


def build_focus_profile(focus: str, crop: str = "tomato") -> dict:
    if focus not in FOCUS_LABELS:
        raise ValueError("Choose a valid advisory focus.")
    actions = ACTION_DETAILS[focus]
    return {
        "profile_id": f"farmer-{focus}-v1",
        "scope": {
            "environment": "field_advisory",
            "crop": crop.strip().lower(),
            "metric": "farmer_reported_helpfulness_v1",
            "grouping": "field_season",
        },
        "metric": {
            "unit": "percent",
            "lower": 0,
            "upper": 100,
            "min_followup_seconds": 0,
            "max_followup_seconds": 365 * 86400,
            "method": "farmer_followup",
        },
        "sources": {
            "farmer_note": {"reliability": 0.92, "attributes": ["stage", "severity"], "scope_kind": "field"},
            "plant_photo_model": {"reliability": 0.88, "attributes": ["severity"], "scope_kind": "field"},
            "field_safety_check": {"reliability": 1.0, "attributes": ["protocol"], "scope_kind": "field"},
            "live_weather": {"reliability": 0.92, "attributes": ["rain", "humidity"], "scope_kind": "zone"},
            "soil_evidence": {"reliability": 0.88, "attributes": ["soil_moisture"], "scope_kind": "field"},
        },
        "quality_tiers": {"checked": 1.0, "incomplete": 0.5, "invalid": 0.0},
        "core": {
            "stage": {"weight": 0.45, "min_score": 0.60, "max_age": 14 * 86400},
            "severity": {"weight": 0.35, "min_score": 0.55, "max_age": 7 * 86400},
            "protocol": {"weight": 0.20, "min_score": 0.90, "max_age": 7 * 86400},
        },
        "core_threshold": 0.70,
        "optional": {
            "rain": {"weight": 0.40, "max_age": 24 * 3600, "max_distance": 35.0, "min_context_score": 0.25},
            "humidity": {"weight": 0.35, "max_age": 24 * 3600, "max_distance": 35.0, "min_context_score": 0.25},
            "soil_moisture": {"weight": 0.25, "max_age": 180 * 86400, "min_context_score": 0.25},
        },
        "optional_threshold": 0.50,
        "optional_min_count": 1,
        "geometry": {
            "reference": ["stage", "severity"],
            "base_weights": {
                "stage": 0.25, "severity": 0.25, "rain": 0.20, "humidity": 0.15, "soil_moisture": 0.15,
            },
            "eta": 0.40,
            "sigma": 0.35,
            "sigma_ref": 0.35,
            "radius": 0.75,
            "k": 30,
            "min_weight": 1.0,
            "min_groups": 3,
            "group_cap": 1.0,
            "prior_strength": 2.0,
            "min_prior_groups": 3,
            "illustrative_prior": 62.0,
        },
        "acquisition": {
            "budget": 0.25,
            "max_calls": 3,
            "deadline_seconds": 30,
            "cost_coefficient": 0.10,
            "floor_enter": 0.15,
            "floor_exit": 0.10,
        },
        "actions": actions,
        "decision": {
            "reserve": 0.40,
            "action_cost_coefficient": 0.25,
            "risk_coefficient": 0.25,
            "uncertainty_coefficient": 0.05,
        },
        "cnda": {
            "pair": ["rain", "humidity"],
            "candidates": ["rain", "humidity", "soil_moisture"],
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
            "promotion_min_coverage_delta": 0.0,
            "promotion_max_cost_delta": 0.05,
            "promotion_max_forecast_loss_delta": 0.03,
        },
        "transfer": {
            "step": 0.04,
            "epoch_total_variation": 0.12,
            "lower": 0.10,
            "upper": 0.70,
        },
    }


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _epoch_seconds(iso_or_date: str | None, fallback: int) -> int:
    if not iso_or_date:
        return fallback
    text = str(iso_or_date).strip()
    try:
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            dt = datetime.fromisoformat(text + "T08:00:00+00:00")
        else:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return max(0, int(dt.timestamp()))
    except ValueError:
        return fallback


def _get_or_init_profile(db: sqlite3.Connection, owner: str, focus: str, profile: dict) -> tuple[engine.ERP, list[dict]]:
    rows = db.execute(
        """SELECT version, parent_version, is_active, payload_json, created_at
           FROM field_advisor_profiles
           WHERE owner_id = ? AND focus = ?
           ORDER BY version ASC""",
        (owner, focus),
    ).fetchall()
    if not rows:
        weights = {k: float(v["weight"]) for k, v in profile["optional"].items()}
        included = sorted(engine.a1_inclusion(weights, frozenset(), profile))
        payload = {
            "weights": sorted(weights.items()),
            "included": included,
            "spent": 0.0,
            "promotions": 0,
            "note": "Starting local check priorities",
        }
        db.execute(
            """INSERT INTO field_advisor_profiles
               (owner_id, focus, version, parent_version, is_active, payload_json)
               VALUES (?, ?, 1, NULL, 1, ?)""",
            (owner, focus, json.dumps(payload, sort_keys=True)),
        )
        erp = engine.ERP(1, tuple(sorted(weights.items())), frozenset(included), 0.0, 0)
        return erp, [{"version": 1, "parent_version": None, "active": True, **payload}]

    history = []
    active_erp = None
    for row in rows:
        p = json.loads(row["payload_json"])
        history.append({
            "version": row["version"],
            "parent_version": row["parent_version"],
            "active": bool(row["is_active"]),
            "created_at": row["created_at"],
            **p,
        })
        if row["is_active"]:
            active_erp = engine.ERP(
                row["version"],
                tuple((k, float(v)) for k, v in p["weights"]),
                frozenset(p["included"]),
                float(p["spent"]),
                int(p["promotions"]),
            )
    assert active_erp is not None
    return active_erp, history


def _activate_profile_version(
    db: sqlite3.Connection, owner: str, focus: str, parent_version: int, next_erp: engine.ERP, note: str
) -> dict:
    db.execute(
        "UPDATE field_advisor_profiles SET is_active = 0 WHERE owner_id = ? AND focus = ? AND is_active = 1",
        (owner, focus),
    )
    payload = {
        "weights": [[k, round(float(v), 4)] for k, v in next_erp.weights],
        "included": sorted(next_erp.included),
        "spent": round(float(next_erp.spent), 4),
        "promotions": int(next_erp.promotions),
        "note": note,
    }
    db.execute(
        """INSERT INTO field_advisor_profiles
           (owner_id, focus, version, parent_version, is_active, payload_json)
           VALUES (?, ?, ?, ?, 1, ?)""",
        (owner, focus, next_erp.version, parent_version, json.dumps(payload, sort_keys=True)),
    )
    return {"version": next_erp.version, **payload}


def _owned_field_context(db: sqlite3.Connection, owner: str, field_id: str) -> sqlite3.Row:
    row = db.execute(
        """SELECT fields.field_id, fields.name AS field_name, fields.soil_type,
                  fields.latitude AS field_lat, fields.longitude AS field_lon,
                  farms.farm_id, farms.name AS farm_name, farms.state_name,
                  farms.district_name, farms.block_name, farms.village_name,
                  farms.latitude AS farm_lat, farms.longitude AS farm_lon
           FROM fields JOIN farms USING (farm_id)
           WHERE fields.field_id = ? AND farms.owner_id = ?""",
        (field_id, owner),
    ).fetchone()
    if row is None:
        raise cultivation.CultivationError(404, "Field not found.")
    return row


def _latest_cultivation_and_photo(db: sqlite3.Connection, field_id: str) -> tuple[dict | None, dict | None]:
    plan = db.execute(
        "SELECT * FROM cultivations WHERE field_id = ? AND status = 'active' ORDER BY start_date DESC LIMIT 1",
        (field_id,),
    ).fetchone()
    if plan is None:
        return None, None
    stage_row = db.execute(
        """SELECT stage, happened_on FROM cultivation_events
           WHERE cultivation_id = ? AND kind = 'stage'
           ORDER BY happened_on DESC, rowid DESC LIMIT 1""",
        (plan["cultivation_id"],),
    ).fetchone()
    photo_row = db.execute(
        """SELECT check_id, result_json, checked_at FROM cultivation_photo_checks
           WHERE cultivation_id = ? ORDER BY checked_at DESC LIMIT 1""",
        (plan["cultivation_id"],),
    ).fetchone()
    photo = None
    if photo_row is not None:
        photo = {"check_id": photo_row["check_id"], "checked_at": photo_row["checked_at"], **json.loads(photo_row["result_json"])}
    return {
        "id": plan["cultivation_id"],
        "crop_id": plan["crop_id"],
        "crop_name": plan["crop_name"],
        "stage": stage_row["stage"] if stage_row else None,
        "stage_date": stage_row["happened_on"] if stage_row else None,
    }, photo


def _friendly_priorities(erp: engine.ERP, profile: dict) -> list[dict]:
    floor_enter = profile["acquisition"]["floor_enter"]
    floor_exit = profile["acquisition"]["floor_exit"]
    items = []
    for key, weight in erp.weights:
        active = key in erp.included
        items.append({
            "key": key,
            "label": ATTRIBUTE_LABELS.get(key, key.replace("_", " ").title()),
            "priority_percent": round(float(weight) * 100),
            "status": "Active" if active else "Skipped unless needed",
            "active": active,
            "reason": (
                "Checked automatically when advising"
                if active
                else f"Paused for now because priority is below {round(floor_enter * 100)}%"
                + (f" (stays active down to {round(floor_exit * 100)}%)" if False else "")
            ),
        })
    return sorted(items, key=lambda item: (-item["priority_percent"], item["label"]))


def _plain_learning_summary(learning: dict | None) -> str:
    if not learning:
        return "Feedback recorded."
    if learning.get("auto_restored"):
        return (
            "Saved to your field history. Earlier check priorities were automatically restored "
            "because recent follow-ups showed no gain over the previous settings."
        )
    if learning.get("priority_updated"):
        rec = ATTRIBUTE_LABELS.get(learning["increased_check"], learning["increased_check"])
        don = ATTRIBUTE_LABELS.get(learning["decreased_check"], learning["decreased_check"])
        return (
            f"Saved to your field history and updated local check priorities: "
            f"{rec} is now weighted higher while {don} was reduced slightly."
        )
    if learning.get("pending_confirmation"):
        rec = ATTRIBUTE_LABELS.get(learning["candidate_check"], learning["candidate_check"])
        return (
            f"Saved to your field history. AgroNexus noticed {rec.lower()} may be helpful here "
            "and is waiting for independent follow-ups to confirm before changing check priorities."
        )
    if learning.get("saved_to_history"):
        return (
            "Saved to your field history to improve future recommendations. "
            "Check priorities were kept unchanged until more confirmed follow-ups agree."
        )
    return "Your note was saved, though it could not be used to estimate future crop responses."


def _district_key(field: sqlite3.Row) -> str:
    district = (field["district_name"] or "").strip().lower()
    state = (field["state_name"] or "").strip().lower()
    return f"{state}|{district}" if district else ""


def _cohort_id(owner: str, district_key: str, include_district: bool) -> str:
    return f"district:{district_key}" if (include_district and district_key) else owner


def _historical_cases(
    db: sqlite3.Connection,
    owner: str,
    focus: str,
    crop: str,
    profile: dict,
    *,
    district_key: str = "",
    include_district: bool = False,
) -> tuple[engine.Case, ...]:
    if include_district and district_key:
        rows = db.execute(
            """SELECT seq, owner_id, id, payload_json FROM field_advisor_events
               WHERE kind = 'outcome_record'
               ORDER BY seq ASC""",
        ).fetchall()
    else:
        rows = db.execute(
            """SELECT seq, owner_id, id, payload_json FROM field_advisor_events
               WHERE owner_id = ? AND kind = 'outcome_record'
               ORDER BY seq ASC""",
            (owner,),
        ).fetchall()
    cohort = _cohort_id(owner, district_key, include_district)
    crop_key = crop.strip().lower()
    cases: list[engine.Case] = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        if payload.get("focus") != focus:
            continue
        is_own = row["owner_id"] == owner
        if not is_own:
            if not (include_district and district_key and payload.get("shared_for_district") and payload.get("district_key") == district_key):
                continue
            if payload.get("crop", "").strip().lower() != crop_key:
                continue
        action_id = payload["actual_action_id"]
        action_ver = int(payload["actual_action_version"])
        pt = (profile["profile_id"], cohort, crop_key, action_id, action_ver, profile["scope"]["metric"])
        owner_tag = hashlib.sha256(str(row["owner_id"]).encode()).hexdigest()[:8]
        cases.append(engine.Case(
            episode=payload["execution_id"],
            revision=int(payload["revision"]),
            seq=int(row["seq"]),
            group=f"{owner_tag}:{payload['group_id']}",
            partition=pt,
            context=tuple((k, v) for k, v in payload["context"]),
            y=float(payload["y"]) if payload.get("eligible") else 0.0,
            residual_ref=payload.get("deviation_ref"),
            eligible=bool(payload.get("eligible")),
            quality=float(payload.get("quality", 1.0)),
        ))
    return tuple(cases)


def _friendly_advice_card(payload: dict) -> dict:
    return {
        "id": payload["id"],
        "focus": payload["focus"],
        "focus_label": FOCUS_LABELS.get(payload["focus"], payload["focus"]),
        "crop": payload["crop"],
        "created_at": payload["created_at"],
        "status": "ready" if payload["status"] == "recommendation" else "needs_more_details",
        "status_message": (
            "Here is a practical next step based on your field checks."
            if payload["status"] == "recommendation"
            else payload.get("needs_detail_message", "Add a crop stage or plant condition check so we can give safe advice.")
        ),
        "recommended_step": payload.get("recommended_step"),
        "safer_alternatives": payload.get("safer_alternatives", []),
        "checks_used": payload.get("checks_used", []),
        "similar_cases_summary": payload.get("similar_cases_summary", ""),
        "local_guidance": payload.get("local_guidance", []),
        "work_recorded": payload.get("work_recorded"),
        "feedback": payload.get("feedback"),
    }


def get_overview(db: sqlite3.Connection, owner: str, field_id: str, focus: str = "crop_protection") -> dict:
    db.execute("BEGIN IMMEDIATE")
    field = _owned_field_context(db, owner, field_id)
    active_crop, latest_photo = _latest_cultivation_and_photo(db, field_id)
    crop_name = active_crop["crop_name"] if active_crop else "Tomato"
    profile = build_focus_profile(focus, crop_name)
    erp, version_history = _get_or_init_profile(db, owner, focus, profile)

    advice_rows = db.execute(
        """SELECT id, payload_json FROM field_advisor_events
           WHERE owner_id = ? AND kind = 'advice'
           ORDER BY seq DESC LIMIT 20""",
        (owner,),
    ).fetchall()
    work_by_advice = {
        json.loads(r["payload_json"])["advice_id"]: json.loads(r["payload_json"])
        for r in db.execute(
            "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'work'",
            (owner,),
        ).fetchall()
    }
    feedback_by_advice: dict[str, dict] = {}
    for r in db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'outcome_record' ORDER BY seq ASC",
        (owner,),
    ).fetchall():
        p = json.loads(r["payload_json"])
        feedback_by_advice[p["advice_id"]] = p

    advisories = []
    for r in advice_rows:
        p = json.loads(r["payload_json"])
        if p.get("field_id") != field_id:
            continue
        p["work_recorded"] = work_by_advice.get(p["id"])
        fb = feedback_by_advice.get(p["id"])
        if fb:
            p["feedback"] = {
                "helpfulness": fb["helpfulness"],
                "note": fb.get("note", ""),
                "revision": fb["revision"],
                "summary": fb.get("learning_summary", ""),
            }
        advisories.append(_friendly_advice_card(p))

    return {
        "field": {
            "field_id": field["field_id"],
            "name": field["field_name"],
            "farm_name": field["farm_name"],
            "location": ", ".join(x for x in (field["district_name"], field["state_name"]) if x),
        },
        "active_crop": active_crop,
        "latest_photo": latest_photo,
        "focus": focus,
        "focus_options": [{"id": k, "label": v} for k, v in FOCUS_LABELS.items()],
        "check_priorities": _friendly_priorities(erp, profile),
        "priority_version": erp.version,
        "priority_history": [
            {
                "version": h["version"],
                "active": h["active"],
                "note": h.get("note", ""),
                "weights": {
                    ATTRIBUTE_LABELS.get(k, k): round(float(v) * 100)
                    for k, v in h.get("weights", [])
                },
            }
            for h in version_history
        ],
        "advisories": advisories,
    }


def create_advice(
    db: sqlite3.Connection,
    *,
    owner: str,
    key: str,
    field_id: str,
    focus: str,
    crop: str | None = None,
    stage: str | None = None,
    condition: str | None = None,
    severity_percent: float | None = None,
    use_weather: bool = True,
    use_soil: bool = True,
    share_district_learning: bool = True,
    notes: str = "",
) -> dict:
    db.execute("BEGIN IMMEDIATE")
    digest = _digest({
        "field_id": field_id, "focus": focus, "crop": crop, "stage": stage,
        "condition": condition, "severity_percent": severity_percent,
        "use_weather": use_weather, "use_soil": use_soil,
        "share_district_learning": share_district_learning, "notes": notes.strip(),
    })
    prev = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'req_advice' AND id = ?",
        (owner, key),
    ).fetchone()
    if prev is not None:
        saved = json.loads(prev["payload_json"])
        if saved["digest"] != digest:
            raise cultivation.CultivationError(409, "That request key was already used for different field details.")
        return saved["result"]

    field = _owned_field_context(db, owner, field_id)
    active_crop, latest_photo = _latest_cultivation_and_photo(db, field_id)
    crop_name = (crop or (active_crop["crop_name"] if active_crop else "Tomato")).strip()
    profile = build_focus_profile(focus, crop_name)
    erp, _ = _get_or_init_profile(db, owner, focus, profile)

    now_ts = int(time.time())
    seq_row = db.execute("SELECT COALESCE(MAX(seq), 0) FROM field_advisor_events WHERE owner_id = ?", (owner,)).fetchone()
    watermark = int(seq_row[0]) + 1
    lat = field["field_lat"] if field["field_lat"] is not None else field["farm_lat"]
    lon = field["field_lon"] if field["field_lon"] is not None else field["farm_lon"]
    zone_id = (field["district_name"] or field["state_name"] or "local-zone").strip().lower().replace(" ", "-")

    scope_ctx = engine.EvidenceContext(
        field=field_id, zone=zone_id, cutoff=now_ts, watermark=watermark, target_at=now_ts,
        latitude=lat, longitude=lon,
    )

    initial_evidence: list[engine.Evidence] = [
        engine.Evidence(
            id=f"protocol-{uuid4().hex[:8]}", attribute="protocol", value=True, unit="boolean",
            source="field_safety_check", source_version="1.0", tier="checked", scope=field_id,
            observed_at=now_ts, available_at=now_ts, available_seq=watermark,
        )
    ]
    checks_used: list[dict] = []

    raw_stage = (stage or (active_crop["stage"] if active_crop else None) or "").strip().lower()
    mapped_stage = STAGE_MAP.get(raw_stage)
    if mapped_stage:
        stage_ts = _epoch_seconds(active_crop.get("stage_date") if active_crop and not stage else None, now_ts)
        initial_evidence.append(engine.Evidence(
            id=f"stage-{uuid4().hex[:8]}", attribute="stage", value=mapped_stage, unit="category",
            source="farmer_note", source_version="1.0", tier="checked", scope=field_id,
            observed_at=min(stage_ts, now_ts), available_at=now_ts, available_seq=watermark,
        ))
        checks_used.append({"name": "Crop growth stage", "status": "Checked", "detail": mapped_stage.title(), "skipped": False})
    else:
        checks_used.append({"name": "Crop growth stage", "status": "Missing", "detail": "Tell us your crop growth stage", "skipped": False})

    sev_val: float | None = None
    sev_source = "farmer_note"
    sev_conf: float | None = None
    sev_ts = now_ts
    if severity_percent is not None:
        sev_val = float(severity_percent)
    elif condition:
        sev_val = SEVERITY_TO_PERCENT.get(condition.strip().lower())
    elif latest_photo is not None and latest_photo.get("status") != "unclear":
        sev_source = "plant_photo_model"
        sev_ts = _epoch_seconds(latest_photo.get("checked_at"), now_ts)
        findings = latest_photo.get("findings") or []
        if latest_photo["status"] == "healthy_appearance":
            sev_val = 5.0
            sev_conf = 0.90
        elif findings:
            top_score = float(findings[0].get("score", 0.7))
            sev_val = round(min(95.0, max(25.0, top_score * 80.0)), 1)
            sev_conf = min(1.0, max(0.5, top_score))

    if sev_val is not None:
        initial_evidence.append(engine.Evidence(
            id=f"severity-{uuid4().hex[:8]}", attribute="severity", value=sev_val, unit="percent",
            source=sev_source, source_version="1.0", tier="checked", scope=field_id,
            observed_at=min(sev_ts, now_ts), available_at=now_ts, available_seq=watermark,
            model_confidence=sev_conf,
        ))
        checks_used.append({
            "name": "Plant condition",
            "status": "Checked",
            "detail": f"From {'recent photo check' if sev_source == 'plant_photo_model' else 'your field report'}",
            "skipped": False,
        })
    else:
        checks_used.append({"name": "Plant condition", "status": "Missing", "detail": "Share what you see on the leaves or check a photo", "skipped": False})

    # Build cost-aware optional provider deliveries ONLY when needed (suppressed items stay uncalled!).
    deliveries: list[engine.RecordedDelivery] = []
    audit_evidence: list[engine.Evidence] = []
    advice_id = uuid4().hex
    audit_sample = set(engine.select_audit_attributes(advice_id, erp, profile, sample_rate=0.25))

    weather_needed = use_weather and (("rain" in erp.included) or ("humidity" in erp.included) or "rain" in audit_sample or "humidity" in audit_sample)
    weather_data = None
    weather_bytes = 0
    weather_cached = False
    if weather_needed:
        if lat is not None and lon is not None:
            w_res = get_weather(lat, lon)
            if w_res.get("provider_status") in {"live", "cached"}:
                weather_data = w_res
                weather_cached = w_res.get("provider_status") == "cached"
                weather_bytes = len(json.dumps(w_res).encode())
        elif field["state_name"] or field["district_name"]:
            w_res = get_weather_for_location(field["state_name"], field["district_name"], field["village_name"])
            if w_res:
                weather_data = w_res
                weather_cached = w_res.get("provider_status") == "cached"
                weather_bytes = len(json.dumps(w_res).encode())

    if use_weather and weather_data:
        rain_val = float(weather_data.get("rain_probability") or 0.0)
        hum_val = float(weather_data.get("humidity") or 65.0)
        obs_ts = _epoch_seconds(weather_data.get("observed_at"), now_ts)
        w_lat = weather_data.get("grid_latitude")
        w_lon = weather_data.get("grid_longitude")
        dist_km = engine.haversine_km(lat, lon, w_lat, w_lon)
        if dist_km is None:
            dist_km = 2.5

        rain_ev = engine.Evidence(
            id=f"rain-{uuid4().hex[:8]}", attribute="rain", value=max(0.0, min(100.0, rain_val)),
            unit="percent", source="live_weather", source_version="open-meteo-v1", tier="checked",
            scope=zone_id, observed_at=min(obs_ts, now_ts), available_at=now_ts, available_seq=watermark,
            distance_km=dist_km, forecast_from=min(obs_ts, now_ts), forecast_until=now_ts + 6 * 3600,
            payload_bytes=weather_bytes,
        )
        hum_ev = engine.Evidence(
            id=f"hum-{uuid4().hex[:8]}", attribute="humidity", value=max(0.0, min(100.0, hum_val)),
            unit="percent", source="live_weather", source_version="open-meteo-v1", tier="checked",
            scope=zone_id, observed_at=min(obs_ts, now_ts), available_at=now_ts, available_seq=watermark,
            distance_km=dist_km, payload_bytes=weather_bytes,
        )
        weather_ev = []
        weather_gains = []
        if "rain" in erp.included:
            weather_ev.append(rain_ev)
            weather_gains.append(("rain", 0.85))
        elif "rain" in audit_sample:
            audit_evidence.append(rain_ev)
        if "humidity" in erp.included:
            weather_ev.append(hum_ev)
            weather_gains.append(("humidity", 0.85))
        elif "humidity" in audit_sample:
            audit_evidence.append(hum_ev)
        if weather_ev:
            deliveries.append(engine.RecordedDelivery(
                engine.Offer(
                    "local_weather_service", tuple(sorted(weather_gains)), 0.05, 1,
                    bytes_estimate=weather_bytes, cached=weather_cached,
                ),
                tuple(weather_ev),
            ))
    elif not use_weather:
        checks_used.append({"name": "Rain forecast", "status": "Not requested", "detail": "Skipped by your choice", "skipped": True})

    soil_needed = use_soil and (("soil_moisture" in erp.included) or "soil_moisture" in audit_sample)
    if soil_needed:
        soil_test = db.execute(
            "SELECT * FROM soil_tests WHERE farm_id = ? ORDER BY created_at DESC LIMIT 1",
            (field["farm_id"],),
        ).fetchone()
        if soil_test is not None:
            fert_score = 65.0
            soil_source_ver = "farm-soil-test-v1"
            soil_ts = _epoch_seconds(soil_test["created_at"], now_ts)
            soil_bytes = 256
        else:
            soil_info = lookup_soil_and_weather_evidence(field["state_name"], field["district_name"], field["village_name"])
            fert_score = round(float(soil_info.get("soil_fertility", 0.60)) * 100.0, 1)
            soil_source_ver = str(soil_info.get("source_level", "regional-baseline"))
            soil_ts = now_ts
            soil_bytes = len(json.dumps(soil_info).encode())
        soil_ev = engine.Evidence(
            id=f"soil-{uuid4().hex[:8]}", attribute="soil_moisture", value=max(0.0, min(100.0, fert_score)),
            unit="percent", source="soil_evidence", source_version=soil_source_ver, tier="checked",
            scope=field_id, observed_at=min(soil_ts, now_ts), available_at=now_ts, available_seq=watermark,
            payload_bytes=soil_bytes,
        )
        if "soil_moisture" in erp.included:
            deliveries.append(engine.RecordedDelivery(
                engine.Offer("local_soil_records", (("soil_moisture", 0.80),), 0.04, 1, bytes_estimate=soil_bytes),
                (soil_ev,),
            ))
        elif "soil_moisture" in audit_sample:
            audit_evidence.append(soil_ev)

    district_key = _district_key(field)
    cohort = _cohort_id(owner, district_key, share_district_learning)
    history = _historical_cases(
        db, owner, focus, crop_name, profile,
        district_key=district_key, include_district=share_district_learning,
    )
    priors = {}
    for action in profile["actions"]:
        pt = (profile["profile_id"], cohort, crop_name.lower(), action["id"], action["version"], profile["scope"]["metric"])
        priors[pt] = engine.a3_prior(history, watermark, pt, profile) or action.get("prior_score", 62.0)

    trace, context, chosen, estimates, rejected = engine.a0_to_a3(
        tuple(initial_evidence), tuple(deliveries), scope_ctx, cohort, history, watermark, priors, erp, 0.0, profile,
    )
    facts = dict(trace.selected_facts)
    audit_facts = engine.a0_resolve(tuple(audit_evidence), scope_ctx, profile)
    audit_context = {
        k: v.value for k, v in audit_facts.items()
        if k in profile["optional"] and v.score >= profile["optional"][k]["min_context_score"]
    }

    for opt_key in sorted(profile["optional"]):
        label = ATTRIBUTE_LABELS[opt_key]
        if opt_key in trace.suppressed_attributes:
            checks_used.append({
                "name": label, "status": "Paused (low priority)",
                "detail": "Skipped automatically to save extra lookups because earlier outcomes showed lower impact.",
                "skipped": True,
            })
        elif opt_key in facts and facts[opt_key].value is not None:
            val = facts[opt_key].value
            pct = f"{round(float(val) * 100)}%" if isinstance(val, (int, float)) else str(val)
            checks_used.append({
                "name": label, "status": "Checked",
                "detail": f"Current reading: {pct}",
                "skipped": False,
            })
        else:
            checks_used.append({
                "name": label, "status": "Unavailable",
                "detail": "No recent local reading was available within distance or freshness limits.",
                "skipped": False,
            })

    baseline_ref = None
    recommended_step = None
    safer_alternatives = []
    similar_cases_summary = "Using vetted agricultural guidance while building local field history."
    if chosen:
        chosen_meta = next(a for a in profile["actions"] if a["id"] == chosen)
        pt = (profile["profile_id"], cohort, crop_name.lower(), chosen_meta["id"], chosen_meta["version"], profile["scope"]["metric"])
        core = tuple((name, dict(context)[name]) for name in profile["geometry"]["reference"])
        baseline_ref = engine.a3_estimate(core, history, watermark, pt, {}, priors.get(pt), profile, mode="reference")
        est = estimates[chosen]
        support_groups = est.groups
        if est.reason == "supported":
            similar_cases_summary = (
                f"Compared with {len(est.neighbors)} similar past situations across {support_groups} field seasons."
            )
        recommended_step = {
            "id": chosen_meta["id"],
            "version": chosen_meta["version"],
            "title": chosen_meta["title"],
            "summary": chosen_meta["summary"],
            "expected_outlook": f"Expected helpfulness around {round(float(est.mean or chosen_meta['prior_score']))}%",
            "why_this_step": (
                "Full local weather and soil checks supported this step."
                if trace.readiness.pathway == "enhanced"
                else "Recommended using your required field checks and safe fallback rules."
            ),
            "cautions": (
                ["Confirm locally before spraying or changing fertilizer rates."]
                if chosen_meta["path"] == "enhanced"
                else []
            ),
        }
        for other in profile["actions"]:
            if other["id"] != chosen and other["id"] not in rejected:
                safer_alternatives.append({"id": other["id"], "title": other["title"], "summary": other["summary"]})

    # Agricultural knowledge retrieval (Claim 18)
    rag_decision_type = {
        "crop_protection": "disease_intervention",
        "irrigation_timing": "irrigation_planning",
        "nutrient_care": "fertilizer_recommendation",
    }[focus]
    rag_res = retrieve_dct_rag_evidence(
        rag_decision_type,
        {
            "crop": crop_name,
            "crop_stage": mapped_stage or "flowering",
            "disease_severity": condition or "moderate",
            "rain_probability": float(facts["rain"].value) * 100.0 if (facts.get("rain") and facts["rain"].value is not None) else 25.0,
            "air_humidity": float(facts["humidity"].value) * 100.0 if (facts.get("humidity") and facts["humidity"].value is not None) else 65.0,
        },
        top_k=2,
    )
    local_guidance = [
        {"title": s["title"], "source": s["source"], "guidance": s["guidance"]}
        for s in rag_res.get("documents", [])
    ]

    needs_detail_message = ""
    if not chosen:
        missing_names = [ATTRIBUTE_LABELS.get(k, k) for k in trace.readiness.missing_core]
        needs_detail_message = (
            f"Please provide: {', '.join(missing_names)}."
            if missing_names
            else "No safe step matched the current field conditions; please consult a local crop adviser."
        )

    decision_record = None
    if chosen and recommended_step:
        pt = (profile["profile_id"], cohort, crop_name.lower(), chosen, recommended_step["version"], profile["scope"]["metric"])
        decision_record = {
            "id": advice_id,
            "partition": list(pt),
            "scope": owner,
            "group": f"cult-{active_crop['id']}" if active_crop else f"field-{field_id}",
            "context": [[k, v] for k, v in context],
            "history_cutoff": watermark,
            "decided_at": now_ts,
            "erp_version": erp.version,
            "metric_version": profile["scope"]["metric"],
            "expected_live": float(estimates[chosen].mean),
            "expected_ref": float(baseline_ref.mean) if baseline_ref and baseline_ref.mean is not None else None,
        }

    stored_payload = {
        "id": advice_id,
        "field_id": field_id,
        "cultivation_id": active_crop["id"] if active_crop else None,
        "focus": focus,
        "crop": crop_name,
        "district_key": district_key,
        "share_district_learning": share_district_learning,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "recommendation" if chosen else "defer",
        "needs_detail_message": needs_detail_message,
        "recommended_step": recommended_step,
        "safer_alternatives": safer_alternatives,
        "checks_used": checks_used,
        "similar_cases_summary": similar_cases_summary,
        "local_guidance": local_guidance,
        "decision": decision_record,
        "audit_context": audit_context,
        "resource_accounting": dict(trace.provider_stats),
        "notes": notes.strip(),
    }
    db.execute(
        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'advice', ?, ?)",
        (owner, advice_id, json.dumps(stored_payload, sort_keys=True)),
    )
    friendly = _friendly_advice_card(stored_payload)
    db.execute(
        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'req_advice', ?, ?)",
        (owner, key, json.dumps({"digest": digest, "result": friendly}, sort_keys=True)),
    )
    return friendly


def record_work(
    db: sqlite3.Connection,
    *,
    owner: str,
    advice_id: str,
    status: str = "performed",
    actual_step_id: str | None = None,
) -> dict:
    db.execute("BEGIN IMMEDIATE")
    row = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'advice' AND id = ?",
        (owner, advice_id),
    ).fetchone()
    if row is None:
        raise cultivation.CultivationError(404, "Advice record not found.")
    advice = json.loads(row["payload_json"])
    if advice["status"] != "recommendation" or not advice.get("decision"):
        raise cultivation.CultivationError(409, "No recommended step was issued for this request.")

    existing = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'work' AND id = ?",
        (owner, advice_id),
    ).fetchone()
    if existing is not None:
        return json.loads(existing["payload_json"])

    profile = build_focus_profile(advice["focus"], advice["crop"])
    step_id = actual_step_id or advice["recommended_step"]["id"]
    action_meta = next((a for a in profile["actions"] if a["id"] == step_id), None)
    if action_meta is None:
        raise cultivation.CultivationError(422, "Choose a valid step from the crop guide.")

    now_ts = max(int(time.time()), int(advice["decision"]["decided_at"]))
    diary_event_id = None
    if advice.get("cultivation_id"):
        plan = db.execute(
            "SELECT status, timezone FROM cultivations WHERE cultivation_id = ?",
            (advice["cultivation_id"],),
        ).fetchone()
        if plan and plan["status"] == "active":
            diary_key = f"advisor-work-{advice_id}"
            cultivation.add_event(
                db, owner=owner, cultivation_id=advice["cultivation_id"], key=diary_key,
                kind="intervention", happened_on=datetime.now(cultivation._timezone(plan["timezone"])).date(),
                memo=action_meta["title"], stage=None, task_id=None, related_event_id=None,
                begin_transaction=False,
            )
            ev = db.execute(
                "SELECT event_id FROM cultivation_events WHERE cultivation_id = ? AND event_key = ?",
                (advice["cultivation_id"], diary_key),
            ).fetchone()
            diary_event_id = ev["event_id"] if ev else None

    work_payload = {
        "execution_id": uuid4().hex,
        "advice_id": advice_id,
        "status": status,
        "action_id": action_meta["id"],
        "action_title": action_meta["title"],
        "action_version": action_meta["version"],
        "executed_at": now_ts,
        "comparable": status == "performed",
        "diary_event_id": diary_event_id,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    db.execute(
        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'work', ?, ?)",
        (owner, advice_id, json.dumps(work_payload, sort_keys=True)),
    )
    return work_payload


def submit_feedback(
    db: sqlite3.Connection,
    *,
    owner: str,
    key: str,
    advice_id: str,
    helpfulness: str,
    note: str = "",
    q_meas: float = 0.95,
    q_comp: float = 1.0,
    q_exec: float = 1.0,
) -> dict:
    score_map = {"helped": 90.0, "partly": 55.0, "did_not_help": 20.0}
    if helpfulness not in score_map:
        raise cultivation.CultivationError(422, "Choose how helpful the step was.")
    db.execute("BEGIN IMMEDIATE")
    digest = _digest({"advice_id": advice_id, "helpfulness": helpfulness, "note": note.strip()})
    prev = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'req_feedback' AND id = ?",
        (owner, key),
    ).fetchone()
    if prev is not None:
        saved = json.loads(prev["payload_json"])
        if saved["digest"] != digest:
            raise cultivation.CultivationError(409, "That request key was already used for different feedback.")
        return saved["result"]

    advice_row = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'advice' AND id = ?",
        (owner, advice_id),
    ).fetchone()
    work_row = db.execute(
        "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'work' AND id = ?",
        (owner, advice_id),
    ).fetchone()
    if advice_row is None or work_row is None:
        raise cultivation.CultivationError(409, "Record the field work before reporting how it worked.")

    advice = json.loads(advice_row["payload_json"])
    work = json.loads(work_row["payload_json"])
    profile = build_focus_profile(advice["focus"], advice["crop"])
    erp, _ = _get_or_init_profile(db, owner, advice["focus"], profile)

    prior_revisions = db.execute(
        """SELECT seq, payload_json FROM field_advisor_events
           WHERE owner_id = ? AND kind = 'outcome_record'
           ORDER BY seq ASC""",
        (owner,),
    ).fetchall()
    existing_for_advice = [json.loads(r["payload_json"]) for r in prior_revisions if json.loads(r["payload_json"])["advice_id"] == advice_id]
    revision = len(existing_for_advice) + 1

    y_obs = score_map[helpfulness]
    dec = advice["decision"]
    outcome_obj = engine.Outcome(
        id=uuid4().hex,
        execution_id=work["execution_id"],
        metric_version=dec["metric_version"],
        revision=revision,
        measured_at=max(int(time.time()), int(work["executed_at"])),
        y=y_obs,
        unit="percent",
        method="farmer_followup",
        permission=True,
        quality=round(q_meas * q_comp * q_exec, 4),
        q_meas=q_meas,
        q_comp=q_comp,
        q_exec=q_exec,
    )
    action_matches = (work["action_id"], work["action_version"]) == tuple(dec["partition"][3:5])
    eligible = (work["status"] == "performed") and bool(work["comparable"]) and action_matches and outcome_obj.quality > 0
    dev_live = (y_obs - float(dec["expected_live"])) if (eligible and dec.get("expected_live") is not None) else None
    dev_ref = (y_obs - float(dec["expected_ref"])) if (eligible and dec.get("expected_ref") is not None) else None

    if advice.get("cultivation_id") and work.get("diary_event_id"):
        plan = db.execute(
            "SELECT status, timezone FROM cultivations WHERE cultivation_id = ?",
            (advice["cultivation_id"],),
        ).fetchone()
        if plan and plan["status"] == "active":
            label = {"helped": "The step helped.", "partly": "The step partly helped.", "did_not_help": "The step did not help."}[helpfulness]
            cultivation.add_event(
                db, owner=owner, cultivation_id=advice["cultivation_id"], key=f"advisor-fb-{advice_id}-r{revision}",
                kind="outcome", happened_on=datetime.now(cultivation._timezone(plan["timezone"])).date(),
                memo=f"{label} {note.strip()}".strip(), stage=None, task_id=None,
                related_event_id=work["diary_event_id"], begin_transaction=False,
            )

    # First adaptive branch: save to relationship history immediately (independent of priority updates).
    full_ctx = dict(dec["context"])
    full_ctx.update(advice.get("audit_context") or {})
    record_id = f"{work['execution_id']}:r{revision}"
    learning = {"saved_to_history": eligible, "priority_updated": False}

    next_seq = int(db.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM field_advisor_events").fetchone()[0])

    # Second adaptive branch: independent confirmation & deterioration monitoring.
    district_key = advice.get("district_key", "")
    share_district = bool(advice.get("share_district_learning", True))
    cohort = _cohort_id(owner, district_key, share_district)
    owner_tag = hashlib.sha256(str(owner).encode()).hexdigest()[:8]
    if eligible and dev_ref is not None:
        all_cases = _historical_cases(
            db, owner, advice["focus"], advice["crop"], profile,
            district_key=district_key, include_district=share_district,
        )
        pt = (profile["profile_id"], cohort, advice["crop"].strip().lower(), work["action_id"],
              int(work["action_version"]), profile["scope"]["metric"])
        anchor = engine.Case(
            episode=work["execution_id"],
            revision=revision,
            seq=next_seq,
            group=f"{owner_tag}:{dec['group']}:{advice_id[:6]}",
            partition=pt,
            context=tuple(sorted(full_ctx.items())),
            y=y_obs,
            residual_ref=dev_ref,
            eligible=True,
            quality=outcome_obj.quality,
        )
        # Check for post-promotion deterioration first when running on an adapted priority version
        _, prof_history = _get_or_init_profile(db, owner, advice["focus"], profile)
        active_meta = prof_history[-1]
        if erp.version > 1 and not str(active_meta.get("note", "")).startswith("Restored") and not str(active_meta.get("note", "")).startswith("Automatically restored"):
            prior_records = [
                json.loads(r["payload_json"])
                for r in db.execute(
                    "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'outcome_record' ORDER BY seq ASC",
                    (owner,),
                ).fetchall()
            ]
            pre_errs = [abs(r["deviation_live"]) for r in prior_records if r.get("focus") == advice["focus"] and r.get("deviation_live") is not None and r.get("erp_version", 1) < erp.version]
            post_errs = [abs(r["deviation_live"]) for r in prior_records if r.get("focus") == advice["focus"] and r.get("deviation_live") is not None and r.get("erp_version", 1) == erp.version]
            if dev_live is not None:
                post_errs.append(abs(dev_live))
            if len(pre_errs) >= 2 and len(post_errs) >= 3:
                pre_mae = sum(pre_errs) / len(pre_errs)
                post_mae = sum(post_errs) / len(post_errs)
                pre_util = sum(r["y"] / 100.0 for r in prior_records if r.get("focus") == advice["focus"] and r.get("erp_version", 1) < erp.version) / max(1, len(pre_errs))
                post_ys = [r["y"] / 100.0 for r in prior_records if r.get("focus") == advice["focus"] and r.get("erp_version", 1) == erp.version] + [y_obs / 100.0]
                post_util = sum(post_ys) / len(post_ys)
                deteriorated, _ = engine.evaluate_deterioration(pre_mae, post_mae, pre_util, post_util, max_mae_increase=8.0, max_utility_drop=0.12)
                if deteriorated:
                    target_snap = prof_history[-2]
                    target_erp = engine.ERP(
                        target_snap["version"],
                        tuple((k, float(v)) for k, v in target_snap["weights"]),
                        frozenset(target_snap["included"]),
                        float(target_snap["spent"]),
                        int(target_snap["promotions"]),
                    )
                    restored = engine.a6_rollback_erp(erp, target_erp, profile)
                    _activate_profile_version(
                        db, owner, advice["focus"], erp.version, restored,
                        f"Automatically restored snapshot #{target_snap['version']} after recent results showed no gain",
                    )
                    learning = {"saved_to_history": True, "priority_updated": False, "auto_restored": True}

        if not learning.get("auto_restored"):
            proposal_key = f"{advice['focus']}:v{erp.version}"
            prop_row = db.execute(
                "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'priority_proposal' AND id = ?",
                (owner, proposal_key),
            ).fetchone()
            if prop_row is None:
                results, receiver, donor, _ = engine.a5_screen_all(anchor, all_cases, erp, profile)
                if receiver and donor and results[receiver].supported:
                    prop_payload = {
                        "focus": advice["focus"],
                        "parent_version": erp.version,
                        "anchor_seq": next_seq,
                        "receiver": receiver,
                        "donor": donor,
                        "rho": results[receiver].rho,
                    }
                    db.execute(
                        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'priority_proposal', ?, ?)",
                        (owner, proposal_key, json.dumps(prop_payload, sort_keys=True)),
                    )
                    learning = {
                        "saved_to_history": True,
                        "priority_updated": False,
                        "pending_confirmation": True,
                        "candidate_check": receiver,
                    }
            else:
                prop = json.loads(prop_row["payload_json"])
                receiver, donor = prop["receiver"], prop["donor"]
                candidate = engine.a6_transfer(erp, receiver, donor, profile)
                # Gather independent confirmation observations recorded strictly after discovery anchor
                confirm_cases = [c for c in (*all_cases, anchor) if c.seq > prop["anchor_seq"] and c.eligible and c.partition == pt]
                if len({c.group for c in confirm_cases}) >= 2 and candidate != erp:
                    gains = []
                    for c_case in confirm_cases:
                        train_hist = tuple(h for h in all_cases if h.seq < c_case.seq)
                        p_est = engine.a3_estimate(c_case.context, train_hist, c_case.seq - 1, pt, dict(erp.weights), profile["geometry"]["illustrative_prior"], profile)
                        c_est = engine.a3_estimate(c_case.context, train_hist, c_case.seq - 1, pt, dict(candidate.weights), profile["geometry"]["illustrative_prior"], profile)
                        if p_est.mean is not None and c_est.mean is not None:
                            gains.append(engine.information_gain(c_case.y, p_est.mean, c_est.mean, 0.05, 0.05, profile))
                    if gains and (sum(gains) / len(gains)) > 0.0:
                        next_info = _activate_profile_version(
                            db, owner, advice["focus"], erp.version, candidate,
                            f"Increased {ATTRIBUTE_LABELS[receiver].lower()} priority after independent follow-up confirmation",
                        )
                        learning = {
                            "saved_to_history": True,
                            "priority_updated": True,
                            "increased_check": receiver,
                            "decreased_check": donor,
                            "new_version": next_info["version"],
                        }
                    else:
                        learning = {
                            "saved_to_history": True,
                            "priority_updated": False,
                            "pending_confirmation": True,
                            "candidate_check": receiver,
                        }
                else:
                    learning = {
                        "saved_to_history": True,
                        "priority_updated": False,
                        "pending_confirmation": True,
                        "candidate_check": receiver,
                    }

    summary_text = _plain_learning_summary(learning)
    outcome_payload = {
        "id": record_id,
        "advice_id": advice_id,
        "execution_id": work["execution_id"],
        "focus": advice["focus"],
        "crop": advice["crop"],
        "district_key": district_key,
        "shared_for_district": share_district,
        "erp_version": int(dec.get("erp_version", 1)),
        "group_id": f"{dec['group']}:{advice_id[:6]}",
        "actual_action_id": work["action_id"],
        "actual_action_version": work["action_version"],
        "revision": revision,
        "context": sorted(full_ctx.items()),
        "y": y_obs,
        "helpfulness": helpfulness,
        "note": note.strip(),
        "quality": outcome_obj.quality,
        "deviation_live": dev_live,
        "deviation_ref": dev_ref,
        "eligible": eligible,
        "learning_summary": summary_text,
    }
    db.execute(
        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'outcome_record', ?, ?)",
        (owner, record_id, json.dumps(outcome_payload, sort_keys=True)),
    )
    # Store user-facing feedback response
    response = {
        "advice_id": advice_id,
        "helpfulness": helpfulness,
        "revision": revision,
        "learning_summary": summary_text,
        "learning": learning,
        "check_priorities": _friendly_priorities(
            _get_or_init_profile(db, owner, advice["focus"], profile)[0], profile
        ),
    }
    db.execute(
        "INSERT INTO field_advisor_events (owner_id, kind, id, payload_json) VALUES (?, 'req_feedback', ?, ?)",
        (owner, key, json.dumps({"digest": digest, "result": response}, sort_keys=True)),
    )
    return response


def restore_priorities(
    db: sqlite3.Connection,
    *,
    owner: str,
    focus: str,
    target_version: int,
    reason: str = "Restored by farmer",
) -> dict:
    db.execute("BEGIN IMMEDIATE")
    profile = build_focus_profile(focus)
    erp, history = _get_or_init_profile(db, owner, focus, profile)
    target = next((h for h in history if h["version"] == target_version), None)
    if target is None:
        raise cultivation.CultivationError(404, "Selected priority snapshot was not found.")
    if target["version"] >= erp.version:
        raise cultivation.CultivationError(422, "Choose an earlier priority snapshot to restore.")
    target_erp = engine.ERP(
        target["version"],
        tuple((k, float(v)) for k, v in target["weights"]),
        frozenset(target["included"]),
        float(target["spent"]),
        int(target["promotions"]),
    )
    restored = engine.a6_rollback_erp(erp, target_erp, profile)
    activated = _activate_profile_version(
        db, owner, focus, erp.version, restored,
        f"Restored check priorities from snapshot #{target_version}: {reason.strip()}",
    )
    return {
        "version": activated["version"],
        "restored_from": target_version,
        "check_priorities": _friendly_priorities(restored, profile),
    }


def get_activity_summary(db: sqlite3.Connection, *, owner: str) -> dict:
    """Return plain-English summary counts across all Field Advisor sessions for an owner."""
    db.execute("BEGIN")
    advices = [
        json.loads(r["payload_json"])
        for r in db.execute(
            "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'advice'",
            (owner,),
        ).fetchall()
    ]
    works = db.execute(
        "SELECT COUNT(*) FROM field_advisor_events WHERE owner_id = ? AND kind = 'work'",
        (owner,),
    ).fetchone()[0]
    outcomes = [
        json.loads(r["payload_json"])
        for r in db.execute(
            "SELECT payload_json FROM field_advisor_events WHERE owner_id = ? AND kind = 'outcome_record'",
            (owner,),
        ).fetchall()
    ]
    priority_updates = db.execute(
        "SELECT COUNT(*) FROM field_advisor_profiles WHERE owner_id = ? AND version > 1",
        (owner,),
    ).fetchone()[0]

    needs_more_details = sum(1 for a in advices if a.get("status") != "recommendation")
    checks_skipped = sum(
        int((a.get("resource_accounting") or {}).get("suppressed_count", 0))
        for a in advices
    )
    live_errs = [abs(float(o["deviation_live"])) for o in outcomes if o.get("eligible") and o.get("deviation_live") is not None]
    ref_errs = [abs(float(o["deviation_ref"])) for o in outcomes if o.get("eligible") and o.get("deviation_ref") is not None]
    return {
        "advisories_given": len(advices),
        "needs_more_details": needs_more_details,
        "steps_recorded": int(works),
        "followups_completed": len(outcomes),
        "checks_skipped": checks_skipped,
        "priority_updates": int(priority_updates),
        "prediction_error": round(sum(live_errs) / len(live_errs), 2) if live_errs else None,
        "starting_error": round(sum(ref_errs) / len(ref_errs), 2) if ref_errs else None,
    }
