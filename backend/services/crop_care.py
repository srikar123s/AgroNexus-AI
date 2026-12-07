"""Farmer-owned plant checks, advice, and follow-up for a real cultivation."""

import json
from datetime import datetime
from uuid import uuid4

from ml.plant_health import MODELS
from . import cultivation
from .adaptive_engine import create_decision, now, record_outcome

DECISION_TYPE = "plant_health_followup"
OUTCOME_UNIT = "reported_helpfulness_0_50_100"
HELPFULNESS = {"helped": (100, "improved"), "partly": (50, "unchanged"), "did_not_help": (0, "worse")}

CASE_QUERY = """
    SELECT link.*, d.status, d.created_at, d.expected_outcome, d.decision_trace_json,
           a.name AS action_name, a.description AS action_description
    FROM cultivation_care_decisions link
    JOIN decisions d ON d.decision_id = link.decision_id
    LEFT JOIN actions a ON a.action_id = d.selected_action_id
"""


def _register_profile(db):
    db.execute(
        """INSERT OR IGNORE INTO decision_types
           (decision_type, display_name, description, sufficiency_threshold) VALUES (?, ?, ?, 0.54)""",
        (DECISION_TYPE, "Plant follow-up", "Choose a practical next step after a field observation."),
    )
    profile = f"{DECISION_TYPE}-v1"
    db.execute(
        """INSERT OR IGNORE INTO erp_profiles
           (erp_profile_id, decision_type, version, sufficiency_threshold, inclusion_floor)
           VALUES (?, ?, 1, 0.54, 0.05)""",
        (profile, DECISION_TYPE),
    )
    for attribute, weight, required in (("plant_observation", 0.8, 1), ("photo_check", 0.2, 0)):
        db.execute(
            """INSERT OR IGNORE INTO erp_requirements
               (erp_requirement_id, erp_profile_id, attribute_name, weight, required, minimum_score)
               VALUES (?, ?, ?, ?, ?, 0.5)""",
            (f"{profile}-{attribute}", profile, attribute, weight, required),
        )
    for source, name, kind, reliability in (
        ("crop-care-note-v1", "Cultivation diary observation", "farmer_input", 0.85),
        ("crop-care-photo-v1", "Cultivation photo check", "ml_model", 0.72),
    ):
        db.execute(
            """INSERT OR IGNORE INTO evidence_sources
               (source_id, name, source_type, default_reliability, version) VALUES (?, ?, ?, ?, '1')""",
            (source, name, kind, reliability),
        )
    for code, title, description, prior, rules in (
        ("watch", "Check the same plant again",
         "Take another look at the same plant and record whether the signs change. Ask for local advice if they spread.",
         60, {"symptom_trends": ["steady"]}),
        ("ask", "Ask a local crop adviser",
         "Show a local crop adviser your photo or notes and ask them to check the plant before you choose a treatment.",
         50, {}),
    ):
        db.execute(
            """INSERT OR IGNORE INTO actions
               (action_id, decision_type, name, description, expected_global_outcome, default_risk, estimated_cost,
                applicability_rules_json) VALUES (?, ?, ?, ?, ?, 0, 0, ?)""",
            (f"{DECISION_TYPE}-{code}", DECISION_TYPE, title, description, prior, json.dumps(rules)),
        )


def _active(db, cultivation_id, owner):
    row = cultivation._owned_cultivation(db, cultivation_id, owner)
    if row["status"] != "active":
        raise cultivation.CultivationError(409, "This season is closed.")
    return row


def check_photo_crop(db, *, cultivation_id, owner, crop):
    row = _active(db, cultivation_id, owner)
    name = row["crop_name"].strip().casefold()
    aliases = {"eggplant": "brinjal", "chili": "chilli"}
    if crop not in MODELS or (aliases.get(name, name) not in (crop, MODELS[crop][0].casefold())):
        raise cultivation.CultivationError(422, "Choose the crop recorded for this planting.")


def save_photo(db, *, cultivation_id, owner, crop, result):
    db.execute("BEGIN IMMEDIATE")
    check_photo_crop(db, cultivation_id=cultivation_id, owner=owner, crop=crop)
    check_id = str(uuid4())
    checked_at = now()
    db.execute(
        "INSERT INTO cultivation_photo_checks VALUES (?, ?, ?, ?)",
        (check_id, cultivation_id, json.dumps(result), checked_at),
    )
    return {**result, "check_id": check_id, "checked_at": checked_at}


def _case(row):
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


def get_care(db, *, cultivation_id, owner):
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


def _evidence(db, cultivation_id, observation_id, photo_id):
    evidence = []
    if observation_id:
        row = db.execute(
            """SELECT memo, happened_on FROM cultivation_events
               WHERE event_id = ? AND cultivation_id = ? AND kind = 'observation'""",
            (observation_id, cultivation_id),
        ).fetchone()
        if row is None:
            raise cultivation.CultivationError(422, "Choose an observation saved for this planting.")
        evidence.append({
            "attribute": "plant_observation", "value": row["memo"], "quality": 1.0,
            "reliability": 0.85, "source_id": "crop-care-note-v1", "captured_at": row["happened_on"],
        })
    if photo_id:
        row = db.execute(
            "SELECT * FROM cultivation_photo_checks WHERE check_id = ? AND cultivation_id = ?",
            (photo_id, cultivation_id),
        ).fetchone()
        if row is None:
            raise cultivation.CultivationError(422, "Choose a photo check saved for this planting.")
        result = json.loads(row["result_json"])
        if result["status"] != "unclear":
            item = {"attribute": "photo_check", "value": result, "quality": 0.8, "reliability": 0.72,
                    "source_id": "crop-care-photo-v1", "captured_at": row["checked_at"]}
            evidence.append(item)
            if not observation_id:
                evidence.append({**item, "attribute": "plant_observation"})
    return evidence


def request_advice(db, *, cultivation_id, owner, key, observation_id, photo_id, symptom_trend):
    db.execute("BEGIN IMMEDIATE")
    planting = cultivation._owned_cultivation(db, cultivation_id, owner)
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
    stage = db.execute(
        """SELECT stage FROM cultivation_events WHERE cultivation_id = ? AND kind = 'stage'
           ORDER BY happened_on DESC, rowid DESC LIMIT 1""", (cultivation_id,)
    ).fetchone()
    evidence = _evidence(db, cultivation_id, observation_id, photo_id)
    _register_profile(db)
    result = create_decision(
        db, field["farm_id"], planting["field_id"],
        {"crop": planting["crop_name"], "cultivation_id": cultivation_id,
         "symptom_trend": symptom_trend, **({"crop_stage": stage["stage"]} if stage else {})},
        evidence, decision_type=DECISION_TYPE, commit=False,
    )
    decision = result["decision_id"]
    db.execute("UPDATE decisions SET expected_outcome_unit = ? WHERE decision_id = ?", (OUTCOME_UNIT, decision))
    db.execute(
        """INSERT INTO cultivation_care_decisions
           (decision_id, cultivation_id, request_key, request_digest, observation_event_id, photo_check_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (decision, cultivation_id, key, digest, observation_id, photo_id),
    )
    return _case(db.execute(CASE_QUERY + " WHERE link.decision_id = ?", (decision,)).fetchone())


def _case_for_write(db, cultivation_id, owner, decision_id):
    planting = cultivation._owned_cultivation(db, cultivation_id, owner)
    row = db.execute(
        CASE_QUERY + " WHERE link.cultivation_id = ? AND link.decision_id = ?", (cultivation_id, decision_id)
    ).fetchone()
    if row is None:
        raise cultivation.CultivationError(404, "Advice was not found for this planting.")
    return planting, row


def _write_diary(db, owner, planting, kind, note, related=None):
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


def confirm_work(db, *, cultivation_id, owner, decision_id):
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


def save_feedback(db, *, cultivation_id, owner, decision_id, key, helpfulness, note):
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
    observed, status = HELPFULNESS[helpfulness]
    label = {"helped": "The step helped.", "partly": "The step partly helped.", "did_not_help": "The step did not help."}[helpfulness]
    event_id = _write_diary(db, owner, planting, "outcome", f"{label} {note}".strip(), row["work_event_id"])
    result = record_outcome(
        db, decision_id, observed, status, notes=note, outcome_measure_quality=0.90,
        feedback_completeness=1.0, outcome_unit=OUTCOME_UNIT, enable_erp_update=False, commit=False,
    )
    summary = {"helpfulness": helpfulness, "relationship_updated": result["adaptive_update"]["r_updated"],
               "cnda_status": result["cnda"]["status"]}
    db.execute(
        """UPDATE cultivation_care_decisions
           SET outcome_event_id = ?, outcome_request_key = ?, outcome_request_digest = ?, outcome_json = ?
           WHERE decision_id = ?""", (event_id, key, digest, json.dumps(summary), decision_id),
    )
    return _case(db.execute(CASE_QUERY + " WHERE link.decision_id = ?", (decision_id,)).fetchone())


def get_activity(db, *, owner):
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
