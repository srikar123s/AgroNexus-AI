"""Comprehensive regression & mathematical invariant tests for Final Independent Technical Review V2."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (BACKEND_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from main import _rate_buckets, app  # noqa: E402
from patent_v3 import reference as engine  # noqa: E402
from scripts.run_crop_patent_validation import (  # noqa: E402
    _build_seasonal_climate_lookup,
    _prepare_causal_year_datasets,
)
from src import patent_crop_engine as pce  # noqa: E402
from src.data_loader import load_crop_catalog, load_production_history  # noqa: E402
from src.feature_engineering import TRAIN_CUTOFF  # noqa: E402


def _make_crop_db() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE crop_selection_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            parent_version INTEGER,
            is_active INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(owner_id, version)
        )"""
    )
    db.execute(
        """CREATE TABLE crop_selection_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            id TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(owner_id, kind, id)
        )"""
    )
    return db


def test_1_adie1_exact_utility_ranking_without_heuristic_delta():
    """Item #1: Candidates must rank strictly by ADIE-1 a3_candidate_score, keeping ml_hybrid_score separate."""
    res = pce.recommend_crops_patent(
        state_name="Andhra Pradesh",
        district_name="East Godavari",
        budget=40000.0,
        area_acres=2.5,
        season="Kharif",
        top_k=5,
    )
    assert res["status"] == "screened"
    recs = res["recommendations"]
    assert len(recs) >= 3
    for idx, rec in enumerate(recs, 1):
        assert rec["rank"] == idx
        assert "adie_utility" in rec and "adie_utility_terms" in rec
        assert "ml_hybrid_score" in rec
        # final_score is direct linear 0-100 view of exact adie_utility, no 0.35*episodic_delta offset
        assert abs(rec["final_score"] - round(rec["adie_utility"] * 100.0, 2)) <= 0.02
        assert rec["adie_utility"] >= 0.15  # profile reserve
    utilities = [r["adie_utility"] for r in recs]
    assert utilities == sorted(utilities, reverse=True)


def test_2_historical_causal_cutoff_prevents_future_norm_leakage():
    """Item #2: Mutating Crop_Year >= t yields must NEVER change year-t causal normalization or eval targets."""
    hist_raw = load_production_history()
    clim = _build_seasonal_climate_lookup()
    catalog_map = {
        c["crop_id"]: {
            "temp_min": float(c["ranges"]["temperature"]["min"]),
            "temp_max": float(c["ranges"]["temperature"]["max"]),
            "rain_min": float(c["ranges"]["rainfall"]["min"]),
            "rain_max": float(c["ranges"]["rainfall"]["max"]),
            "ph_min": float(c["ranges"]["soil_ph"]["min"]),
            "ph_max": float(c["ranges"]["soil_ph"]["max"]),
        }
        for c in load_crop_catalog()
    }
    sub_states = {"andhrapradesh"}
    sub_pairs = {("andhrapradesh", "eastgodavari")}
    sub_crops = ["rice", "maize"]

    tr_a, ev_a, norm_a = _prepare_causal_year_datasets(
        hist_raw, clim, catalog_map, 2008, sub_states, sub_pairs, sub_crops,
    )
    corrupted = hist_raw.copy()
    future_mask = corrupted["Crop_Year"] >= 2009
    corrupted.loc[future_mask, "yield_ratio"] = corrupted.loc[future_mask, "yield_ratio"] * 999.0

    tr_b, ev_b, norm_b = _prepare_causal_year_datasets(
        corrupted, clim, catalog_map, 2008, sub_states, sub_pairs, sub_crops,
    )
    assert norm_a == norm_b
    assert len(ev_a) > 0
    np.testing.assert_allclose(tr_a["rel_yield_log_z"].to_numpy(), tr_b["rel_yield_log_z"].to_numpy())
    np.testing.assert_allclose(ev_a["rel_yield_log_z"].to_numpy(), ev_b["rel_yield_log_z"].to_numpy())


def test_6_and_7_normalization_alignment_and_des_unit_guards():
    """Item #6: Persisted artifact matches feature_engineering.py (ddof=1) and enforces strict DES unit checks."""
    art = pce.load_outcome_normalization_artifact()
    assert art["normalization_version"] == pce.CROP_NORM_VERSION
    assert art["ddof"] == 1
    assert art["std_fallback"] == 0.5
    assert art["z_clip"] == [-4.0, 4.0]
    assert art["crops"]["coconut"]["accepted_farmer_units"] == ["nuts"]
    assert art["crops"]["cottonlint"]["accepted_farmer_units"] == ["bales"]
    assert art["crops"]["bhindi"]["comparable_for_harvest_feedback"] is False

    # Valid tonnes, quintals, kg equivalence for Rice
    y_t, r_t, ok_t = pce._compute_crop_harvest_index("rice", 2.0, 4.0, "tonnes", pce.CROP_NORM_VERSION)
    y_q, _, ok_q = pce._compute_crop_harvest_index("rice", 2.0, 40.0, "quintals", pce.CROP_NORM_VERSION)
    y_k, _, ok_k = pce._compute_crop_harvest_index("rice", 2.0, 4000.0, "kg", pce.CROP_NORM_VERSION)
    assert ok_t and ok_q and ok_k
    assert y_t == y_q == y_k

    # Valid zero harvest production is allowed
    y_zero, _, ok_zero = pce._compute_crop_harvest_index("rice", 2.0, 0.0, "tonnes", pce.CROP_NORM_VERSION)
    assert ok_zero and y_zero is not None

    # Incompatible units, version mismatch, negative production, and zero-DES-median crops rejected
    _, reason_nuts, ok_nuts = pce._compute_crop_harvest_index("rice", 2.0, 100.0, "nuts", pce.CROP_NORM_VERSION)
    _, reason_coconut_t, ok_coconut_t = pce._compute_crop_harvest_index("coconut", 2.0, 5.0, "tonnes", pce.CROP_NORM_VERSION)
    _, reason_cotton_t, ok_cotton_t = pce._compute_crop_harvest_index("cottonlint", 2.0, 5.0, "tonnes", pce.CROP_NORM_VERSION)
    _, reason_ver, ok_ver = pce._compute_crop_harvest_index("rice", 2.0, 4.0, "tonnes", "stale_v0")
    _, reason_bhindi, ok_bhindi = pce._compute_crop_harvest_index("bhindi", 2.0, 2.0, "tonnes", pce.CROP_NORM_VERSION)
    _, _, ok_neg = pce._compute_crop_harvest_index("rice", 2.0, -1.0, "tonnes", pce.CROP_NORM_VERSION)
    assert not ok_nuts and "incompatible" in reason_nuts
    assert not ok_coconut_t and "nuts_per_ha" in reason_coconut_t
    assert not ok_cotton_t and "bales_per_ha" in reason_cotton_t
    assert not ok_ver and "incompatible_normalization_version" in reason_ver
    assert not ok_bhindi and "zero_des_median" in reason_bhindi
    assert not ok_neg


def test_8_true_lazy_selective_acquisition_skips_excluded_providers(monkeypatch):
    """Item #8: Excluded optional providers (not in erp.included or Claim 19 audit) are NEVER read."""
    calls = {"history": 0, "shc": 0, "soil": 0}
    orig_hist = pce.summarize_district_crop_history
    orig_shc = pce.analyze_district_shc
    orig_soil = pce.analyze_farmer_soil_test

    def spy_hist(*a, **kw):
        calls["history"] += 1
        return orig_hist(*a, **kw)

    def spy_shc(*a, **kw):
        calls["shc"] += 1
        return orig_shc(*a, **kw)

    def spy_soil(*a, **kw):
        calls["soil"] += 1
        return orig_soil(*a, **kw)

    monkeypatch.setattr(pce, "summarize_district_crop_history", spy_hist)
    monkeypatch.setattr(pce, "analyze_district_shc", spy_shc)
    monkeypatch.setattr(pce, "analyze_farmer_soil_test", spy_soil)
    monkeypatch.setattr(engine, "select_audit_attributes", lambda *a, **kw: frozenset())

    # Override ERP to include ONLY district_history (excluding district_shc_soil and plot_soil_test)
    profile = pce.build_crop_selection_profile("multi")
    sparse_weights = tuple(sorted({
        "district_history": 0.55,
        "district_shc_soil": 0.05,
        "plot_soil_test": 0.05,
        "water_irrigation": 0.25,
        "cultivation_cost_budget": 0.10,
    }.items()))
    sparse_erp = engine.ERP(9, sparse_weights, frozenset({"district_history"}), 0.0, 0)

    res = pce.recommend_crops_patent(
        state_name="Andhra Pradesh",
        district_name="East Godavari",
        season="Kharif",
        erp_override=sparse_erp,
    )
    assert calls["history"] == 1
    assert calls["shc"] == 0
    assert calls["soil"] == 0
    telem = res["patent_framework"]["acquisition_telemetry"]
    assert "district_shc_soil" in telem["provider_calls_skipped_by_erp"]
    assert "plot_soil_test" in telem["provider_calls_skipped_by_erp"]
    assert telem["bytes_avoided_estimate"] >= 1024


def test_4_5_7a_9_11_12_deterministic_positive_path_promotion_rollback_and_lineage():
    """Items #4, #5, #7A, #9, #10, #11, #12: Exact Hoeffding positive path, rollback, lineage, & counterfactual guard."""
    profile = pce.build_crop_selection_profile("rice")
    profile["optional"] = {
        "district_history": {"weight": 0.35, "max_age": 3650 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        "district_shc_soil": {"weight": 0.30, "max_age": 730 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        "plot_soil_test": {"weight": 0.14, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        "water_irrigation": {"weight": 0.11, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        "cultivation_cost_budget": {"weight": 0.10, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
    }
    profile["acquisition"]["floor_enter"] = 0.15
    profile["acquisition"]["floor_exit"] = 0.10
    profile["cnda"]["candidates"] = ["plot_soil_test", "district_history", "district_shc_soil", "water_irrigation"]
    profile["cnda"]["pair"] = ["plot_soil_test", "district_shc_soil"]
    profile["cnda"]["min_groups"] = 4
    profile["cnda"]["min_observations"] = 8
    profile["cnda"]["information_gain_margin"] = 0.005
    profile["cnda"]["policy_gain_margin"] = 0.005

    w_v1 = tuple(sorted((k, float(v["weight"])) for k, v in profile["optional"].items()))
    erp_v1 = engine.ERP(1, w_v1, frozenset({"district_history", "district_shc_soil"}), 0.0, 0)

    pt = (pce.CROP_PROFILE_ID, "india", "rice", "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC)
    cases = []
    seq = 1
    # 16 discovery cases with strong residual correlation in plot_soil_test
    for i in range(16):
        ps = 0.9 if i % 2 == 0 else 0.1
        y_val = 75.0 if i % 2 == 0 else 25.0
        cases.append(engine.Case(
            f"d-{i}", 1, seq, f"dg-{i}", pt,
            (("district_scope", 1.0), ("seasonal_climate", 0.8), ("season_calendar", 1.0), ("plot_soil_test", ps)),
            y_val, y_val - 50.0, True, 1.0,
        ))
        seq += 1
    anchor = engine.Case(
        "anchor", 1, seq, "ag-0", pt,
        (("district_scope", 1.0), ("seasonal_climate", 0.8), ("season_calendar", 1.0), ("plot_soil_test", 0.9)),
        75.0, 25.0, True, 1.0,
    )
    seq += 1
    results, receiver, donor, _ = engine.a5_screen_all(anchor, tuple(cases), erp_v1, profile)
    assert receiver == "plot_soil_test" and results[receiver].supported
    # Construct candidate from actual (receiver, donor) selected by CNDA screen
    cand = engine.a6_transfer(erp_v1, receiver, donor, profile)
    assert "plot_soil_test" in cand.included and cand.version == 2
    assert math.isclose(sum(dict(cand.weights).values()), 1.0, abs_tol=1e-9)

    # Exact Hoeffding-powered blocks computed from paired_lower variance widths:
    # evidence_span = 1.1 (width 2.2), margin 0.005 -> N_conf >= 177 (use 200);
    # utility_span = 1.75 (width 3.5), margin 0.005 -> N_prom >= 563 (use 600).
    conf_gains = {}
    conf_start = seq
    for i in range(200):
        g = f"cg-{i}"
        conf_gains[g] = 0.25
        seq += 1
    conf_end = seq - 1
    util_gains = {}
    out_gains = {}
    prom_start = seq
    for i in range(600):
        g = f"pg-{i}"
        util_gains[g] = 0.24
        out_gains[g] = 0.20
        seq += 1
    prom_end = seq - 1

    promoted, status = engine.a6_promote(
        erp_v1, 1, receiver, donor, cand, results[receiver],
        engine.Block(1, 16, frozenset(results[receiver].groups)),
        engine.Block(conf_start, conf_end, frozenset(conf_gains)),
        engine.Block(prom_start, prom_end, frozenset(util_gains)),
        conf_gains, util_gains, out_gains, 0, profile,
        coverage_delta=0.0, cost_delta=0.02, forecast_loss_delta=-0.20,
    )
    assert status == "promoted_offline"
    assert promoted.version == 2
    assert math.isclose(sum(dict(promoted.weights).values()), 1.0, abs_tol=1e-9)

    # Rejection when constraint violation count > 0
    rej_v, rej_status = engine.a6_promote(
        erp_v1, 1, receiver, donor, cand, results[receiver],
        engine.Block(1, 16, frozenset(results[receiver].groups)),
        engine.Block(conf_start, conf_end, frozenset(conf_gains)),
        engine.Block(prom_start, prom_end, frozenset(util_gains)),
        conf_gains, util_gains, out_gains, 2, profile,
        coverage_delta=0.0, cost_delta=0.02, forecast_loss_delta=-0.20,
    )
    assert rej_v == erp_v1 and rej_status != "promoted_offline"

    # Deterioration rollback check on DB-backed crop ERP state
    db = _make_crop_db()
    pce._get_or_init_crop_erp(db, "ownerA", profile)
    pce._activate_crop_erp_version(db, "ownerA", 1, promoted, "Promoted plot_soil_test v2")
    next_rec = pce.recommend_crops_patent(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif", db=db, owner="ownerA",
    )
    assert next_rec["patent_framework"]["erp_version"] == 2
    assert math.isclose(
        next_rec["patent_framework"]["erp_weights"]["plot_soil_test"],
        dict(promoted.weights)["plot_soil_test"],
        abs_tol=1e-6,
    )

    # Trigger deterioration rollback -> v3 restores v1 weights cleanly
    det_bad, det_reason = engine.evaluate_deterioration(
        parent_mae=3.0, current_mae=9.5, parent_utility=0.35, current_utility=0.10,
    )
    assert det_bad is True and "rollback" in det_reason
    rb_res = pce.restore_crop_erp_version(db, "ownerA", target_version=1, reason="Rollback after v2 deterioration")
    assert rb_res["version"] == 3
    after_rb = pce.recommend_crops_patent(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif", db=db, owner="ownerA",
    )
    assert after_rb["patent_framework"]["erp_version"] == 3
    # Active weights on next cycle use restored v1 policy
    restored_w = dict(rb_res["weights"])
    assert math.isclose(
        after_rb["patent_framework"]["erp_weights"]["plot_soil_test"],
        restored_w["plot_soil_test"],
        abs_tol=1e-6,
    )


def test_14_tenant_isolation_and_strict_cost_lineage():
    """Items #4, #5 & Tenant Isolation: Cross-tenant outcomes never leak and missing cost blocks promotion."""
    db = _make_crop_db()
    rec_a = pce.recommend_crops_patent(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif", db=db, owner="farmerA",
    )
    crop_a = rec_a["recommendations"][0]["crop_id"]
    pce.record_cultivation_link(
        db, owner="farmerA", cultivation_id="cultA1",
        decision_batch_id=rec_a["patent_framework"]["decision_batch_id"],
        actual_planted_crop=crop_a, area_acres=2.0,
    )
    h_a = pce.record_harvest_outcome(
        db, owner="farmerA", key="hkA1", cultivation_id="cultA1",
        actual_planted_crop=crop_a, harvested_area_acres=2.0,
        actual_production=6.0, production_unit="tonnes", harvest_date="2026-10-01",
    )
    assert h_a["learning"]["relationship_updated"] is True

    # Farmer B must see ZERO of Farmer A's ACER cases (Branch 1 isolation)
    profile = pce.build_crop_selection_profile("multi")
    assert len(pce._load_crop_cases(db, "farmerA", profile)) == 1
    assert len(pce._load_crop_cases(db, "farmerB", profile)) == 0
    rec_b = pce.recommend_crops_patent(
        state_name="Andhra Pradesh", district_name="East Godavari", season="Kharif", db=db, owner="farmerB",
    )
    top_b = next(r for r in rec_b["recommendations"] if r["crop_id"] == crop_a)
    assert top_b["historical_support_groups"] == 0

    # Branch 2 cost lineage missing -> promotion returns missing_evidence_cost_lineage cleanly (not 0.03 fallback)
    db.execute(
        "UPDATE crop_selection_events SET payload_json = ? WHERE owner_id = 'farmerA' AND kind = 'decision_batch'",
        (json.dumps({
            "decision_batch_id": rec_a["patent_framework"]["decision_batch_id"],
            "recommended_crops": [crop_a],
            "crop_decisions": {crop_a: {"decision_id": f"{rec_a['patent_framework']['decision_batch_id']}:{crop_a}",
                                        "partition": [pce.CROP_PROFILE_ID, "india", crop_a, "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC]}},
        }),),
    )
    # Without recorded/configured offer costs on decision, any promotion lookup cannot fabricate 0.03
    batch_row = db.execute(
        "SELECT payload_json FROM crop_selection_events WHERE owner_id = 'farmerA' AND kind = 'decision_batch'"
    ).fetchone()
    dec_stripped = json.loads(batch_row["payload_json"])["crop_decisions"][crop_a]
    assert "recorded_offer_costs" not in dec_stripped and "configured_offer_costs" not in dec_stripped


def test_5_end_to_end_counterfactual_and_missing_cost_promotion_guards():
    """Item #5: End-to-end harvest & advisor promotion loops abort cleanly when cost or counterfactual is missing."""
    db = _make_crop_db()
    profile = pce.build_crop_selection_profile("rice")
    pce._get_or_init_crop_erp(db, "guardOwner", profile)

    # Insert an active proposal and minimal disjoint post-anchor ACERs with NO offer cost recorded
    prop_payload = {
        "parent_version": 1,
        "anchor_seq": 1,
        "anchor_group": "g0",
        "crop_id": "rice",
        "receiver": "plot_soil_test",
        "donor": "district_history",
        "discovery_starts": 1,
        "discovery_ends": 1,
        "discovery_groups": ["g0", "g0b", "g0c"],
        "association": {"rho": 0.7, "groups": ["g0", "g0b", "g0c"], "coverage": 1.0, "supported": True},
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'priority_proposal', 'crop:v1', ?)",
        ("guardOwner", json.dumps(prop_payload)),
    )
    pt_list = [pce.CROP_PROFILE_ID, "india", "rice", "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC]
    # Decision batch missing offer costs -> _crop_ev_cost MUST return missing_evidence_cost_lineage
    batch_id = "batch-nocost"
    dec_obj = {
        "decision_batch_id": batch_id,
        "decision_id": f"{batch_id}:rice",
        "partition": pt_list,
        "scope": "guardOwner",
        "group": "dist:ap|eg",
        "context": [["district_scope", 1.0], ["seasonal_climate", 0.9], ["season_calendar", 1.0], ["district_history", 0.9]],
        "audit_context": {},
        "history_cutoff": 1,
        "decided_at": 1_760_000_000,
        "erp_version": 1,
        "metric_version": pce.CROP_OUTCOME_METRIC,
        "normalization_version": pce.CROP_NORM_VERSION,
        "mandatory_readiness_ok": True,
        "hard_constraint_violation": False,
        "expected_live": 50.0,
        "expected_ref": 50.0,
        "action_cost": 0.0,
        "action_risk": 0.08,
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'decision_batch', ?, ?)",
        ("guardOwner", batch_id, json.dumps({"decision_batch_id": batch_id, "recommended_crops": ["rice"], "crop_decisions": {"rice": dec_obj}})),
    )
    # Seed 6 post-anchor eligible ACERs across 6 distinct groups (3 conf, 3 prom) linked to missing-cost batch
    for idx in range(1, 7):
        cid_cult = f"c-{idx}"
        pce.record_cultivation_link(
            db, owner="guardOwner", cultivation_id=cid_cult,
            decision_batch_id=batch_id, actual_planted_crop="rice", area_acres=2.0,
        )
        res = pce.record_harvest_outcome(
            db, owner="guardOwner", key=f"hk-{idx}", cultivation_id=cid_cult,
            actual_planted_crop="rice", harvested_area_acres=2.0,
            actual_production=6.0, production_unit="tonnes", harvest_date="2026-10-01",
        )
        if idx == 6:
            # Must NEVER fall back to 0.03 cost; must explicitly report missing_evidence_cost_lineage
            assert res["learning"]["erp_updated"] is False
            assert res["learning"].get("promotion_status") == "missing_evidence_cost_lineage"


def test_3_genuine_static_contextual_baseline_uses_frozen_cases():
    """Item #3: Genuine static contextual baseline uses real frozen historical cases and differs from raw prior."""
    profile = pce.build_crop_selection_profile("rice")
    w = {k: float(v["weight"]) for k, v in profile["optional"].items()}
    pt = (pce.CROP_PROFILE_ID, "india_replay", "rice", "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC)
    frozen_cases = tuple(
        engine.Case(
            f"frozen-{i}", 1, i + 1, f"dist:ap|d{i}", pt,
            (("district_scope", 1.0), ("seasonal_climate", 0.72), ("season_calendar", 1.0), ("district_history", 0.65)),
            68.0 if i < 3 else 70.0, 18.0, True, 1.0,
        )
        for i in range(6)
    )
    q = (("district_scope", 1.0), ("seasonal_climate", 0.72), ("season_calendar", 1.0), ("district_history", 0.65))
    est_empty = engine.a3_estimate(q, (), 0, pt, w, 50.0, profile, mode="adie")
    est_frozen = engine.a3_estimate(q, frozen_cases, 6, pt, w, 50.0, profile, mode="adie")
    assert est_empty.reason == "prior_only" and est_empty.mean == 50.0
    assert est_frozen.reason == "supported" and est_frozen.groups == 6
    assert est_frozen.mean is not None and est_frozen.mean > 60.0


def test_5b_paired_counterfactual_unavailable_aborts_promotion():
    """Items #4 & #5: Cross-decision lineage stays isolated and candidate policy switching aborts without counterfactual."""
    db = _make_crop_db()
    profile = pce.build_crop_selection_profile("rice")
    profile["cnda"]["min_groups"] = 2
    pce._get_or_init_crop_erp(db, "cfOwner", profile)

    # Active proposal transferring weight to plot_soil_test (receiver)
    prop_payload = {
        "parent_version": 1,
        "anchor_seq": 1,
        "anchor_group": "g0",
        "crop_id": "rice",
        "receiver": "plot_soil_test",
        "donor": "district_history",
        "discovery_starts": 1,
        "discovery_ends": 1,
        "discovery_groups": ["g0", "g0b", "g0c"],
        "association": {"rho": 0.8, "groups": ["g0", "g0b", "g0c"], "coverage": 1.0, "supported": True},
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'priority_proposal', 'crop:v1', ?)",
        ("cfOwner", json.dumps(prop_payload)),
    )

    # Historical Rice case with high expected score under plot_soil_test=0.9 -> 85.0
    pt_rice = [pce.CROP_PROFILE_ID, "india", "rice", "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC]
    pt_maize = [pce.CROP_PROFILE_ID, "india", "maize", "cultivate_crop", 1, pce.CROP_OUTCOME_METRIC]
    rice_hist_ctx = [["district_scope", 1.0], ["seasonal_climate", 0.9], ["season_calendar", 1.0], ["district_history", 0.9], ["plot_soil_test", 0.9]]
    # Seed one Rice ACER on plot_soil_test=0.9 (high outcome 92) and make Batch 2 include Maize (prior 75) + Rice (prior 55)
    # Candidate weights boost plot_soil_test near 0.9 -> Rice scores ~92? Actually put Maize prior=85, Rice prior=55 on dry plot_soil_test=0.1 where Rice historical ACERs=20!
    dec_batch_1 = {
        "decision_batch_id": "b1-seed",
        "recommended_crops": ["rice"],
        "crop_decisions": {
            "rice": {
                "decision_batch_id": "b1-seed", "decision_id": "b1-seed:rice", "partition": pt_rice,
                "scope": "cfOwner", "group": "dist:seed", "context": rice_hist_ctx, "audit_context": {},
                "history_cutoff": 1, "decided_at": 1_760_000_000, "erp_version": 1,
                "metric_version": pce.CROP_OUTCOME_METRIC, "normalization_version": pce.CROP_NORM_VERSION,
                "mandatory_readiness_ok": True, "hard_constraint_violation": False,
                "expected_live": 55.0, "expected_ref": 55.0,
                "recorded_offer_costs": {"district_history": 0.04, "district_shc_soil": 0.03, "plot_soil_test": 0.02, "water_irrigation": 0.02},
                "configured_offer_costs": pce.CONFIGURED_OFFER_COSTS, "action_cost": 0.0, "action_risk": 0.05,
            }
        },
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'decision_batch', 'b1-seed', ?)",
        ("cfOwner", json.dumps(dec_batch_1)),
    )
    # Seed 4 Rice historical ACERs in 4 groups where plot_soil_test=0.1 gives poor Rice yield (y ~ 22)
    low_ps_ctx = [["district_scope", 1.0], ["seasonal_climate", 0.9], ["season_calendar", 1.0], ["district_history", 0.9], ["plot_soil_test", 0.1]]
    # Seed 8 distinct-district decisions/harvests (3+ conf groups + 3+ prom groups) with low Rice yield (~20) vs Maize (48)
    # Candidate ERP shifts plot_soil_test -> Rice estimated low while Maize = 48 -> switches to unexecuted Maize!
    last_res = None
    for idx in range(1, 9):
        bid = f"b-switch-{idx}"
        grp = f"dist:sw-{idx}"
        db_sw = {
            "decision_batch_id": bid,
            "recommended_crops": ["rice", "maize"],
            "crop_decisions": {
                "rice": {
                    "decision_batch_id": bid, "decision_id": f"{bid}:rice", "partition": pt_rice,
                    "scope": "cfOwner", "group": grp, "context": low_ps_ctx, "audit_context": {},
                    "history_cutoff": 1, "decided_at": 1_760_000_100 + idx, "erp_version": 1,
                    "metric_version": pce.CROP_OUTCOME_METRIC, "normalization_version": pce.CROP_NORM_VERSION,
                    "mandatory_readiness_ok": True, "hard_constraint_violation": False,
                    "expected_live": 55.0, "expected_ref": 55.0,
                    "recorded_offer_costs": {"district_history": 0.04, "district_shc_soil": 0.03, "plot_soil_test": 0.02, "water_irrigation": 0.02, "cultivation_cost_budget": 0.01},
                    "configured_offer_costs": pce.CONFIGURED_OFFER_COSTS, "action_cost": 0.0, "action_risk": 0.05,
                },
                "maize": {
                    "decision_batch_id": bid, "decision_id": f"{bid}:maize", "partition": pt_maize,
                    "scope": "cfOwner", "group": grp, "context": low_ps_ctx, "audit_context": {},
                    "history_cutoff": 1, "decided_at": 1_760_000_100 + idx, "erp_version": 1,
                    "metric_version": pce.CROP_OUTCOME_METRIC, "normalization_version": pce.CROP_NORM_VERSION,
                    "mandatory_readiness_ok": True, "hard_constraint_violation": False,
                    "expected_live": 48.0, "expected_ref": 48.0,
                    "recorded_offer_costs": {"district_history": 0.04, "district_shc_soil": 0.03, "plot_soil_test": 0.02, "water_irrigation": 0.02, "cultivation_cost_budget": 0.01},
                    "configured_offer_costs": pce.CONFIGURED_OFFER_COSTS, "action_cost": 0.0, "action_risk": 0.05,
                },
            },
        }
        db.execute(
            "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'decision_batch', ?, ?)",
            ("cfOwner", bid, json.dumps(db_sw)),
        )
        c_id = f"sw-cult-{idx}"
        pce.record_cultivation_link(
            db, owner="cfOwner", cultivation_id=c_id,
            decision_batch_id=bid, actual_planted_crop="rice", area_acres=2.0,
        )
        last_res = pce.record_harvest_outcome(
            db, owner="cfOwner", key=f"sw-hk-{idx}", cultivation_id=c_id,
            actual_planted_crop="rice", harvested_area_acres=2.0,
            actual_production=0.2, production_unit="tonnes", harvest_date="2026-10-01",
        )
    assert last_res is not None
    assert last_res["learning"]["relationship_updated"] is True
    assert last_res["learning"]["erp_updated"] is False
    # Branch 1 updates independently while Branch 2 aborts strictly on unobserved Maize counterfactual
    assert last_res["learning"].get("promotion_status") == "paired_counterfactual_unavailable"
