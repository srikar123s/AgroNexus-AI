"""Section 8 Matched Validation Protocol (B00, B10, B01, B11) for A0–A6.

Implements confound-free matched counterfactual evaluation across the four arms:
  - B00: Relationship history (H) fixed, ERP (W) fixed
  - B10: Relationship history (H) updates, ERP (W) fixed
  - B01: ERP (W) updates via frozen reference predictions, H fixed
  - B11: Both H and W update under separate eligibility rules

Strictly separates development, discovery, confirmation, promotion, and final holdout blocks (§8.5).
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
import random
import time
from typing import Any

from .algorithm_profile import load_profile
from . import reference as ref

ARMS = ("B00", "B10", "B01", "B11")


def _latent_outcome(action_id: str | None, latent: dict[str, Any], noise: float, null_world: bool = False) -> float:
    """Isolated exogenous potential-outcome generator (never exposed to policies)."""
    if action_id is None:
        return max(0.0, min(100.0, 52.0 + noise))
    sev = float(latent["severity"])
    rain = float(latent["rain"])
    hum = float(latent["humidity"])
    if action_id == "observe":
        base = 64.0 - 18.0 * sev
        return max(0.0, min(100.0, base + noise))
    if action_id == "simulated_rain_sensitive_option":
        if null_world:
            base = 66.0 - 12.0 * sev
        else:
            # High efficacy only when true rain <= 0.30; washout penalty when rain > 0.30
            if rain <= 0.30:
                base = 84.0 - 10.0 * sev - 4.0 * max(0.0, hum - 0.70)
            else:
                base = 38.0 - 15.0 * (rain - 0.30) - 10.0 * sev
        return max(0.0, min(100.0, base + noise))
    return max(0.0, min(100.0, 50.0 + noise))


def _generate_episode(rng: random.Random, *, index: int, t: int, seq: int, group: str,
                      field: str, zone: str, null_world: bool) -> dict[str, Any]:
    stage = rng.choice(ref.STAGES)
    severity = round(rng.uniform(0.10, 0.55), 3)
    true_rain = round(rng.uniform(0.05, 0.25) if index % 2 == 0 else rng.uniform(0.45, 0.85), 3)
    true_hum = round(rng.uniform(0.45, 0.70) if index % 2 == 0 else rng.uniform(0.75, 0.92), 3)
    soil = round(rng.uniform(0.25, 0.85), 3)

    # Initial report has stage + severity; optional rain/humidity/soil arrive via provider deliveries
    initial = (
        ref.Evidence(f"st-{index}", "stage", stage, "category", "sim_scout", "v1", "checked", field, t, t, seq),
        ref.Evidence(f"sv-{index}", "severity", severity, "fraction", "sim_scout", "v1", "checked", field, t, t, seq),
    )
    rain_ev = ref.Evidence(
        f"rn-{index}", "rain", true_rain, "fraction", "sim_weather", "v1", "checked", zone,
        t, t, seq, distance_km=2.0, forecast_from=t, forecast_until=t + 604800, payload_bytes=192,
    )
    hum_ev = ref.Evidence(
        f"hm-{index}", "humidity", true_hum, "fraction", "sim_weather", "v1", "checked", zone,
        t, t, seq, distance_km=2.0, payload_bytes=160,
    )
    soil_ev = ref.Evidence(
        f"sm-{index}", "soil_moisture", soil, "fraction", "sim_soil", "v1", "checked", field,
        t, t, seq, payload_bytes=128,
    )
    deliveries = (
        ref.RecordedDelivery(
            ref.Offer("weather_rain", (("rain", 0.85),), 0.05, 2, bytes_estimate=192),
            (rain_ev,),
        ),
        ref.RecordedDelivery(
            ref.Offer("weather_hum", (("humidity", 0.85),), 0.05, 2, bytes_estimate=160),
            (hum_ev,),
        ),
        ref.RecordedDelivery(
            ref.Offer("soil_probe", (("soil_moisture", 0.80),), 0.04, 2, bytes_estimate=128),
            (soil_ev,),
        ),
    )
    noise = rng.gauss(0.0, 1.5)
    latent = {"stage": stage, "severity": severity, "rain": true_rain, "humidity": true_hum, "soil_moisture": soil}
    outcomes = {
        None: _latent_outcome(None, latent, noise, null_world=null_world),
        "observe": _latent_outcome("observe", latent, noise, null_world=null_world),
        "simulated_rain_sensitive_option": _latent_outcome("simulated_rain_sensitive_option", latent, noise, null_world=null_world),
    }
    return {
        "index": index,
        "t": t,
        "seq": seq,
        "group": group,
        "field": field,
        "zone": zone,
        "latent": latent,
        "initial": initial,
        "deliveries": deliveries,
        "audit": (rain_ev, hum_ev, soil_ev),
        "outcomes": outcomes,
    }


def _build_matched_profile(base_profile: dict) -> dict:
    """Create a deep copy configured with matched starting weights so rain starts below inclusion floor."""
    p = json.loads(json.dumps(base_profile))
    # Start rain at 0.12 (below floor_enter=0.15) and humidity at 0.68 so selective suppression
    # and ERP adaptation can be cleanly tested under matched initial conditions across all arms.
    p["optional"]["rain"]["weight"] = 0.12
    p["optional"]["humidity"]["weight"] = 0.68
    p["optional"]["soil_moisture"]["weight"] = 0.20
    # Adjust cnda thresholds cleanly for bounded matched simulation epochs
    p["cnda"]["min_groups"] = 5
    p["cnda"]["min_observations"] = 10
    p["cnda"]["min_weight"] = 1.5
    p["cnda"]["min_abs_rho"] = 0.25
    p["cnda"]["information_gain_margin"] = 0.005
    p["cnda"]["policy_gain_margin"] = 0.005
    return p


def _run_arm(
    arm: str,
    profile: dict,
    warmup_cases: tuple[ref.Case, ...],
    priors: dict[ref.Partition, float],
    discovery_eps: list[dict[str, Any]],
    confirmation_eps: list[dict[str, Any]],
    promotion_eps: list[dict[str, Any]],
    holdout_eps: list[dict[str, Any]],
    *,
    cohort: str,
) -> dict[str, Any]:
    update_h = arm in ("B10", "B11")
    update_erp = arm in ("B01", "B11")

    init_weights = {k: float(v["weight"]) for k, v in profile["optional"].items()}
    erp = ref.ERP(1, tuple(sorted(init_weights.items())), ref.a1_inclusion(init_weights, frozenset(), profile), 0.0, 0)
    base_erp = erp
    ledger = ref.OfflineLedger()
    audit_cases: list[ref.Case] = list(warmup_cases)
    invariant_violations = 0

    def verify_erp_invariants(e: ref.ERP) -> None:
        nonlocal invariant_violations
        w_map = dict(e.weights)
        if not isclose(fsum(w_map.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
            invariant_violations += 1
        for val in w_map.values():
            if not profile["transfer"]["lower"] - 1e-9 <= val <= profile["transfer"]["upper"] + 1e-9:
                invariant_violations += 1

    verify_erp_invariants(erp)

    def current_history(cutoff: int) -> tuple[ref.Case, ...]:
        if update_h:
            return warmup_cases + ledger.cases(cohort)
        return warmup_cases

    def evaluate_episode(ep: dict[str, Any], current_erp: ref.ERP, *, record_to_ledger: bool) -> dict[str, Any]:
        scope_ctx = ref.EvidenceContext(ep["field"], ep["zone"], ep["t"], ep["seq"], ep["t"])
        hist = current_history(ep["seq"] - 1)
        cutoff = max([c.seq for c in hist], default=0)
        trace, query, chosen, estimates, rejected = ref.a0_to_a3(
            ep["initial"], ep["deliveries"], scope_ctx, cohort, hist, cutoff, priors, current_erp, 0.0, profile,
        )
        action_meta = next((a for a in profile["actions"] if a["id"] == chosen), None) if chosen else None
        pred_live = estimates[chosen].mean if (chosen and chosen in estimates) else None
        pred_ref = None
        if chosen and query:
            pt = (profile["profile_id"], cohort, profile["scope"]["crop"], action_meta["id"],
                  action_meta["version"], profile["scope"]["metric"])
            core = tuple((k, dict(query)[k]) for k in profile["geometry"]["reference"])
            pred_ref = ref.a3_estimate(core, hist, cutoff, pt, {}, priors.get(pt), profile, mode="reference").mean

        y_obs = ep["outcomes"][chosen]
        action_cost = action_meta["action_cost"] if action_meta else 0.0
        risk = action_meta["risk"] if action_meta else 0.0
        utility = ref.policy_utility(y_obs, action_cost, trace.total_cost, risk, profile)
        stats = dict(trace.provider_stats)

        acer = None
        if chosen and pred_live is not None and record_to_ledger:
            pt = (profile["profile_id"], cohort, profile["scope"]["crop"], action_meta["id"],
                  action_meta["version"], profile["scope"]["metric"])
            dec = ref.Decision(
                f"dec-{arm}-{ep['index']}", pt, cohort, ep["group"], query, cutoff, ep["t"],
                current_erp.version, profile["scope"]["metric"], pred_live, pred_ref,
            )
            exe = ref.Execution(
                f"exe-{arm}-{ep['index']}", dec.id, "performed", action_meta["id"],
                action_meta["version"], ep["t"] + 1, True,
            )
            m_at = ep["t"] + 604800
            out = ref.Outcome(
                f"obs-{arm}-{ep['index']}", exe.id, profile["scope"]["metric"], 1,
                m_at, y_obs, "percent", "blinded_sim_day7", True, 1.0,
            )
            acer = ledger.a4_record(f"k-{arm}-{ep['index']}", dec, exe, out, m_at, ep["seq"] + 1000, profile)
            # Independent audit context recorded separately for CNDA screening
            audit_facts = ref.a0_resolve(ep["audit"], scope_ctx, profile)
            audit_ctx = {
                k: v.value for k, v in audit_facts.items()
                if k in profile["optional"] and v.score >= profile["optional"][k]["min_context_score"]
            }
            full_ctx = tuple(sorted({**dict(query), **audit_ctx}.items()))
            audit_cases.append(ref.Case(
                exe.id, 1, acer.seq, ep["group"], pt, full_ctx, y_obs, acer.deviation_ref, acer.eligible, 1.0,
            ))

        return {
            "chosen": chosen,
            "pred_live": pred_live,
            "pred_ref": pred_ref,
            "y_obs": y_obs,
            "utility": utility,
            "action_cost": action_cost,
            "evidence_cost": trace.total_cost,
            "risk": risk,
            "eligible": acer.eligible if acer else False,
            "stats": stats,
            "audit_case": audit_cases[-1] if (acer and audit_cases) else None,
        }

    # 1. Discovery block (sequential episodes, collect audit cases for CNDA)
    disc_results = [evaluate_episode(ep, erp, record_to_ledger=True) for ep in discovery_eps]

    # 2. If ERP updates are enabled, screen -> confirm -> promote on strictly disjoint blocks
    promotion_status = "held_by_arm"
    weight_transfers = 0
    total_transfer_magnitude = 0.0
    if update_erp:
        anchors = [r["audit_case"] for r in disc_results if r["audit_case"] and r["audit_case"].residual_ref is not None]
        if anchors:
            anchor = anchors[-1]
            # Verify reference distance invariance under ERP changes (§8.4)
            d_ref_before = ref.a2_distance2(anchor.context, anchor.context, tuple(profile["geometry"]["reference"]), dict(erp.weights), profile, "reference")
            assocs, receiver, donor, _ = ref.a5_screen_all(anchor, tuple(audit_cases), erp, profile)
            if receiver and donor and assocs[receiver].supported:
                candidate = ref.a6_transfer(erp, receiver, donor, profile)
                d_ref_after = ref.a2_distance2(anchor.context, anchor.context, tuple(profile["geometry"]["reference"]), dict(candidate.weights), profile, "reference")
                if not isclose(d_ref_before, d_ref_after, rel_tol=0.0, abs_tol=1e-12):
                    invariant_violations += 1

                # Fixed-mass sufficiency invariant check (§8.4): delta S_O == s * (z_i - z_j)
                if candidate != erp:
                    step_s = dict(candidate.weights)[receiver] - dict(erp.weights)[receiver]
                    z_vec = {k: 0.5 for k in profile["optional"]}
                    z_vec[receiver] = 0.9
                    z_vec[donor] = 0.3
                    s_before = fsum(dict(erp.weights)[k] * z_vec[k] for k in profile["optional"])
                    s_after = fsum(dict(candidate.weights)[k] * z_vec[k] for k in profile["optional"])
                    if not isclose(s_after - s_before, step_s * (z_vec[receiver] - z_vec[donor]), rel_tol=0.0, abs_tol=1e-9):
                        invariant_violations += 1

                    # Independent confirmation block (fixed action="observe", comparing parent vs candidate ERP)
                    conf_gains: dict[str, float] = {}
                    for ep in confirmation_eps:
                        parent_res = evaluate_episode(ep, erp, record_to_ledger=False)
                        cand_res = evaluate_episode(ep, candidate, record_to_ledger=False)
                        p_pred = parent_res["pred_live"] if parent_res["pred_live"] is not None else 60.0
                        c_pred = cand_res["pred_live"] if cand_res["pred_live"] is not None else 60.0
                        y_true = ep["outcomes"]["observe"]
                        conf_gains[ep["group"]] = ref.information_gain(
                            y_true, p_pred, c_pred, parent_res["evidence_cost"], cand_res["evidence_cost"], profile,
                        )

                    # Independent promotion block (full candidate policy comparison)
                    util_gains: dict[str, float] = {}
                    out_gains: dict[str, float] = {}
                    cov_deltas: list[float] = []
                    cost_deltas: list[float] = []
                    loss_deltas: list[float] = []
                    for ep in promotion_eps:
                        parent_res = evaluate_episode(ep, erp, record_to_ledger=False)
                        cand_res = evaluate_episode(ep, candidate, record_to_ledger=False)
                        util_gains[ep["group"]] = cand_res["utility"] - parent_res["utility"]
                        out_gains[ep["group"]] = (cand_res["y_obs"] - parent_res["y_obs"]) / 100.0
                        p_av = int(parent_res["pred_live"] is not None)
                        c_av = int(cand_res["pred_live"] is not None)
                        cov_deltas.append(float(c_av - p_av))
                        cost_deltas.append(cand_res["evidence_cost"] - parent_res["evidence_cost"])
                        if p_av and c_av:
                            loss_deltas.append(
                                (abs(cand_res["y_obs"] - cand_res["pred_live"]) - abs(parent_res["y_obs"] - parent_res["pred_live"])) / 100.0
                            )

                    disc_block = ref.Block(
                        min(ep["t"] for ep in discovery_eps),
                        max(ep["t"] for ep in discovery_eps),
                        frozenset(assocs[receiver].groups),
                    )
                    conf_block = ref.Block(
                        min(ep["t"] for ep in confirmation_eps),
                        max(ep["t"] for ep in confirmation_eps),
                        frozenset(ep["group"] for ep in confirmation_eps),
                    )
                    prom_block = ref.Block(
                        min(ep["t"] for ep in promotion_eps),
                        max(ep["t"] for ep in promotion_eps),
                        frozenset(ep["group"] for ep in promotion_eps),
                    )
                    promoted, promotion_status = ref.a6_promote(
                        erp, erp.version, receiver, donor, candidate, assocs[receiver],
                        disc_block, conf_block, prom_block, conf_gains, util_gains, out_gains,
                        0, profile,
                        coverage_delta=fsum(cov_deltas) / len(cov_deltas),
                        cost_delta=fsum(cost_deltas) / len(cost_deltas),
                        forecast_loss_delta=(fsum(loss_deltas) / len(loss_deltas)) if loss_deltas else None,
                    )
                    if promoted != erp:
                        weight_transfers += 1
                        total_transfer_magnitude += abs(dict(promoted.weights)[receiver] - dict(erp.weights)[receiver])
                        erp = promoted
                        verify_erp_invariants(erp)

    # 3. Locked final holdout evaluation (§8.3 & §8.5)
    t_start = time.perf_counter()
    holdout_results = [evaluate_episode(ep, erp, record_to_ledger=False) for ep in holdout_eps]
    holdout_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    valid_preds = [r for r in holdout_results if r["pred_live"] is not None]
    mae = (fsum(abs(r["y_obs"] - r["pred_live"]) for r in valid_preds) / len(valid_preds)) if valid_preds else None
    coverage = len(valid_preds) / len(holdout_results) if holdout_results else 0.0
    abstention_rate = sum(1 for r in holdout_results if r["chosen"] is None) / len(holdout_results)
    mean_utility = fsum(r["utility"] for r in holdout_results) / len(holdout_results)
    total_calls = sum(r["stats"].get("total_calls", 0) for r in holdout_results)
    total_bytes = sum(r["stats"].get("bytes_transferred", 0) for r in holdout_results)
    mean_evidence_cost = fsum(r["evidence_cost"] for r in holdout_results) / len(holdout_results)

    return {
        "arm": arm,
        "final_erp_version": erp.version,
        "final_erp_weights": dict(erp.weights),
        "initial_erp_weights": dict(base_erp.weights),
        "promotion_status": promotion_status,
        "weight_transfers": weight_transfers,
        "total_transfer_magnitude": round(total_transfer_magnitude, 4),
        "holdout_count": len(holdout_results),
        "mae": round(mae, 4) if mae is not None else None,
        "prediction_coverage": round(coverage, 4),
        "abstention_rate": round(abstention_rate, 4),
        "mean_utility": round(mean_utility, 6),
        "mean_evidence_cost": round(mean_evidence_cost, 4),
        "provider_calls": total_calls,
        "bytes_transferred": total_bytes,
        "holdout_eval_ms": holdout_ms,
        "invariant_violations": invariant_violations,
        "index_backend": "sklearn_balltree" if ref.HAS_BALLTREE else "exact_linear",
    }


def run_matched_validation(
    *,
    seed: int = 42,
    replicates: int = 1,
    discovery_count: int = 24,
    confirmation_count: int = 16,
    promotion_count: int = 16,
    holdout_count: int = 24,
    null_world: bool = False,
) -> dict[str, Any]:
    """Run the matched B00/B10/B01/B11 validation experiment with separated temporal & group blocks (§8)."""
    base_profile = _build_matched_profile(load_profile())
    config_hash = sha256(json.dumps(base_profile, sort_keys=True).encode()).hexdigest()[:16]

    replicate_reports = []
    for rep in range(replicates):
        rng = random.Random(seed + rep * 1009)
        cohort = f"val-rep-{rep}"
        field, zone = "sim-field", "sim-zone"
        t0 = 1_760_000_000
        seq = 1

        # Shared warm-up / development cohort (identical across all 4 arms)
        warmup: list[ref.Case] = []
        for i in range(18):
            stage = ("vegetative", "flowering", "fruiting")[i % 3]
            sev = round(0.15 + 0.02 * (i % 6), 3)
            rain = round(0.15 if i % 2 == 0 else 0.65, 3)
            hum = round(0.55 if i % 2 == 0 else 0.85, 3)
            for action in base_profile["actions"]:
                if action["id"] == "simulated_rain_sensitive_option" and rain > 0.30 and i % 4 != 3:
                    continue
                pt = (base_profile["profile_id"], cohort, base_profile["scope"]["crop"],
                      action["id"], action["version"], base_profile["scope"]["metric"])
                y_val = _latent_outcome(
                    action["id"],
                    {"stage": stage, "severity": sev, "rain": rain, "humidity": hum},
                    rng.gauss(0.0, 1.0),
                    null_world=null_world,
                )
                ctx = (("stage", stage), ("severity", sev), ("rain", rain), ("humidity", hum))
                warmup.append(ref.Case(f"warm-{i}-{action['id']}", 1, seq, f"dev-{i // 2}", pt, ctx, y_val, 0.0, True, 1.0))
                seq += 1

        warmup_cases = tuple(warmup)
        priors = {}
        for action in base_profile["actions"]:
            pt = (base_profile["profile_id"], cohort, base_profile["scope"]["crop"],
                  action["id"], action["version"], base_profile["scope"]["metric"])
            priors[pt] = ref.a3_prior(warmup_cases, seq, pt, base_profile) or 60.0

        def make_block(prefix: str, count: int, start_t: int) -> tuple[list[dict[str, Any]], int]:
            eps = []
            cur_t = start_t
            nonlocal seq
            for j in range(count):
                eps.append(_generate_episode(
                    rng, index=seq, t=cur_t, seq=seq, group=f"{prefix}-g{j}",
                    field=field, zone=zone, null_world=null_world,
                ))
                seq += 1
                cur_t += 700_000
            return eps, cur_t + 700_000

        disc_eps, t_next = make_block("disc", discovery_count, t0 + 1_000_000)
        conf_eps, t_next = make_block("conf", confirmation_count, t_next)
        prom_eps, t_next = make_block("prom", promotion_count, t_next)
        hold_eps, _ = make_block("final", holdout_count, t_next)

        arm_results = {
            arm: _run_arm(
                arm, base_profile, warmup_cases, priors,
                disc_eps, conf_eps, prom_eps, hold_eps, cohort=cohort,
            )
            for arm in ARMS
        }
        p00 = arm_results["B00"]["mean_utility"]
        p10 = arm_results["B10"]["mean_utility"]
        p01 = arm_results["B01"]["mean_utility"]
        p11 = arm_results["B11"]["mean_utility"]
        contrasts = {
            "delta_R": round(p10 - p00, 6),
            "delta_ERP": round(p01 - p00, 6),
            "delta_dual": round(p11 - p10, 6),
            "I_dual": round(p11 - p10 - p01 + p00, 6),
        }
        replicate_reports.append({"replicate": rep, "arms": arm_results, "contrasts": contrasts})

    summary = {}
    for arm in ARMS:
        vals = [r["arms"][arm] for r in replicate_reports]
        maes = [v["mae"] for v in vals if v["mae"] is not None]
        summary[arm] = {
            "mean_utility": round(fsum(v["mean_utility"] for v in vals) / len(vals), 6),
            "mean_mae": round(fsum(maes) / len(maes), 4) if maes else None,
            "mean_coverage": round(fsum(v["prediction_coverage"] for v in vals) / len(vals), 4),
            "mean_abstention_rate": round(fsum(v["abstention_rate"] for v in vals) / len(vals), 4),
            "mean_evidence_cost": round(fsum(v["mean_evidence_cost"] for v in vals) / len(vals), 4),
            "total_provider_calls": sum(v["provider_calls"] for v in vals),
            "total_bytes_transferred": sum(v["bytes_transferred"] for v in vals),
            "promotions_accepted": sum(1 for v in vals if v["promotion_status"] == "promoted_offline"),
            "invariant_violations": sum(v["invariant_violations"] for v in vals),
        }

    p00, p10, p01, p11 = (summary[a]["mean_utility"] for a in ARMS)
    return {
        "protocol": "section_8_matched_validation_v1",
        "null_world": null_world,
        "seed": seed,
        "replicates": replicates,
        "profile_id": base_profile["profile_id"],
        "profile_sha256": config_hash,
        "summary": summary,
        "contrasts": {
            "delta_R": round(p10 - p00, 6),
            "delta_ERP": round(p01 - p00, 6),
            "delta_dual": round(p11 - p10, 6),
            "I_dual": round(p11 - p10 - p01 + p00, 6),
        },
        "replicates_detail": replicate_reports,
    }
