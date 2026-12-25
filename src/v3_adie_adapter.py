"""Final Phase 3: Production V3 + ADIE-1 Integration Adapter (Backward-Compatible & Rollback-Safe)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from src.data_v3.research_inference import ResearchV3InferenceEngine
from src.data_v3.unified_repository import UnifiedV3EvidenceRepository

ACRES_TO_HECTARES = 0.40468564224
DEFAULT_ENGINE_VERSION = os.environ.get("AGRONEXUS_ENGINE_VERSION", "v3_adie1")
REGISTRY_PATH = Path("models/PRODUCTION_MODEL_REGISTRY.json")


@lru_cache(maxsize=2)
def load_production_registry(path: str | Path = REGISTRY_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _get_v3_engine() -> ResearchV3InferenceEngine:
    return ResearchV3InferenceEngine()


@lru_cache(maxsize=1)
def _get_v3_repo() -> UnifiedV3EvidenceRepository:
    return UnifiedV3EvidenceRepository()


def enrich_patent_recommendations_v3(
    base_result: dict[str, Any],
    *,
    state_name: str,
    district_name: str,
    budget: Optional[float],
    area_acres: float,
    season: str,
    decision_date: str = "2025-01-01",
    engine_version: Optional[str] = None,
) -> dict[str, Any]:
    """Enrich authoritative ADIE-1 patent recommendations with V3 physical yield, market, cost, & risk.

    Preserves exact ADIE-1 utility ranking, order, A0-A6 semantics, and phase1 fallback.
    """
    selected_engine = (engine_version or os.environ.get("AGRONEXUS_ENGINE_VERSION", DEFAULT_ENGINE_VERSION)).strip().lower()
    if selected_engine == "phase1":
        return {
            **base_result,
            "engine_version": "phase1",
            "rollback_available": True,
        }

    reg = load_production_registry()
    v3_engine = _get_v3_engine()
    v3_repo = _get_v3_repo()
    area_ha = float(area_acres) * ACRES_TO_HECTARES
    erp_suppressed = list((base_result.get("patent_framework") or {}).get("suppressed_attributes") or [])

    enriched_recs = []
    for rec in base_result.get("recommendations", []):
        crop_id = str(rec.get("crop_id") or rec.get("crop") or "").strip().lower()
        try:
            prof = v3_engine.predict_crop_research_profile(
                state=state_name,
                district=district_name,
                crop_id=crop_id,
                budget_inr=float(budget) if budget is not None else 0.0,
                land_area_acres=float(area_acres),
                decision_date=decision_date,
                season=season,
            )
            ev = v3_repo.get_crop_evidence(
                state=state_name,
                district=district_name,
                crop_id=crop_id,
                decision_date=decision_date,
                season=season,
                land_area_acres=float(area_acres),
            )
            yld = prof["physical_yield_v3"]
            pt_yld = yld.get("point_estimate")
            expected_prod = round(pt_yld * area_ha, 3) if pt_yld is not None else None
            mkt = ev.get("economics_market", {})
            fin = prof["financial_research_compatibility"]
            risk = prof["agricultural_risk"]

            try:
                from src.data_v3.precision_advisory.advisory_orchestrator import build_pre_planting_precision_summary
                pa_sum = build_pre_planting_precision_summary(
                    crop_id=crop_id,
                    state_name=state_name,
                    district_name=district_name,
                )
            except Exception:
                pa_sum = {}

            rec_v3 = {
                **rec,
                "engine_version": "v3_adie1",
                "model_versions": {
                    "suitability": reg["selected_models"]["suitability_full_history"]["selected_version"],
                    "productivity": reg["selected_models"]["productivity_full_history"]["selected_version"],
                    "physical_yield": yld.get("pathway"),
                },
                "v3_physical_yield": {
                    **yld,
                    "expected_production_for_area": expected_prod,
                    "area_hectares": round(area_ha, 4),
                },
                "v3_market_context": {
                    "missingness_status": mkt.get("missingness_status", "unknown"),
                    "compatibility_status": mkt.get("compatibility_status", "unknown"),
                    "latest_mandi_median_inr_qtl": (mkt.get("latest_monthly_mandi") or {}).get("median_price_inr_qtl"),
                    "latest_farm_harvest_inr_qtl": (mkt.get("farm_harvest_price") or {}).get("price_inr_per_qtl"),
                },
                "v3_financial_feasibility": {
                    **fin,
                    "status": "unverified_2026_operational_cost",
                },
                "v3_risk_intelligence": risk,
                "v3_lifecycle": ev.get("lifecycle", {}).get("value", {}),
                "v3_water_assessment": pa_sum.get("water_assessment"),
                "v3_nutrient_considerations": pa_sum.get("nutrient_considerations"),
                "missing_or_restricted_evidence": [
                    *(ev.get("soil", {}).get("restrictions") or []),
                    *(ev.get("water_and_irrigation", {}).get("restrictions") or []),
                    fin.get("restriction"),
                    *([f"erp_withheld:{a}" for a in erp_suppressed] if erp_suppressed else []),
                ],
            }
        except Exception as exc:
            rec_v3 = {
                **rec,
                "engine_version": "v3_adie1_partial_fallback",
                "v3_enrichment_note": f"Preserved ADIE-1 core; V3 enrichment unavailable ({type(exc).__name__})",
            }
        enriched_recs.append(rec_v3)

    return {
        **base_result,
        "engine_version": "v3_adie1",
        "rollback_available": True,
        "production_registry_version": reg.get("registry_version"),
        "recommendations": enriched_recs,
        "top_crops": enriched_recs,
    }
