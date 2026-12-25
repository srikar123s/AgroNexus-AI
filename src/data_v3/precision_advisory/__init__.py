"""Phase A: Precision Farm Advisory Intelligence (Irrigation, Fertilizer, Risk).

Authoritative, evidence-based, non-fabricating agronomic advisory package that reuses
V3 unified datasets, FAO-56 water parameters, EcoCrop bounds, Soil Health Card context,
saved plot soil tests, CGWB 2025 groundwater, and Open-Meteo weather forecasts.
"""
from src.data_v3.precision_advisory.advisory_orchestrator import (
    build_cultivation_precision_advisory,
    build_pre_planting_precision_summary,
)
from src.data_v3.precision_advisory.cultivation_risk_engine import (
    assess_cultivation_risks,
)
from src.data_v3.precision_advisory.fertilizer_intelligence import (
    compute_fertilizer_guidance,
)
from src.data_v3.precision_advisory.irrigation_intelligence import (
    compute_irrigation_advisory,
    estimate_crop_stage_v3,
)

__all__ = [
    "build_cultivation_precision_advisory",
    "build_pre_planting_precision_summary",
    "assess_cultivation_risks",
    "compute_fertilizer_guidance",
    "compute_irrigation_advisory",
    "estimate_crop_stage_v3",
]
