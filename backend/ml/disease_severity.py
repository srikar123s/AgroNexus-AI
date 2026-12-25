"""Honest, Evidence-Gated Disease Severity & Management Guidance Intelligence.

Scientific rules strictly enforced:
- NEVER equates disease classification confidence, bounding-box size, or lesion count
  with disease severity.
- Computes visible affected leaf area ONLY when compatible leaf + lesion segmentation
  masks are present.
- Returns `healthy` ONLY when a crop model explicitly confirms a healthy class with
  no disease findings.
- Returns `insufficient_evidence` whenever mask/ordinal ground-truth evidence is
  unavailable (explicitly explaining what is missing).
- Never extrapolates a single leaf photo into field-wide disease severity.
- Never issues unsupported chemical prescriptions or dosages.
"""
from __future__ import annotations

from typing import Any, Optional

SEVERITY_VERSION = "phase_b_severity_evidence_gated_v1"

# Non-chemical, evidence-safe general monitoring & cultural guidance only.
CULTURAL_GUIDANCE: dict[str, str] = {
    "blight": "Remove and safely destroy heavily affected leaves away from the field; avoid overhead watering during humid evenings and confirm diagnosis with a local KVK/adviser before any treatment.",
    "blast": "Avoid excessive nitrogen top-dressing and ensure balanced field drainage/airflow; confirm lesion pattern with a local rice extension adviser.",
    "sigatoka": "Prune severely spotted older leaves to reduce spore load and improve canopy ventilation; consult a local horticulture adviser.",
    "leaf spot": "Improve plant spacing/airflow and avoid wetting foliage late in the day; monitor whether spots spread across new leaves.",
    "mildew": "Reduce dense canopy humidity and monitor nearby plants closely; seek KVK advice before choosing any fungicidal spray.",
    "rust": "Track spread on upper vs. lower leaves and avoid walking through wet foliage; consult a local adviser.",
    "curl": "Inspect undersides of leaves for insect vectors (whitefly/thrips) and isolate severely affected plants if practical.",
    "virus": "Viral symptoms cannot be cured by fungicides; remove heavily symptomatic plants to limit vector spread and consult a local adviser.",
    "mites": "Check leaf undersides with a hand lens for fine webbing or mites; wash dust/light infestations cautiously and confirm with a local adviser.",
    "aphids": "Inspect young shoots for clusters of aphids and encourage beneficial insects; confirm threshold with a local adviser before treatment.",
    "borer": "Check damaged shoots/fruits carefully and remove infested material; consult a local IPM adviser.",
    "wilt": "Do not over-irrigate waterlogged root zones; inspect stem/root condition and consult a plant pathologist before replanting.",
}


def _guidance_for_findings(findings: list[dict[str, Any]]) -> str:
    if not findings:
        return "Continue routine field scouting every 3–5 days across multiple parts of the field."
    joined = " ".join(str(f.get("name", "")).lower() for f in findings)
    for kw, msg in CULTURAL_GUIDANCE.items():
        if kw in joined:
            return msg
    return "Record this observation in your field diary, monitor nearby plants over 2–3 days, and show clear daylight photos to a local KVK/crop adviser before applying any treatment."


def assess_disease_severity(
    *,
    crop: str,
    status: str,
    findings: list[dict[str, Any]],
    task: str = "detect",
    lesion_mask_area_px: Optional[float] = None,
    leaf_mask_area_px: Optional[float] = None,
) -> dict[str, Any]:
    """Assess single-photo visible disease severity strictly from valid evidence."""
    # Case 1: Model explicitly detected healthy appearance and zero disease findings
    if status == "healthy_appearance" and not findings:
        return {
            "severity_version": SEVERITY_VERSION,
            "crop": crop,
            "severity_level": "healthy",
            "estimated_visible_affected_pct": 0.0,
            "methodology": "healthy_class_detection_single_photo",
            "evidence_availability": "healthy_appearance_observed",
            "confidence_or_uncertainty": "Single-photo check only; may miss hidden or early symptoms elsewhere on the plant or field.",
            "field_wide_extrapolation_allowed": False,
            "chemical_prescription_withheld": True,
            "management_guidance": "Continue routine scouting every 5–7 days and keep field records updated.",
            "limitations": [
                "Single-photo healthy appearance does not guarantee the entire plant or field is disease-free.",
            ],
        }

    # Case 2: Both lesion and leaf segmentation masks available -> genuine visible % area
    if (
        task == "segment"
        and lesion_mask_area_px is not None
        and leaf_mask_area_px is not None
        and leaf_mask_area_px > 0
    ):
        pct = round(max(0.0, min(100.0, (float(lesion_mask_area_px) / float(leaf_mask_area_px)) * 100.0)), 2)
        level = "low" if pct < 10.0 else "moderate" if pct < 30.0 else "high"
        return {
            "severity_version": SEVERITY_VERSION,
            "crop": crop,
            "severity_level": level,
            "estimated_visible_affected_pct": pct,
            "methodology": "lesion_over_leaf_segmentation_mask_ratio",
            "evidence_availability": "segmentation_area_measured",
            "confidence_or_uncertainty": "Single-leaf visible mask ratio only; lighting and occlusion affect pixel area.",
            "field_wide_extrapolation_allowed": False,
            "chemical_prescription_withheld": True,
            "management_guidance": _guidance_for_findings(findings),
            "limitations": [
                "Do not extrapolate a single leaf percentage into field-wide disease severity.",
                "Chemical prescriptions and dosages are withheld pending local KVK confirmation.",
            ],
        }

    # Case 3: Detection-only model OR missing leaf mask -> HONEST insufficient_evidence
    if task == "segment":
        reason = "Lesion mask exists, but a compatible whole-leaf segmentation mask is unavailable to compute % affected leaf area."
    elif status == "unclear":
        reason = "Image yielded unclear detection results; cannot assess severity."
    else:
        reason = "Existing detection model outputs bounding boxes only; AgroNexus never equates box size, lesion count, or classification confidence with disease severity."

    return {
        "severity_version": SEVERITY_VERSION,
        "crop": crop,
        "severity_level": "insufficient_evidence",
        "estimated_visible_affected_pct": None,
        "methodology": "evidence_gated_no_bbox_or_confidence_proxy",
        "evidence_availability": "insufficient_for_severity_quantification",
        "confidence_or_uncertainty": reason,
        "field_wide_extrapolation_allowed": False,
        "chemical_prescription_withheld": True,
        "management_guidance": _guidance_for_findings(findings),
        "limitations": [
            reason,
            "Do not extrapolate a single photograph into field-wide disease severity.",
            "Chemical prescriptions and dosages are withheld pending local KVK confirmation.",
        ],
    }
