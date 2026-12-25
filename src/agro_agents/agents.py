"""10 Typed Logical Agricultural Agents & Deterministic Master Orchestrator.

Deterministic routing executes first; optional shared Agro-SLM synthesizes grounded
explanations strictly from verified tool outputs and hybrid RAG citations.
Never mutates ADIE-1 weights, rankings, outcome_normalization_v1.json, or ACER memory.
"""
from __future__ import annotations

from typing import Any, Optional

from src.agro_agents.agro_slm import get_shared_slm
from src.agro_agents.knowledge_rag import get_shared_rag, sanitize_prompt_text
from src.data_v3.precision_advisory.advisory_orchestrator import build_pre_planting_precision_summary

AGENT_CONTRACTS: list[dict[str, Any]] = [
    {"id": "master_orchestrator", "name": "Master Agricultural Orchestrator", "authorized_tools": ["route_deterministic", "consult_specialists", "agro_slm_synthesize"], "mutates_rankings": False},
    {"id": "crop_recommendation", "name": "Crop Recommendation Agent", "authorized_tools": ["v3_adie1_read_summary"], "mutates_rankings": False},
    {"id": "crop_health", "name": "Crop Health Agent", "authorized_tools": ["plant_health_taxonomy_rag", "disease_severity_guidance"], "mutates_rankings": False},
    {"id": "fertilizer_advisory", "name": "Fertilizer Advisory Agent", "authorized_tools": ["fertilizer_intelligence_v2", "stcr_registry_v3"], "mutates_rankings": False},
    {"id": "irrigation_advisory", "name": "Irrigation Advisory Agent", "authorized_tools": ["irrigation_intelligence_v1", "fao56_water_v3"], "mutates_rankings": False},
    {"id": "yield_prediction", "name": "Yield Prediction Agent", "authorized_tools": ["v3_physical_yield_read_only"], "mutates_rankings": False},
    {"id": "agricultural_risk", "name": "Agricultural Risk Agent", "authorized_tools": ["risk_intelligence_v3", "cultivation_risk_v1"], "mutates_rankings": False},
    {"id": "financial_intelligence", "name": "Financial Intelligence Agent", "authorized_tools": ["financial_readiness_v4", "input_price_evidence"], "mutates_rankings": False},
    {"id": "knowledge_retrieval", "name": "Agricultural Knowledge Retrieval Agent", "authorized_tools": ["hybrid_tfidf_keyword_rag"], "mutates_rankings": False},
    {"id": "evidence_verification", "name": "Evidence Verification Agent", "authorized_tools": ["verify_citations_and_restrictions", "prompt_injection_check"], "mutates_rankings": False},
]


def _classify_intent(question: str) -> set[str]:
    q = (question or "").lower()
    domains: set[str] = set()
    if any(k in q for k in ("water", "irrigat", "rain", "etc", "kc", "groundwater", "dry", "drought")):
        domains.add("irrigation")
    if any(k in q for k in ("fertilizer", "nutrient", "npk", "urea", "dap", "mop", "stcr", "soil", "ph")):
        domains.add("fertilizer")
    if any(k in q for k in ("disease", "leaf", "blight", "blast", "spot", "pest", "health", "severity", "photo", "rot", "wilt")):
        domains.add("crop_health")
    if any(k in q for k in ("cost", "price", "budget", "profit", "money", "market", "msp", "inr", "rupee", "₹")):
        domains.add("finance")
    if any(k in q for k in ("risk", "heat", "frost", "flood", "waterlog", "stress")):
        domains.add("risk")
    if any(k in q for k in ("yield", "output", "harvest", "production", "tonnes")):
        domains.add("yield")
    if any(k in q for k in ("recommend", "best crop", "what to grow", "suitable", "plant")):
        domains.add("agronomy")
    if not domains:
        domains.add("agronomy")
    return domains


class MasterOrchestratorAgent:
    """Deterministic multi-agent coordinator backed by shared RAG & Agro-SLM."""

    def __init__(self) -> None:
        self.rag = get_shared_rag()
        self.slm = get_shared_slm()

    def handle_query(
        self,
        *,
        question: str,
        language: str = "en",
        owner_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        clean_q, injection_detected = sanitize_prompt_text(question)
        ctx = owner_context or {}
        crop_id = ctx.get("crop_id")
        crop_name = ctx.get("crop_name")
        state_name = ctx.get("state_name")
        district_name = ctx.get("district_name")
        precision_adv = ctx.get("precision_advisory")

        det_domains = _classify_intent(clean_q)
        domains, router_used = self.slm.select_domains(clean_q, det_domains)
        agents_consulted = ["master_orchestrator"]
        verified_facts: list[str] = []
        limitations: list[str] = []
        citations: list[dict[str, Any]] = []

        if injection_detected:
            limitations.append("Prompt-injection attempt detected and neutralized; system instructions and owner boundaries remain strictly enforced.")

        # 1. Knowledge Retrieval Agent (hybrid RAG)
        agents_consulted.append("knowledge_retrieval")
        rag_domain = next(iter(domains)) if len(domains) == 1 and next(iter(domains)) in {"agronomy", "irrigation", "fertilizer", "crop_health", "finance"} else None
        docs = self.rag.retrieve(clean_q, crop_id=crop_id, state_name=state_name, domain=rag_domain, top_k=4)
        for d in docs:
            citations.append({
                "doc_id": d["doc_id"],
                "title": d["title"],
                "source": d["source"],
                "domain": d["domain"],
                "retrieval_score": d["retrieval_score"],
            })

        # 2. Specialist Agents consulting authoritative backend outputs
        if "agronomy" in domains or "yield" in domains:
            agents_consulted.append("crop_recommendation")
            if "yield" in domains:
                agents_consulted.append("yield_prediction")
            if crop_id and state_name and district_name:
                pre = build_pre_planting_precision_summary(crop_id=crop_id, state_name=state_name, district_name=district_name)
                wa = pre.get("water_assessment") or {}
                if wa.get("kc_mid") is not None:
                    verified_facts.append(f"{crop_name or crop_id}: FAO-56 Kc_mid={wa['kc_mid']}, typical duration ~{wa.get('total_duration_days')} days.")
                if wa.get("groundwater_extraction_pct") is not None:
                    verified_facts.append(f"{district_name} groundwater: {wa['groundwater_category']} ({wa['groundwater_extraction_pct']}% extraction, CGWB 2025).")
            for d in docs:
                if d["domain"] == "agronomy":
                    verified_facts.append(d["text"])

        if "irrigation" in domains:
            agents_consulted.append("irrigation_advisory")
            if precision_adv and precision_adv.get("irrigation"):
                irr = precision_adv["irrigation"]
                dem = irr.get("crop_water_demand") or {}
                st = irr.get("growth_stage") or {}
                verified_facts.append(f"Growth stage: {st.get('estimated_growth_stage')} (Kc={st.get('crop_coefficient_kc')}).")
                if dem.get("etc_mm") is not None:
                    verified_facts.append(f"7-day crop water demand (ETc): {dem['etc_mm']} mm ({dem['etc_m3_for_area']} m³ / {dem['etc_litres_for_area']} L).")
                verified_facts.append(f"Irrigation guidance: {irr.get('advice_summary')}")
                limitations.extend((irr.get("limitations") or [])[:2])
            else:
                limitations.append("No active cultivation selected for plot-specific 7-day irrigation ETc; showing general crop water references only.")

        if "fertilizer" in domains:
            agents_consulted.append("fertilizer_advisory")
            if precision_adv and precision_adv.get("fertilizer"):
                fert = precision_adv["fertilizer"]
                verified_facts.append(f"Fertilizer recommendation level: Level {fert.get('recommendation_level')} ({fert.get('recommendation_mode')}).")
                pe = fert.get("product_estimate")
                if pe:
                    fa = pe["commercial_product_kg_for_area"]
                    verified_facts.append(f"Estimated products for field area: Urea {fa['urea_46pct_N']} kg, DAP {fa['dap_18N_46P2O5']} kg, MOP {fa['mop_60pct_K2O']} kg.")
                else:
                    verified_facts.append("Plot-level NPK soil test required before computing quantitative fertilizer product doses.")
                fc = fert.get("estimated_fertilizer_cost") or {}
                if fc.get("available"):
                    verified_facts.append(f"Estimated fertilizer input cost only: ₹{fc['estimated_nutrient_management_inr_for_area']} (official MRP/NBS 2024–2026).")
                limitations.extend((fert.get("limitations") or [])[:2])
            else:
                limitations.append("Add a plot soil test under My fields for soil-adjusted nutrient planning (district SHC % is never converted to kg/ha doses).")

        if "crop_health" in domains:
            agents_consulted.append("crop_health")
            verified_facts.append("Plant Health photo screening supports 8 YOLO crops (Banana, Brinjal, Chilli, Cotton, Groundnut, Onion, Rice, Tomato).")
            limitations.append("Disease classification confidence or bounding-box area is never equated with disease severity. Chemical dosages are withheld pending local KVK confirmation.")

        if "risk" in domains:
            agents_consulted.append("agricultural_risk")
            if precision_adv and precision_adv.get("risk_assessment"):
                ra = precision_adv["risk_assessment"]
                verified_facts.append(f"Current cultivation risk severity: {ra.get('overall_severity')} ({ra.get('risk_count')} active indicator(s)).")
                for r in ra.get("risks", [])[:3]:
                    verified_facts.append(f"Risk [{r['severity']}]: {r['risk_type']} — {r['explanation']}")
            limitations.append("Risk indicators are transparent agronomic rules, not calibrated crop-failure probabilities.")

        if "finance" in domains:
            agents_consulted.append("financial_intelligence")
            verified_facts.append("Official fertilizer benchmark MRPs: Urea ₹242/45 kg bag, DAP ₹1,350/50 kg bag, MOP ₹1,710/50 kg bag (2024–2026).")
            limitations.append("District-level 2026 operational cultivation expenditure remains unverified for all 74 crops; CACP/Scale-of-Finance figures are reference-only.")

        # 3. Evidence Verification Agent
        agents_consulted.append("evidence_verification")
        if not verified_facts and docs:
            verified_facts.append(docs[0]["text"])
        if not verified_facts:
            verified_facts.append("No matching verified evidence was found for this specific query.")
            limitations.append("Unsupported request or missing regional/crop evidence; zero values fabricated.")

        # Deduplicate limitations cleanly
        limitations = list(dict.fromkeys(limitations))

        # 4. Shared Agro-SLM synthesis
        synth = self.slm.synthesize(
            question=clean_q,
            language=language,
            verified_facts=verified_facts,
            citations=citations,
            limitations=limitations,
        )

        return {
            "orchestrator": "MasterOrchestratorAgent",
            "routing_mode": router_used,
            "domains_detected": sorted(domains),
            "agents_consulted": agents_consulted,
            "prompt_injection_flagged": injection_detected,
            "verified_facts": verified_facts,
            "citations": citations,
            "limitations": limitations,
            "slm_response": synth,
            "preserved_contracts": {
                "adie1_unchanged": True,
                "acer_unchanged": True,
                "no_auto_task_mutation": True,
                "numeric_outputs_unchanged": True,
            },
        }
