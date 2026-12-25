"""Hybrid TF-IDF + Keyword Metadata-Filtered Agricultural RAG Knowledge Base.

Built strictly from verified project evidence repositories:
- crop_agronomic_profiles_v3.parquet (74 canonical crops)
- crop_water_requirements_v3.parquet (74 rows; 53 Kc / 39 stage / 46 root/p)
- STCR_EQUATION_REGISTRY_V3.json (8 verified TNAU/AICRP-STCR equations)
- AGRICULTURAL_INPUT_PRICE_EVIDENCE.parquet (4 verified fertilizer entries)
- perennial_lifecycle_profiles_v3.parquet (74 rows)
- DISEASE_TAXONOMY_AND_DATASET_INVENTORY.csv (44 Plant Health YOLO classes)
- Non-chemical cultural disease guidance (backend/ml/disease_severity.py)

Zero external unverified claims. Defends against prompt injection by sanitizing
retrieved passages and never executing instructions embedded inside retrieved text.
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
INJECTION_PATTERNS = re.compile(
    r"(ignore (all |previous |prior )?instructions|system prompt|override|jailbreak|forget everything)",
    re.IGNORECASE,
)


def sanitize_prompt_text(text: str) -> tuple[str, bool]:
    """Strip/flag obvious prompt-injection phrases while preserving factual content."""
    if not text:
        return "", False
    flagged = bool(INJECTION_PATTERNS.search(text))
    cleaned = INJECTION_PATTERNS.sub("[redacted_instruction]", str(text))
    return cleaned.strip(), flagged


class AgriculturalRAG:
    """Single shared local hybrid TF-IDF + keyword RAG index with metadata filters."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self._build_corpus()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        texts = [d["text"] for d in self.documents] or ["agricultural evidence"]
        self.matrix = self.vectorizer.fit_transform(texts)

    def _add(
        self,
        *,
        doc_id: str,
        domain: str,
        title: str,
        text: str,
        source: str,
        crop_id: Optional[str] = None,
        state_name: Optional[str] = None,
        verified_status: str = "verified_project_evidence",
    ) -> None:
        clean_text, _ = sanitize_prompt_text(text)
        self.documents.append({
            "doc_id": doc_id,
            "domain": domain,
            "title": title,
            "text": clean_text,
            "source": source,
            "crop_id": crop_id.lower() if crop_id else None,
            "state_name": state_name.lower() if state_name else None,
            "verified_status": verified_status,
        })

    def _build_corpus(self) -> None:
        # 1. Agronomy profiles (74 crops)
        agro_p = ROOT / "data/processed_v3/agronomy/crop_agronomic_profiles_v3.parquet"
        if agro_p.exists():
            df = pd.read_parquet(agro_p)
            for _, r in df.iterrows():
                cid = str(r["canonical_crop_id"])
                cname = str(r["canonical_crop_name"])
                txt = (
                    f"{cname} ({cid}) category {r.get('crop_category')}. "
                    f"Temperature range {r.get('temp_min_c')}–{r.get('temp_max_c')} C, "
                    f"rainfall {r.get('rainfall_min_mm')}–{r.get('rainfall_max_mm')} mm, "
                    f"soil pH {r.get('soil_ph_min')}–{r.get('soil_ph_max')}, "
                    f"growth cycle {r.get('growth_cycle_min_days')}–{r.get('growth_cycle_max_days')} days."
                )
                if pd.notna(r.get("salinity_ece_threshold_ds_m")):
                    txt += f" Salinity ECe threshold {r.get('salinity_ece_threshold_ds_m')} dS/m."
                self._add(
                    doc_id=f"agro:{cid}",
                    domain="agronomy",
                    title=f"Agronomic Profile: {cname}",
                    text=txt,
                    source=str(r.get("agronomy_source") or "EcoCrop v3"),
                    crop_id=cid,
                )

        # 2. FAO-56 Water profiles
        water_p = ROOT / "data/processed_v3/water/crop_water_requirements_v3.parquet"
        if water_p.exists():
            df = pd.read_parquet(water_p)
            for _, r in df.iterrows():
                if pd.isna(r.get("kc_mid")):
                    continue
                cid = str(r["crop_id"])
                cname = str(r["crop_name"])
                txt = (
                    f"{cname} FAO-56 water parameters: Kc_ini={r.get('kc_ini')}, Kc_mid={r.get('kc_mid')}, "
                    f"Kc_end={r.get('kc_end')}, root depth {r.get('max_root_depth_m')} m, "
                    f"depletion fraction p={r.get('depletion_fraction_p')}, duration {r.get('total_duration_days')} days."
                )
                self._add(
                    doc_id=f"water:{cid}",
                    domain="irrigation",
                    title=f"FAO-56 Water Profile: {cname}",
                    text=txt,
                    source=str(r.get("source_name") or "FAO-56"),
                    crop_id=cid,
                )

        # 3. STCR equations (8 verified TNAU/AICRP-STCR)
        stcr_p = ROOT / "data/processed_v3/agronomy/STCR_EQUATION_REGISTRY_V3.json"
        if stcr_p.exists():
            stcr = json.loads(stcr_p.read_text(encoding="utf-8"))
            for eq in stcr.get("equations", []):
                cid = eq["canonical_crop_id"]
                st = eq["state_name"]
                txt = (
                    f"Verified STCR equation {eq['equation_id']} for {cid} in {st} ({eq['soil_type']}, "
                    f"{eq['production_system']}). Valid target yield {eq['valid_target_yield_range']} {eq['target_yield_unit']}. "
                    f"Restriction: {eq['applicability_restriction']}"
                )
                self._add(
                    doc_id=f"stcr:{eq['equation_id']}",
                    domain="fertilizer",
                    title=f"STCR Equation ({st}): {cid}",
                    text=txt,
                    source=eq["source_name"],
                    crop_id=cid,
                    state_name=st,
                )

        # 4. Fertilizer official MRP prices
        inp_p = ROOT / "data/processed_v3/economics/AGRICULTURAL_INPUT_PRICE_EVIDENCE.parquet"
        if inp_p.exists():
            df = pd.read_parquet(inp_p)
            for _, r in df.iterrows():
                txt = (
                    f"Fertilizer {r['product_name']}: ₹{r['price_inr_per_bag']} per {r['bag_size_kg']} kg bag "
                    f"(₹{r['price_inr_per_kg']}/kg). Composition N={r['n_pct']}%, P2O5={r['p2o5_pct']}%, "
                    f"K2O={r['k2o_pct']}%. Type: {r['price_type']} ({r['observation_period']})."
                )
                self._add(
                    doc_id=f"input:{r['input_id']}",
                    domain="finance",
                    title=f"Fertilizer Price: {r['product_name']}",
                    text=txt,
                    source=str(r["source"]),
                )

        # 5. Disease taxonomy (44 YOLO classes)
        dis_p = ROOT / "reports/audits_and_matrices/DISEASE_TAXONOMY_AND_DATASET_INVENTORY.csv"
        if dis_p.exists():
            with dis_p.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    cid = row["canonical_crop_id"]
                    cname = row["crop_name"]
                    dname = row["disease_name"]
                    txt = (
                        f"Plant Health ({cname}): detectable class '{dname}' via {row['model_file']} "
                        f"(task={row['task']}, healthy={row['is_healthy_class']}). "
                        f"Severity masks available: {row['whole_leaf_mask_available']}."
                    )
                    self._add(
                        doc_id=f"disease:{cid}:{row['class_id']}",
                        domain="crop_health",
                        title=f"Disease Class ({cname}): {dname}",
                        text=txt,
                        source=f"Production YOLO {row['model_file']}",
                        crop_id=cid,
                    )

        # 6. Level 2 regional SAU fertilizer guides (PAU Punjab)
        self._add(
            doc_id="sau:pau_punjab_wheat",
            domain="fertilizer",
            title="PAU Package of Practices: Wheat (Punjab)",
            text="Level 2 regional benchmark for Punjab wheat: N 125 kg/ha, P2O5 62.5 kg/ha, K2O 30 kg/ha (medium soil; adjusted by ICAR soil-test class: low 1.25x, medium 1.00x, high 0.75x).",
            source="PAU Package of Practices (Rabi)",
            crop_id="wheat",
            state_name="Punjab",
        )
        self._add(
            doc_id="sau:pau_punjab_rice",
            domain="fertilizer",
            title="PAU Package of Practices: Rice (Punjab)",
            text="Level 2 regional benchmark for Punjab Kharif paddy: N 105 kg/ha, P2O5 30 kg/ha, K2O 30 kg/ha (P/K recommended primarily when soil test is low).",
            source="PAU Package of Practices (Kharif)",
            crop_id="rice",
            state_name="Punjab",
        )

        # 7. Financial transparency limitation doc
        self._add(
            doc_id="policy:financial_2026_disclosure",
            domain="finance",
            title="2026 Operational Cost Disclosure",
            text=(
                "District-level 2026 operational cultivation expenditure is currently unverified for all 74 crops. "
                "CACP KMS 2026-27 national C2 projections (rice ₹2,162/qtl, maize ₹1,997/qtl) and Scale of Finance norms "
                "are reference-only and must never be presented as confirmed district-level INR/ha budgets."
            ),
            source="AgroNexus-AI v3.1.0 Financial Readiness Matrix V4",
        )

    def retrieve(
        self,
        query: str,
        *,
        crop_id: Optional[str] = None,
        state_name: Optional[str] = None,
        domain: Optional[str] = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Hybrid TF-IDF cosine + keyword boost retrieval with metadata filtering."""
        clean_q, _ = sanitize_prompt_text(query)
        q_vec = self.vectorizer.transform([clean_q or "crop advisory"])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        q_tokens = set(re.findall(r"[a-z0-9]+", clean_q.lower()))

        cid_norm = crop_id.lower().strip() if crop_id else None
        st_norm = state_name.lower().strip() if state_name else None
        dom_norm = domain.lower().strip() if domain else None

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self.documents):
            score = float(sims[idx])
            if cid_norm and doc["crop_id"] == cid_norm:
                score += 0.35
            if st_norm and doc["state_name"] == st_norm:
                score += 0.25
            if dom_norm and doc["domain"] == dom_norm:
                score += 0.20
            d_tokens = set(re.findall(r"[a-z0-9]+", (doc["title"] + " " + doc["text"]).lower()))
            if q_tokens:
                overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
                score += 0.15 * overlap
            if score > 0.05:
                scored.append((round(score, 4), doc))

        scored.sort(key=lambda x: -x[0])
        return [{**doc, "retrieval_score": sc} for sc, doc in scored[:top_k]]


@lru_cache(maxsize=1)
def get_shared_rag() -> AgriculturalRAG:
    return AgriculturalRAG()
