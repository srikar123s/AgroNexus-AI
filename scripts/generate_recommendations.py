"""Generate India-wide final_crop_recommendations.csv and recommendation_explanations.csv."""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import PROCESSED_DIR
from src.hybrid_ranking import get_recommender

FINAL_REC_CSV = PROCESSED_DIR / "final_crop_recommendations.csv"
FINAL_EXP_CSV = PROCESSED_DIR / "recommendation_explanations.csv"

SEASONS = ("Kharif", "Rabi", "Zaid")


def main() -> None:
    geo_audit = pd.read_csv(PROCESSED_DIR / "india_geographic_coverage_audit.csv")
    # Include Strong and Partial districts across all Indian states/UTs cleanly (plus key targets)
    target_districts = geo_audit[geo_audit["tier"].isin(["Strong", "Partial"])][["display_state", "district"]].drop_duplicates()

    rec_engine = get_recommender()
    rec_rows = []
    exp_rows = []

    for row in target_districts.itertuples(index=False):
        st, dt = str(row.display_state), str(row.district)
        for season in SEASONS:
            out = rec_engine.recommend(state_name=st, district_name=dt, season=season, top_k=5)
            if out["status"] != "screened":
                continue
            for item in out["recommendations"]:
                exp = item["explanation"]
                rec_rows.append({
                    "state": st,
                    "district": dt,
                    "season": season,
                    "crop_name": item["crop"],
                    "final_rank": item["rank"],
                    "final_recommendation_score": item["final_score"],
                    "agronomic_suitability_score": item["agronomic_score"],
                    "soil_suitability_score": item["soil_score"],
                    "soil_provenance": item["soil_provenance"],
                    "climate_suitability_score": item["climate_score"],
                    "historical_frequency_score": item["historical_frequency_score"],
                    "within_crop_percentile": item["within_crop_percentile"],
                    "ml_suitability_score": item["ml_suitability_score"],
                    "historical_median_yield_ratio": item["historical_median_yield_ratio"],
                    "yield_trend_pct_per_yr": item["yield_trend_pct_per_yr"],
                    "growth_duration_days": f"{item['growth_duration_days'][0]}-{item['growth_duration_days'][1]}",
                    "water_compatibility_score": item["water_score"],
                    "evidence_confidence": item["confidence"],
                    "confidence_score": item["confidence_score"],
                    "explanation": exp["summary"],
                    "risk_factors": " | ".join(exp["risk_factors"]) if exp["risk_factors"] else "None flagged",
                    "missing_data_indicators": " | ".join(item["missing_indicators"]) if item["missing_indicators"] else "None",
                })
                exp_rows.append({
                    "state": st,
                    "district": dt,
                    "season": season,
                    "final_rank": item["rank"],
                    "crop_name": item["crop"],
                    "summary": exp["summary"],
                    "soil_explanation": exp["soil"],
                    "climate_explanation": exp["climate"],
                    "historical_explanation": exp["historical_performance"],
                    "water_irrigation_explanation": exp["water_irrigation"],
                    "duration_explanation": exp["duration"],
                    "strengths": " | ".join(exp["strengths"]),
                    "limitations": " | ".join(exp["limitations"]),
                    "risk_factors": " | ".join(exp["risk_factors"]),
                })

    pd.DataFrame(rec_rows).to_csv(FINAL_REC_CSV, index=False)
    pd.DataFrame(exp_rows).to_csv(FINAL_EXP_CSV, index=False)
    print(f"Generated {len(rec_rows):,} crop recommendations across {len(target_districts)} districts -> {FINAL_REC_CSV.name}")
    print(f"Generated {len(exp_rows):,} detailed explanations -> {FINAL_EXP_CSV.name}")


if __name__ == "__main__":
    main()
