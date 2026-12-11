"""Verify and summarize the finalized Hybrid ML + Agronomic recommendation artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import MODELS_DIR
from src.hybrid_ranking import get_recommender


def main() -> None:
    rec = get_recommender()
    sample = rec.recommend(
        state_name="Andhra Pradesh",
        district_name="East Godavari",
        season="Kharif",
        irrigation_method="Canal",
        water_availability="High",
        top_k=5,
    )
    print(f"Loaded hybrid engine: ml_model_used={sample['model_info']['ml_model_used']}")
    print("East Godavari (Kharif, Canal irrigation, High water) Top 5:")
    for item in sample["recommendations"]:
        print(
            f"  #{item['rank']} {item['crop']:18s} score={item['final_score']:5.1f} "
            f"agro={item['agronomic_score']} ml={item['ml_suitability_score']} conf={item['confidence']}"
        )


if __name__ == "__main__":
    main()
