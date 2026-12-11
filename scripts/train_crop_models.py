"""Train and compare candidate ML and hybrid crop models without leakage."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_training import train_and_save_all


def main() -> None:
    manifest = train_and_save_all()
    print(f"Selected suitability ML: {manifest['suitability_best_ml']} (hybrid_alpha={manifest['hybrid_alpha']})")
    print(f"Productivity model: {manifest['productivity_model']} (deployed={manifest['productivity_deployed']})")
    print("Test split suitability benchmarks:")
    for row in manifest["suitability_benchmarks"]:
        if row["split"] == "test_2014_15":
            print(
                f"  {row['model']:36s} P@5={row['precision_at_k']:.4f} R@5={row['recall_at_k']:.4f} "
                f"NDCG@5={row['ndcg_at_k']:.4f} ROC={row['roc_auc']}"
            )
    print("Test split productivity regression benchmarks:")
    for row in manifest["productivity_benchmarks"]:
        if row["split"] == "test_2014_15":
            print(f"  {row['model']:32s} MAE={row['mae']} RMSE={row['rmse']} R2={row['r2']}")


if __name__ == "__main__":
    main()
