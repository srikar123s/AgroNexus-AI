"""Generate detailed model comparison and evaluation reports from benchmark artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import MODELS_DIR, REPORTS_DIR


def main() -> None:
    manifest = json.loads((MODELS_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    suit_rows = manifest["suitability_benchmarks"]
    prod_rows = manifest["productivity_benchmarks"]

    cmp_lines = [
        "# Crop Recommendation Model Comparison",
        "",
        "## 1. Validation Design (Strict Temporal & District-Grouped Splits)",
        "- **Train**: `<= 2011` (`2007–2011`) strictly lagged features (`feature_year < target_year`).",
        "- **Validation (blend & model selection only)**: `2012–2013`.",
        "- **Untouched Holdout Test**: `2014–2015`.",
        "- **5-Fold District-Grouped Cross-Validation**: Unseen districts (`<= 2013`) testing cold-start generalization (`Climate + State + Crop Catalog`, zero district lag).",
        "- **No future leakage**: Realized annual weather (`year == target_year`), test-period crop normalization stats, and `2023–25` Soil Health Card summaries are **excluded** from historical training and evaluation.",
        "- **Excluded synthetic CSV**: `Crop recommendation dataset.csv` (57k rows, 1,000/crop uniform samples) is excluded.",
        "",
        "## 2. Task A — Seasonal Crop Suitability & Cultivation Ranking",
        "| Model Architecture | Feature Scope | Split | Queries | P@5 | R@5 | NDCG@5 | Hit@1 | Hit@3 | MRR@5 | ROC-AUC | Brier |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in suit_rows:
        cmp_lines.append(
            f"| {r['model']} | {r['feature_scope']} | {r['split']} | {r['queries']} | "
            f"{r['precision_at_k']:.4f} | {r['recall_at_k']:.4f} | {r['ndcg_at_k']:.4f} | "
            f"{r['hit_rate_at_1']:.4f} | {r['hit_rate_at_3']:.4f} | {r['mrr_at_k']:.4f} | "
            f"{r['roc_auc']} | {r['brier']:.4f} |"
        )

    cmp_lines.extend([
        "",
        "## 3. Task B — Within-Crop Relative Productivity Regression (`rel_yield_log_z`)",
        "Because raw physical units vary across crops (e.g., Coconut nuts vs sugarcane vs cereals), models predict **within-crop standardized log productivity (`rel_yield_log_z`)** normalized strictly on `<= 2011` training records.",
        "",
        "| Model | Split | Rows | MAE | RMSE | R² |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for r in prod_rows:
        cmp_lines.append(f"| {r['model']} | {r['split']} | {r['rows']} | {r['mae']} | {r['rmse']} | {r['r2']} |")

    cmp_lines.extend([
        "",
        "## 4. Final Architecture Selection & Justification",
        f"- **Selected primary suitability ML**: `{manifest['suitability_best_ml']}` combined with transparent Agronomic Eligibility & Suitability Rules (**Hybrid alpha = `{manifest['hybrid_alpha']}`**).",
        f"- **Selected cold-start unseen-district model**: `{manifest['coldstart_ml']}` (evaluated under 5-fold district-grouped CV without district lag features).",
        f"- **Selected productivity regression model**: `{manifest['productivity_model']}` (`deployed={manifest['productivity_deployed']}`).",
        "- **Why Hybrid beats pure black-box ML or pure rules**: Pure climate-only rules miss regional crop adoption reality, while pure historical frequency or unconstrained ML can recommend agronomically risky crops if past records existed. Combining validated ML probabilities with hard agronomic gates (`temperature`, `water/irrigation`, farmer `pH`, `season duration`) and climate/SHC risk guards delivers high empirical accuracy without unsafe recommendations.",
        "",
    ])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(cmp_lines), encoding="utf-8")

    # Also write dedicated model_evaluation.md
    test_suit = [r for r in suit_rows if r["split"] == "test_2014_15"]
    test_prod = [r for r in prod_rows if r["split"] == "test_2014_15"]
    eval_lines = [
        "# Final Model Evaluation Report",
        "",
        "## Holdout Test Performance (`2014–2015`, Strictly Out-of-Time)",
        "| Model | P@5 | R@5 | NDCG@5 | ROC-AUC | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in test_suit:
        eval_lines.append(f"| {r['model']} | {r['precision_at_k']:.4f} | {r['recall_at_k']:.4f} | {r['ndcg_at_k']:.4f} | {r['roc_auc']} | {r['pr_auc']} |")

    eval_lines.extend([
        "",
        "## Unseen District Generalization (5-Fold District-Grouped CV, Zero District History)",
        "| Model | Queries | P@5 | R@5 | NDCG@5 | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in [x for x in suit_rows if x["split"] == "grouped_5fold_cv"]:
        eval_lines.append(f"| {r['model']} | {r['queries']} | {r['precision_at_k']:.4f} | {r['recall_at_k']:.4f} | {r['ndcg_at_k']:.4f} | {r['roc_auc']} |")

    eval_lines.extend([
        "",
        "## Within-Crop Productivity Holdout Evaluation (`2014–2015`)",
        "| Model | Rows | MAE | RMSE | R² |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for r in test_prod:
        eval_lines.append(f"| {r['model']} | {r['rows']} | {r['mae']} | {r['rmse']} | {r['r2']} |")

    eval_lines.extend([
        "",
        "## Evaluation Caveats",
        "1. Ranking labels represent subsequent *cultivated* crops (`Area > 0`). Uncultivated feasible crops are treated as negatives during offline benchmarking (`P@5`/`R@5` are conservative lower bounds on true agronomic feasibility).",
        "2. Recommendation scores represent suitability/ranking scores (`0–100`), **not calibrated probabilities of harvest success**.",
        "",
    ])
    (REPORTS_DIR / "model_evaluation.md").write_text("\n".join(eval_lines), encoding="utf-8")
    print("Wrote reports/model_comparison.md and reports/model_evaluation.md")


if __name__ == "__main__":
    main()
