"""
Isolated Phase 3B Research Productivity Inference Interface (NOT deployed to backend/).
Loads models/crop_recommender_v2/productivity/ artifacts and enforces v1 normalization contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class ProductivityResearchPredictorV2:
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parents[2] / "models" / "crop_recommender_v2" / "productivity"
        self.schema = json.loads((self.model_dir / "productivity_feature_schema_v2.json").read_text(encoding="utf-8"))
        self.contract = json.loads((self.model_dir / "productivity_preprocessing_contract_v2.json").read_text(encoding="utf-8"))
        self.unc = json.loads((self.model_dir / "productivity_uncertainty_contract_v2.json").read_text(encoding="utf-8"))
        self.full_model = joblib.load(self.model_dir / "productivity_model_v2.joblib")
        self.cold_model = joblib.load(self.model_dir / "productivity_coldstart_model_v2.joblib")
        norm_path = self.model_dir.parents[1] / "crop_recommender" / "outcome_normalization_v1.json"
        self.supported_crops = set(json.loads(norm_path.read_text(encoding="utf-8"))["crops"].keys())

    def predict(self, df: pd.DataFrame, *, use_coldstart: bool = False) -> list[dict]:
        num_cols = self.schema["coldstart_numeric_features"] if use_coldstart else self.schema["full_numeric_features"]
        cat_cols = self.schema["categorical_features"]
        req_cols = num_cols + cat_cols
        missing_schema = [c for c in req_cols if c not in df.columns]
        if missing_schema:
            raise ValueError(f"Missing required schema columns: {missing_schema}")

        model = self.cold_model if use_coldstart else self.full_model
        raw_preds = np.clip(model.predict(df[req_cols]), -4.0, 4.0)

        results = []
        for idx, (_, row) in enumerate(df.iterrows()):
            cid = str(row["crop_id"]) if "crop_id" in df.columns else ""
            miss_feats = [c for c in req_cols if pd.isna(row[c])]
            if cid not in self.supported_crops:
                results.append({
                    "crop_id": cid,
                    "predicted_relative_yield_z": None,
                    "predicted_productivity_index": None,
                    "prediction_interval_lower": None,
                    "prediction_interval_upper": None,
                    "model_version": "productivity_v2.0.0",
                    "normalization_version": self.schema["normalization_version"],
                    "evidence_support": "unsupported_by_v1_normalization",
                    "missing_features": miss_feats,
                    "prediction_status": "unsupported",
                    "limitations": "Crop lacks reference statistics in outcome_normalization_v1.json",
                })
                continue

            z_val = float(raw_preds[idx])
            p_idx = float(np.clip(50.0 + 12.5 * z_val, 0.0, 100.0))
            has_hist = (not use_coldstart) and ("prior_obs_count" in df.columns) and (float(row.get("prior_obs_count") or 0) > 0)
            hw = float(self.unc["q90_halfwidth_with_hist_z"] if has_hist else self.unc["q90_halfwidth_no_hist_z"])
            lo_idx = float(np.clip(50.0 + 12.5 * (z_val - hw), 0.0, 100.0))
            hi_idx = float(np.clip(50.0 + 12.5 * (z_val + hw), 0.0, 100.0))

            results.append({
                "crop_id": cid,
                "predicted_relative_yield_z": round(z_val, 5),
                "predicted_productivity_index": round(p_idx, 2),
                "prediction_interval_lower": round(lo_idx, 2),
                "prediction_interval_upper": round(hi_idx, 2),
                "model_version": "productivity_coldstart_v2.0.0" if use_coldstart else "productivity_v2.0.0",
                "normalization_version": self.schema["normalization_version"],
                "evidence_support": "coldstart_regional" if use_coldstart or not has_hist else "district_history",
                "missing_features": miss_feats,
                "prediction_status": "ok",
                "limitations": "State-level/global climate & regional irrigation only; not plot-level yield guarantee",
            })
        return results
