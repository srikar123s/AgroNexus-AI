"""
Isolated Phase 3A Research Inference Interface (NOT deployed to backend/).
Loads models/crop_recommender_v2/ artifacts and enforces schema parity & thermal gating.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class SuitabilityResearchPredictorV2:
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parents[2] / "models" / "crop_recommender_v2"
        self.schema = json.loads((self.model_dir / "suitability_feature_schema_v2.json").read_text(encoding="utf-8"))
        self.contract = json.loads((self.model_dir / "suitability_preprocessing_contract_v2.json").read_text(encoding="utf-8"))
        self.full_model = joblib.load(self.model_dir / "suitability_full_model_v2.joblib")
        self.cold_model = joblib.load(self.model_dir / "suitability_coldstart_model_v2.joblib")

    def predict(self, df: pd.DataFrame, *, use_coldstart: bool = False) -> pd.DataFrame:
        num_cols = self.schema["coldstart_numeric_features"] if use_coldstart else self.schema["full_numeric_features"]
        cat_cols = self.schema["categorical_features"]
        req_cols = num_cols + cat_cols
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        model = self.cold_model if use_coldstart else self.full_model
        probs = model.predict_proba(df[req_cols])[:, 1]

        t = df["temp_suitability_fit"].to_numpy(dtype=float)
        r = df["rain_suitability_fit"].to_numpy(dtype=float)
        d = df["duration_suitability_fit"].to_numpy(dtype=float)
        num = np.where(np.isfinite(t), 0.45 * t, 0.0) + np.where(np.isfinite(r), 0.35 * r, 0.0) + 0.20 * np.nan_to_num(d, nan=50.0)
        den = np.where(np.isfinite(t), 0.45, 0.0) + np.where(np.isfinite(r), 0.35, 0.0) + 0.20
        agro = (num / den) / 100.0

        alpha = float(self.contract["hybrid_alpha"])
        raw = alpha * probs + (1.0 - alpha) * agro
        gate = np.where(np.isfinite(t) & (t < 25.0), 0.55 + 0.45 * (t / 25.0), 1.0)
        hybrid = raw * gate

        return pd.DataFrame({
            "crop_id": df["crop_id"].values if "crop_id" in df.columns else np.arange(len(df)),
            "ml_occurrence_prob": np.round(probs, 6),
            "agronomic_fit_score": np.round(agro, 6),
            "hybrid_suitability_score": np.round(hybrid, 6),
            "score_is_probability": False,
            "model_mode": "coldstart_v2" if use_coldstart else "full_v2",
        })
