"""
Phase 3A Checkpoints 7 & 8: Freeze Selected Configs, Evaluate Sealed Holdout (2021-2022),
and Export Research Artifacts under models/crop_recommender_v2/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase3a_03_benchmark_and_select import (
    CAT_FEATS,
    COLD_NUM_V2,
    FULL_NUM_V2,
    P1_COLD_NUM,
    P1_FULL_NUM,
    agro_rule_score,
    eval_metrics,
    hybrid_score,
    make_pre,
)

V2_MODELS = ROOT / "models" / "crop_recommender_v2"
V2_MODELS.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_parquet(ROOT / "SUITABILITY_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    hold = df[df["split"] == "holdout"].copy()
    hold_unseen = hold[hold["is_unseen_district"] == 1].copy()
    legacy = df[df["is_legacy_2014_15"] == 1].copy()

    y_train = train["label"].to_numpy(dtype=int)

    # Frozen configs (determined strictly on val 2019-2020)
    FROZEN_CFG = {
        "full_algorithm": "ExtraTreesClassifier",
        "coldstart_algorithm": "ExtraTreesClassifier",
        "hyperparameters": {"n_estimators": 100, "max_depth": 22, "min_samples_leaf": 3, "random_state": 42},
        "hybrid_alpha": 0.95,
        "hybrid_power": 1.0,
        "full_features": FULL_NUM_V2 + CAT_FEATS,
        "coldstart_features": COLD_NUM_V2 + CAT_FEATS,
    }
    cfg_sha = hashlib.sha256(json.dumps(FROZEN_CFG, sort_keys=True).encode()).hexdigest()

    # Fit frozen Full-History & Cold-Start models on train (2007-2018)
    full_cols = FROZEN_CFG["full_features"]
    cold_cols = FROZEN_CFG["coldstart_features"]

    full_pipe = Pipeline([
        ("pre", make_pre(FULL_NUM_V2, CAT_FEATS, "tree")),
        ("clf", ExtraTreesClassifier(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    t0 = time.perf_counter()
    full_pipe.fit(train[full_cols], y_train)
    full_tr_s = time.perf_counter() - t0

    cold_pipe = Pipeline([
        ("pre", make_pre(COLD_NUM_V2, CAT_FEATS, "tree")),
        ("clf", ExtraTreesClassifier(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    t0 = time.perf_counter()
    cold_pipe.fit(train[cold_cols], y_train)
    cold_tr_s = time.perf_counter() - t0

    # Evaluate ONCE on sealed Holdout (2021-2022) + baselines
    p1_full = joblib.load(ROOT / "models" / "crop_recommender" / "suitability_full_model.joblib")
    p1_cold = joblib.load(ROOT / "models" / "crop_recommender" / "suitability_coldstart_model.joblib")

    hold_results = {}
    for name, scores, sub in [
        ("V2_Full_ET_RawProb", full_pipe.predict_proba(hold[full_cols])[:, 1], hold),
        ("V2_Full_ET_Hybrid_a95", hybrid_score(hold, full_pipe.predict_proba(hold[full_cols])[:, 1], alpha=0.95), hold),
        ("V2_Cold_ET_RawProb", cold_pipe.predict_proba(hold[cold_cols])[:, 1], hold),
        ("V2_Cold_ET_Unseen", cold_pipe.predict_proba(hold_unseen[cold_cols])[:, 1], hold_unseen),
        ("Phase1_Full_ET_Holdout", p1_full.predict_proba(hold[P1_FULL_NUM + CAT_FEATS])[:, 1], hold),
        ("Phase1_Cold_HGB_Holdout", p1_cold.predict_proba(hold[P1_COLD_NUM + CAT_FEATS])[:, 1], hold),
        ("Phase1_Cold_HGB_Unseen", p1_cold.predict_proba(hold_unseen[P1_COLD_NUM + CAT_FEATS])[:, 1], hold_unseen),
        ("Baseline_RuleAgronomic_Holdout", agro_rule_score(hold), hold),
        ("Baseline_RecencyHist_Holdout", np.clip(hold["hist_recency_sum"].to_numpy() / max(float(train["hist_recency_sum"].max()), 1.0), 0, 1), hold),
        ("V2_Full_ET_Legacy_2014_15", full_pipe.predict_proba(legacy[full_cols])[:, 1], legacy),
    ]:
        m = eval_metrics(sub, scores)
        hold_results[name] = m
        print(f"  {name:32s} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} NDCG@5={m['ndcg_at_5']:.4f} P@5={m['p_at_5']:.4f} Brier={m['brier']:.4f}")

    # Seasonal breakdown on Holdout
    hold_probs = full_pipe.predict_proba(hold[full_cols])[:, 1]
    seasonal_hold = {}
    for sk in ("kharif", "rabi", "summer"):
        mask = (hold["season_key"] == sk).to_numpy()
        seasonal_hold[sk] = eval_metrics(hold[mask], hold_probs[mask])

    # Export artifacts
    full_path = V2_MODELS / "suitability_full_model_v2.joblib"
    cold_path = V2_MODELS / "suitability_coldstart_model_v2.joblib"
    joblib.dump(full_pipe, full_path, compress=3)
    joblib.dump(cold_pipe, cold_path, compress=3)

    schema = {
        "schema_version": "2.0.0",
        "full_numeric_features": FULL_NUM_V2,
        "coldstart_numeric_features": COLD_NUM_V2,
        "categorical_features": CAT_FEATS,
        "target": "label (historical cultivation occurrence; NOT biological suitability)",
    }
    (V2_MODELS / "suitability_feature_schema_v2.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    contract = {
        "contract_version": "2.0.0",
        "numeric_imputation": "median (fit on train 2007-2018 only)",
        "categorical_encoding": "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)",
        "score_is_probability": True,
        "hybrid_alpha": 0.95,
        "hybrid_power": 1.0,
        "thermal_gate": "if temp_suitability_fit < 25.0: gate = 0.55 + 0.45 * (temp_suitability_fit / 25.0)",
    }
    (V2_MODELS / "suitability_preprocessing_contract_v2.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

    manifest = {
        "manifest_version": "2.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frozen_config_sha256": cfg_sha,
        "evaluation_protocol": "PHASE_3_FROZEN_EVALUATION_PROTOCOL.md",
        "train_period": "2007-2018",
        "val_period": "2019-2020",
        "holdout_period": "2021-2022",
        "train_rows": int(len(train)),
        "train_dataset_sha256": sha256_file(ROOT / "SUITABILITY_TRAINING_DATASET_V2.parquet"),
        "full_model_bytes": full_path.stat().st_size,
        "coldstart_model_bytes": cold_path.stat().st_size,
        "full_train_time_s": round(full_tr_s, 2),
        "coldstart_train_time_s": round(cold_tr_s, 2),
        "holdout_results": hold_results,
        "holdout_by_season": seasonal_hold,
    }
    (V2_MODELS / "suitability_model_manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Representative before/after samples (Phase 1 vs Phase 3A V2) on Holdout 2022
    samples = []
    for st, dist, sk in [
        ("punjab", "ludhiana", "rabi"),
        ("andhra_pradesh", "east_godavari", "kharif"),
        ("maharashtra", "pune", "rabi"),
        ("tamil_nadu", "thanjavur", "kharif"),
    ]:
        sub = hold[(hold["canon_state"] == st) & (hold["canon_district"] == dist) & (hold["season_key"] == sk) & (hold["Crop_Year"] == 2022)].copy()
        if sub.empty:
            continue
        sub["p1_prob"] = p1_full.predict_proba(sub[P1_FULL_NUM + CAT_FEATS])[:, 1]
        sub["v2_prob"] = full_pipe.predict_proba(sub[full_cols])[:, 1]
        top_p1 = sub.sort_values("p1_prob", ascending=False).head(5)[["crop_id", "p1_prob", "label"]].to_dict(orient="records")
        top_v2 = sub.sort_values("v2_prob", ascending=False).head(5)[["crop_id", "v2_prob", "label"]].to_dict(orient="records")
        samples.append({"state": st, "district": dist, "season": sk, "year": 2022, "phase1_top5": top_p1, "v2_top5": top_v2})
    (V2_MODELS / "before_after_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print("\nExported all Phase 3A V2 artifacts to models/crop_recommender_v2/")


if __name__ == "__main__":
    main()
