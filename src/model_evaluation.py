"""Evaluation metrics for ranking (P@K, R@K, NDCG@K, Hit@K, MRR), classification, and regression."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def evaluate_ranking_dataframe(df: pd.DataFrame, score_col: str, k: int = 5) -> dict:
    """Compute genuine query-level Precision@K, Recall@K, NDCG@K, MRR, Hit@1/Hit@3, and ROC/PR-AUC."""
    req_cols = ["canon_state", "canon_district", "season_key", "Crop_Year", "label", score_col]
    sub = df[req_cols].copy()
    sub = sub.sort_values(
        ["canon_state", "canon_district", "season_key", "Crop_Year", score_col],
        ascending=[True, True, True, True, False],
    )

    p_sum = r_sum = ndcg_sum = mrr_sum = hit1_sum = hit3_sum = 0.0
    n_queries = 0
    recommended_crops = set()

    # Vectorized-friendly group loop over query tuples
    labels_arr = sub["label"].to_numpy()
    keys_arr = list(zip(sub["canon_state"], sub["canon_district"], sub["season_key"], sub["Crop_Year"]))

    start = 0
    n = len(sub)
    while start < n:
        key = keys_arr[start]
        end = start + 1
        while end < n and keys_arr[end] == key:
            end += 1
        y_q = labels_arr[start:end]
        pos_total = int(y_q.sum())
        if pos_total > 0:
            n_queries += 1
            topk = y_q[:k]
            hits = int(topk.sum())
            p_sum += hits / k
            r_sum += hits / pos_total
            hit1_sum += int(topk[0] == 1)
            hit3_sum += int(topk[:3].sum() > 0)
            dcg = sum(int(val) / math.log2(rank + 2) for rank, val in enumerate(topk))
            idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(pos_total, k)))
            ndcg_sum += dcg / idcg if idcg > 0 else 0.0
            first_hit = next((rank + 1 for rank, val in enumerate(topk) if val == 1), None)
            mrr_sum += (1.0 / first_hit) if first_hit is not None else 0.0
        start = end

    scores = np.clip(df[score_col].to_numpy(dtype=float), 0.0, 1.0)
    labels = df["label"].to_numpy(dtype=int)
    valid_mask = np.isfinite(scores)
    roc = float(roc_auc_score(labels[valid_mask], scores[valid_mask])) if len(np.unique(labels[valid_mask])) == 2 else None
    pr = float(average_precision_score(labels[valid_mask], scores[valid_mask])) if len(np.unique(labels[valid_mask])) == 2 else None
    brier = float(brier_score_loss(labels[valid_mask], np.clip(scores[valid_mask], 0.0, 1.0)))

    return {
        "queries": n_queries,
        "precision_at_k": round(p_sum / n_queries, 4) if n_queries else 0.0,
        "recall_at_k": round(r_sum / n_queries, 4) if n_queries else 0.0,
        "ndcg_at_k": round(ndcg_sum / n_queries, 4) if n_queries else 0.0,
        "mrr_at_k": round(mrr_sum / n_queries, 4) if n_queries else 0.0,
        "hit_rate_at_1": round(hit1_sum / n_queries, 4) if n_queries else 0.0,
        "hit_rate_at_3": round(hit3_sum / n_queries, 4) if n_queries else 0.0,
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "brier": round(brier, 4),
    }


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return {"rows": 0, "mae": None, "rmse": None, "r2": None}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(math.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    return {
        "rows": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }
