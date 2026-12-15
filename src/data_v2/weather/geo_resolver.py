"""
Phase 5A: Automatic Geographic Resolution to District Centroids.
Never substitutes device location for selected farming district.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing import resolve_district_scope

ROOT = Path(__file__).resolve().parents[3]
CENTROIDS_PATH = ROOT / "models" / "crop_recommender_v2" / "weather" / "district_centroids_v2.parquet"


@lru_cache(maxsize=1)
def _load_centroids() -> pd.DataFrame:
    return pd.read_parquet(CENTROIDS_PATH)


def resolve_district_coordinates(state: str, district: str) -> dict[str, Any]:
    """Resolve state and district to canonical IDs and representative centroid."""
    sc = resolve_district_scope(state, district)
    state_key = sc["state_key"]
    district_key = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]

    df = _load_centroids()
    sub = df[(df["state_key"] == state_key) & (df["district_key"] == district_key)]
    if sub.empty:
        return {
            "found": False,
            "state_key": state_key,
            "district_key": district_key,
            "latitude": None,
            "longitude": None,
            "n_grid_cells": 0,
            "geographic_resolution": "unresolved",
            "location_uncertainty": "No verified district boundary centroid found.",
        }

    row = sub.iloc[0]
    return {
        "found": True,
        "state_key": state_key,
        "district_key": district_key,
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "n_grid_cells": int(row["n_grid_cells"]),
        "geographic_resolution": "district_centroid",
        "location_uncertainty": "District-centroid coordinate (~11 km NWP / 0.25-1.0 deg IMD grid); not a plot-level station measurement.",
    }
