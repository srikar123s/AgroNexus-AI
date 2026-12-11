"""
Phase 2E Task 12: Standardized, Leakage-Safe Research Evidence Query Layer.
Supports explicit `as_of_date` cutoff filtering across all 10 data domains.
Does NOT alter production models, APIs, or A0-A6 / ADIE-1 / ACER / CNDA / ERP.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl


@dataclass
class EvidenceResponse:
    value: Any
    source: str
    measurement_unit: str
    observation_period: str
    availability_date: str | None
    geographic_resolution: str
    freshness: str
    coverage: str
    verification_status: str
    missingness_reason: str | None
    dataset_version: str


def _parse_as_of(as_of_date: str | date | None) -> str:
    if as_of_date is None:
        return "9999-12-31"
    if isinstance(as_of_date, date):
        return as_of_date.isoformat()
    return str(as_of_date)[:10]


class ResearchDataRepository:
    """Lazy, leakage-safe query interface over data/processed_v2/."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root = Path(root_dir) if root_dir else Path(__file__).resolve().parents[2]
        self.v2 = self.root / "data" / "processed_v2"
        self.daily_mkt_glob = str(self.root / "data" / "staging_phase2" / "market_prices" / "year=*" / "data.parquet")

    def get_crop_catalog(self) -> EvidenceResponse:
        df = pd.read_parquet(self.v2 / "dimensions" / "dim_crops.parquet")
        return EvidenceResponse(
            value=df, source="AgroNexus 74-Crop Canonical Registry", measurement_unit="N/A",
            observation_period="Static Catalog", availability_date="2026-01-01",
            geographic_resolution="National", freshness="Current",
            coverage=f"{len(df)} rankable crops", verification_status="Verified",
            missingness_reason=None, dataset_version="v1.0.0_74crops",
        )

    def get_geography(self) -> EvidenceResponse:
        df = pd.read_parquet(self.v2 / "dimensions" / "dim_geography.parquet")
        return EvidenceResponse(
            value=df, source="Multi-Source Administrative Registry", measurement_unit="N/A",
            observation_period="1997-2025", availability_date="2026-12-11",
            geographic_resolution="State x District", freshness="Current",
            coverage=f"{len(df)} district entries", verification_status="Verified",
            missingness_reason=None, dataset_version="v2.0.0",
        )

    def get_production_history(
        self, state_id: str | None = None, district_id: str | None = None,
        crop_id: str | None = None, as_of_date: str | date | None = None,
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        lf = pl.scan_parquet(str(self.v2 / "production" / "crop_production_unified.parquet"))
        lf = lf.filter(pl.col("availability_date") <= cutoff)
        if state_id:
            lf = lf.filter(pl.col("state_id") == state_id)
        if district_id:
            lf = lf.filter(pl.col("district_id") == district_id)
        if crop_id:
            lf = lf.filter(pl.col("crop_id") == crop_id)
        df = lf.collect().to_pandas()
        return EvidenceResponse(
            value=df, source="DES Archive (1997-2015) + DESAGRI (2016-2022)",
            measurement_unit="Mixed (Tonnes, Bales, Nuts; per Hectare)",
            observation_period=f"{df['agricultural_year_start'].min()}..{df['agricultural_year_start'].max()}" if len(df) else "Empty",
            availability_date=cutoff, geographic_resolution="District",
            freshness="Latest 2022-23", coverage=f"{len(df)} rows",
            verification_status="Verified",
            missingness_reason="No records matching filters/cutoff" if len(df) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_climate_history(
        self, state_key: str, district_key: str, as_of_date: str | date | None = None
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        lf = pl.scan_parquet(str(self.v2 / "climate" / "district_climate_unified_2000_2025.parquet"))
        df = lf.filter(
            (pl.col("state_key") == state_key)
            & (pl.col("district_key") == district_key)
            & (pl.col("availability_date") <= cutoff)
        ).collect().to_pandas()
        return EvidenceResponse(
            value=df, source="IMD Gridded Rainfall (0.25 deg) & Temp (1.0 deg)",
            measurement_unit="mm, deg C, days",
            observation_period=f"{df['year'].min()}..{df['year'].max()}" if len(df) else "Empty",
            availability_date=cutoff, geographic_resolution="District",
            freshness="Latest 2025", coverage=f"{len(df)} district-years",
            verification_status="Verified",
            missingness_reason="No climate records for district/cutoff" if len(df) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_soil_evidence(
        self, state_key: str, district_key: str, as_of_date: str | date | None = None
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        df = pd.read_parquet(self.v2 / "soil" / "district_soil_features.parquet")
        sub = df[(df["state_key"] == state_key) & (df["district_key"] == district_key) & (df["availability_date"] <= cutoff)]
        return EvidenceResponse(
            value=sub, source="Soil Health Card District Summaries",
            measurement_unit="Category shares (High/Medium/Low) & sample counts",
            observation_period="SHC Cycle", availability_date=cutoff,
            geographic_resolution="District (NOT plot-level)", freshness="SHC Latest",
            coverage=f"{len(sub)} rows", verification_status="Verified",
            missingness_reason="No SHC summary for district/cutoff" if len(sub) == 0 else None,
            dataset_version="v1.0.0",
        )

    def get_cultivation_cost(
        self, state_key: str, crop_id: str, cost_concept: str = "A2+FL",
        as_of_date: str | date | None = None,
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        df = pd.read_parquet(self.v2 / "economics" / "cultivation_costs.parquet")
        sub = df[
            (df["state_key"] == state_key)
            & (df["crop_id"] == crop_id)
            & (df["cost_concept"] == cost_concept)
            & (df["original_cost_unit"] == "INR/Hectare")
            & (df["availability_date"] <= cutoff)
        ].sort_values("agricultural_year")
        return EvidenceResponse(
            value=sub, source="DES Comprehensive Scheme (DA&FW)",
            measurement_unit="INR/Hectare & INR/Acre",
            observation_period=f"{sub['agricultural_year'].min()}..{sub['agricultural_year'].max()}" if len(sub) else "Unavailable",
            availability_date=cutoff, geographic_resolution="State-level annual (no district/season)",
            freshness="Latest 2021-22", coverage=f"{len(sub)} rows",
            verification_status="Verified_Official_Excel" if len(sub) else "Unavailable",
            missingness_reason="Crop or state not covered in DES Comprehensive Scheme / cutoff" if len(sub) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_market_prices(
        self, state_key: str, crop_id: str, district_key: str | None = None,
        as_of_date: str | date | None = None,
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        cutoff_ym = cutoff[:7]
        lf = pl.scan_parquet(str(self.v2 / "economics" / "market_prices_monthly_summary.parquet"))
        lf = lf.filter((pl.col("state_key") == state_key) & (pl.col("crop_id") == crop_id))
        if district_key:
            lf = lf.filter(pl.col("district_key") == district_key)
        lf = lf.with_columns(
            (pl.col("year").cast(pl.Utf8) + "-" + pl.col("month").cast(pl.Utf8).str.zfill(2)).alias("ym")
        ).filter(pl.col("ym") <= cutoff_ym)
        df = lf.collect().to_pandas()
        return EvidenceResponse(
            value=df, source="AGMARKNET via data.gov.in / GODL Mirror",
            measurement_unit="INR/Quintal (unweighted across markets; arrivals unavailable)",
            observation_period=f"{df['ym'].min()}..{df['ym'].max()}" if len(df) else "Unavailable", availability_date=cutoff,
            geographic_resolution="District x Month" if district_key else "State x District x Month",
            freshness="Up to 2026-04-21", coverage=f"{len(df)} monthly rows",
            verification_status="Verified_AGMARKNET_GODL" if len(df) else "Unavailable_Or_Excluded_Ambiguous",
            missingness_reason="No non-ambiguous market summary for query/cutoff" if len(df) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_regional_irrigation(
        self, state_key: str, district_key: str, crop_id: str | None = None,
        as_of_date: str | date | None = None,
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        if crop_id:
            lf = pl.scan_parquet(str(self.v2 / "water" / "irrigation_crop_district.parquet"))
            lf = lf.filter(pl.col("crop_id") == crop_id)
        else:
            lf = pl.scan_parquet(str(self.v2 / "water" / "irrigation_source_district.parquet"))
        df = lf.filter(
            (pl.col("state_key") == state_key)
            & (pl.col("district_key") == district_key)
            & (pl.col("availability_date") <= cutoff)
        ).collect().to_pandas()
        return EvidenceResponse(
            value=df, source="DESAGRI LUS Irrigation Statistics",
            measurement_unit="Hectare", observation_period=f"{df['agricultural_year'].min()}..{df['agricultural_year'].max()}" if len(df) else "Unavailable",
            availability_date=cutoff, geographic_resolution="District (regional prevalence, NOT plot-level)",
            freshness="2024-25 full; 2025-26 provisional", coverage=f"{len(df)} rows",
            verification_status="Verified_Official_DES_LUS",
            missingness_reason="No regional irrigation rows for district/crop/cutoff" if len(df) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_groundwater_context(
        self, state_key: str, district_key: str, as_of_date: str | date | None = None
    ) -> EvidenceResponse:
        cutoff = _parse_as_of(as_of_date)
        df = pd.read_parquet(self.v2 / "water" / "groundwater_district_2025.parquet")
        sub = df[(df["state_key"] == state_key) & (df["district_key"] == district_key) & (df["availability_date"] <= cutoff)]
        return EvidenceResponse(
            value=sub, source="CGWB Dynamic Ground Water Resources 2025",
            measurement_unit="Ham (Hectare-metres) & % Stage of Extraction",
            observation_period="2025 Assessment", availability_date=cutoff,
            geographic_resolution="District (regional risk indicator, NOT farm water access)",
            freshness="2025 Assessment", coverage=f"{len(sub)} rows",
            verification_status="Verified_CGWB_2025",
            missingness_reason="No 2025 groundwater data before availability cutoff or for district" if len(sub) == 0 else None,
            dataset_version="v2.0.0",
        )

    def get_crop_water_parameters(self, crop_id: str) -> EvidenceResponse:
        df = pd.read_parquet(self.v2 / "water" / "crop_water_requirements.parquet")
        sub = df[df["crop_id"] == crop_id]
        return EvidenceResponse(
            value=sub, source="FAO Irrigation and Drainage Paper No. 56",
            measurement_unit="days, dimensionless (Kc, p, Ky), m",
            observation_period="Reference Standard", availability_date="1998-01-01",
            geographic_resolution="Global/Climatic Standard", freshness="Reference",
            coverage=f"{len(sub)} rows", verification_status="Verified_FAO56_Table" if len(sub) else "Unsupported",
            missingness_reason="Crop not mapped in FAO-56" if len(sub) == 0 else None,
            dataset_version="v2.0.0",
        )
