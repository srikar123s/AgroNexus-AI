"""
Phase 2D Task 7: Build 74-Crop Water Evidence Coverage Matrix and Source Registry
Outputs:
  - WATER_EVIDENCE_COVERAGE_MATRIX.csv
  - CLIMATE_WATER_SOURCE_REGISTRY.csv
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"
FAO_CSV = ROOT / "data" / "staging_phase2" / "crop_water_requirements.csv"
IRR_CROP = ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_crop_district_2016_2025.parquet"
IRR_SRC = ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_source_district_2016_2025.parquet"
GW_DIST = ROOT / "data" / "staging_phase2" / "groundwater" / "cgwb_district_groundwater_2025.parquet"

OUT_MATRIX = ROOT / "WATER_EVIDENCE_COVERAGE_MATRIX.csv"
OUT_REGISTRY = ROOT / "CLIMATE_WATER_SOURCE_REGISTRY.csv"


def main() -> None:
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")
    fao = pd.read_csv(FAO_CSV).set_index("crop_id")
    irr_c = pd.read_parquet(IRR_CROP, columns=["crop_id", "district_key", "agricultural_year"])
    irr_crops = irr_c.groupby("crop_id")["district_key"].nunique().to_dict()

    irr_s = pd.read_parquet(IRR_SRC, columns=["district_key"])
    n_irr_dist = irr_s["district_key"].nunique()

    gw = pd.read_parquet(GW_DIST, columns=["district_key"])
    n_gw_dist = gw["district_key"].nunique()

    rows = []
    for _, r in ms.iterrows():
        cid = r["crop_id"]
        cname = r["crop_name"]
        has_fao = cid in fao.index
        has_kc = bool(has_fao and pd.notna(fao.loc[cid, "kc_mid"]))
        has_dur = bool(has_fao and pd.notna(fao.loc[cid, "l_ini_days"]))
        irr_d_cnt = int(irr_crops.get(cid, 0))
        has_crop_irr = irr_d_cnt > 0

        srcs = ["IMD 2000-2025 (733 districts)", f"DES LUS Source Irrigation ({n_irr_dist} districts)", f"CGWB GWRA 2025 ({n_gw_dist} districts)"]
        if has_crop_irr:
            srcs.append(f"DES LUS Crop Irrigation ({irr_d_cnt} districts)")
        if has_fao:
            srcs.append("FAO-56")

        lims = []
        if not has_fao:
            lims.append("No FAO-56 Kc/stage entry mapped (missing crop water parameter)")
        elif not has_dur:
            lims.append("FAO-56 Kc available, but stage durations missing for this crop")
        if not has_crop_irr:
            lims.append("No crop-specific irrigated area in DES LUS (grouped under Other)")
        lims.append("IMD lacks ET0/wind/radiation; regional irrigation/GW != plot-level water access")

        rows.append({
            "Crop ID": cid,
            "Crop Name": cname,
            "Verified Crop Water Requirements Available": "Yes (FAO-56)" if has_fao else "No",
            "Crop Coefficients Available": "Yes" if has_kc else "No",
            "Growth Stage Duration Available": "Yes" if has_dur else "No",
            "Crop Specific Irrigation Statistics Available": f"Yes ({irr_d_cnt} districts)" if has_crop_irr else "No",
            "Regional Irrigation Statistics Available": f"Yes ({n_irr_dist} districts)",
            "Groundwater Context Available": f"Yes ({n_gw_dist} districts, CGWB 2025)",
            "Climate Compatibility": "IMD 2000-2025 Rainfall (0.25 deg) + Temp (1.0 deg)",
            "Geographic Applicability": str(fao.loc[cid, "geographic_climatic_applicability"]) if has_fao else "Regional climate/GW/irrigation only",
            "Source": "; ".join(srcs),
            "Limitations": "; ".join(lims),
        })

    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_MATRIX, index=False)
    print(f"Saved {OUT_MATRIX}: {len(mdf)} crops")
    print("  FAO-56 available:", (mdf["Verified Crop Water Requirements Available"] != "No").sum())
    print("  Crop-specific irrigation available:", mdf["Crop Specific Irrigation Statistics Available"].str.startswith("Yes").sum())

    reg = [
        {
            "source_id": "IMD_RF25_2025",
            "domain": "Climate (Rainfall)",
            "source_name": "IMD 0.25-deg Daily Gridded Rainfall NetCDF (2025)",
            "url": "https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html",
            "temporal_coverage": "2025-01-01 to 2025-12-31 (extends 2000-2024)",
            "spatial_resolution": "0.25 deg x 0.25 deg (129x135)",
            "units": "mm/day",
            "status": "Acquired & Staged (733 districts)",
            "local_path": "data/raw/phase2/climate/RF25_ind2025_rfp25.nc",
        },
        {
            "source_id": "IMD_TMIN_TMAX_2025",
            "domain": "Climate (Temperature)",
            "source_name": "IMD 1.0-deg Daily Gridded Min & Max Temperature GRD (2025)",
            "url": "https://imdpune.gov.in/cmpg/Griddata/Min_1_Bin.html ; Max_1_Bin.html",
            "temporal_coverage": "2025-01-01 to 2025-12-31 (extends 2000-2024)",
            "spatial_resolution": "1.0 deg x 1.0 deg (31x31)",
            "units": "deg C (99.9 sentinel)",
            "status": "Acquired & Staged (733 districts)",
            "local_path": "data/raw/phase2/climate/Mintemp_MinT_2025.GRD ; Maxtemp_MaxT_2025.GRD",
        },
        {
            "source_id": "IMD_2026_GRIDDED",
            "domain": "Climate (2026)",
            "source_name": "IMD Gridded Rainfall & Temperature 2026",
            "url": "https://imdpune.gov.in/cmpg/Griddata/",
            "temporal_coverage": "Not yet published (annual release)",
            "spatial_resolution": "N/A",
            "units": "N/A",
            "status": "Not Available Yet (2026 not published on IMD portal)",
            "local_path": "",
        },
        {
            "source_id": "DES_LUS_SOURCE_IRR",
            "domain": "Irrigation (Source-wise)",
            "source_name": "DESAGRI LUS District-wise Area Irrigated by Source (2016-2025)",
            "url": "https://data.desagri.gov.in/weblus/lus-source-irrigated-area-report-web",
            "temporal_coverage": "2016-17 to 2024-25 full; 2025-26 partial (31 districts)",
            "spatial_resolution": "District",
            "units": "Hectare",
            "status": "Acquired & Staged (5,745 district-year rows)",
            "local_path": "data/staging_phase2/irrigation/irrigation_source_district_2016_2025.parquet",
        },
        {
            "source_id": "DES_LUS_CROP_IRR",
            "domain": "Irrigation (Crop-wise)",
            "source_name": "DESAGRI LUS District-wise Area Irrigated by Crop (2016-2025)",
            "url": "https://data.desagri.gov.in/weblus/lus-crop-irrigated-area-report-web",
            "temporal_coverage": "2016-17 to 2024-25 full; 2025-26 partial",
            "spatial_resolution": "District x Crop x Season",
            "units": "Hectare",
            "status": "Acquired & Staged (56,203 rows, 30 canonical crops)",
            "local_path": "data/staging_phase2/irrigation/irrigation_crop_district_2016_2025.parquet",
        },
        {
            "source_id": "CGWB_GWRA_2025",
            "domain": "Groundwater",
            "source_name": "CGWB National Compilation on Dynamic Ground Water Resources of India 2025",
            "url": "https://cgwb.gov.in/GWRA/GWRA_2025.pdf",
            "temporal_coverage": "2025 Assessment",
            "spatial_resolution": "State (Annexure I, 35) & District (Annexure II, 691)",
            "units": "Ham (District), bcm (State), % (Stage of Extraction)",
            "status": "Acquired & Staged (691 districts, 35 states)",
            "local_path": "data/staging_phase2/groundwater/cgwb_district_groundwater_2025.parquet",
        },
        {
            "source_id": "CGWB_INGRES",
            "domain": "Groundwater (Block-level API)",
            "source_name": "IN-GRES Portal (ingres.iitr.ac.in)",
            "url": "https://ingres.iitr.ac.in/",
            "temporal_coverage": "Assessment units",
            "spatial_resolution": "Block/Mandal/Taluk",
            "units": "Ham / %",
            "status": "Blocked (HTTP 502 DNS failure)",
            "local_path": "",
        },
        {
            "source_id": "FAO_56",
            "domain": "Crop Water Requirements",
            "source_name": "FAO Irrigation and Drainage Paper No. 56 (Tables 11, 12, 22, 24)",
            "url": "https://www.fao.org/4/X0490E/x0490e0b.htm",
            "temporal_coverage": "Scientific Reference Standard",
            "spatial_resolution": "Global/Climatic Standard",
            "units": "days (L), dimensionless (Kc, p, Ky), m (Zr, h)",
            "status": "Acquired & Staged (49 canonical crops)",
            "local_path": "data/staging_phase2/crop_water_requirements.csv",
        },
    ]
    pd.DataFrame(reg).to_csv(OUT_REGISTRY, index=False)
    print(f"Saved {OUT_REGISTRY} ({len(reg)} sources)")


if __name__ == "__main__":
    main()
