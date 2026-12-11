"""
Phase 2B: Quality Audit, 74-Crop Coverage Matrix, and Source Registry Generator
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STD_CSV = ROOT / "data" / "staging_phase2" / "cultivation_cost_standardized.csv"
SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"
MATRIX_CSV = ROOT / "CULTIVATION_COST_COVERAGE_MATRIX.csv"
REGISTRY_CSV = ROOT / "CULTIVATION_COST_SOURCE_REGISTRY.csv"

SPICE_CROPS = {"blackpepper", "cardamom", "coriander", "drychillies", "garlic", "ginger", "turmeric"}
PLANTATION_CROPS = {"cashewnut", "coffee", "rubber", "tea"}
HORTI_CROPS = {
    "apple", "banana", "bhindi", "brinjal", "cabbage", "carrot", "cauliflower",
    "colocosia", "drumstick", "grapes", "jackfruit", "lemon", "litchi", "mango",
    "orange", "papaya", "peach", "peasvegetable", "pineapple", "plums",
    "pomegranet", "pumpkin", "redish", "ribedguard", "sapota", "snakguard",
    "tapioca", "tomato", "turnip", "watermelon", "yam",
}


def main() -> None:
    df = pd.read_csv(STD_CSV)
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")

    print("=== 1. STANDARDIZED DATASET SUMMARY ===")
    print("Total rows:", len(df))
    print("Unique original crops:", df["original_crop_name"].nunique())
    print("Unique canonical crop_ids:", df["crop_id"].nunique())
    print("Unique states:", df["state"].nunique(), sorted(df["state"].unique().tolist()))
    print("Years:", sorted(df["agricultural_year"].unique().tolist()))
    print("Geographic levels:", df["geographic_level"].value_counts().to_dict())

    print("\n=== 2. COST CONCEPT & UNIT COVERAGE ===")
    print(df.groupby(["cost_concept", "original_cost_unit"]).size())

    print("\n=== 3. MISSING VALUES (%) ===")
    miss_pct = (df.isna().mean() * 100).round(2)
    print(miss_pct)

    print("\n=== 4. DUPLICATE CHECK ===")
    key_cols = ["state_key", "original_crop_name", "agricultural_year", "cost_concept", "cost_component", "original_cost_unit"]
    print("Exact duplicates:", df.duplicated().sum())
    print("Key duplicates:", df.duplicated(subset=key_cols).sum())

    print("\n=== 5. UNIT CONVERSION & OUTLIERS CHECK ===")
    ha_rows = df[df["original_cost_unit"] == "INR/Hectare"]
    non_ha = df[df["original_cost_unit"] != "INR/Hectare"]
    print("INR/Hectare rows with null cost_inr_per_hectare:", ha_rows["cost_inr_per_hectare"].isna().sum())
    print("Non-Hectare rows with non-null cost_inr_per_hectare:", non_ha["cost_inr_per_hectare"].notna().sum())
    neg_vals = (df["original_cost_value"] < 0).sum()
    print("Negative cost values:", neg_vals)

    for concept in ["A2", "A2+FL", "C2"]:
        sub = ha_rows[(ha_rows["cost_concept"] == concept) & (ha_rows["cost_component"] == "Total_Cultivation_Cost")]
        print(f"  {concept} (INR/Ha): n={len(sub)}, min={sub['original_cost_value'].min():.2f}, median={sub['original_cost_value'].median():.2f}, max={sub['original_cost_value'].max():.2f}")

    # Build 74-crop Coverage Matrix
    matrix_rows = []
    for _, row in ms.iterrows():
        cid = row["crop_id"]
        cname = row["crop_name"]
        sub = df[df["crop_id"] == cid]
        if len(sub) > 0:
            states = sorted(sub["state"].unique().tolist())
            years = sorted(sub["agricultural_year"].unique().tolist())
            concepts = set(sub["cost_concept"].unique())
            units = sorted(sub["original_cost_unit"].unique().tolist())
            has_comp = "Itemized" in concepts
            lims = ["State-level annual estimates only (no district or season split); latest DES year is 2021-22"]
            if cid == "blackgram":
                lims.append("Mapped from DES 'Urad'")
            if cid == "coconut":
                lims.append("Age Group 3 (bearing palms) extracted; Cost of Production in INR/Nut")
            matrix_rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Cost Available": "Yes",
                "Available States": "; ".join(states),
                "Available Districts": "None (State-level only)",
                "Earliest Year": years[0],
                "Latest Year": years[-1],
                "A2 Available": "Yes" if "A2" in concepts else "No",
                "A2+FL Available": "Yes" if "A2+FL" in concepts else "No",
                "C2 Available": "Yes" if "C2" in concepts else "No",
                "Component Costs Available": "Yes" if has_comp else "No",
                "Verified Units": "; ".join(units),
                "Source": "DES Comprehensive Scheme (DA&FW) 2020-21 & 2021-22",
                "Limitations": "; ".join(lims),
            })
        else:
            if cid in SPICE_CROPS:
                supp = "Not in DES Comprehensive Scheme; investigate Spices Board India / ICAR-IISR / TNAU Agritech"
            elif cid in PLANTATION_CROPS:
                supp = "Not in DES Comprehensive Scheme; investigate Tea/Coffee/Rubber Boards or Directorate of Cashewnut & Cocoa"
            elif cid in HORTI_CROPS:
                supp = "Not in DES Comprehensive Scheme; investigate NHB cost norms / TNAU Agritech Horticulture / State Horticulture Depts"
            else:
                supp = "Not in DES Comprehensive Scheme; investigate State Agricultural Universities (SAUs) / ICAR crop budgets"
            matrix_rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Cost Available": "No",
                "Available States": "",
                "Available Districts": "",
                "Earliest Year": "",
                "Latest Year": "",
                "A2 Available": "No",
                "A2+FL Available": "No",
                "C2 Available": "No",
                "Component Costs Available": "No",
                "Verified Units": "",
                "Source": "None acquired",
                "Limitations": supp,
            })

    mdf = pd.DataFrame(matrix_rows)
    mdf.to_csv(MATRIX_CSV, index=False)
    print(f"\nSaved {MATRIX_CSV} ({len(mdf)} crops, {(mdf['Cost Available']=='Yes').sum()} covered)")

    # Build Source Registry
    registry = [
        {
            "source_id": "DES_COC_2021_22",
            "source_name": "DES Comprehensive Scheme Cost of Cultivation/Production 2021-22",
            "publisher": "Directorate of Economics & Statistics, DA&FW",
            "url": "https://desagri.gov.in/wp-content/uploads/2023/06/CS-Consolidated-Crop-year-wise-2021-22-4.xlsx",
            "format": "XLSX",
            "geographic_level": "State",
            "years_covered": "2021-22",
            "status": "Acquired & Verified",
            "local_file": "data/raw/phase2/cultivation_cost/CS-Consolidated-Crop-year-wise-2021-22-4.xlsx",
            "notes": "28 sheets (25 crops), A1/A2/A2+FL/B1/B2/C1/C2/C2_Revised/C3 + itemized inputs",
        },
        {
            "source_id": "DES_COC_2020_21",
            "source_name": "DES Comprehensive Scheme Cost of Cultivation/Production 2020-21",
            "publisher": "Directorate of Economics & Statistics, DA&FW",
            "url": "https://desagri.gov.in/wp-content/uploads/2023/04/Crop-year-wise-2020-21-2.xlsx",
            "format": "XLSX",
            "geographic_level": "State",
            "years_covered": "2020-21",
            "status": "Acquired & Verified",
            "local_file": "data/raw/phase2/cultivation_cost/Crop-year-wise-2020-21-2.xlsx",
            "notes": "28 sheets (25 crops), A1/A2/A2+FL/B1/B2/C1/C2/C2_Revised/C3 + itemized inputs",
        },
        {
            "source_id": "DES_COST_CONCEPTS",
            "source_name": "DES Cost Concepts & Imputation Methodology",
            "publisher": "Directorate of Economics & Statistics, DA&FW",
            "url": "https://desagri.gov.in/wp-content/uploads/2021/04/Cost_Con.pdf",
            "format": "PDF",
            "geographic_level": "Methodology",
            "years_covered": "Reference",
            "status": "Acquired & Verified",
            "local_file": "data/raw/phase2/cultivation_cost/Cost_Con.pdf",
            "notes": "Official definitions of A1, A2, B1, B2, C1, C2, C2*, C3 and Coconut 50-yr/6% annuity",
        },
        {
            "source_id": "DES_BLOCK_CROPS",
            "source_name": "Crops Covered Under Comprehensive Scheme (2023-26 & 2026-29)",
            "publisher": "Directorate of Economics & Statistics, DA&FW",
            "url": "https://desagri.gov.in/wp-content/uploads/2026/08/Document-2-2.pdf",
            "format": "PDF",
            "geographic_level": "National",
            "years_covered": "2023-2029",
            "status": "Acquired & Verified",
            "local_file": "data/raw/phase2/cultivation_cost/Document-2-2.pdf",
            "notes": "Confirms 25 principal crops covered by DES Comprehensive Scheme",
        },
        {
            "source_id": "DES_SAU_AGENCIES",
            "source_name": "Agencies Implementing Comprehensive Scheme",
            "publisher": "Directorate of Economics & Statistics, DA&FW",
            "url": "https://desagri.gov.in/wp-content/uploads/2026/08/Document-2-1.pdf",
            "format": "PDF",
            "geographic_level": "State",
            "years_covered": "Reference",
            "status": "Acquired & Verified",
            "local_file": "data/raw/phase2/cultivation_cost/Document-2-1.pdf",
            "notes": "Lists State Agricultural Universities conducting field cost surveys",
        },
        {
            "source_id": "DES_LEGACY_2007",
            "source_name": "Cost of Cultivation of Principal Crops in India (2007)",
            "publisher": "Directorate of Economics & Statistics, MoA",
            "url": "https://desagri.gov.in/wp-content/uploads/2021/04/costofcultivation.pdf",
            "format": "PDF",
            "geographic_level": "State",
            "years_covered": "Pre-2007",
            "status": "Acquired (Out of Scope / Legacy)",
            "local_file": "data/raw/phase2/cultivation_cost/costofcultivation.pdf",
            "notes": "337-page 2007 publication in legacy KrutiDev font; excluded from 2016+ dataset",
        },
        {
            "source_id": "CACP_PRICE_POLICY",
            "source_name": "CACP Price Policy Reports (Kharif, Rabi, Sugarcane, Copra, Jute)",
            "publisher": "Commission for Agricultural Costs and Prices",
            "url": "https://cacp.dacnet.nic.in/",
            "format": "PDF",
            "geographic_level": "State",
            "years_covered": "2023-24 to 2025-26 (Projected)",
            "status": "Blocked (HTTP 502 Bad Gateway)",
            "local_file": "",
            "notes": "Server returned HTTP 502 during automated check; hosts projected A2, A2+FL, C2 tables when online",
        },
        {
            "source_id": "DATA_GOV_IN",
            "source_name": "Open Government Data (OGD) Platform India",
            "publisher": "NIC / MeitY",
            "url": "https://data.gov.in/",
            "format": "Catalog / CSV",
            "geographic_level": "State",
            "years_covered": "Various",
            "status": "Checked (No newer 2020-22 CSV beyond DESAGRI)",
            "local_file": "",
            "notes": "Upstream DES Excel workbooks on desagri.gov.in are more complete and direct",
        },
        {
            "source_id": "TNAU_AGRITECH",
            "source_name": "TNAU Agritech Portal - Cost of Cultivation (Horticulture & Agriculture)",
            "publisher": "Tamil Nadu Agricultural University",
            "url": "https://agritech.tnau.ac.in/horticulture/horti_cost%20of%20cultivation.html",
            "format": "HTML",
            "geographic_level": "State (Tamil Nadu)",
            "years_covered": "Reference",
            "status": "Discovered (Supplementary Reference)",
            "local_file": "",
            "notes": "Accessible (200 OK); candidate supplementary source for horticulture crops missing from DES",
        },
        {
            "source_id": "NHB_SPICES_BOARDS",
            "source_name": "NHB Cost Norms & Spices Board India Cultivation Cost",
            "publisher": "National Horticulture Board / Spices Board India",
            "url": "https://nhb.gov.in/ ; https://www.indianspices.com/",
            "format": "PDF / HTML",
            "geographic_level": "National / State",
            "years_covered": "Reference",
            "status": "Discovered (Supplementary Reference)",
            "local_file": "",
            "notes": "Candidate supplementary sources for spices, fruits, and plantation crops",
        },
    ]
    pd.DataFrame(registry).to_csv(REGISTRY_CSV, index=False)
    print(f"Saved {REGISTRY_CSV} ({len(registry)} sources)")


if __name__ == "__main__":
    main()
