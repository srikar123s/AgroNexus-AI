"""
Phase 2E Stage 2: Build Canonical Crop & Geographical Dimension Tables and Mapping Audits.
Outputs:
  - data/processed_v2/dimensions/dim_crops.parquet
  - data/processed_v2/dimensions/dim_geography.parquet
  - CANONICAL_CROP_MAPPING_AUDIT.csv
  - CANONICAL_GEOGRAPHY_MAPPING_AUDIT.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIM_DIR = ROOT / "data" / "processed_v2" / "dimensions"
DIM_DIR.mkdir(parents=True, exist_ok=True)

SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"
OLD_PROD = ROOT / "data" / "crop_production_history.csv"
NEW_PROD = ROOT / "data" / "raw" / "phase2" / "production" / "desagri_apy_district_2016_2022.csv"
COST_STD = ROOT / "data" / "staging_phase2" / "cultivation_cost_standardized.csv"
MKT_MAP = ROOT / "MARKET_COMMODITY_MAPPING.csv"
IRR_CROP = ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_crop_district_2016_2025.parquet"
FAO_CSV = ROOT / "data" / "staging_phase2" / "crop_water_requirements.csv"

CLIM_BASE = ROOT / "data" / "processed" / "district_climate_features_weighted_2000_2024.parquet"
SHC_CSV = ROOT / "data" / "processed" / "district_soil_features.csv"
IRR_SRC = ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_source_district_2016_2025.parquet"
GW_DIST = ROOT / "data" / "staging_phase2" / "groundwater" / "cgwb_district_groundwater_2025.parquet"


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


# Explicit production crop -> canonical crop_id mapping (shared by 1997-2015 and 2016-2022 DES)
PROD_CROP_TO_ID = {
    "apple": "apple",
    "arhar/tur": "arhartur",
    "bajra": "bajra",
    "banana": "banana",
    "barley": "barley",
    "bhindi": "bhindi",
    "blackgram": "blackgram",
    "urad": "blackgram",
    "black pepper": "blackpepper",
    "brinjal": "brinjal",
    "cabbage": "cabbage",
    "cardamom": "cardamom",
    "carrot": "carrot",
    "cashewnut": "cashewnut",
    "castor seed": "castorseed",
    "cauliflower": "cauliflower",
    "coconut": "coconut",
    "coffee": "coffee",
    "colocosia": "colocosia",
    "coriander": "coriander",
    "cotton(lint)": "cottonlint",
    "cowpea(lobia)": "cowpealobia",
    "drum stick": "drumstick",
    "dry chillies": "drychillies",
    "garlic": "garlic",
    "ginger": "ginger",
    "dry ginger": "ginger",
    "gram": "gram",
    "grapes": "grapes",
    "groundnut": "groundnut",
    "guar seed": "guarseed",
    "horse-gram": "horsegram",
    "jack fruit": "jackfruit",
    "jowar": "jowar",
    "jute": "jute",
    "lemon": "lemon",
    "lentil": "lentil",
    "masoor": "lentil",
    "linseed": "linseed",
    "litchi": "litchi",
    "maize": "maize",
    "mango": "mango",
    "moong(green gram)": "moonggreengram",
    "onion": "onion",
    "orange": "orange",
    "papaya": "papaya",
    "peach": "peach",
    "peas & beans (pulses)": "peasbeanspulses",
    "peas  (vegetable)": "peasvegetable",
    "pineapple": "pineapple",
    "plums": "plums",
    "pome granet": "pomegranet",
    "potato": "potato",
    "pumpkin": "pumpkin",
    "ragi": "ragi",
    "rapeseed &mustard": "rapeseedmustard",
    "redish": "redish",
    "ribed guard": "ribedguard",
    "rice": "rice",
    "rubber": "rubber",
    "safflower": "safflower",
    "sannhamp": "sannhamp",
    "sapota": "sapota",
    "sesamum": "sesamum",
    "snak guard": "snakguard",
    "soyabean": "soyabean",
    "sugarcane": "sugarcane",
    "sunflower": "sunflower",
    "tapioca": "tapioca",
    "tea": "tea",
    "tobacco": "tobacco",
    "tomato": "tomato",
    "turmeric": "turmeric",
    "turnip": "turnip",
    "water melon": "watermelon",
    "wheat": "wheat",
    "yam": "yam",
}

AGGREGATE_CROPS = {"oilseeds total", "total foodgrain", "other cereals", "other kharif pulses", "other rabi pulses", "other summer pulses", "other oilseeds", "other fresh fruits", "other vegetables", "cond-spcs other", "other citrus fruits", "other dry fruits"}

CROP_CATEGORIES = {
    "rice": "Cereal", "wheat": "Cereal", "maize": "Cereal", "jowar": "Cereal", "bajra": "Cereal", "ragi": "Cereal", "barley": "Cereal",
    "arhartur": "Pulse", "blackgram": "Pulse", "gram": "Pulse", "lentil": "Pulse", "moonggreengram": "Pulse", "horsegram": "Pulse", "cowpealobia": "Pulse", "peasbeanspulses": "Pulse",
    "groundnut": "Oilseed", "soyabean": "Oilseed", "rapeseedmustard": "Oilseed", "sunflower": "Oilseed", "sesamum": "Oilseed", "safflower": "Oilseed", "linseed": "Oilseed", "castorseed": "Oilseed",
    "cottonlint": "Fibre", "jute": "Fibre", "sannhamp": "Fibre",
    "sugarcane": "Sugar",
    "potato": "Vegetable", "onion": "Vegetable", "tomato": "Vegetable", "brinjal": "Vegetable", "cabbage": "Vegetable", "cauliflower": "Vegetable", "bhindi": "Vegetable", "carrot": "Vegetable", "redish": "Vegetable", "turnip": "Vegetable", "pumpkin": "Vegetable", "ribedguard": "Vegetable", "snakguard": "Vegetable", "peasvegetable": "Vegetable", "drumstick": "Vegetable", "colocosia": "Vegetable", "tapioca": "Vegetable", "yam": "Vegetable",
    "apple": "Fruit", "banana": "Fruit", "mango": "Fruit", "grapes": "Fruit", "orange": "Fruit", "lemon": "Fruit", "papaya": "Fruit", "pineapple": "Fruit", "pomegranet": "Fruit", "sapota": "Fruit", "watermelon": "Fruit", "jackfruit": "Fruit", "litchi": "Fruit", "peach": "Fruit", "plums": "Fruit",
    "blackpepper": "Spice", "cardamom": "Spice", "coriander": "Spice", "drychillies": "Spice", "garlic": "Spice", "ginger": "Spice", "turmeric": "Spice",
    "coconut": "Plantation", "cashewnut": "Plantation", "coffee": "Plantation", "tea": "Plantation", "rubber": "Plantation",
    "tobacco": "Narcotic/Other", "guarseed": "Guar/Other",
}

PROD_UNITS = {
    "coconut": "Nuts",
    "cottonlint": "Bales (170 kg)",
    "jute": "Bales (180 kg)",
}


def build_crops() -> None:
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")
    mkt = pd.read_csv(MKT_MAP)
    active_mkt = mkt[~mkt["Mapping Status"].isin(["Processed product mismatch", "Unsupported"])]
    mkt_forms = active_mkt.groupby("Crop ID")["Product Form"].apply(lambda s: "; ".join(sorted(set(s.dropna().astype(str))))).to_dict()

    # Build dim_crops (74 rows)
    dim_rows = []
    for _, r in ms.iterrows():
        cid = r["crop_id"]
        cname = r["crop_name"]
        aliases = sorted({k for k, v in PROD_CROP_TO_ID.items() if v == cid})
        dim_rows.append({
            "crop_id": cid,
            "canonical_crop_name": cname,
            "scientific_name": None,
            "crop_category": CROP_CATEGORIES.get(cid, "Other"),
            "aliases": "; ".join(aliases),
            "rankable_status": "rankable",
            "production_unit": PROD_UNITS.get(cid, "Tonnes"),
            "supported_market_product_forms": mkt_forms.get(cid, ""),
            "crop_catalog_version": "v1.0.0_74crops",
        })
    df_dim = pd.DataFrame(dim_rows)
    df_dim.to_parquet(DIM_DIR / "dim_crops.parquet", index=False)

    # Audit every crop across all sources
    audit_rows = []
    old_crops = sorted(pd.read_csv(OLD_PROD, usecols=["Crop"])["Crop"].dropna().unique())
    new_crops = sorted(pd.read_csv(NEW_PROD, usecols=["Crop"])["Crop"].dropna().unique())
    cost_crops = sorted(pd.read_csv(COST_STD, usecols=["original_crop_name", "crop_id"]).drop_duplicates().itertuples(index=False), key=lambda x: str(x[0]))
    irr_crops = sorted(pd.read_parquet(IRR_CROP, columns=["original_crop", "crop_id"]).drop_duplicates().itertuples(index=False), key=lambda x: str(x[0]))
    fao_crops = sorted(pd.read_csv(FAO_CSV, usecols=["fao56_crop_name", "crop_id"]).drop_duplicates().itertuples(index=False), key=lambda x: str(x[0]))

    for src_name, raw_list in [("DES_Production_1997_2015", old_crops), ("DES_Production_2016_2022", new_crops)]:
        for c in raw_list:
            cl = " ".join(c.strip().lower().split())
            cid = PROD_CROP_TO_ID.get(cl)
            if cid:
                status = "Verified"
            elif cl in AGGREGATE_CROPS or "other " in cl or "total" in cl:
                status = "Excluded_Aggregate"
            else:
                status = "Unmatched_NonCatalog"
            audit_rows.append({"source": src_name, "original_name": c, "mapped_crop_id": cid, "mapping_status": status})

    for c, cid in cost_crops:
        audit_rows.append({
            "source": "DES_Cultivation_Cost_2020_2022",
            "original_name": c,
            "mapped_crop_id": None if pd.isna(cid) else cid,
            "mapping_status": "Unmatched_NonCatalog" if pd.isna(cid) else "Verified",
        })

    for _, mr in mkt.iterrows():
        audit_rows.append({
            "source": "AGMARKNET_2016_2026",
            "original_name": mr["Original Commodity"],
            "mapped_crop_id": mr["Crop ID"],
            "mapping_status": mr["Mapping Status"],
        })

    for c, cid in irr_crops:
        audit_rows.append({"source": "DES_LUS_Irrigation_2016_2025", "original_name": c, "mapped_crop_id": cid, "mapping_status": "Verified"})

    for c, cid in fao_crops:
        audit_rows.append({"source": "FAO_56_Crop_Water", "original_name": c, "mapped_crop_id": cid, "mapping_status": "Verified"})

    adf = pd.DataFrame(audit_rows)
    adf.to_csv(ROOT / "CANONICAL_CROP_MAPPING_AUDIT.csv", index=False)
    print(f"dim_crops: {len(df_dim)} canonical crops | CANONICAL_CROP_MAPPING_AUDIT: {len(adf)} rows")


def build_geography() -> None:
    clim = pd.read_parquet(CLIM_BASE, columns=["state_key", "district_key"]).drop_duplicates()
    clim["source"] = "IMD_Climate_2000_2025"

    shc = pd.read_csv(SHC_CSV, usecols=["state_name", "district_name", "state_code", "district_code"]).drop_duplicates()
    shc["state_key"] = shc["state_name"].map(slugify)
    shc["district_key"] = shc["district_name"].map(slugify)

    old_p = pd.read_csv(OLD_PROD, usecols=["State_Name", "District_Name"]).drop_duplicates()
    old_p["state_key"] = old_p["State_Name"].map(slugify)
    old_p["district_key"] = old_p["District_Name"].map(slugify)

    new_p = pd.read_csv(NEW_PROD, usecols=["State", "District"]).drop_duplicates()
    new_p["state_key"] = new_p["State"].map(slugify)
    new_p["district_key"] = new_p["District"].map(slugify)

    irr = pd.read_parquet(IRR_SRC, columns=["state_key", "district_key", "state", "district"]).drop_duplicates()
    gw = pd.read_parquet(GW_DIST, columns=["state_key", "district_key", "state", "district"]).drop_duplicates()

    # Build canonical dim_geography from IMD Climate (733 districts) + SHC + New DES Prod + GW
    clim_keys = set(zip(clim["state_key"], clim["district_key"]))
    shc_keys = set(zip(shc["state_key"], shc["district_key"]))
    old_keys = set(zip(old_p["state_key"], old_p["district_key"]))
    new_keys = set(zip(new_p["state_key"], new_p["district_key"]))
    irr_keys = set(zip(irr["state_key"], irr["district_key"]))
    gw_keys = set(zip(gw["state_key"], gw["district_key"]))

    all_keys = sorted(clim_keys | shc_keys | new_keys | old_keys | irr_keys | gw_keys)
    state_codes = {slugify(r.state_name): int(r.state_code) for r in shc.itertuples() if pd.notna(r.state_code)}
    dist_codes = {(slugify(r.state_name), slugify(r.district_name)): int(r.district_code) for r in shc.itertuples() if pd.notna(r.district_code)}
    shc_names = {(slugify(r.state_name), slugify(r.district_name)): (r.state_name, r.district_name) for r in shc.itertuples()}
    new_names = {(slugify(r.State), slugify(r.District)): (r.State, r.District) for r in new_p.itertuples()}

    geo_rows = []
    audit_rows = []
    for sk, dk in all_keys:
        sname, dname = shc_names.get((sk, dk)) or new_names.get((sk, dk)) or (sk.replace("_", " ").title(), dk.replace("_", " ").title())
        in_clim = (sk, dk) in clim_keys
        in_shc = (sk, dk) in shc_keys
        in_old = (sk, dk) in old_keys
        in_new = (sk, dk) in new_keys
        in_irr = (sk, dk) in irr_keys
        in_gw = (sk, dk) in gw_keys

        if in_clim and in_new:
            chg = "Stable_Verified"
        elif in_new and not in_old:
            chg = "New_Or_Renamed_Post_2015"
        elif in_old and not in_new:
            chg = "Historical_Or_Renamed_Pre_2016"
        else:
            chg = "Partial_Source_Coverage"

        geo_rows.append({
            "state_id": state_codes.get(sk),
            "state_key": sk,
            "state_name": sname,
            "district_id": dist_codes.get((sk, dk)),
            "district_key": dk,
            "district_name": dname,
            "boundary_version": "v2.0.0_multi_source",
            "effective_from": "1997-01-01" if in_old else "2016-01-01",
            "effective_to": None if (in_new or in_clim or in_gw) else "2015-12-31",
            "historical_aliases": None,
            "administrative_change_status": chg,
        })
        audit_rows.append({
            "state_key": sk,
            "district_key": dk,
            "district_name": dname,
            "in_imd_climate": in_clim,
            "in_shc": in_shc,
            "in_old_prod_1997_2015": in_old,
            "in_new_prod_2016_2022": in_new,
            "in_des_irrigation": in_irr,
            "in_cgwb_2025": in_gw,
            "administrative_change_status": chg,
        })

    gdf = pd.DataFrame(geo_rows)
    gdf.to_parquet(DIM_DIR / "dim_geography.parquet", index=False)
    adf = pd.DataFrame(audit_rows)
    adf.to_csv(ROOT / "CANONICAL_GEOGRAPHY_MAPPING_AUDIT.csv", index=False)
    print(f"dim_geography: {len(gdf)} total (state_key, district_key) entries")
    print(adf["administrative_change_status"].value_counts())


if __name__ == "__main__":
    build_crops()
    build_geography()
