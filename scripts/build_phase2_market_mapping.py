"""
Phase 2C: Build Verified Crop-to-AGMARKNET Commodity Mapping
Outputs:
  - MARKET_COMMODITY_MAPPING.csv
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"
AG_JSON = Path(r"C:\Users\srikar\.gemini\antigravity\brain\c85c161e-ebb8-41db-8f5f-20d063896789\scratch\agmarknet_commodities_2016_2026.json")
OUT_CSV = ROOT / "MARKET_COMMODITY_MAPPING.csv"

# Verified canonical mappings (only raw/primary harvest forms compatible with physical production)
# Format: crop_id -> list of (Commodity, Commodity_Code, product_form, price_unit, prod_compat, status, limitations)
CANONICAL_MAPPINGS: dict[str, list[tuple[str, int, str, str, str, str, str]]] = {
    "apple": [("Apple", 17, "Fresh fruit", "INR/Quintal", "Compatible (Tonnes -> Quintal = 10x)", "Verified direct mapping", "Variety/grade heterogeneity across Himachal/J&K/other states")],
    "arhartur": [("Arhar (Tur/Red Gram)(Whole)", 49, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Arhar Dal (Tur Dal) to avoid processed mismatch"),
                 ("Red Gram", 7, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Legacy/alternate AGMARKNET name for whole Tur")],
    "bajra": [("Bajra (Pearl Millet/Cumbu)", 28, "Whole grain", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "banana": [("Banana", 19, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "Some markets report per dozen/bunch; inspect extreme low/high outliers"),
               ("Banana - Green", 90, "Unripe culinary banana", "INR/Quintal", "Compatible", "Verified direct mapping", "Culinary plantain/green banana form")],
    "barley": [("Barley (Jau)", 29, "Whole grain", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "bhindi": [("Bhindi (Ladies Finger)", 85, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", ""),
               ("Ladies Finger", 155, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "Alternate AGMARKNET label")],
    "blackgram": [("Black Gram (Urd Beans)(Whole)", 8, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Black Gram Dal (Urd Dal)")],
    "blackpepper": [("Black pepper", 38, "Dried whole spice", "INR/Quintal", "Compatible", "Verified direct mapping", ""),
                    ("Pepper ungarbled", 110, "Dried whole spice (ungarbled)", "INR/Quintal", "Compatible", "Verified direct mapping", "Regional Kerala/Karnataka grade"),
                    ("Pepper garbled", 109, "Dried whole spice (garbled)", "INR/Quintal", "Compatible", "Verified direct mapping", "Regional Kerala/Karnataka grade")],
    "brinjal": [("Brinjal", 35, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "cabbage": [("Cabbage", 154, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "cardamom": [("Cardamoms", 40, "Dried spice capsules", "INR/Quintal", "Compatible", "Verified direct mapping", ""),
                 ("Cardamom", 40, "Dried spice capsules", "INR/Quintal", "Compatible", "Verified direct mapping", "Variant spelling")],
    "carrot": [("Carrot", 153, "Fresh root vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "cashewnut": [("Cashewnuts", 36, "Raw nuts / mixed varieties", "INR/Quintal", "Compatible with caution", "Ambiguous mapping", "Mixes raw cashew nuts and processed kernels in some markets; exclude Cashew Kernnel (238)")],
    "castorseed": [("Castor Seed", 123, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "cauliflower": [("Cauliflower", 34, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "coconut": [("Coconut", 138, "Whole nut", "Mixed (INR/Quintal & INR/1000 Nuts)", "Requires unit harmonization", "Ambiguous mapping", "DES production is in Nuts; AGMARKNET mixes INR/Quintal (Kerala/TN) and INR/1000 Nuts (Karnataka/Odisha); exclude Copra")],
    "coffee": [("Coffee", 45, "Coffee beans/berries", "INR/Quintal", "Compatible with caution", "Ambiguous mapping", "Sparse mandi coverage (10k rows); auction prices dominate")],
    "colocosia": [("Colacasia", 318, "Fresh tuber", "INR/Quintal", "Compatible", "Verified direct mapping", "AGMARKNET spelling 'Colacasia'")],
    "coriander": [("Corriander seed", 108, "Dried spice seed", "INR/Quintal", "Compatible", "Verified direct mapping", "DES Coriander is dry seed; do not use Coriander (Leaves) (43)")],
    "cottonlint": [("Cotton", 15, "Raw seed cotton (Kapas)", "INR/Quintal", "Requires ginning conversion (kapas->lint) & 170 kg/bale", "Verified mapping requiring unit conversion", "DES production is in Bales (170 kg lint); AGMARKNET Cotton is unginned Kapas per Quintal (~33-35% lint recovery)")],
    "cowpealobia": [("Cowpea (Lobia/Karamani)", 92, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Cowpea (Veg) (89) when mapping dry pulse")],
    "drumstick": [("Drumstick", 168, "Fresh pods", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "drychillies": [("Dry Chillies", 132, "Dried whole chilli", "INR/Quintal", "Compatible", "Verified direct mapping", "Do not merge with Green Chilli (87)")],
    "garlic": [("Garlic", 25, "Dried bulbs", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "ginger": [("Ginger (Green)", 103, "Fresh green ginger", "INR/Quintal", "Ambiguous (fresh vs dry weight)", "Ambiguous mapping", "DES reports Ginger; AGMARKNET splits Ginger (Green) vs Ginger (Dry) (~5:1 moisture ratio)")],
    "gram": [("Bengal Gram (Gram)(Whole)", 6, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Bengal Gram Dal (Chana Dal) (263)")],
    "grapes": [("Grapes", 22, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Dry Grapes (278)")],
    "groundnut": [("Groundnut", 10, "Pods / unshelled", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Groundnut (Split) (314)"),
                  ("Groundnut pods (raw)", 312, "Raw pods", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "guarseed": [("Guar", 75, "Dry seed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "horsegram": [("Kulthi (Horse Gram)", 114, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "jackfruit": [("Jack Fruit", 182, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "jowar": [("Jowar (Sorghum)", 5, "Whole grain", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "jute": [("Jute", 16, "Raw jute fibre", "INR/Quintal", "Requires 180 kg/bale conversion", "Verified mapping requiring unit conversion", "DES production is in Bales (180 kg); AGMARKNET price is INR/Quintal")],
    "lemon": [("Lemon", 310, "Fresh citrus", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "lentil": [("Lentil (Masur)(Whole)", 63, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Masur Dal (259)")],
    "linseed": [("Linseed", 67, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "litchi": [("Litchi", 351, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "maize": [("Maize", 4, "Dry grain", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Sweet Corn (fresh)")],
    "mango": [("Mango", 20, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude dried mango (423) and mango powder (422)")],
    "moonggreengram": [("Green Gram (Moong)(Whole)", 9, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Green Gram Dal (Moong Dal) (265)")],
    "onion": [("Onion", 23, "Fresh/cured bulbs", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "orange": [("Orange", 18, "Fresh citrus", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "papaya": [("Papaya", 72, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "peach": [("Peach", 331, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "peasbeanspulses": [("Peas (Dry)", 347, "Whole dry pulse", "INR/Quintal", "Compatible", "Verified direct mapping", "Dry pulse form; distinct from Peas Wet (174)")],
    "peasvegetable": [("Peas Wet", 174, "Fresh green peas", "INR/Quintal", "Compatible", "Verified direct mapping", ""),
                      ("Green Peas", 50, "Fresh green peas", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "pineapple": [("Pineapple", 21, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "plums": [("Plum", 329, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "pomegranet": [("Pomegranate", 190, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "potato": [("Potato", 24, "Fresh tubers", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "pumpkin": [("Pumpkin", 84, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "ragi": [("Ragi (Finger Millet)", 30, "Whole grain", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "rapeseedmustard": [("Mustard", 12, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Mustard Oil")],
    "redish": [("Raddish", 161, "Fresh root vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "AGMARKNET spelling 'Raddish'")],
    "ribedguard": [("Ridgeguard (Tori)", 160, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "rice": [("Paddy (Dhan)(Common)", 2, "Unhusked paddy grain", "INR/Quintal", "Requires paddy-to-rice (~0.67) or direct paddy comparison", "Verified mapping requiring unit conversion", "DES Rice production is milled rice equivalent (~67% of paddy); do not confuse with milled Rice (3)"),
             ("Paddy (Common)", 2, "Unhusked paddy grain", "INR/Quintal", "Requires paddy-to-rice (~0.67) or direct paddy comparison", "Verified mapping requiring unit conversion", "Alternate AGMARKNET label for code 2"),
             ("Paddy (Dhan)(Basmati)", 414, "Unhusked basmati paddy", "INR/Quintal", "Requires paddy-to-rice (~0.67)", "Verified mapping requiring unit conversion", "Basmati paddy"),
             ("Paddy (Basmati)", 414, "Unhusked basmati paddy", "INR/Quintal", "Requires paddy-to-rice (~0.67)", "Verified mapping requiring unit conversion", "Alternate Basmati label")],
    "rubber": [("Rubber", 111, "Natural rubber sheet (RSS-4)", "INR/Quintal", "Compatible", "Verified direct mapping", "Kerala-concentrated mandi coverage")],
    "safflower": [("Safflower", 59, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "sannhamp": [("Sunhemp", 139, "Fibre", "INR/Quintal", "Compatible", "Verified direct mapping", "Very sparse mandi volume (376 rows)")],
    "sapota": [("Chikoos (Sapota)", 71, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "sesamum": [("Sesamum (Sesame,Gingelly,Til)", 11, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "snakguard": [("Snakeguard", 156, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "soyabean": [("Soyabean", 13, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "sugarcane": [("Sugarcane", 150, "Raw cane", "INR/Quintal", "Compatible", "Verified direct mapping", "Very sparse (1,099 rows); mill-gate FRP/SAP dominates over APMC mandis; exclude Sugar (48)")],
    "sunflower": [("Sunflower", 14, "Oilseed", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "tapioca": [("Tapioca", 100, "Fresh tuber", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "tea": [("Tea", 44, "Processed tea leaf/dust", "INR/Quintal", "Processed form", "Ambiguous mapping", "Very sparse (978 rows); tea auctions dominate")],
    "tobacco": [("Tobacco", 141, "Cured leaf", "INR/Quintal", "Compatible", "Verified direct mapping", "Sparse mandi volume (8,121 rows)")],
    "tomato": [("Tomato", 78, "Fresh vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "turmeric": [("Turmeric", 39, "Dried cured rhizome", "INR/Quintal", "Ambiguous (dry vs raw)", "Ambiguous mapping", "AGMARKNET has Turmeric (cured/dry) and Turmeric (raw) (309)")],
    "turnip": [("Turnip", 341, "Fresh root vegetable", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "watermelon": [("Water Melon", 73, "Fresh fruit", "INR/Quintal", "Compatible", "Verified direct mapping", "")],
    "wheat": [("Wheat", 1, "Whole grain", "INR/Quintal", "Compatible", "Verified direct mapping", "Exclude Wheat Atta (287)")],
    "yam": [("Yam", 244, "Fresh tuber", "INR/Quintal", "Compatible", "Verified direct mapping", ""),
            ("Elephant Yam (Suran)", 296, "Fresh tuber", "INR/Quintal", "Compatible", "Verified direct mapping", "Suran/Amorphophallus yam")],
}

# Explicit processed / mismatched commodities documented as exclusions
EXCLUDED_PROCESSED = [
    ("rice", "Rice", 3, "Milled rice (processed)", "INR/Quintal", "Incompatible with raw Paddy without milling factor", "Processed product mismatch", "Milled rice; do not merge with Paddy (Dhan)"),
    ("sugarcane", "Sugar", 48, "Refined sugar (processed)", "INR/Quintal", "Incompatible with raw Sugarcane", "Processed product mismatch", "Processed sugar; ~10% cane recovery"),
    ("coconut", "Copra", 129, "Dried coconut kernel", "INR/Quintal", "Incompatible with whole Coconut (Nuts)", "Processed product mismatch", "Dried copra; do not multiply by nut production"),
    ("moonggreengram", "Green Gram Dal (Moong Dal)", 265, "Split/milled dal", "INR/Quintal", "Incompatible with whole grain", "Processed product mismatch", "Processed dal"),
    ("arhartur", "Arhar Dal (Tur Dal)", 260, "Split/milled dal", "INR/Quintal", "Incompatible with whole grain", "Processed product mismatch", "Processed dal"),
    ("blackgram", "Black Gram Dal (Urd Dal)", 264, "Split/milled dal", "INR/Quintal", "Incompatible with whole grain", "Processed product mismatch", "Processed dal"),
    ("gram", "Bengal Gram Dal (Chana Dal)", 263, "Split/milled dal", "INR/Quintal", "Incompatible with whole grain", "Processed product mismatch", "Processed dal"),
    ("lentil", "Masur Dal", 259, "Split/milled dal", "INR/Quintal", "Incompatible with whole grain", "Processed product mismatch", "Processed dal"),
    ("groundnut", "Groundnut (Split)", 314, "Shelled/split kernel", "INR/Quintal", "Incompatible with unshelled pods", "Processed product mismatch", "Shelled/split kernels (~70% shelling ratio)"),
    ("drychillies", "Green Chilli", 87, "Fresh green chilli", "INR/Quintal", "Incompatible with Dry Chillies", "Processed product mismatch", "Fresh green chilli vs dried red chilli"),
    ("ginger", "Ginger (Dry)", 27, "Dried ginger", "INR/Quintal", "Incompatible with fresh green ginger", "Processed product mismatch", "Dried form (~20% of green ginger weight)"),
    ("coriander", "Coriander (Leaves)", 43, "Fresh herb leaves", "INR/Quintal", "Incompatible with dry Coriander seed", "Processed product mismatch", "Fresh leaves vs dry spice seed"),
    ("cottonlint", "Cotton Seed", 99, "Oilseed by-product", "INR/Quintal", "Incompatible with Cotton lint", "Processed product mismatch", "By-product seed, not lint or kapas"),
    ("wheat", "Wheat Atta", 287, "Milled flour", "INR/Quintal", "Incompatible with whole wheat grain", "Processed product mismatch", "Processed flour"),
]


def main() -> None:
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")
    ag = pd.DataFrame(json.loads(AG_JSON.read_text(encoding="utf-8")))
    ag_lookup = {(r["Commodity"], int(r["Commodity_Code"])): r for _, r in ag.iterrows()}

    rows = []
    mapped_crops = 0
    for _, cr in ms.iterrows():
        cid = cr["crop_id"]
        cname = cr["crop_name"]
        entries = CANONICAL_MAPPINGS.get(cid, [])
        if not entries:
            rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Original Commodity": "",
                "Commodity Code": "",
                "Variety": "",
                "Product Form": "",
                "Price Unit": "",
                "Production Unit Compatibility": "N/A",
                "Mapping Status": "Unsupported",
                "Verification Source": "AGMARKNET 2016-2026 Commodity Inventory",
                "Limitations": "No matching commodity in AGMARKNET 2016-2026",
            })
            continue
        mapped_crops += 1
        for comm, code, pform, punit, compat, status, lim in entries:
            meta = ag_lookup.get((comm, code))
            varieties = meta["sample_varieties"] if meta is not None else ""
            rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Original Commodity": comm,
                "Commodity Code": code,
                "Variety": varieties,
                "Product Form": pform,
                "Price Unit": punit,
                "Production Unit Compatibility": compat,
                "Mapping Status": status,
                "Verification Source": "AGMARKNET 2016-2026 Commodity Inventory & data.gov.in",
                "Limitations": lim,
            })

    cname_map = dict(zip(ms["crop_id"], ms["crop_name"]))
    for cid, comm, code, pform, punit, compat, status, lim in EXCLUDED_PROCESSED:
        meta = ag_lookup.get((comm, code))
        varieties = meta["sample_varieties"] if meta is not None else ""
        rows.append({
            "Crop ID": cid,
            "Crop Name": cname_map.get(cid, cid),
            "Original Commodity": comm,
            "Commodity Code": code,
            "Variety": varieties,
            "Product Form": pform,
            "Price Unit": punit,
            "Production Unit Compatibility": compat,
            "Mapping Status": status,
            "Verification Source": "AGMARKNET 2016-2026 Commodity Inventory",
            "Limitations": lim,
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}: {len(out)} mapping rows covering {mapped_crops}/74 canonical crops")
    print(out["Mapping Status"].value_counts())


if __name__ == "__main__":
    main()
