# Dataset Quality & Provenance Audit

## A. Crop Catalog (`data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx`)
- **Rows / columns**: 79 rows × 12 columns; 0 missing values; 74 unique canonical rankable crops after collapsing duplicate aliases (`Paddy`→`Rice`, `Urad`→`Blackgram`, `Masoor`→`Lentil`, `Kapas`→`Cotton`, excluding aggregate `Jute & mesta`).
- **Validated ranges**: Temperature (`°C`), Rainfall (`mm`), Soil pH (`0–14`), and Growth Cycle (`days`) are complete and non-inverted across all 79 rows.
- **Critical limitation**: `N_mean`, `P_mean`, `K_mean` lack verified units, extraction method, and analytical basis (`kg/ha` vs `mg/kg` vs index), so workbook NPK means are **not** used as exact nutrient cutoffs. Crop-specific water need reference with FAO source citation is documented for `Tomato` (400–800 mm); seasonal rainfall bounds serve as moisture envelope guides elsewhere.

## B. Historical Crop Production (`data/crop_production_history.csv`)
- **Raw rows**: 246,091 rows (`1997–2015`, 33 states, 646 raw districts, 124 crops).
- **Cleaned usable cultivation rows (`Area > 0`)**: 246,091 rows; positive production rows: 238,838; unmapped historical crop labels excluded from catalog matching: 46 coarse/other labels (e.g. `Total foodgrain`, `Other Kharif pulses`, minor local fruits).
- **Unit & reporting findings**: Production ratios (`Production / Area`) vary across disparate crop types (`Coconut` median ratio ~43 vs `Sugarcane` ~53 vs cereals `~1.0–2.0`) and minor vegetable entries often record `Production = 0`. Therefore:
  1. Cross-crop raw ratios are **never** compared directly on a common tonne/ha scale.
  2. Productivity comparisons and ML productivity targets use **within-crop standardized log-yield anomalies** computed against pre-test crop statistics.

## C. District & Gridded Climate Datasets (`2000–2024`)
- **`district_climate_features_weighted_2000_2024.parquet`**: 18,250 district-year rows across 36 normalized states/UTs and 733 districts (`2000–2024`).
- **Seasonal resolution**: Dedicated seasonal min/max temperatures (`monsoon` for Kharif, `winter` for Rabi, `pre_monsoon` for Zaid, `post_monsoon` for Autumn) + monsoon and annual spatial mean rainfall + stress days (`hot_days >= 35°C`, `cold_nights < 10°C`, `dry_days`, `heavy_rainfall_days`).
- **`climate_features_1deg_2000_2024.parquet`**: 8,763 grid-year rows (1° resolution) — retained as reference; weighted district Parquet is preferred for district resolution.
- **`crop_climate_integrated_2000_2015.parquet`**: Pre-joined 213,144-row table (`climate_match = 96.15%`). Warning: stores contemporaneous realized annual weather alongside production; our ML feature pipeline strictly enforces `climate_year < target_year` to prevent future weather leakage.

## D. Soil Health Card Dataset (`data/soil-nutrient-analysis.csv` & `data/processed/soil_category_summary.csv`)
- **Raw archive**: 10,853,209 rows across 2023–24 and 2024–25 (~1 GB). Handled strictly via chunked pre-aggregation — never loaded raw into RAM.
- **Official meaning of `value`**: Verified via `soil_total_consistency_audit.csv` and `district_soil_feature_validation_summary.json` to represent **reported sample category counts** (`Low`/`Medium`/`High`, `Acidic`/`Neutral`/`Alkaline`, `Deficient`/`Sufficient`, `Non-Saline`/`Saline`), **NOT measured mg/kg or kg/ha nutrient concentrations**.
- **Full India-wide summary (`soil_category_summary.csv`)**: 32 normalized states/UTs, 738 districts, years `2023-24` & `2024-25`, all **12 nutrients**: Boron, Copper, Electrical Conductivity, Iron, Manganese, Nitrogen, Organic Carbon, Phosphorus, Potassium, Soil Ph, Sulphur, Zinc.
- **Critical temporal rule**: Because SHC covers 2023–25 while production history ends in 2015, SHC data is strictly excluded from historical 2000–2015 ML training/evaluation to eliminate temporal leakage, and is used only as contextual district evidence during live inference.

## E. Excluded Dataset — `backend/crop_recommendation/data/Crop recommendation dataset.csv`
- **Rows / classes**: 57,000 rows across 57 crops — exact `1,000` rows per crop sampled uniformly across static intervals.
- **Decision**: **Excluded from ML training & validation** because synthetic uniform data yields artificially inflated accuracy unrelated to real Indian district conditions.
