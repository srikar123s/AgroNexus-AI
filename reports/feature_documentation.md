# Feature Engineering & Data Dictionary

## Strict Anti-Leakage Architecture
1. Every historical cultivation, yield, and climate feature for target year `t` uses **only observations strictly `< t`**.
2. Crop-level within-crop yield normalization constants (`crop_mean_log`, `crop_std_log`) are estimated **solely on training years `<= 2011`**.
3. `2023–25` Soil Health Card category summaries (`soil_category_summary.csv`) are **strictly excluded** from `2007–2015` historical ML training/backtesting and are surfaced solely as contextual 2023–25 regional evidence at serving time.
4. Synthetic legacy table `Crop recommendation dataset.csv` is excluded.

## Generated Modeling Datasets
- **Suitability / Cultivation Ranking Dataset** (`ml_suitability_dataset.parquet`): **731,194** rows across 9,881 `(district, season, year)` queries (`2007–2015`) × 74 canonical crops.
- **Within-Crop Productivity Regression Dataset** (`ml_productivity_dataset.parquet`): **96,119** positive-production observations (`2007–2015`).

## Feature Audit Summary
| Feature | Source | Unit | Missing % | Usage | Validation |
| --- | --- | --- | ---: | --- | --- |
| `hist_years_count` | Historical Crop Production (pre-target) | years | 0.00% | Suitability ML + History | Validated - Zero leakage |
| `hist_years_since_last` | Historical Crop Production (pre-target) | years | 0.00% | Suitability ML | Validated - Zero leakage |
| `hist_recency_sum` | Historical Crop Production (pre-target) | score | 0.00% | Suitability ML + Hybrid | Validated - Zero leakage |
| `hist_freq_ratio` | Historical Crop Production (pre-target) | proportion [0,1] | 0.00% | Suitability ML + History | Validated - Zero leakage |
| `hist_med_rel_yield` | Historical Crop Production (pre-target) | z-score | 87.14% | Suitability ML + Hybrid | Validated - Crop normalized |
| `hist_mean_area_log` | Historical Crop Production (pre-target) | log(ha+1) | 86.94% | Suitability ML + Productivity ML | Validated |
| `state_season_prevalence` | Historical Crop Production (pre-target) | proportion [0,1] | 0.00% | Suitability ML (grouped generalization) | Validated |
| `national_season_prevalence` | Historical Crop Production (pre-target) | proportion [0,1] | 0.00% | Suitability ML (cold-start baseline) | Validated |
| `seas_tmean_prior` | Weighted District Climate (2000-2024) | °C | 1.06% | Suitability ML + Agronomic Rule | Validated - No future weather |
| `seas_rain_prior` | Weighted District Climate (2000-2024) | mm | 1.09% | Suitability ML + Agronomic Rule | Validated - Proxy noted for Rabi/Zaid |
| `rain_cv_10yr` | Weighted District Climate (2000-2024) | ratio | 1.11% | Suitability ML + Risk Layer | Validated |
| `hot_days_10yr` | Weighted District Climate (2000-2024) | days/yr | 1.06% | Suitability ML + Risk Layer | Validated |
| `cold_nights_10yr` | Weighted District Climate (2000-2024) | days/yr | 1.06% | Suitability ML + Risk Layer | Validated |
| `dry_days_10yr` | Weighted District Climate (2000-2024) | days/yr | 1.09% | Suitability ML + Risk Layer | Validated |
| `heavy_rain_days_10yr` | Weighted District Climate (2000-2024) | days/yr | 1.09% | Suitability ML + Risk Layer | Validated |
| `temp_suitability_fit` | Engineered (Catalog x Climate) | score [0,100] | 1.06% | Suitability ML + Hybrid | Validated |
| `rain_suitability_fit` | Engineered (Catalog x Climate) | score [0,100] | 1.09% | Suitability ML + Hybrid | Validated |
| `duration_suitability_fit` | Engineered (Catalog x Season) | score [0,100] | 0.00% | Suitability ML + Hybrid | Validated |
| `lag1_rel_yield_z` | Historical Crop Production (t-1) | z-score | 19.83% | Productivity ML | Validated |
| `prior_mean_rel_yield_z` | Historical Crop Production (< t) | z-score | 19.83% | Productivity ML | Validated |
| `prev_yr_tmean_c` | Weighted District Climate (t-1) | °C | 1.11% | Productivity ML | Validated - Lagged 1 yr |
| `prev_yr_rain_mm` | Weighted District Climate (t-1) | mm | 1.11% | Productivity ML | Validated - Lagged 1 yr |
| `farmer_soil_ph` | Farmer Plot Soil Input (Runtime) | pH [0,14] | Runtime only | Agronomic Rule + Runtime Soil Layer | Verified when provided |
| `district_shc_12_nutrients` | SHC Category Summary (2023-25) | % sample shares | Runtime only | Runtime Contextual Soil + Risk Layer | Excluded from <=2015 ML training |