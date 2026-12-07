# Dataset registry

Sizes describe the local files at audit time. The workbook and two runtime Parquets retain their local paths. Their redistribution rights remain unverified, so they are excluded from GitHub and external mirrors.

| Dataset | Local path and format | Size | Current use and Git decision |
| --- | --- | ---: | --- |
| 79-row crop workbook | `data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx` | 16,124 bytes | Local runtime input. Catalog crop-specific ranges and archived NPK reference values. Project-curated EcoCrop-related workbook. The exact extract, NPK sources and redistribution rights remain unverified. Preserve the original workbook and its metadata locally. |
| Admin crosswalk | `backend/crop_recommendation/data/district_crosswalk.json` | Under 5 KiB | Tracked reference. District aliases and boundary dates include government links. |
| SHC district master | `backend/crop_recommendation/data/agronexus_district_soil_master_v3.csv` | 32,251 bytes | Tracked reference from project Soil Health Card aggregation. District context in `local_evidence.py` and `evidence_providers.py`. |
| SHC village master | `backend/crop_recommendation/data/agronexus_village_soil_master_v4.csv` | 8.89 MiB | Tracked reference from project Soil Health Card aggregation. Village lookup and block hierarchy. |
| Compact district crop history | `data/processed/crop_climate_integrated_2000_2015.parquet` | 4.28 MiB | Local runtime history fallback and offline evaluation input. Project join of crop history and climate. The exact source versions, units and redistribution rights remain unverified. |
| Weighted district climate | `data/processed/district_climate_features_weighted_2000_2024.parquet` | 2.82 MiB | Local runtime input for district weather history and coverage. Based on local IMD-format gridded inputs and project grid-to-district weighting. Acquisition terms, boundary vintage and redistribution rights remain unverified. |
| Raw crop production history | `data/crop_production_history.csv` | 12.38 MiB | Local preferred history input. Can replace the integrated history Parquet at runtime. Also used by `scripts/clean_crop_production.py`. The exact source and production units remain unverified. |
| Raw Soil Health Card observations | `data/soil-nutrient-analysis.csv` | 1,046 MiB | Local. Needed for the legacy soil location index and soil audit/processing scripts. Restore from the owner’s copy. Exact upstream export and redistribution terms need verification. |
| District geometry | `data/boundaries/district_nwic.GeoJSON` | 160.56 MiB | Local. Spatial matching input for `scripts/process.py`. Filename indicates NWIC. Verify the release, license and boundary vintage. |
| IMD-format temperatures and rainfall | `data/max_temp/*.GRD`, `data/min_temp/*.GRD`, `data/rainfall/*.nc` | About 675 MiB with the rainfall companion Parquet | Local archives for the 2000–2024 climate workflow. Verify product versions and redistribution terms before sharing. |
| Mandi market exports | `data/raw/mandi_history_50/`, associated raw and processed CSV/JSON files | 152.81 MiB for the raw group | Local market experiments, separate from serving. Provider access and commodity units need verification. |
| Large soil and climate exports | `data/processed/`, CSV | About 1.18 GiB across the whole processed directory | Local generated audits and intermediates. The two runtime Parquets in the same directory also stay local. |
| Older crop reference table | `backend/crop_recommendation/data/Crop recommendation dataset.csv` | 6.91 MiB in Git | Legacy reference already published. Preserved as-is. Original source and redistribution clearance remain unverified. |
| Model checkpoints | `models/*.pt` | 42.27 MiB combined | Local experimental artifacts. Runtime adapters do not load them. Verify source, class mappings, and compatibility before selecting an external distribution method. |

## Local setup and schemas

Copy authorized files to the exact relative paths above, then run `python -m backend.crop_recommendation.dataset_setup` from the repository root and restart the backend. The command validates file availability. The existing loaders validate the data they consume. The runtime expects the workbook, the weighted climate snapshot, and either the history Parquet or the raw history CSV.

- Workbook columns: `target_crop`, `temperature_min`, `temperature_max`, `rainfall_min`, `rainfall_max`, `soil_ph_min`, `soil_ph_max`, `growth_cycle_min`, `growth_cycle_max`, `N_mean`, `P_mean`, `K_mean`. The loader expects the canonical 79-entry catalog.
- Either history input uses `State_Name`, `District_Name`, `Crop_Year`, `Season`, `Crop`, `Area`, `Production`. The runtime uses positive-area records as occurrence evidence. Verified physical yield units are still required before treating production ratios as yield.
- Climate requires `state_key`, `district_key`, `year`, `valid_day_fraction`, `annual_tmean_est_c`, `annual_tmin_mean_c`, `annual_tmax_mean_c`, `hot_days_tmax_ge_35c`, `cold_nights_tmin_lt_10c`, `dry_days_spatial_mean`, `heavy_rainfall_days_spatial_mean`, `annual_rainfall_mm_spatial_mean` and `monsoon_rainfall_mm_spatial_mean`. The periods `monsoon`, `winter`, `pre_monsoon` and `post_monsoon` each require fields with the suffixes `_coverage`, `_tmin_mean_c` and `_tmax_mean_c`.

For permitted local restoration, use the project owner’s original copies. FAO EcoCrop is a reference for the crop workbook, India’s DES district-season series is a candidate origin for the crop records, and the IMD product pages describe the gridded climate inputs. These references do not establish a license or supply an exact replacement for the project-derived files. Confirm version, acquisition terms and attribution before redistribution. [FAO EcoCrop](https://www.fao.org/geospatial/data-and-tools/data-portals/ecocrop/en) · [DES crop production data](https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0) · [IMD gridded rainfall](https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) · [IMD data supply undertaking](https://dsp.imdpune.gov.in/documents/COU-2.pdf#page=1)

## Review of previously published references

- The legacy crop table contains crop attributes and growing-condition fields. The original publisher, transformation history and redistribution terms remain unverified.
- The district and village soil masters contain geographic codes and aggregated soil category statistics. Direct farmer identifiers and email patterns were absent in the inspected CSVs. Small-count group inference was not assessed. The exact source export and permission to redistribute the aggregates remain unverified. The portal terms do not establish rights for these project derivatives. [Soil Health Card portal terms](https://support.soilhealth.dac.gov.in/privacy-policy/)
- The crosswalk contains six administrative entries with government citations and no personal fields. The project’s crosswalk and its citations remain in Git. A separate redistribution notice for the crosswalk was not located. [Kakinada district history](https://kakinada.ap.gov.in/about-district/history/) · [Alluri Sitharamaraju district history](https://allurisitharamaraju.ap.gov.in/history/)

All four previously tracked references retain the exact published Git content and paths. This review leaves the outstanding provenance, privacy and rights questions documented.

## Regeneration and verification

The checked-in scripts cover parts of the raw-to-snapshot workflow. Complete, version-matched regeneration of the workbook and both Parquets is not documented. Preserve the original data and outputs locally.

- Use `scripts/clean_crop_production.py` for the raw history audit, then `scripts/process.py` for district matching against the local boundaries. The spatial script also requires GeoPandas in the offline environment.
- Use `scripts/build_district_soil_features.py` and `scripts/build_soil_feature_audit.py` with the original soil export. The legacy location index can also be derived from that export.
- Use `scripts/evaluate_crop_history.py` for the publication-sized occurrence benchmark summary. Use `scripts/prepare_crop_yield.py` for offline data preparation, with the documented unit limits.
- Keep raw data and generated exports available in backup or local data storage. For redistribution, first verify dataset-specific terms, source, version and checksum.
