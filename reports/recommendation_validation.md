# Multi-State Recommendation Validation Report

Tested across 8 representative Indian agricultural states & districts spanning Kharif, Rabi, and Zaid seasons plus stress/missing-data boundary cases.

## 1. District × Season Scenarios
| State | District | Season | Status | Top 3 Recommended Crops | Confidence |
| --- | --- | --- | --- | --- | --- |
| Andhra Pradesh | East Godavari | Kharif | screened | Rice (96.9), Maize (96.8), Dry chillies (95.5) | High |
| Andhra Pradesh | East Godavari | Rabi | screened | Dry chillies (99.9), Maize (99.9), Rice (99.9) | High |
| Andhra Pradesh | East Godavari | Zaid | screened | Cowpea(Lobia) (51.8), Groundnut (51.3), Maize (49.8) | Moderate |
| Andhra Pradesh | Krishna | Kharif | screened | Maize (99.9), Cotton (99.9), Groundnut (98.5) | High |
| Andhra Pradesh | Krishna | Rabi | screened | Blackgram (99.9), Dry chillies (99.9), Maize (99.9) | High |
| Andhra Pradesh | Krishna | Zaid | screened | Groundnut (54.6), Cowpea(Lobia) (51.4), Maize (50.7) | Moderate |
| Telangana | Karimnagar | Kharif | screened | Maize (98.0), Cotton (97.2), Rice (97.1) | High |
| Telangana | Karimnagar | Rabi | screened | Gram (99.9), Maize (99.9), Rice (99.9) | High |
| Telangana | Karimnagar | Zaid | screened | Groundnut (55.9), Cowpea(Lobia) (52.3), Maize (51.7) | Moderate |
| Tamil Nadu | Thanjavur | Kharif | screened | Rice (85.0), Blackgram (71.8), Groundnut (71.0) | High |
| Tamil Nadu | Thanjavur | Rabi | screened | Groundnut (76.9), Maize (74.3), Cotton (73.3) | High |
| Tamil Nadu | Thanjavur | Zaid | screened | Moong(Green Gram) (69.8), Groundnut (69.7), Maize (62.8) | Moderate |
| Karnataka | Belagavi | Kharif | screened | Maize (96.5), Rice (96.1), Jowar (93.8) | High |
| Karnataka | Belagavi | Rabi | screened | Maize (99.4), Jowar (95.3), Sunflower (93.6) | High |
| Karnataka | Belagavi | Zaid | screened | Maize (96.0), Dry chillies (89.5), Jowar (89.2) | High |
| Maharashtra | Pune | Kharif | screened | Soybean (94.2), Moong(Green Gram) (92.5), Rice (92.4) | High |
| Maharashtra | Pune | Rabi | screened | Gram (95.3), Wheat (93.6), Maize (87.8) | High |
| Maharashtra | Pune | Zaid | screened | Groundnut (92.3), Maize (83.7), Sunflower (73.9) | High |
| Punjab | Ludhiana | Kharif | screened | Rice (99.5), Maize (94.8), Arhar/Tur (94.7) | High |
| Punjab | Ludhiana | Rabi | screened | Wheat (99.9), Rapeseed &Mustard (95.4), Barley (94.8) | High |
| Punjab | Ludhiana | Zaid | screened | Maize (48.3), Moong(Green Gram) (46.1), Cowpea(Lobia) (45.5) | Moderate |
| Uttar Pradesh | Prayagraj | Kharif | screened | Rice (98.4), Jowar (96.6), Sugarcane (94.9) | High |
| Uttar Pradesh | Prayagraj | Rabi | screened | Wheat (99.6), Barley (97.7), Rapeseed &Mustard (97.4) | High |
| Uttar Pradesh | Prayagraj | Zaid | screened | Blackgram (91.7), Moong(Green Gram) (91.6), Onion (88.8) | High |

## 2. Boundary & Robustness Checks
- **Complete farmer inputs (East Godavari, Kharif, pH=6.7, NPK provided)**: Top crop = `Arhar/Tur`, confidence = `High` (100/100).
- **Missing plot soil test fallback (East Godavari, Kharif)**: Top crop = `Maize`, soil_provenance = `district_shc_context`, confidence = `86/100` (properly lower than complete inputs).
- **District rename alias (`Allahabad` → `Prayagraj`, Rabi)**: Status = `screened`, match_status = `alias_matched`, Top crop = `Wheat`.
- **Unmatched location (`UnknownState`/`UnknownDistrict`)**: Status = `insufficient_evidence`, Recommendations = `0` (refuses silent cross-district substitution).
- **Extreme acidic soil + Rainfed Low Water (`pH=3.5`, East Godavari)**: Eligible crops count in Top 3 = `3`, top risk/limitation disclosed transparently.
