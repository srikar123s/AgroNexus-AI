# Crop Recommendation Model Comparison

## 1. Validation Design (Strict Temporal & District-Grouped Splits)
- **Train**: `<= 2011` (`2007–2011`) strictly lagged features (`feature_year < target_year`).
- **Validation (blend & model selection only)**: `2012–2013`.
- **Untouched Holdout Test**: `2014–2015`.
- **5-Fold District-Grouped Cross-Validation**: Unseen districts (`<= 2013`) testing cold-start generalization (`Climate + State + Crop Catalog`, zero district lag).
- **No future leakage**: Realized annual weather (`year == target_year`), test-period crop normalization stats, and `2023–25` Soil Health Card summaries are **excluded** from historical training and evaluation.
- **Excluded synthetic CSV**: `Crop recommendation dataset.csv` (57k rows, 1,000/crop uniform samples) is excluded.

## 2. Task A — Seasonal Crop Suitability & Cultivation Ranking
| Model Architecture | Feature Scope | Split | Queries | P@5 | R@5 | NDCG@5 | Hit@1 | Hit@3 | MRR@5 | ROC-AUC | Brier |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RuleBasedAgronomicOnly | Catalog+Climate | val_2012_13 | 2394 | 0.3243 | 0.2193 | 0.3424 | 0.3317 | 0.6717 | 0.5040 | 0.7255 | 0.6694 |
| RuleBasedAgronomicOnly | Catalog+Climate | test_2014_15 | 1057 | 0.3169 | 0.2196 | 0.3318 | 0.2990 | 0.6443 | 0.4709 | 0.7191 | 0.6703 |
| HistoricalFrequencyBaseline | DistrictHistory | val_2012_13 | 2394 | 0.8351 | 0.6591 | 0.9585 | 0.9557 | 0.9971 | 0.9756 | 0.9784 | 0.0245 |
| HistoricalFrequencyBaseline | DistrictHistory | test_2014_15 | 1057 | 0.8095 | 0.6774 | 0.9542 | 0.9669 | 0.9877 | 0.9774 | 0.9913 | 0.0198 |
| LogisticRegression | FullFeatures | val_2012_13 | 2394 | 0.8435 | 0.6615 | 0.9661 | 0.9724 | 0.9908 | 0.9816 | 0.9848 | 0.0183 |
| LogisticRegression | FullFeatures | test_2014_15 | 1057 | 0.8178 | 0.6830 | 0.9617 | 0.9640 | 0.9896 | 0.9763 | 0.994 | 0.0136 |
| RandomForestClassifier | FullFeatures | val_2012_13 | 2394 | 0.8427 | 0.6602 | 0.9647 | 0.9678 | 0.9908 | 0.9795 | 0.988 | 0.0164 |
| RandomForestClassifier | FullFeatures | test_2014_15 | 1057 | 0.8193 | 0.6824 | 0.9649 | 0.9754 | 0.9877 | 0.9814 | 0.995 | 0.0121 |
| ExtraTreesClassifier | FullFeatures | val_2012_13 | 2394 | 0.8421 | 0.6631 | 0.9685 | 0.9749 | 0.9942 | 0.9848 | 0.9871 | 0.0168 |
| ExtraTreesClassifier | FullFeatures | test_2014_15 | 1057 | 0.8163 | 0.6806 | 0.9594 | 0.9584 | 0.9877 | 0.9729 | 0.9944 | 0.0129 |
| HistGradientBoostingClassifier | FullFeatures | val_2012_13 | 2394 | 0.8438 | 0.6627 | 0.9661 | 0.9674 | 0.9908 | 0.9800 | 0.987 | 0.0172 |
| HistGradientBoostingClassifier | FullFeatures | test_2014_15 | 1057 | 0.8185 | 0.6836 | 0.9663 | 0.9830 | 0.9877 | 0.9856 | 0.995 | 0.0136 |
| Hybrid(ExtraTreesClassifier+AgronomicGate,a=0.92) | HybridFull | val_2012_13 | 2394 | 0.8422 | 0.6633 | 0.9685 | 0.9754 | 0.9942 | 0.9850 | 0.9858 | 0.0210 |
| Hybrid(ExtraTreesClassifier+AgronomicGate,a=0.92) | HybridFull | test_2014_15 | 1057 | 0.8157 | 0.6802 | 0.9594 | 0.9612 | 0.9877 | 0.9743 | 0.9929 | 0.0177 |
| ColdStartML(UnseenDistrictNoLag) | Climate+State+Catalog | test_2014_15 | 1057 | 0.7709 | 0.6401 | 0.9118 | 0.9470 | 0.9830 | 0.9643 | 0.9877 | 0.0262 |
| HybridColdStart(NoLag+Agronomic) | Climate+State+Catalog | test_2014_15 | 1057 | 0.7731 | 0.6426 | 0.9122 | 0.9461 | 0.9830 | 0.9641 | 0.9825 | 0.0838 |
| ColdStartML(UnseenDistrictNoLag) | Climate+State+Catalog | grouped_5fold_cv | 8824 | 0.7997 | 0.6558 | 0.9350 | 0.9607 | 0.9909 | 0.9760 | 0.99 | 0.0231 |
| HybridColdStart(NoLag+Agronomic) | Climate+State+Catalog | grouped_5fold_cv | 8824 | 0.7993 | 0.6553 | 0.9344 | 0.9601 | 0.9909 | 0.9757 | 0.9862 | 0.0818 |

## 3. Task B — Within-Crop Relative Productivity Regression (`rel_yield_log_z`)
Because raw physical units vary across crops (e.g., Coconut nuts vs sugarcane vs cereals), models predict **within-crop standardized log productivity (`rel_yield_log_z`)** normalized strictly on `<= 2011` training records.

| Model | Split | Rows | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| CropMeanZeroBaseline | val_2012_13 | 23746 | 0.8219 | 1.0527 | -0.0825 |
| CropMeanZeroBaseline | test_2014_15 | 10127 | 0.7828 | 1.0105 | -0.029 |
| PriorDistrictCropMeanBaseline | val_2012_13 | 23746 | 0.4634 | 0.6986 | 0.5232 |
| PriorDistrictCropMeanBaseline | test_2014_15 | 10127 | 0.4189 | 0.6386 | 0.5891 |
| RidgeRegression | val_2012_13 | 23746 | 0.4726 | 0.6805 | 0.5476 |
| RidgeRegression | test_2014_15 | 10127 | 0.44 | 0.6313 | 0.5984 |
| RandomForestRegressor | val_2012_13 | 23746 | 0.4348 | 0.6561 | 0.5795 |
| RandomForestRegressor | test_2014_15 | 10127 | 0.4091 | 0.6233 | 0.6084 |
| ExtraTreesRegressor | val_2012_13 | 23746 | 0.426 | 0.6488 | 0.5888 |
| ExtraTreesRegressor | test_2014_15 | 10127 | 0.4048 | 0.6183 | 0.6147 |
| HistGradientBoostingRegressor | val_2012_13 | 23746 | 0.4307 | 0.6534 | 0.5829 |
| HistGradientBoostingRegressor | test_2014_15 | 10127 | 0.4162 | 0.6347 | 0.5941 |
| HistGradientBoostingRegressor | grouped_5fold_cv | 85882 | 0.4261 | 0.6266 | 0.6162 |

## 4. Final Architecture Selection & Justification
- **Selected primary suitability ML**: `ExtraTreesClassifier` combined with transparent Agronomic Eligibility & Suitability Rules (**Hybrid alpha = `0.92`** offline benchmark; integrated into patent `crop_selection` ERP + `ADIE-1`).
- **Selected cold-start unseen-district model**: `HistGradientBoostingClassifier(NoLag)` (evaluated under 5-fold district-grouped CV without district lag features).
- **Selected productivity regression model**: `ExtraTreesRegressor` (`deployed=True`), mapped via dimensionless outcome contract `within_crop_rel_productivity_index_0_100 = clip(50 + 15 * z, 0, 100)`.
- **Validation vs. Holdout Test Comparison (`HistGradientBoostingClassifier` vs `ExtraTreesClassifier`)**:
  - On Validation (`2012–2013`), `ExtraTreesClassifier` achieved the highest `NDCG@5 = 0.9685` and `MRR@5 = 0.9848`, compared to `HistGradientBoostingClassifier` (`NDCG@5 = 0.9661`, `MRR@5 = 0.9800`). Model selection followed strict no-test-peeking rules and selected `ExtraTreesClassifier` purely on Validation.
  - On untouched Holdout Test (`2014–2015`), `HistGradientBoostingClassifier` achieved slightly higher ranking `NDCG@5` (`0.9663` vs `0.9594`) and `Hit@1` (`0.9830` vs `0.9584`), consistent with histogram boosting regularizing mild temporal drift and rare-class tail ordering better across out-of-time shifts. Both models are retained rather than swapped after test inspection, preserving unbiased holdout evaluation integrity.
- **Why Hybrid + Patent ADIE-1 beats pure black-box ML or pure rules**: Pure climate-only rules miss regional crop adoption reality, while pure historical frequency or unconstrained ML can recommend agronomically risky crops if past records existed. Combining validated ML probabilities and regressor priors with hard agronomic gates (`temperature`, `water/irrigation`, plot `pH`, `season duration`) and patent `A0–A3` readiness/utility checks delivers high empirical reliability without fabricated outcomes or unsafe recommendations.
