# Final Model Evaluation Report

## Holdout Test Performance (`2014–2015`, Strictly Out-of-Time)
| Model | P@5 | R@5 | NDCG@5 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| RuleBasedAgronomicOnly | 0.3169 | 0.2196 | 0.3318 | 0.7191 | 0.2126 |
| HistoricalFrequencyBaseline | 0.8095 | 0.6774 | 0.9542 | 0.9913 | 0.9367 |
| LogisticRegression | 0.8178 | 0.6830 | 0.9617 | 0.994 | 0.9617 |
| RandomForestClassifier | 0.8193 | 0.6824 | 0.9649 | 0.995 | 0.9619 |
| ExtraTreesClassifier | 0.8163 | 0.6806 | 0.9594 | 0.9944 | 0.9588 |
| HistGradientBoostingClassifier | 0.8185 | 0.6836 | 0.9663 | 0.995 | 0.9623 |
| Hybrid(ExtraTreesClassifier+AgronomicGate,a=0.92) | 0.8157 | 0.6802 | 0.9594 | 0.9929 | 0.9583 |
| ColdStartML(UnseenDistrictNoLag) | 0.7709 | 0.6401 | 0.9118 | 0.9877 | 0.8985 |
| HybridColdStart(NoLag+Agronomic) | 0.7731 | 0.6426 | 0.9122 | 0.9825 | 0.894 |

## Unseen District Generalization (5-Fold District-Grouped CV, Zero District History)
| Model | Queries | P@5 | R@5 | NDCG@5 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| ColdStartML(UnseenDistrictNoLag) | 8824 | 0.7997 | 0.6558 | 0.9350 | 0.99 |
| HybridColdStart(NoLag+Agronomic) | 8824 | 0.7993 | 0.6553 | 0.9344 | 0.9862 |

## Within-Crop Productivity Holdout Evaluation (`2014–2015`)
| Model | Rows | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| CropMeanZeroBaseline | 10127 | 0.7828 | 1.0105 | -0.029 |
| PriorDistrictCropMeanBaseline | 10127 | 0.4189 | 0.6386 | 0.5891 |
| RidgeRegression | 10127 | 0.44 | 0.6313 | 0.5984 |
| RandomForestRegressor | 10127 | 0.4091 | 0.6233 | 0.6084 |
| ExtraTreesRegressor | 10127 | 0.4048 | 0.6183 | 0.6147 |
| HistGradientBoostingRegressor | 10127 | 0.4162 | 0.6347 | 0.5941 |

## Evaluation Caveats
1. Ranking labels represent subsequent *cultivated* crops (`Area > 0`). Uncultivated feasible crops are treated as negatives during offline benchmarking (`P@5`/`R@5` are conservative lower bounds on true agronomic feasibility).
2. Recommendation scores represent suitability/ranking scores (`0–100`), **not calibrated probabilities of harvest success**.
