# Ablation Study: Powered Dual-Adaptive Arms, Null World, CNDA & Missing Evidence (V2)

**Source Artifacts:** [`adaptive_learning_metrics.csv`](file:///c:/Users/srikar/Downloads/all%20projects/AgroNexus-AI/data/processed/adaptive_learning_metrics.csv), [`erp_weight_history.csv`](file:///c:/Users/srikar/Downloads/all%20projects/AgroNexus-AI/data/processed/erp_weight_history.csv), [`evidence_processing_metrics.csv`](file:///c:/Users/srikar/Downloads/all%20projects/AgroNexus-AI/data/processed/evidence_processing_metrics.csv), [`model_evaluation_metrics.csv`](file:///c:/Users/srikar/Downloads/all%20projects/AgroNexus-AI/data/processed/model_evaluation_metrics.csv).

---

## 1. Ablation Summary

| Ablation Axis | Control vs Treatment | Metric Before | Metric After | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **ERP Adaptation (`B01`/`B11` vs `B00`/`B10`)** | Powered CropSim Signal World (`5` reps) | MAE `36.7477`, Util `0.583449`, `v1` (`0/5` prom) | MAE **`2.3174`**, Util **`0.713793`**, **`v2`** (`5/5` prom) | **Verified Gain (+0.1303 utility, -93.7% MAE)** via unlocking `water_irrigation` (`0.14 -> 0.18`). |
| **CNDA Ablation (`B11` vs `B11_NoCNDA`)** | Powered CropSim with CNDA discovery disabled (`3` reps) | MAE `2.3174`, Util `0.713793` (`B11`) | MAE `36.7056`, Util `0.585571`, **`0/3` prom** | **CNDA Essential:** Without stable-reference screening (`a5_screen_all`), `B11` fails to identify `water_irrigation` and loses `+0.128` utility. |
| **Null-World Safety (`NullWorld`, `3` reps)** | `B01` & `B11` with zero true correlation | MAE `0.815–0.842`, Util `0.567510` | **`0 / 6` false promotions**, ERPs stay `v1` | **Zero False Promotions** preserved under statistical noise. |
| **Missing-Evidence Robustness (`50%` withheld `water_irrigation`)** | `B00`/`B10` vs `B01`/`B11` (`3` reps) | MAE `36.70`, Util `0.585571` (`B00`/`B10`) | MAE **`19.5016`**, Util **`0.648176`**, **`3/3` prom** | **Graceful Adaptation:** Promoted `v2` ERP improves utility across observed plots even under 50% missing holdout telemetry. |
| **Branch 1 vs Branch 2 Independence (`TomatoSim`, `N=16`)** | `B10` & `B11` vs `B00` & `B01` (`5` reps) | MAE `2.6565` | MAE **`2.2920`** (`0/5` ERP prom) | **Independent Eligibility Verified:** Branch 1 lowers prediction MAE when Branch 2 conservatively rejects ERP changes. |
| **Causal Replay Contextual Prior Ablation (`2008–2015`, `N=1,819`)** | `GlobalBaseline50` $\to$ `Frozen` $\to$ `Adaptive_Pure` $\to$ `MLSupported` $\to$ `ExtraTrees` | MAE `11.8368` (`Global50`) | MAE `10.1182` $\to$ `9.4480` $\to$ `7.9023` $\to$ `6.1072` | Expanding-window `R_W` improves over frozen context (`10.1182 -> 9.4480`), and ML prior adds another `-1.55` MAE reduction. |

## 2. Weight Mass & Bounded Adaptation Trajectory (`CropSim_Signal_Powered`)

- **Parent ERP (`v1`):** `{"cultivation_cost_budget": 0.10, "district_history": 0.30, "district_shc_soil": 0.18, "plot_soil_test": 0.28, "water_irrigation": 0.14}` ($\sum w_i = 1.00$; `water_irrigation` excluded $< 0.16$).
- **Promoted ERP (`v2`, 5/5 Signal & 3/3 Missing-Evidence replicates):** `{"cultivation_cost_budget": 0.10, "district_history": 0.26, "district_shc_soil": 0.18, "plot_soil_test": 0.28, "water_irrigation": 0.18}` ($\sum w_i = 1.00$; step `0.04`, `water_irrigation` crosses `floor_enter = 0.16` cleanly).
- **Mandatory Core Attributes (`stage`, `district_scope`):** Untouched across all versions (`0` invariant violations).
