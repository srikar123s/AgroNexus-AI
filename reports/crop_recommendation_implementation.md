# Crop recommendation implementation and validation

The runtime uses a provisional evidence-based screen. It does not fit or deploy a yield, risk, or crop success model. The frozen V2 adaptive engine, CNDA, and benchmark implementation remain available for comparison. Commit `6c70246` identifies the checkout before this crop recommendation change.

| Plan area | Implemented | Remaining evidence |
| --- | --- | --- |
| Catalog and source checks | All 79 workbook rows have source entry IDs and validated ranges. Four reviewed duplicate pairs share crop identities. The combined Jute and mesta commodity remains in the catalog. There are 74 distinct single-crop ranking candidates. | Regional season, taxonomy, irrigation and water metadata are incomplete. The workbook does not establish the basis of its temperature and rainfall statistics. |
| Soil | Typed plot tests require documented compatible unit, analytical basis and method. The NPK comparer exposes a below-range gap or above-range excess when supported. Village and district Soil Health Card categories retain scope and provenance. | The workbook NPK values have no verified unit, method or basis. No crop currently activates numeric NPK scoring. Exact fertilizer quantities and application timing need regional guidance and verified test interpretation. |
| Location | State, district, block or mandal, and village selection use a scoped lookup. Dated starter mappings include Allahabad to Prayagraj and boundary changes in Andhra Pradesh. Unresolved splits do not inherit former-district aggregates. | Expand the national crosswalk with reviewed official codes, time-stamped boundaries, and verified village coordinates. A field location can be entered explicitly for weather. |
| History | District-season matching uses unique positive-area crop-years, surveyed years, recency, and a strict past-year cutoff. Source fields and archive coverage are visible in the response. | Verify physical units and aggregation before reporting yield, area and production trends or stability. The supplied archive ends in 2015 and has substantially fewer records in that year. |
| Climate | Historical district climate reports seasonal temperature support and annual descriptive exposure, variation, trends and anomalies where supported. Live weather is retrieved separately by field coordinates. | Crop-specific stress targets, comparable crop-season rainfall, irrigation supply, and a validated future scenario ensemble are unavailable. The district data measures dry days, which does not establish the frequency of dry spells. |
| Evaluation | National and state seasonal-frequency baselines and district persistence use rolling-origin and grouped-district evaluation. | Verify physical and advisory targets before training. Evaluate candidate models on identical splits against these baselines and verify crop, geography and season subgroup performance before deployment. |
| Ranking and feasibility | Weighted components, support, omissions and objective fallback are explicit. Balanced, soil, diversification and duration objectives have working rules. Plot area and budget are separate feasibility inputs. | Yield, stability, water, climate resilience, profit and budget objectives fall back to balanced screening when evidence is missing. Profit and affordability estimates require compatible crop output, market prices, costs and available irrigation. |
| Monitoring | Requests persist a timestamp, input snapshot, data identifiers and available hashes, components, coverage and resulting ranks. Weather records preserve validated provider timestamps and grid coordinates in their separate cache. | Course-of-season and harvest outcomes are needed for error and drift monitoring. Production retention policy, unattended alerting, and refresh cadence remain operational decisions. |

The score is the sum of available component utilities times their configured objective weights and evidence support. The raw weighted contribution avoids a full-score result from a single supported component. The API also returns the weighted average fit among the available evidence. Support and confidence thresholds are provisional. The catalog's rainfall minimum is excluded from water demand and rainfall matching. FAO publishes an indicative tomato water range for a full growing period. [FAO crop water needs](https://www.fao.org/4/s2022e/s2022e07.htm)

This initial crosswalk distinguishes a documented rename from geographic boundary changes. The original names in the production archive remain queryable. [Gazette of India](https://cdnbbsr.s3waas.gov.in/s30f46c64b74a6c964c674853a89796c8e/uploads/2025/02/202502192002212955.pdf#page=2) · [Kakinada district notification](https://kakinada.ap.gov.in/about-district/history/) · [Alluri Sitharamaraju district history](https://allurisitharamaraju.ap.gov.in/history/)

## Reproduction

```powershell
& .\.venv\phase1\Scripts\python.exe -m pytest -q
& .\.venv\phase1\Scripts\python.exe scripts/evaluate_crop_history.py --output reports/crop_history_evaluation.json
& .\.venv\phase1\Scripts\python.exe scripts/summarize_crop_audits.py backend/database/agronexus.db
```

The held-out 2013–2015 rolling window contains 3,443 district-season-year queries. District persistence achieved Precision@5 of 0.714 and NDCG@5 of 0.947 for reported crop occurrence. In the five-fold grouped evaluation, district persistence abstained in unseen districts. The state seasonal baseline achieved Precision@5 of 0.666 and NDCG@5 of 0.892 there. These results describe historical reported cultivation. The model deployment gate remains closed. [Benchmark output](crop_history_evaluation.json)

Verification completed with 34 passing pytest tests, a passing frontend lint check, and a successful production build. The live Open-Meteo smoke request returned unavailable in this environment. Fixtures verified grid and unit checks, the UTC forecast window, and behavior when cached data is stale or the provider is offline.

Resume with source verification for one pilot region. Establish compatible plot and crop nutrient references and production units, use official current village identifiers and coordinates, and then rerun the data checks. Advance to model comparisons only after a trustworthy outcome target is available.
