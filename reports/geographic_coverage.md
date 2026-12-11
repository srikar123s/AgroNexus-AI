# India-Wide Geographic Coverage Report

Evaluated across normalized `(state, district)` entities combining Historical Production (`1997–2015`), Weighted District Climate (`2000–2024`), and 12-Nutrient Soil Health Card District Summaries (`2023–2025`), using official rename/spelling aliases while withholding ambiguous post-split districts.

## National Coverage Summary
- **Total distinct resolved district entities**: 821
- **Strong coverage** *(history >= 20 rows + climate >= 10 yrs + SHC >= 4 nutrients)*: **591**
- **Partial coverage** *(strong in >= 2 major layers, e.g. newly formed districts with climate + SHC)*: **108**
- **Weak / boundary-review coverage** *(1 layer only or post-2015 split district withheld from parent history)*: **122**
- **No reliable coverage**: **0**

## Coverage by State / UT
| State / UT Label | Strong | Partial | Weak / Split-Review | No Reliable |
| --- | ---: | ---: | ---: | ---: |
| Andaman and Nicobar Islands | 0 | 0 | 3 | 0 |
| Andhra Pradesh | 12 | 1 | 14 | 0 |
| Arunachal Pradesh | 16 | 9 | 0 | 0 |
| Assam | 26 | 6 | 4 | 0 |
| Bihar | 38 | 0 | 0 | 0 |
| Chandigarh | 0 | 1 | 0 | 0 |
| Chhattisgarh | 22 | 5 | 12 | 0 |
| Dadra and Nagar Haveli | 0 | 1 | 2 | 0 |
| Delhi | 0 | 0 | 11 | 0 |
| Goa | 2 | 0 | 0 | 0 |
| Gujarat | 23 | 10 | 3 | 0 |
| Haryana | 21 | 0 | 2 | 0 |
| Himachal Pradesh | 11 | 1 | 1 | 0 |
| Jammu and Kashmir | 19 | 3 | 2 | 0 |
| Jharkhand | 22 | 2 | 0 | 0 |
| Karnataka | 25 | 5 | 6 | 0 |
| Kerala | 14 | 0 | 0 | 0 |
| Ladakh | 2 | 0 | 0 | 0 |
| Lakshadweep | 0 | 0 | 1 | 0 |
| Madhya Pradesh | 48 | 4 | 6 | 0 |
| Maharashtra | 33 | 1 | 2 | 0 |
| Manipur | 1 | 8 | 7 | 0 |
| Meghalaya | 11 | 0 | 1 | 0 |
| Mizoram | 7 | 1 | 4 | 0 |
| Nagaland | 11 | 0 | 6 | 0 |
| Odisha | 28 | 2 | 2 | 0 |
| Puducherry | 1 | 3 | 1 | 0 |
| Punjab | 22 | 0 | 1 | 0 |
| Rajasthan | 33 | 0 | 8 | 0 |
| Sikkim | 4 | 0 | 2 | 0 |
| Tamil Nadu | 28 | 8 | 5 | 0 |
| Telangana | 9 | 23 | 1 | 0 |
| Tripura | 8 | 0 | 0 | 0 |
| Uttar Pradesh | 72 | 3 | 3 | 0 |
| Uttarakhand | 12 | 1 | 1 | 0 |
| West Bengal | 10 | 10 | 11 | 0 |

## Administrative Handling Notes
- State boundary/name harmonizations applied: `Orissa`↔`Odisha`, `Uttaranchal`↔`Uttarakhand`, `Pondicherry`↔`Puducherry`, `Andaman & Nicobar Islands`, `Jammu & Kashmir` / `Ladakh` (`Kargil`, `Leh`), and `Dadra & Nagar Haveli and Daman & Diu`.
- Verified 1-to-1 district renames mapped explicitly (e.g., `Kadapa`↔`YSR`, `Mewat`↔`Nuh`, `Khandwa`↔`East Nimar`, `Allahabad`↔`Prayagraj`, Karnataka/Punjab/Maharashtra/Telangana/Sikkim renames).
- Split districts (`Kakinada`, `Dr. B.R. Ambedkar Konaseema`, `Alluri Sitharamaraju`, `Purba/Paschim Bardhaman`) are preserved as `boundary_review` so former composite district totals are not misattributed.
