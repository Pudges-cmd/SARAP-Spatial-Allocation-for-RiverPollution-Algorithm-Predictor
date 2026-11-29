# SARAP — Spatial Allocation for River Pollution Algorithm Predictor

SARAP is a reproducible, leakage-free machine learning benchmark for river pollution source attribution (`Domestic`, `Industrial`, `Mixed`) along the **Naga River** (Naga City, Philippines), built using **real DENR-EMB Region V water quality monitoring data (2019–2025)**, **OpenStreetMap (OSM)** spatial geometry (`osmnx` + `EPSG:32651`), and **independent two-auditor ground-truth station labels**.

No synthetic or randomly generated water-quality data is used anywhere in the `main` pipeline.

---

## Repository Structure (`main`)

| Path | Description |
| --- | --- |
| `SARAP_real_data.ipynb` | End-to-end real-data benchmark notebook (data provenance, DMS coordinate verification, OSM extraction, rule-based vs. audited ground-truth labeling, Random Forest / XGBoost / CatBoost evaluation, permutation tests, and figures). |
| `data/naga_river_water_quality_2019-2025.csv` | Real DENR-EMB Region V annual-average water quality records for all 22 Naga River stations across 7 years (`2019–2025`, `154` rows). |
| `data/station_labels.csv` | Two-auditor Street View + satellite ground-truth labels (`20` usable stations: `12` Domestic, `7` Mixed, `1` Industrial; `2` Unclear excluded). |
| `data/osm_layers.gpkg` | Cached per-station 600 m OSM layers (waterways, roads, residential/industrial buildings and land-use polygons). |
| `outputs_real/` | Generated tables (`station_features.csv`, `model_dataset.csv`, `results_summary*.csv`, `results_2019_2025_*.csv`) and figures (`confusion_matrices.png`, `rf_feature_importance_set*.png`, `baseline_vs_regularized.png`, `results_2019_2025_comparison.png`). |

### Other Branches
- **`upgrade`**: Development branch used to build and verify `SARAP_real_data.ipynb` before merging into `main`.
- **`xgboost` / `catboost`**: Archived earlier prototype branches (`XGBoost.ipynb`, `Catboost.ipynb`) preserved for reference.

---

## Methodology & Anti-Leakage Design

1. **Coordinate & Provenance Verification**: Recomputes decimal coordinates from DENR-EMB DMS strings (`deg + min/60`) and tracks every column as `DENR-EMB`, `OSM-derived`, or `Rule-derived` / audited ground truth.
2. **Strict Separation of Label Evidence**: OSM residential/industrial building counts and land-use areas (250 m buffer) are used solely for rule-based labeling diagnostics and are **asserted absent** from all model feature matrices `X`.
3. **Feature Sets**:
   - **2024–2025 Baseline (`42`–`44` rows)**: `Set A` (8 water parameters: `pH`, `Temp_C`, `DO_mgL`, `BOD_mgL`, `TSS_mgL`, `Oil_Grease_mgL`, `Phosphate_mgL`, `Nitrate_mgL`), `Set B` (`Set A` + `dist_to_river_m`, `dist_road_m`), and `Set C` (`Set A` + `log_Chloride`, `Color_TCU`).
   - **2019–2025 Multi-Year (`100`–`140` usable rows)**: `W7` (7 parameters complete across all 7 years), `W10` (`W7` + `Temp_C`, `log_Chloride`, `Color_TCU` complete across `2020, 2021, 2023, 2024, 2025`), and `+OSM` (`dist_to_river_m`, `dist_road_m`).
4. **Validation**: Leave-One-Station-Out (LOSO) CV, Temporal Validation (`Train 2019–2023 → Test 2024–2025`), majority-class baselines, station-level bootstrap 95% CIs, and 20-shuffle label-permutation checks.

---

## Headline Results

- **2024–2025 Untuned Baseline (`Set A` / `Set B`, OSM rule labels, LOSO):** `0.2750–0.3571` accuracy (below `0.5000–0.5238` majority baseline due to deep-tree overfitting on 21 stations).
- **2024–2025 Small-$N$ Regularized (`Set C`, `+ log_Chloride + Color_TCU`, LOSO):**
  - `RF_reg`: **`0.5714`** accuracy (`95% CI [0.4231, 0.7000]`, Macro-F1 `0.5697`, >2 SD above `0.3560 ± 0.0889` permutation null).
  - `CB_reg`: **`0.5476`** accuracy (Macro-F1 `0.5507`).
- **2019–2025 Multi-Year + Audited Ground-Truth Labels (20 usable stations, majority baseline `0.6000`):**
  - **3-Class Temporal (`Train ≤2023 → Test 2024–2025`)**: `RF_reg` (`W10` water-only) **`0.7250`** (Macro-F1 `0.6686`); `CB_reg` (`W7+OSM`) **`0.9500`** (Macro-F1 `0.9633`, note: static OSM distances provide station-level continuity across years).
  - **2-Class Companion (`Domestic=12` vs `Mixed_Industrial=8`)**: Temporal up to **`0.9500`** (`CB_reg`, `W7+OSM`); LOSO (unseen stations) up to **`0.5700`** (`CB_reg`, `W10+OSM`).

---

## Setup & Execution

1. Create and activate a Python virtual environment, then install dependencies:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate

   pip install pandas numpy scikit-learn xgboost catboost osmnx geopandas shapely matplotlib openpyxl pyogrio jupyter ipykernel
   ```
2. Register the kernel (optional, for headless execution) and run `SARAP_real_data.ipynb`:
   ```bash
   python -m ipykernel install --user --name sarap-venv --display-name "SARAP venv (Python 3.12)"
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sarap-venv SARAP_real_data.ipynb
   ```
