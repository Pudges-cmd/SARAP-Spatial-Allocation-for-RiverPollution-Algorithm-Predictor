# SARAP — Spatial Allocation for River Pollution Algorithm Predictor

<<<<<<< xgboost
SARAP is a geospatial machine learning project for predicting river pollution sources, assessing Water Quality Index (WQI) levels, and identifying pollution hotspots along the **Naga River** using OpenStreetMap geometry, spatial proximity features, water quality parameters, and tree-based classifiers (**Random Forest** on `main` and **XGBoost** on `xgboost`).

## Branches

- **`main`**: Baseline Random Forest implementation (`RandomForests.ipynb`).
- **`xgboost`**: Gradient-boosted implementation (`XGBoost.ipynb`) using `xgboost.XGBClassifier` on the same 15-feature OpenStreetMap + water quality pipeline.

## Repository Contents (`xgboost` branch)

| File | Description |
| --- | --- |
| `XGBoost.ipynb` | XGBoost pipeline: fetches Naga River geometry from OpenStreetMap via `osmnx`, computes spatial and water-quality features, trains and evaluates `XGBClassifier` (holdout split + 10-fold stratified CV), detects spatial hotspots via `BallTree`, and generates Folium maps and feature importance plots. |
| `RandomForests.ipynb` | Baseline Random Forest pipeline (`RandomForestClassifier`, formerly `v6.ipynb`). |
| `v3.ipynb` | Earlier iteration of the pipeline using manually traced river waypoints and `osmnx` spatial exploration. |
| `sarap_full_dataset_xgboost.csv` | Generated dataset from `XGBoost.ipynb` including spatial metrics, water quality values, WQI, prediction confidence, and hotspot status (`Normal`: 210, `Hotspot`: 36, `Watch Zone`: 4). |
| `sarap_model_xgboost.pkl` | Serialized XGBoost model bundle (`model`, `label_encoder`, `feature_columns`). |
| `feature_importance_xgboost.png` | Feature importance chart from `XGBoost.ipynb`. |
| `sarap_pollution_map_xgboost.html` | Interactive Folium map of predicted pollution sources (`XGBoost.ipynb`). |
| `sarap_hotspot_map_xgboost.html` | Interactive Folium map highlighting `Hotspot`, `Watch Zone`, and `Normal` areas (`XGBoost.ipynb`). |
| `sarap_full_dataset.csv`, `sarap_model_v6.pkl`, `feature_importance_v6.png`, `sarap_pollution_map_v6.html`, `sarap_hotspot_map_v6.html` | Baseline `v6` dataset, Random Forest model artifact, plot, and maps. |

## Methodology (`XGBoost.ipynb` & `RandomForests.ipynb`)
=======
SARAP is a geospatial machine learning project for predicting river pollution sources, assessing Water Quality Index (WQI) levels, and identifying pollution hotspots along the **Naga River** using OpenStreetMap geometry, spatial proximity features, water quality parameters, and tree-based classifiers (**Random Forest** on `main`, **XGBoost** on `xgboost`, and **CatBoost** on `catboost`).

## Branches

- **`main`**: Baseline Random Forest pipeline (`RandomForests.ipynb`).
- **`xgboost`**: Gradient-boosted pipeline (`XGBoost.ipynb`) using `xgboost.XGBClassifier`.
- **`catboost`**: Gradient-boosted pipeline (`Catboost.ipynb`) using `catboost.CatBoostClassifier` on the same 15-feature OpenStreetMap + water quality pipeline.

## Repository Contents (`catboost` branch)

| File | Description |
| --- | --- |
| `Catboost.ipynb` | CatBoost pipeline: fetches Naga River geometry from OpenStreetMap via `osmnx`, computes spatial and water-quality features, trains and evaluates `CatBoostClassifier` (holdout split + 10-fold stratified CV), detects spatial hotspots via `BallTree`, and generates Folium maps and feature importance plots. |
| `RandomForests.ipynb` | Baseline Random Forest pipeline (`RandomForestClassifier`, formerly `v6.ipynb`). |
| `v3.ipynb` | Earlier iteration of the pipeline using manually traced river waypoints and `osmnx` spatial exploration. |
| `sarap_full_dataset_catboost.csv` | Generated dataset from `Catboost.ipynb` including spatial metrics, water quality values, WQI, prediction confidence, and hotspot status (`Normal`: 210, `Hotspot`: 36, `Watch Zone`: 4). |
| `sarap_model_catboost.pkl` | Serialized CatBoost model bundle (`model`, `label_encoder`, `feature_columns`). |
| `feature_importance_catboost.png` | Feature importance chart from `Catboost.ipynb`. |
| `sarap_pollution_map_catboost.html` | Interactive Folium map of predicted pollution sources (`Catboost.ipynb`). |
| `sarap_hotspot_map_catboost.html` | Interactive Folium map highlighting `Hotspot`, `Watch Zone`, and `Normal` areas (`Catboost.ipynb`). |
| `sarap_full_dataset.csv`, `sarap_model_v6.pkl`, `feature_importance_v6.png`, `sarap_pollution_map_v6.html`, `sarap_hotspot_map_v6.html` | Baseline `v6` dataset, Random Forest model artifact, plot, and maps. |

## Methodology (`Catboost.ipynb` & `RandomForests.ipynb`)
>>>>>>> main

1. **River & Spatial Geometry**: Retrieves real Naga River waterway geometry from OpenStreetMap (`osmnx` + `shapely`) and projects coordinates to local XY space to compute distances to residential areas, industrial zones, roads, and the river.
2. **Feature Set (15 features)**:
   - **Spatial & Demographic**: `dist_residential_m`, `dist_industrial_m`, `dist_road_m`, `dist_to_river_m`, `building_density`, `population_density`, `household_density`
   - **Water Quality**: `pH`, `DO`, `BOD`, `COD`, `turbidity`, `nitrate`, `phosphate`, `oil_grease`
3. **Classification Models**:
<<<<<<< xgboost
   - **XGBoost (`XGBoost.ipynb`)**: `XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric='mlogloss', random_state=42)` classifying `Domestic`, `Industrial`, and `Mixed` sources.
     - **Holdout Test Accuracy (`n=25`)**: `0.960` (weighted F1: `0.96`)
     - **10-Fold Stratified CV**: Mean Accuracy `0.940`, Mean Weighted Precision `0.947`, Mean Weighted Recall `0.940`, Mean Weighted F1 `0.940`
=======
   - **CatBoost (`Catboost.ipynb`)**: `CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, loss_function='MultiClass', random_seed=42, verbose=0, allow_writing_files=False)` classifying `Domestic`, `Industrial`, and `Mixed` sources.
     - **Holdout Test Accuracy (`n=25`)**: `0.960` (weighted F1: `0.96`)
     - **10-Fold Stratified CV**: Mean Accuracy `0.948`, Mean Weighted Precision `0.953`, Mean Weighted Recall `0.948`, Mean Weighted F1 `0.948`
>>>>>>> main
   - **Random Forest (`RandomForests.ipynb`)**: `RandomForestClassifier(n_estimators=200, random_state=42)` evaluated with the same split and 10-fold `StratifiedKFold` setup.
4. **Hotspot Detection & Visualization**: Uses `sklearn.neighbors.BallTree` (300 m radius) to identify nearby poor-quality neighbors (`WQI < 35`, `prediction_confidence > 0.75`, `poor_quality_neighbors >= 4`) and classifies points into `Hotspot`, `Watch Zone`, and `Normal`, rendered on interactive `folium` maps (`Esri.WorldStreetMap` basemap).

## Setup & Usage

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```
2. Install the required dependencies:
   ```bash
<<<<<<< xgboost
   pip install pandas numpy matplotlib scikit-learn xgboost osmnx shapely folium joblib jupyter
   ```
3. Launch Jupyter and open `XGBoost.ipynb` (or `RandomForests.ipynb` for the Random Forest baseline):
   ```bash
   jupyter notebook XGBoost.ipynb
   ```
   You can also open `sarap_pollution_map_xgboost.html` and `sarap_hotspot_map_xgboost.html` directly in any web browser to view the generated maps.
=======
   pip install pandas numpy matplotlib scikit-learn catboost osmnx shapely folium joblib jupyter
   ```
3. Launch Jupyter and open `Catboost.ipynb` (or `RandomForests.ipynb` for the Random Forest baseline):
   ```bash
   jupyter notebook Catboost.ipynb
   ```
   You can also open `sarap_pollution_map_catboost.html` and `sarap_hotspot_map_catboost.html` directly in any web browser to view the generated maps.
>>>>>>> main
