# SARAP — Spatial Allocation for River Pollution Algorithm Predictor

SARAP is a geospatial machine learning project for predicting river pollution sources, assessing Water Quality Index (WQI) levels, and identifying pollution hotspots along the **Naga River** using OpenStreetMap geometry, spatial proximity features, water quality parameters, and a Random Forest classifier.

## Branches

- **`main`**: Random Forest pipeline (`RandomForests.ipynb`).
- **`xgboost`**: Gradient-boosted pipeline (`XGBoost.ipynb`) using `XGBClassifier`.

## Repository Contents

| File | Description |
| --- | --- |
| `RandomForests.ipynb` | Latest Random Forest notebook (formerly `v6.ipynb`): fetches Naga River geometry from OpenStreetMap via `osmnx`, computes spatial and water-quality features, trains and evaluates `RandomForestClassifier` (with 10-fold stratified cross-validation), detects spatial hotspots via `BallTree`, and generates interactive Folium maps and feature importance plots. |
| `v3.ipynb` | Earlier iteration of the pipeline using manually traced river waypoints and `osmnx` spatial exploration. |
| `sarap_full_dataset.csv` | Dataset containing sample coordinates, spatial proximity metrics, water quality measurements, WQI scores/categories, predicted labels, and hotspot classifications. |
| `sarap_model_v6.pkl` | Serialized `v6` model artifact. |
| `feature_importance_v6.png` | Feature importance visualization from the `v6` Random Forest model. |
| `sarap_pollution_map_v6.html` | Interactive Folium map visualizing predicted pollution sources along the Naga River. |
| `sarap_hotspot_map_v6.html` | Interactive Folium map highlighting `Hotspot`, `Watch Zone`, and `Normal` areas. |

## Methodology (`RandomForests.ipynb`)

1. **River & Spatial Geometry**: Retrieves real Naga River waterway geometry from OpenStreetMap (`osmnx` + `shapely`) and projects coordinates to local XY space to compute distances to residential areas, industrial zones, roads, and the river.
2. **Feature Set**:
   - **Spatial & Demographic**: `dist_residential_m`, `dist_industrial_m`, `dist_road_m`, `dist_to_river_m`, `building_density`, `population_density`, `household_density`
   - **Water Quality**: `pH`, `DO`, `BOD`, `COD`, `turbidity`, `nitrate`, `phosphate`, `oil_grease`
3. **Classification Model**: `RandomForestClassifier` (`n_estimators=200`, `random_state=42`) trained to classify pollution source `label` (e.g., `Domestic`, `Industrial`, `Mixed`) and evaluated with a stratified train/test split and 10-fold `StratifiedKFold` cross-validation.
4. **Hotspot Detection & Visualization**: Uses `sklearn.neighbors.BallTree` to identify nearby poor-quality neighbors (`Hotspot`, `Watch Zone`, `Normal`) and renders interactive `folium` maps (`Esri.WorldStreetMap` basemap).

## Setup & Usage

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```
2. Install the core dependencies used in the notebooks:
   ```bash
   pip install pandas numpy matplotlib scikit-learn osmnx shapely folium jupyter
   ```
3. Launch Jupyter and open `RandomForests.ipynb`:
   ```bash
   jupyter notebook RandomForests.ipynb
   ```
   You can also open `sarap_pollution_map_v6.html` and `sarap_hotspot_map_v6.html` directly in any web browser to view the generated maps.
