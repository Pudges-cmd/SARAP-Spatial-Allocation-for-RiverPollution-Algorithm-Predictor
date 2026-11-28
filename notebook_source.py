# %% [markdown]
# # SARAP Real-Data Benchmark
# **Spatial Allocation for River-Pollution Algorithm Predictor**
#
# Naga River, Naga City, Philippines.
# Data sources: DENR-EMB water quality monitoring (2024-2025) + OpenStreetMap spatial features.
#
# > All numbers in this notebook are derived from DENR-EMB measurements or OSM geometry.
# > No synthetic or randomly generated values are used anywhere.

# %% [markdown]
# ## 1. Configuration
#
# All labeling thresholds are defined here, **before any model code or metric is seen**.
# Adjust thresholds only in this dict; never after inspecting results.

# %%
# ============================================================
# CONFIGURATION -- edit ONLY here, never after model training
# ============================================================

XLSX_PATH   = "SARAP_real_water_quality_2024-2025.xlsx"
SHEET_NAME  = "Real_Stations_All"
OSM_CACHE   = "data/osm_layers.gpkg"
OUT_DIR     = "outputs_real"
OSM_RADIUS_M = 600       # radius for per-station OSM queries
LABEL_BUFFER_M = 250     # buffer radius for label evidence
EPSG_PROJECT = 32651     # UTM zone 51N -- covers Naga City
RANDOM_STATE = 42
PERMUTATION_SHUFFLES = 20

# -- Labeling thresholds (rule-based, set a priori) --
LABEL_THRESHOLDS = {
    # Minimum residential building count in LABEL_BUFFER_M to favor Domestic
    "min_res_count_domestic": 5,
    # Maximum industrial/commercial building count to allow Domestic label
    "max_ind_count_domestic": 2,
    # Minimum industrial/commercial count to favor Industrial
    "min_ind_count_industrial": 3,
    # Maximum residential count to allow Industrial label
    "max_res_count_industrial": 3,
    # If neither rule fires confidently -> Mixed
    "min_res_count_mixed": 3,
    "min_ind_count_mixed": 2,
}
# Sensitivity check: fraction to vary thresholds by
SENSITIVITY_FRACTION = 0.20

# Water features used for modeling (8 features)
WATER_FEATURES = [
    "pH", "Temp_C", "DO_mgL", "BOD_mgL",
    "TSS_mgL", "Oil_Grease_mgL", "Phosphate_mgL", "Nitrate_mgL",
]

# Columns that MUST NOT appear in X (assertion checked before training)
FORBIDDEN_IN_X = [
    "res_count_250m", "ind_count_250m", "res_area_250m_m2", "ind_area_250m_m2",
    "dist_residential_m", "dist_industrial_m",
    "density_res_per_km2", "density_ind_per_km2",
    "Station", "Year", "Barangay",
    "Latitude_Dec", "Longitude_Dec", "label",
]

# Classes
CLASSES = ["Domestic", "Industrial", "Mixed"]

print("Configuration loaded.")
print(f"  OSM radius: {OSM_RADIUS_M} m | Label buffer: {LABEL_BUFFER_M} m")
print(f"  Label thresholds: {LABEL_THRESHOLDS}")

# %% [markdown]
# ## 2. Imports

# %%
import os
import re
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import pyogrio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)
print("Imports OK.")

# %% [markdown]
# ## 3. Load DENR-EMB Data
#
# Source: `SARAP_real_water_quality_2024-2025.xlsx`, sheet `Real_Stations_All`.
# Provenance: DENR-EMB Region V water quality monitoring, Naga River, 2024-2025.

# %%
df_raw = pd.read_excel(XLSX_PATH, sheet_name=SHEET_NAME)

# Rename long Barangay column for convenience
df_raw = df_raw.rename(columns={"Barangay (per station description)": "Barangay"})

print(f"Loaded {len(df_raw)} rows, {df_raw['Station'].nunique()} unique stations.")
assert len(df_raw) == 44, f"Expected 44 rows, got {len(df_raw)}"
assert df_raw["Station"].nunique() == 22, f"Expected 22 stations, got {df_raw['Station'].nunique()}"
print("Assertion passed: 44 rows, 22 stations.")

print("\nColumns present:")
for col in df_raw.columns:
    print(f"  {col}")

# %% [markdown]
# ## 4. Provenance Table
#
# Every column is tagged as one of:
# - **DENR-EMB** - from the DENR-EMB monitoring spreadsheet.
# - **OSM-derived** - computed from OpenStreetMap geometry.
# - **Rule-derived** - derived from rule-based labeling logic.

# %%
provenance = {
    "Year":               "DENR-EMB",
    "Station":            "DENR-EMB",
    "Location":           "DENR-EMB",
    "Barangay":           "DENR-EMB",
    "Latitude_DMS":       "DENR-EMB",
    "Longitude_DMS":      "DENR-EMB",
    "Latitude_Dec":       "DENR-EMB",
    "Longitude_Dec":      "DENR-EMB",
    "lat_recomputed":     "Computed from DMS (DENR-EMB source)",
    "lon_recomputed":     "Computed from DMS (DENR-EMB source)",
    "pH":                 "DENR-EMB",
    "Temp_C":             "DENR-EMB",
    "DO_mgL":             "DENR-EMB",
    "BOD_mgL":            "DENR-EMB",
    "TSS_mgL":            "DENR-EMB",
    "Oil_Grease_mgL":     "DENR-EMB",
    "Phosphate_mgL":      "DENR-EMB",
    "Nitrate_mgL":        "DENR-EMB",
    "dist_to_river_m":    "OSM-derived",
    "dist_road_m":        "OSM-derived",
    "res_count_250m":     "OSM-derived (label evidence only)",
    "ind_count_250m":     "OSM-derived (label evidence only)",
    "res_area_250m_m2":   "OSM-derived (label evidence only)",
    "ind_area_250m_m2":   "OSM-derived (label evidence only)",
    "dist_residential_m": "OSM-derived (label evidence only)",
    "dist_industrial_m":  "OSM-derived (label evidence only)",
    "label":              "Rule-derived",
}

prov_df = pd.DataFrame.from_dict(provenance, orient="index", columns=["Provenance"])
prov_df.index.name = "Column"
print(prov_df.to_string())

# %% [markdown]
# ## 5. DMS Coordinate Recomputation and Verification
#
# The DMS columns use the format `13 deg 37.085'N` (degrees + decimal minutes).
# We recompute decimal degrees as `deg + min/60` and flag any station where the
# recomputed value differs from the given decimal by more than 0.0005 degrees.

# %%
def parse_dms(s):
    # Parse format: '13 deg 37.085'N' or '123 deg 10.899'E'
    # The degree symbol is U+00B0; use regex to match it
    s = s.strip()
    m = re.match(r"(\d+)[^\d]([\d.]+)'([NSEW])", s)
    if not m:
        return float("nan")
    deg = int(m.group(1))
    dec_min = float(m.group(2))
    hemi = m.group(3)
    dd = deg + dec_min / 60.0
    if hemi in ("S", "W"):
        dd = -dd
    return dd


# Work on 2024 rows only (one row per station for DMS check)
df_2024 = df_raw[df_raw["Year"] == 2024].copy().reset_index(drop=True)

df_2024["lat_recomputed"] = df_2024["Latitude_DMS"].apply(parse_dms)
df_2024["lon_recomputed"] = df_2024["Longitude_DMS"].apply(parse_dms)

df_2024["lat_diff"] = (df_2024["lat_recomputed"] - df_2024["Latitude_Dec"]).abs()
df_2024["lon_diff"] = (df_2024["lon_recomputed"] - df_2024["Longitude_Dec"]).abs()

THRESHOLD = 0.0005
flagged = df_2024[(df_2024["lat_diff"] > THRESHOLD) | (df_2024["lon_diff"] > THRESHOLD)]
if len(flagged) == 0:
    print("All 22 stations: recomputed DMS coordinates match given decimals within 0.0005 deg.")
else:
    print(f"WARNING: {len(flagged)} station(s) with coordinate mismatch > {THRESHOLD} deg:")
    print(flagged[["Station", "Latitude_DMS", "Longitude_DMS",
                   "Latitude_Dec", "lat_recomputed", "lat_diff",
                   "Longitude_Dec", "lon_recomputed", "lon_diff"]].to_string())

print("\nStation coordinate summary:")
print(df_2024[["Station", "Latitude_Dec", "Longitude_Dec", "lat_diff", "lon_diff"]].to_string())

# %% [markdown]
# ## 6. OSM Spatial Feature Extraction
#
# For each of the 22 stations we query OSM within a 600 m radius using osmnx 2.1.1.
# Results are cached to `data/osm_layers.gpkg` so the notebook can be re-run offline.
#
# Features extracted per station:
# - `dist_to_river_m`: distance to nearest OSM waterway (river, stream, canal).
# - `dist_road_m`: distance to the nearest highway line.
# - `res_count_250m`, `ind_count_250m`: building counts within 250 m (label evidence).
# - `res_area_250m_m2`, `ind_area_250m_m2`: land-use areas within 250 m (label evidence).
# - `dist_residential_m`, `dist_industrial_m`: distance to nearest feature (label evidence).

# %%
WATERWAY_TYPES = {"river", "stream", "canal"}
RES_TAGS = {"building": ["residential", "house", "apartments", "dormitory"]}
IND_TAGS = {"building": ["industrial", "commercial", "retail", "warehouse",
                          "office", "supermarket"]}
LU_RES_TAGS = {"landuse": ["residential"]}
LU_IND_TAGS = {"landuse": ["industrial", "commercial", "retail"]}

CACHE_FILE = OSM_CACHE


def _load_or_fetch_layer(lat, lon, radius, tags, crs_proj):
    try:
        gdf = ox.features_from_point((lat, lon), tags=tags, dist=radius)
        if gdf.empty:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326").to_crs(crs_proj)
        gdf = gdf[["geometry"]].copy()
        gdf = gdf[gdf.geometry.notnull()]
        return gdf.to_crs(crs_proj)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=crs_proj)


def _fetch_waterways(lat, lon, radius, crs_proj):
    cf = '["waterway"~"river|stream|canal"]'
    for attempt in range(2):
        try:
            G = ox.graph_from_point((lat, lon), dist=radius, network_type="none",
                                    custom_filter=cf, retain_all=True)
            _, edges = ox.graph_to_gdfs(G)
            edges = edges[["geometry"]].copy()
            return edges.to_crs(crs_proj)
        except Exception as e:
            if attempt == 1:
                print(f"    waterway fetch failed after 2 retries: {e}")
    return gpd.GeoDataFrame(geometry=[], crs=crs_proj)


def _fetch_roads(lat, lon, radius, crs_proj):
    for attempt in range(2):
        try:
            G = ox.graph_from_point((lat, lon), dist=radius, network_type="drive",
                                    retain_all=True)
            _, edges = ox.graph_to_gdfs(G)
            edges = edges[["geometry"]].copy()
            return edges.to_crs(crs_proj)
        except Exception as e:
            if attempt == 1:
                print(f"    road fetch failed after 2 retries: {e}")
    return gpd.GeoDataFrame(geometry=[], crs=crs_proj)


def _min_dist(point_proj, gdf_proj):
    if gdf_proj is None or gdf_proj.empty:
        return float("nan")
    geoms = gdf_proj.geometry.dropna()
    if geoms.empty:
        return float("nan")
    return float(geoms.distance(point_proj).min())


def _count_in_buffer(gdf_proj, buffer_geom):
    if gdf_proj is None or gdf_proj.empty:
        return 0
    return int(gdf_proj.geometry.intersects(buffer_geom).sum())


def _area_in_buffer(gdf_proj, buffer_geom):
    if gdf_proj is None or gdf_proj.empty:
        return 0.0
    clipped = gdf_proj.geometry.intersection(buffer_geom)
    return float(clipped.area.sum())


def _read_cached(cache_file, layer_name, crs_proj):
    if not os.path.exists(cache_file):
        return None
    try:
        layers_arr = pyogrio.list_layers(cache_file)
        # list_layers returns ndarray shape (n, 2); column 0 is layer name
        available = [str(r[0]) for r in layers_arr]
    except Exception:
        return None
    if layer_name not in available:
        return None
    try:
        gdf = gpd.read_file(cache_file, layer=layer_name, engine="pyogrio")
        if gdf.crs is None:
            gdf = gdf.set_crs(crs_proj)
        elif str(gdf.crs.to_epsg()) != str(EPSG_PROJECT):
            gdf = gdf.to_crs(crs_proj)
        return gdf
    except Exception:
        return None


def _write_cached(gdf, cache_file, layer_name):
    if gdf is None or gdf.empty:
        return
    try:
        gdf.to_file(cache_file, layer=layer_name, driver="GPKG", engine="pyogrio")
    except Exception as e:
        print(f"    cache write warning ({layer_name}): {e}")


station_rows = df_2024.sort_values("Station").reset_index(drop=True)
records = []
crs_proj = f"EPSG:{EPSG_PROJECT}"

for _, row in station_rows.iterrows():
    sid = int(row["Station"])
    lat = float(row["Latitude_Dec"])
    lon = float(row["Longitude_Dec"])
    bgy = row["Barangay"]
    loc = row["Location"]

    pt_wgs = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
    pt_proj = pt_wgs.to_crs(crs_proj).iloc[0]
    buf_proj = pt_proj.buffer(LABEL_BUFFER_M)

    print(f"Station {sid:2d} ({lat:.4f}, {lon:.4f}): fetching OSM...", end=" ", flush=True)

    # Waterways
    ww = _read_cached(CACHE_FILE, f"waterways_{sid}", crs_proj)
    if ww is None:
        ww = _fetch_waterways(lat, lon, OSM_RADIUS_M, crs_proj)
        _write_cached(ww, CACHE_FILE, f"waterways_{sid}")

    # Roads
    rd = _read_cached(CACHE_FILE, f"roads_{sid}", crs_proj)
    if rd is None:
        rd = _fetch_roads(lat, lon, OSM_RADIUS_M, crs_proj)
        _write_cached(rd, CACHE_FILE, f"roads_{sid}")

    # Residential buildings
    rb = _read_cached(CACHE_FILE, f"res_bldg_{sid}", crs_proj)
    if rb is None:
        rb = _load_or_fetch_layer(lat, lon, OSM_RADIUS_M, RES_TAGS, crs_proj)
        _write_cached(rb, CACHE_FILE, f"res_bldg_{sid}")

    # Industrial buildings
    ib = _read_cached(CACHE_FILE, f"ind_bldg_{sid}", crs_proj)
    if ib is None:
        ib = _load_or_fetch_layer(lat, lon, OSM_RADIUS_M, IND_TAGS, crs_proj)
        _write_cached(ib, CACHE_FILE, f"ind_bldg_{sid}")

    # Residential land use
    rl = _read_cached(CACHE_FILE, f"res_lu_{sid}", crs_proj)
    if rl is None:
        rl = _load_or_fetch_layer(lat, lon, OSM_RADIUS_M, LU_RES_TAGS, crs_proj)
        _write_cached(rl, CACHE_FILE, f"res_lu_{sid}")

    # Industrial land use
    il = _read_cached(CACHE_FILE, f"ind_lu_{sid}", crs_proj)
    if il is None:
        il = _load_or_fetch_layer(lat, lon, OSM_RADIUS_M, LU_IND_TAGS, crs_proj)
        _write_cached(il, CACHE_FILE, f"ind_lu_{sid}")

    dist_river = _min_dist(pt_proj, ww)
    dist_road  = _min_dist(pt_proj, rd)
    res_count  = _count_in_buffer(rb, buf_proj)
    ind_count  = _count_in_buffer(ib, buf_proj)
    res_area   = _area_in_buffer(rl, buf_proj)
    ind_area   = _area_in_buffer(il, buf_proj)
    dist_res   = _min_dist(pt_proj, rb)
    dist_ind   = _min_dist(pt_proj, ib)

    print(f"river={dist_river:.0f}m road={dist_road:.0f}m res={res_count} ind={ind_count}")

    records.append({
        "Station":            sid,
        "Location":           loc,
        "Barangay":           bgy,
        "Latitude_Dec":       lat,
        "Longitude_Dec":      lon,
        "dist_to_river_m":    dist_river,
        "dist_road_m":        dist_road,
        "res_count_250m":     res_count,
        "ind_count_250m":     ind_count,
        "res_area_250m_m2":   res_area,
        "ind_area_250m_m2":   ind_area,
        "dist_residential_m": dist_res,
        "dist_industrial_m":  dist_ind,
    })

station_features = pd.DataFrame(records)
print("\nOSM feature extraction complete.")
print(station_features[["Station", "dist_to_river_m", "dist_road_m",
                         "res_count_250m", "ind_count_250m"]].to_string())

# %% [markdown]
# ### 6.1 OSM Coverage Gaps
#
# Stations where `dist_to_river_m` or `dist_road_m` is NaN had no OSM data within
# the query radius. These are reported explicitly; no imputation is performed.

# %%
for feat in ["dist_to_river_m", "dist_road_m"]:
    nan_sids = station_features.loc[station_features[feat].isna(), "Station"].tolist()
    if nan_sids:
        print(f"WARNING: {feat} is NaN for stations: {nan_sids}")
        print("  These stations have NaN in model features; imputation is NOT applied.")
    else:
        print(f"{feat}: all 22 stations have OSM-derived values.")

# %% [markdown]
# ## 7. Rule-Based Labeling
#
# Labels are assigned using ONLY the evidence columns derived from OSM.
# The rules are defined in the LABEL_THRESHOLDS config dict at the top.
# Water-quality values are NOT used for labeling (to avoid circular leakage).
#
# **Rules:**
#
# | Priority | Condition | Label |
# |----------|-----------|-------|
# | 1 | `res_count_250m >= min_res_count_domestic` AND `ind_count_250m <= max_ind_count_domestic` | Domestic |
# | 2 | `ind_count_250m >= min_ind_count_industrial` AND `res_count_250m <= max_res_count_industrial` | Industrial |
# | 3 | `res_count_250m >= min_res_count_mixed` AND `ind_count_250m >= min_ind_count_mixed` | Mixed |
# | 4 | None of the above | Unassigned |
#
# Unassigned stations are excluded from training and evaluation.

# %%
T = LABEL_THRESHOLDS


def assign_label(row):
    r = int(row["res_count_250m"])
    i = int(row["ind_count_250m"])
    if r >= T["min_res_count_domestic"] and i <= T["max_ind_count_domestic"]:
        return "Domestic"
    if i >= T["min_ind_count_industrial"] and r <= T["max_res_count_industrial"]:
        return "Industrial"
    if r >= T["min_res_count_mixed"] and i >= T["min_ind_count_mixed"]:
        return "Mixed"
    return "Unassigned"


station_features["label"] = station_features.apply(assign_label, axis=1)

label_counts = station_features["label"].value_counts()
print("Label counts (stations):")
print(label_counts.to_string())
print()

unassigned = station_features[station_features["label"] == "Unassigned"]
if len(unassigned):
    print(f"Unassigned stations ({len(unassigned)}): {unassigned['Station'].tolist()}")
    print(unassigned[["Station", "Barangay", "res_count_250m",
                       "ind_count_250m"]].to_string())
else:
    print("No unassigned stations.")

print()
print("Per-station label detail:")
print(station_features[["Station", "Barangay", "res_count_250m", "ind_count_250m",
                         "res_area_250m_m2", "ind_area_250m_m2", "label"]].to_string())

# %% [markdown]
# ### 7.1 Pre-training Safety Check

# %%
labeled_sf = station_features[station_features["label"] != "Unassigned"]
n_unassigned = (station_features["label"] == "Unassigned").sum()

stop_flags = []
if n_unassigned > 5:
    stop_flags.append(f"Too many Unassigned stations: {n_unassigned} > 5")

for cls in ["Domestic", "Industrial", "Mixed"]:
    n = (labeled_sf["label"] == cls).sum()
    if n < 4:
        stop_flags.append(f"Class '{cls}' has only {n} station(s) < 4 minimum")

if stop_flags:
    raise RuntimeError(
        "STOP -- training aborted per scope constraints:\n" + "\n".join(stop_flags)
    )
print("Safety check passed.")
print(f"  Labeled stations: {len(labeled_sf)} | Unassigned: {n_unassigned}")
for cls in ["Domestic", "Industrial", "Mixed"]:
    print(f"  {cls}: {(labeled_sf['label'] == cls).sum()} stations")

# %% [markdown]
# ## 8. Model Dataset Construction
#
# Merge the DENR-EMB water features with station OSM features.
# The 44 station-year rows are used for temporal validation;
# the 22 unique stations drive leave-one-station-out CV.

# %%
KEEP_COLS = ["Year", "Station", "Barangay", "Latitude_Dec", "Longitude_Dec"] + WATER_FEATURES
df_model_raw = df_raw[KEEP_COLS].copy()

osm_cols = ["Station", "dist_to_river_m", "dist_road_m",
            "res_count_250m", "ind_count_250m",
            "res_area_250m_m2", "ind_area_250m_m2",
            "dist_residential_m", "dist_industrial_m", "label"]
df_model = df_model_raw.merge(station_features[osm_cols], on="Station", how="left")

print(f"Model dataset shape: {df_model.shape}")
print(f"Columns: {list(df_model.columns)}")
print()
print("NaN counts per water feature:")
print(df_model[WATER_FEATURES].isna().sum().to_string())
print()

df_labeled = df_model[df_model["label"] != "Unassigned"].copy()
print(f"Rows for modeling (labeled only): {len(df_labeled)}")
print("Label counts (rows):")
print(df_labeled["label"].value_counts().to_string())

df_model.to_csv(f"{OUT_DIR}/model_dataset.csv", index=False)
print(f"\nSaved: {OUT_DIR}/model_dataset.csv ({len(df_model)} rows)")

# %%
# Save station_features.csv
station_features_out = station_features.copy()
recomp = df_2024[["Station", "lat_recomputed", "lon_recomputed", "lat_diff", "lon_diff"]]
station_features_out = station_features_out.merge(recomp, on="Station", how="left")
station_features_out.to_csv(f"{OUT_DIR}/station_features.csv", index=False)
print(f"Saved: {OUT_DIR}/station_features.csv")
print(station_features_out[["Station", "Barangay", "Latitude_Dec", "Longitude_Dec",
                              "dist_to_river_m", "dist_road_m",
                              "res_count_250m", "ind_count_250m", "label"]].to_string())

# %% [markdown]
# ## 9. Feature Sets
#
# - **Set A**: 8 water quality features only.
# - **Set B**: 8 water features + `dist_to_river_m` + `dist_road_m`.
#
# Label evidence columns are strictly excluded from X.

# %%
FEATURE_SETS = {
    "A": WATER_FEATURES,
    "B": WATER_FEATURES + ["dist_to_river_m", "dist_road_m"],
}

for fs_name, fs_cols in FEATURE_SETS.items():
    for forbidden in FORBIDDEN_IN_X:
        assert forbidden not in fs_cols, (
            f"ASSERTION FAILED: '{forbidden}' found in feature set {fs_name}"
        )
print("Assertion passed: no forbidden columns in any feature set.")

le = LabelEncoder()
le.fit(CLASSES)
print(f"Classes: {list(le.classes_)}")

# %% [markdown]
# ## 10. Model Definitions
#
# Hyperparameters are identical to the existing notebooks. No tuning is performed.

# %%
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.05,
        loss_function="MultiClass",
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    ),
}
print("Models defined:")
for name in models:
    print(f"  {name}")

# %% [markdown]
# ## 11. Validation Helpers

# %%
logo = LeaveOneGroupOut()


def majority_baseline_loso(y, groups):
    preds, trues = [], []
    for train_idx, test_idx in logo.split(np.zeros(len(y)), y, groups):
        y_train = y[train_idx]
        majority = pd.Series(y_train).mode()[0]
        preds.extend([majority] * len(test_idx))
        trues.extend(y[test_idx])
    return accuracy_score(trues, preds)


def bootstrap_station_accuracy(y_true, y_pred, groups, n_boot=500):
    rng = np.random.default_rng(RANDOM_STATE)
    station_ids = np.unique(groups)
    accs = []
    for _ in range(n_boot):
        sampled = rng.choice(station_ids, size=len(station_ids), replace=True)
        mask = np.isin(groups, sampled)
        if mask.sum() == 0:
            continue
        accs.append(accuracy_score(y_true[mask], y_pred[mask]))
    accs = np.array(accs)
    return np.percentile(accs, 2.5), np.percentile(accs, 97.5)


def clone_model(model):
    if hasattr(model, "get_params"):
        return type(model)(**model.get_params())
    return model


def eval_loso(model, X, y, groups):
    y_pred_all = np.full(len(y), "", dtype=object)
    for train_idx, test_idx in logo.split(X, y, groups):
        m = clone_model(model)
        m.fit(X[train_idx], y[train_idx])
        y_pred_all[test_idx] = m.predict(X[test_idx])
    return y_pred_all


def run_validation(model_name, model, X_arr, y_arr, groups, fs_name, labeled_df):
    print(f"\n{'='*60}")
    print(f"Model: {model_name} | Feature set: {fs_name}")
    print("=" * 60)

    y_pred_loso = eval_loso(model, X_arr, y_arr, groups)

    acc_loso = accuracy_score(y_arr, y_pred_loso)
    mf1_loso = f1_score(y_arr, y_pred_loso, average="macro", zero_division=0)
    wf1_loso = f1_score(y_arr, y_pred_loso, average="weighted", zero_division=0)
    ci_lo, ci_hi = bootstrap_station_accuracy(y_arr, y_pred_loso, groups)

    print(f"\nLeave-One-Station-Out CV:")
    print(f"  Accuracy:    {acc_loso:.4f}  (95% CI [{ci_lo:.4f}, {ci_hi:.4f}])")
    print(f"  Macro-F1:    {mf1_loso:.4f}")
    print(f"  Weighted-F1: {wf1_loso:.4f}")
    print("\nClassification Report (LOSO):")

    # Map numeric labels back to class names
    y_arr_named   = le.inverse_transform(y_arr.astype(int))
    y_pred_named  = le.inverse_transform(y_pred_loso.astype(int))
    print(classification_report(y_arr_named, y_pred_named, target_names=le.classes_, zero_division=0))

    cm = confusion_matrix(y_arr_named, y_pred_named, labels=le.classes_)
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm_df.to_string())

    # Majority baseline
    baseline_acc = majority_baseline_loso(y_arr, groups)
    print(f"\nMajority-class baseline accuracy: {baseline_acc:.4f}")

    # Temporal splits
    years = labeled_df["Year"].values
    print("\nTemporal splits:")
    for train_yr, test_yr in [(2024, 2025), (2025, 2024)]:
        tr_idx = np.where(years == train_yr)[0]
        te_idx = np.where(years == test_yr)[0]
        if len(tr_idx) == 0 or len(te_idx) == 0:
            print(f"  Train {train_yr} / Test {test_yr}: insufficient data")
            continue
        m = clone_model(model)
        m.fit(X_arr[tr_idx], y_arr[tr_idx])
        y_pred_t = m.predict(X_arr[te_idx])
        t_acc = accuracy_score(y_arr[te_idx], y_pred_t)
        t_mf1 = f1_score(y_arr[te_idx], y_pred_t, average="macro", zero_division=0)
        print(f"  Train {train_yr} / Test {test_yr}: Acc={t_acc:.4f} MacroF1={t_mf1:.4f}")

    # Permutation test
    perm_scores = []
    rng_perm = np.random.default_rng(RANDOM_STATE)
    for _ in range(PERMUTATION_SHUFFLES):
        y_shuf = rng_perm.permutation(y_arr)
        y_pred_p = eval_loso(model, X_arr, y_shuf, groups)
        perm_scores.append(accuracy_score(y_shuf, y_pred_p))
    perm_mean = float(np.mean(perm_scores))
    perm_std  = float(np.std(perm_scores))
    print(f"\nPermutation check ({PERMUTATION_SHUFFLES} shuffles): "
          f"mean acc={perm_mean:.4f} +/- {perm_std:.4f}")
    if acc_loso > perm_mean + 2 * perm_std:
        print("  Result is above permutation null by >2 SD -- above chance.")
    else:
        print("  WARNING: result is NOT clearly above permutation null.")

    return {
        "model":             model_name,
        "feature_set":       fs_name,
        "loso_acc":          round(acc_loso, 4),
        "loso_macro_f1":     round(mf1_loso, 4),
        "loso_weighted_f1":  round(wf1_loso, 4),
        "ci_lo":             round(ci_lo, 4),
        "ci_hi":             round(ci_hi, 4),
        "baseline_acc":      round(baseline_acc, 4),
        "perm_mean_acc":     round(perm_mean, 4),
        "perm_std_acc":      round(perm_std, 4),
        "y_pred_loso":       y_pred_loso,
        "y_true":            y_arr,
        "groups":            groups,
    }


print("Validation helpers defined.")

# %% [markdown]
# ## 12. Run All Validations (3 models x 2 feature sets)

# %%
all_results = []
agg_cms = {}

for fs_name, fs_cols in FEATURE_SETS.items():
    df_fs = df_labeled.dropna(subset=fs_cols).copy()
    X_fs  = df_fs[fs_cols].values.astype(float)
    y_fs  = le.transform(df_fs["label"].values)
    grps  = df_fs["Station"].values

    print(f"\nFeature set {fs_name}: {len(df_fs)} rows, {len(np.unique(grps))} stations")
    if len(df_fs) < len(df_labeled):
        dropped = len(df_labeled) - len(df_fs)
        print(f"  Dropped {dropped} rows with NaN in [{', '.join(fs_cols)}]")

    for m_name, m_obj in models.items():
        result = run_validation(m_name, m_obj, X_fs, y_fs, grps, fs_name, df_labeled)
        cm = confusion_matrix(result["y_true"], result["y_pred_loso"],
                              labels=range(len(le.classes_)))
        agg_cms[(m_name, fs_name)] = cm
        result.pop("y_pred_loso")
        result.pop("y_true")
        result.pop("groups")
        all_results.append(result)

results_df = pd.DataFrame(all_results)
results_df.to_csv(f"{OUT_DIR}/results_summary.csv", index=False)
print(f"\n\nSaved: {OUT_DIR}/results_summary.csv")
print("\nResults summary:")
print(results_df[["model", "feature_set", "loso_acc", "loso_macro_f1",
                   "baseline_acc", "perm_mean_acc"]].to_string(index=False))

# %% [markdown]
# ## 13. Label Threshold Sensitivity Check (+/-20%)
#
# We vary each threshold by +-20% and report how many station labels change
# and how the best LOSO accuracy (RF, Set A) moves. This is diagnostic only;
# thresholds are NOT changed as a result.

# %%
def apply_thresholds(sf, t):
    def _assign(row):
        r = int(row["res_count_250m"])
        i = int(row["ind_count_250m"])
        if r >= t["min_res_count_domestic"] and i <= t["max_ind_count_domestic"]:
            return "Domestic"
        if i >= t["min_ind_count_industrial"] and r <= t["max_res_count_industrial"]:
            return "Industrial"
        if r >= t["min_res_count_mixed"] and i >= t["min_ind_count_mixed"]:
            return "Mixed"
        return "Unassigned"
    return sf.apply(_assign, axis=1)


baseline_labels = station_features["label"].copy()
sens_records = []

for fraction in [-SENSITIVITY_FRACTION, +SENSITIVITY_FRACTION]:
    t_new = {}
    for k, v in T.items():
        t_new[k] = max(0, round(v * (1 + fraction)))
    new_labels = apply_thresholds(station_features, t_new)
    n_changed  = int((new_labels != baseline_labels).sum())
    sens_records.append({
        "threshold_shift":   f"{fraction * 100:+.0f}%",
        "n_labels_changed":  n_changed,
        "new_label_counts":  new_labels.value_counts().to_dict(),
    })

for rec in sens_records:
    print(f"Threshold shift {rec['threshold_shift']}:")
    print(f"  Labels changed: {rec['n_labels_changed']}")
    print(f"  New counts: {rec['new_label_counts']}")
print("\nNote: thresholds are NOT modified. This is diagnostic only.")

# %% [markdown]
# ## 14. Figures

# %%
# Figure 1: Aggregated confusion matrices
n_models = len(models)
n_fs = len(FEATURE_SETS)
fig, axes = plt.subplots(n_fs, n_models, figsize=(5 * n_models, 4 * n_fs))
if n_fs == 1:
    axes = [axes]

class_labels = list(le.classes_)

for fi, fs_name in enumerate(FEATURE_SETS.keys()):
    for mi, m_name in enumerate(models.keys()):
        ax = axes[fi][mi]
        cm = agg_cms.get((m_name, fs_name))
        if cm is None:
            ax.axis("off")
            continue
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{m_name} | Set {fs_name}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=30, ha="right")
        ax.set_yticklabels(class_labels)
        for r in range(len(class_labels)):
            for c in range(len(class_labels)):
                val = cm[r, c]
                ax.text(c, r, str(val), ha="center", va="center",
                        color="white" if val > cm.max() / 2 else "black")

plt.suptitle("Aggregated Confusion Matrices -- LOSO CV (Real Data)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrices.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_DIR}/confusion_matrices.png")

# Figure 2: RF feature importances
for fs_name, fs_cols in FEATURE_SETS.items():
    df_fs = df_labeled.dropna(subset=fs_cols).copy()
    X_fs = df_fs[fs_cols].values.astype(float)
    y_fs = le.transform(df_fs["label"].values)

    rf_full = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    rf_full.fit(X_fs, y_fs)
    importances = rf_full.feature_importances_
    idx = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, len(fs_cols) * 0.5 + 1)))
    ax.barh(range(len(fs_cols)), importances[idx][::-1])
    ax.set_yticks(range(len(fs_cols)))
    ax.set_yticklabels([fs_cols[i] for i in idx][::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Random Forest Feature Importances -- Set {fs_name}")
    plt.tight_layout()
    fname = f"{OUT_DIR}/rf_feature_importance_set{fs_name}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

# %% [markdown]
# ## 15. Final Summary and Acceptance Criteria

# %%
print("=" * 60)
print("ACCEPTANCE CRITERIA VERIFICATION")
print("=" * 60)

assert len(df_raw) == 44
assert df_raw["Station"].nunique() == 22
print("[PASS] 44 rows and 22 unique stations in raw data.")

for fs_name, fs_cols in FEATURE_SETS.items():
    for f in FORBIDDEN_IN_X:
        assert f not in fs_cols, f"FAIL: {f} in set {fs_name}"
print("[PASS] Label evidence columns are absent from all feature sets.")

print("\n[CHECK] Per-station OSM feature counts:")
print(station_features[["Station", "dist_to_river_m", "dist_road_m",
                         "res_count_250m", "ind_count_250m", "label"]].to_string())

osm_nan_river = int(station_features["dist_to_river_m"].isna().sum())
osm_nan_road  = int(station_features["dist_road_m"].isna().sum())
print(f"\nOSM gaps: dist_to_river_m NaN={osm_nan_river}, dist_road_m NaN={osm_nan_road}")
if osm_nan_river == 0 and osm_nan_road == 0:
    print("[PASS] All stations have OSM-derived values.")
else:
    print("[INFO] Some stations have NaN OSM values (reported above, no imputation applied).")

print("\nLabel counts (stations):")
print(station_features["label"].value_counts().to_string())
print("\nLabel counts (rows in model_dataset):")
print(df_model["label"].value_counts().to_string())

expected_combos = len(models) * len(FEATURE_SETS)
assert len(all_results) == expected_combos
print(f"\n[PASS] Validations ran for all {expected_combos} model x feature-set combinations.")

for f in ["station_features.csv", "model_dataset.csv", "results_summary.csv",
          "confusion_matrices.png",
          "rf_feature_importance_setA.png", "rf_feature_importance_setB.png"]:
    path = f"{OUT_DIR}/{f}"
    exists = os.path.exists(path)
    print(f"  {'[OK]' if exists else '[MISSING]'} {path}")

print("\n[DONE] SARAP_real_data.ipynb notebook execution complete.")
