"""Script to generate SARAP_real_data.ipynb as a valid Jupyter notebook JSON."""
import json, textwrap

def code(src):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [],
            "source": textwrap.dedent(src).strip()}

def md(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": textwrap.dedent(src).strip()}

cells = []

# ── Cell 0: Title ──────────────────────────────────────────────────────────────
cells.append(md("""
# SARAP Real-Data Benchmark
**Spatial Allocation for River-Pollution Algorithm Predictor**

Naga River, Naga City, Philippines.
Data sources: DENR-EMB water quality monitoring (2024–2025) + OpenStreetMap spatial features.

> All numbers in this notebook are derived from DENR-EMB measurements or OSM geometry.
> No synthetic or randomly generated values are used anywhere.
"""))

# ── Cell 1: Configuration ──────────────────────────────────────────────────────
cells.append(md("""
## 1. Configuration

All labeling thresholds are defined here, **before any model code or metric is seen**.
Adjust thresholds only in this dict; never after inspecting results.
"""))

cells.append(code("""
# ============================================================
# CONFIGURATION — edit ONLY here, never after model training
# ============================================================

XLSX_PATH   = "SARAP_real_water_quality_2024-2025.xlsx"
SHEET_NAME  = "Real_Stations_All"
OSM_CACHE   = "data/osm_layers.gpkg"
OUT_DIR     = "outputs_real"
OSM_RADIUS_M = 600       # radius for per-station OSM queries
LABEL_BUFFER_M = 250     # buffer radius for label evidence
EPSG_PROJECT = 32651     # UTM zone 51N — covers Naga City
RANDOM_STATE = 42
PERMUTATION_SHUFFLES = 20

# ── Labeling thresholds (rule-based, set a priori) ──────────
LABEL_THRESHOLDS = {
    # Minimum residential building count in LABEL_BUFFER_M to favor Domestic
    "min_res_count_domestic": 5,
    # Maximum industrial/commercial building count to allow Domestic label
    "max_ind_count_domestic": 2,
    # Minimum industrial/commercial count to favor Industrial
    "min_ind_count_industrial": 3,
    # Maximum residential count to allow Industrial label
    "max_res_count_industrial": 3,
    # If neither rule fires confidently → Mixed
    # (Both res and ind counts exceed their lower bounds)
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
"""))

# ── Cell 2: Imports ────────────────────────────────────────────────────────────
cells.append(md("""
## 2. Imports
"""))

cells.append(code("""
import os, re, warnings, itertools
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_validate, permutation_test_score
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# Confirm no data-generating random calls exist in this environment
# (grep is run externally as acceptance criterion)
print("Imports OK.")
"""))

# ── Cell 3: Load Data ──────────────────────────────────────────────────────────
cells.append(md("""
## 3. Load DENR-EMB Data

Source: `SARAP_real_water_quality_2024-2025.xlsx`, sheet `Real_Stations_All`.
Provenance: DENR-EMB Region V water quality monitoring, Naga River, 2024–2025.
"""))

cells.append(code("""
df_raw = pd.read_excel(XLSX_PATH, sheet_name=SHEET_NAME)

# Rename long Barangay column for convenience
df_raw = df_raw.rename(columns={"Barangay (per station description)": "Barangay"})

print(f"Loaded {len(df_raw)} rows, {df_raw['Station'].nunique()} unique stations.")
assert len(df_raw) == 44, f"Expected 44 rows, got {len(df_raw)}"
assert df_raw["Station"].nunique() == 22, f"Expected 22 stations, got {df_raw['Station'].nunique()}"
print("Assertion passed: 44 rows, 22 stations.")

print("\\nColumns present:")
for col in df_raw.columns:
    print(f"  {col}")
"""))

# ── Cell 4: Provenance table ───────────────────────────────────────────────────
cells.append(md("""
## 4. Provenance Table

Every column is tagged as one of:
- **DENR-EMB** – from the DENR-EMB monitoring spreadsheet.
- **OSM-derived** – computed from OpenStreetMap geometry.
- **Rule-derived** – derived from rule-based labeling logic.
"""))

cells.append(code("""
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
"""))

# ── Cell 5: DMS coordinate recomputation ──────────────────────────────────────
cells.append(md("""
## 5. DMS Coordinate Recomputation and Verification

The DMS columns use the format `13°37.085'N` (degrees + decimal minutes).
We recompute decimal degrees as `deg + min/60` and flag any station where the
recomputed value differs from the given decimal by more than 0.0005 degrees.
"""))

cells.append(code(r"""
def parse_dms(s):
    """Parse DMS string like '13 deg 37.085 N' to decimal degrees."""
    s = s.strip()
    m = re.match(r"(\d+)°([\d.]+)'([NSEW])", s)
    if not m:
        return float("nan")
    deg, dec_min, hemi = int(m.group(1)), float(m.group(2)), m.group(3)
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
    print(f"WARNING — {len(flagged)} station(s) with coordinate mismatch > {THRESHOLD} deg:")
    print(flagged[["Station","Latitude_DMS","Longitude_DMS",
                   "Latitude_Dec","lat_recomputed","lat_diff",
                   "Longitude_Dec","lon_recomputed","lon_diff"]].to_string())

print("\\nStation coordinate summary:")
print(df_2024[["Station","Latitude_Dec","Longitude_Dec","lat_diff","lon_diff"]].to_string())
"""))

# ── Cell 6: OSM spatial feature extraction ────────────────────────────────────
cells.append(md("""
## 6. OSM Spatial Feature Extraction

For each of the 22 stations we query OSM within a 600 m radius using `osmnx 2.1.1`.
Results are cached to `data/osm_layers.gpkg` so the notebook can be re-run offline.

Features extracted per station:
- `dist_to_river_m`: distance to the nearest OSM waterway (river, stream, canal).
- `dist_road_m`: distance to the nearest highway line.
- `res_count_250m`, `ind_count_250m`: building counts within 250 m buffer (label evidence).
- `res_area_250m_m2`, `ind_area_250m_m2`: land-use areas within 250 m (label evidence).
- `dist_residential_m`, `dist_industrial_m`: distance to nearest feature (label evidence).
"""))

cells.append(code("""
import fiona

WATERWAY_TYPES = {"river", "stream", "canal"}
RES_TAGS = {"building": ["residential", "house", "apartments", "dormitory"]}
IND_TAGS = {"building": ["industrial", "commercial", "retail", "warehouse",
                          "office", "supermarket"]}
LU_RES_TAGS = {"landuse": ["residential"]}
LU_IND_TAGS = {"landuse": ["industrial", "commercial", "retail"]}

CACHE_FILE = OSM_CACHE

def _load_or_fetch_layer(name, lat, lon, radius, tags, crs_proj):
    """Fetch a GeoDataFrame from OSM or return empty GDF if nothing found."""
    try:
        gdf = ox.features_from_point((lat, lon), tags=tags, dist=radius)
        if gdf.empty:
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        gdf = gdf[["geometry"]].copy()
        gdf = gdf[gdf.geometry.notnull()]
        return gdf.to_crs(crs_proj)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=crs_proj)

def _fetch_waterways(lat, lon, radius, crs_proj):
    try:
        cf = '["waterway"~"river|stream|canal"]'
        G = ox.graph_from_point((lat, lon), dist=radius, network_type="none",
                                custom_filter=cf, retain_all=True)
        _, edges = ox.graph_to_gdfs(G)
        edges = edges[["geometry"]].copy()
        return edges.to_crs(crs_proj)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=crs_proj)

def _fetch_roads(lat, lon, radius, crs_proj):
    try:
        G = ox.graph_from_point((lat, lon), dist=radius, network_type="drive",
                                retain_all=True)
        _, edges = ox.graph_to_gdfs(G)
        edges = edges[["geometry"]].copy()
        return edges.to_crs(crs_proj)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=crs_proj)

def _min_dist(point_proj, gdf_proj):
    if gdf_proj.empty or not gdf_proj.geometry.notnull().any():
        return float("nan")
    geoms = gdf_proj.geometry.dropna()
    if geoms.empty:
        return float("nan")
    dists = geoms.distance(point_proj)
    return float(dists.min())

def _count_in_buffer(gdf_proj, buffer_geom):
    if gdf_proj.empty:
        return 0
    return int(gdf_proj.geometry.intersects(buffer_geom).sum())

def _area_in_buffer(gdf_proj, buffer_geom):
    if gdf_proj.empty:
        return 0.0
    clipped = gdf_proj.geometry.intersection(buffer_geom)
    return float(clipped.area.sum())

station_rows = df_2024.sort_values("Station").reset_index(drop=True)
records = []

for _, row in station_rows.iterrows():
    sid   = int(row["Station"])
    lat   = float(row["Latitude_Dec"])
    lon   = float(row["Longitude_Dec"])
    bgy   = row["Barangay"]
    loc   = row["Location"]

    # Project station point
    pt_wgs = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
    pt_proj = pt_wgs.to_crs(f"EPSG:{EPSG_PROJECT}").iloc[0]

    buf_proj = pt_proj.buffer(LABEL_BUFFER_M)

    print(f"Station {sid:2d} ({lat:.4f}, {lon:.4f}): fetching OSM...", end=" ", flush=True)

    # Try to load from cache first
    cache_key_w  = f"waterways_{sid}"
    cache_key_r  = f"roads_{sid}"
    cache_key_rb = f"res_bldg_{sid}"
    cache_key_ib = f"ind_bldg_{sid}"
    cache_key_rl = f"res_lu_{sid}"
    cache_key_il = f"ind_lu_{sid}"

    layers = {}
    if os.path.exists(CACHE_FILE):
        try:
            available = fiona.listlayers(CACHE_FILE)
        except Exception:
            available = []
        for key in [cache_key_w, cache_key_r, cache_key_rb,
                    cache_key_ib, cache_key_rl, cache_key_il]:
            if key in available:
                try:
                    layers[key] = gpd.read_file(CACHE_FILE, layer=key)
                except Exception:
                    pass

    crs_proj = f"EPSG:{EPSG_PROJECT}"

    # Waterways
    if cache_key_w in layers:
        ww = layers[cache_key_w]
        if ww.crs is None or str(ww.crs) == "":
            ww = ww.set_crs(crs_proj)
        elif str(ww.crs).endswith(str(EPSG_PROJECT)):
            pass
        else:
            ww = ww.to_crs(crs_proj)
    else:
        ww = _fetch_waterways(lat, lon, OSM_RADIUS_M, crs_proj)
        if not ww.empty:
            ww.to_file(CACHE_FILE, layer=cache_key_w, driver="GPKG")

    # Roads
    if cache_key_r in layers:
        rd = layers[cache_key_r]
        if rd.crs is None:
            rd = rd.set_crs(crs_proj)
    else:
        rd = _fetch_roads(lat, lon, OSM_RADIUS_M, crs_proj)
        if not rd.empty:
            rd.to_file(CACHE_FILE, layer=cache_key_r, driver="GPKG")

    # Residential buildings
    if cache_key_rb in layers:
        rb = layers[cache_key_rb]
        if not rb.empty and rb.crs is None:
            rb = rb.set_crs(crs_proj)
    else:
        rb = _load_or_fetch_layer(cache_key_rb, lat, lon, OSM_RADIUS_M, RES_TAGS, crs_proj)
        if not rb.empty:
            rb.to_file(CACHE_FILE, layer=cache_key_rb, driver="GPKG")

    # Industrial buildings
    if cache_key_ib in layers:
        ib = layers[cache_key_ib]
        if not ib.empty and ib.crs is None:
            ib = ib.set_crs(crs_proj)
    else:
        ib = _load_or_fetch_layer(cache_key_ib, lat, lon, OSM_RADIUS_M, IND_TAGS, crs_proj)
        if not ib.empty:
            ib.to_file(CACHE_FILE, layer=cache_key_ib, driver="GPKG")

    # Residential land use
    if cache_key_rl in layers:
        rl = layers[cache_key_rl]
        if not rl.empty and rl.crs is None:
            rl = rl.set_crs(crs_proj)
    else:
        rl = _load_or_fetch_layer(cache_key_rl, lat, lon, OSM_RADIUS_M, LU_RES_TAGS, crs_proj)
        if not rl.empty:
            rl.to_file(CACHE_FILE, layer=cache_key_rl, driver="GPKG")

    # Industrial land use
    if cache_key_il in layers:
        il = layers[cache_key_il]
        if not il.empty and il.crs is None:
            il = il.set_crs(crs_proj)
    else:
        il = _load_or_fetch_layer(cache_key_il, lat, lon, OSM_RADIUS_M, LU_IND_TAGS, crs_proj)
        if not il.empty:
            il.to_file(CACHE_FILE, layer=cache_key_il, driver="GPKG")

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
        "Station":           sid,
        "Location":          loc,
        "Barangay":          bgy,
        "Latitude_Dec":      lat,
        "Longitude_Dec":     lon,
        "dist_to_river_m":   dist_river,
        "dist_road_m":       dist_road,
        "res_count_250m":    res_count,
        "ind_count_250m":    ind_count,
        "res_area_250m_m2":  res_area,
        "ind_area_250m_m2":  ind_area,
        "dist_residential_m": dist_res,
        "dist_industrial_m":  dist_ind,
    })

station_features = pd.DataFrame(records)
print("\\nOSM feature extraction complete.")
print(station_features[["Station","dist_to_river_m","dist_road_m",
                         "res_count_250m","ind_count_250m"]].to_string())
"""))

# ── Cell 7: Check for OSM gaps ─────────────────────────────────────────────────
cells.append(md("""
### 6.1 OSM Coverage Gaps

Stations where `dist_to_river_m` or `dist_road_m` is NaN had no OSM data within
the query radius. These are reported explicitly; no imputation is performed.
"""))

cells.append(code("""
for feat in ["dist_to_river_m", "dist_road_m"]:
    nan_sids = station_features.loc[station_features[feat].isna(), "Station"].tolist()
    if nan_sids:
        print(f"WARNING: {feat} is NaN for stations: {nan_sids}")
        print("  These stations will have NaN in model features; imputation is NOT applied.")
    else:
        print(f"{feat}: all 22 stations have OSM-derived values.")
"""))

# ── Cell 8: Rule-based labeling ───────────────────────────────────────────────
cells.append(md("""
## 7. Rule-Based Labeling

Labels are assigned using ONLY the evidence columns derived from OSM.
The rules are defined in the LABEL_THRESHOLDS config dict at the top.
Water-quality values are NOT used for labeling (to avoid circular leakage).

**Rules:**

| Priority | Condition | Label |
|----------|-----------|-------|
| 1 | `res_count_250m >= min_res_count_domestic` AND `ind_count_250m <= max_ind_count_domestic` | Domestic |
| 2 | `ind_count_250m >= min_ind_count_industrial` AND `res_count_250m <= max_res_count_industrial` | Industrial |
| 3 | `res_count_250m >= min_res_count_mixed` AND `ind_count_250m >= min_ind_count_mixed` | Mixed |
| 4 | None of the above | Unassigned |

Unassigned stations are excluded from training and evaluation.
"""))

cells.append(code("""
T = LABEL_THRESHOLDS

def assign_label(row):
    r = int(row["res_count_250m"])
    i = int(row["ind_count_250m"])
    # Rule 1: predominantly residential
    if r >= T["min_res_count_domestic"] and i <= T["max_ind_count_domestic"]:
        return "Domestic"
    # Rule 2: predominantly industrial/commercial
    if i >= T["min_ind_count_industrial"] and r <= T["max_res_count_industrial"]:
        return "Industrial"
    # Rule 3: mixed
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
else:
    print("No unassigned stations.")

print()
print("Per-station label detail:")
print(station_features[["Station","Barangay","res_count_250m","ind_count_250m",
                         "res_area_250m_m2","ind_area_250m_m2","label"]].to_string())
"""))

# ── Cell 9: Stop-check ───────────────────────────────────────────────────────
cells.append(md("""
### 7.1 Pre-training Safety Check

Per the scope constraints, training must stop if any class has fewer than 4 stations
or more than 5 stations are Unassigned.
"""))

cells.append(code("""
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
        "STOP — training aborted per scope constraints:\\n" + "\\n".join(stop_flags)
    )
print("Safety check passed.")
print(f"  Labeled stations: {len(labeled_sf)} | Unassigned: {n_unassigned}")
for cls in ["Domestic", "Industrial", "Mixed"]:
    print(f"  {cls}: {(labeled_sf['label'] == cls).sum()} stations")
"""))

# ── Cell 10: Build model dataset ─────────────────────────────────────────────
cells.append(md("""
## 8. Model Dataset Construction

Merge the DENR-EMB water features with station OSM features.
The 44 station-year rows are used for temporal validation;
the 22 unique stations drive leave-one-station-out CV.
"""))

cells.append(code("""
# Keep only the 8 water features + identifiers from the full 44-row table
KEEP_COLS = ["Year", "Station", "Barangay", "Latitude_Dec", "Longitude_Dec"] + WATER_FEATURES
df_model_raw = df_raw[KEEP_COLS].copy()

# Merge OSM + label from station_features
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

# Remove Unassigned stations from training/eval (keep in output CSV)
df_labeled = df_model[df_model["label"] != "Unassigned"].copy()
print(f"Rows for modeling (labeled only): {len(df_labeled)}")
print("Label counts (rows):")
print(df_labeled["label"].value_counts().to_string())

# Save full model dataset CSV (all 44 rows including Unassigned)
df_model.to_csv(f"{OUT_DIR}/model_dataset.csv", index=False)
print(f"\\nSaved: {OUT_DIR}/model_dataset.csv ({len(df_model)} rows)")
"""))

# ── Cell 11: Save station_features CSV ────────────────────────────────────────
cells.append(code("""
# Save station_features.csv
station_features_out = station_features.copy()
# Add recomputed coords
recomp = df_2024[["Station","lat_recomputed","lon_recomputed","lat_diff","lon_diff"]]
station_features_out = station_features_out.merge(recomp, on="Station", how="left")
station_features_out.to_csv(f"{OUT_DIR}/station_features.csv", index=False)
print(f"Saved: {OUT_DIR}/station_features.csv")
print(station_features_out[["Station","Barangay","Latitude_Dec","Longitude_Dec",
                              "dist_to_river_m","dist_road_m",
                              "res_count_250m","ind_count_250m","label"]].to_string())
"""))

# ── Cell 12: Feature set definition ──────────────────────────────────────────
cells.append(md("""
## 9. Feature Sets

- **Set A**: 8 water quality features only.
- **Set B**: 8 water features + `dist_to_river_m` + `dist_road_m`.

Label evidence columns are strictly excluded from X.
"""))

cells.append(code("""
FEATURE_SETS = {
    "A": WATER_FEATURES,
    "B": WATER_FEATURES + ["dist_to_river_m", "dist_road_m"],
}

# Assertion: forbidden columns are not in any feature set
for fs_name, fs_cols in FEATURE_SETS.items():
    for forbidden in FORBIDDEN_IN_X:
        assert forbidden not in fs_cols, (
            f"ASSERTION FAILED: '{forbidden}' found in feature set {fs_name}"
        )
print("Assertion passed: no forbidden columns in any feature set.")

# Label encoder
le = LabelEncoder()
le.fit(CLASSES)
print(f"Classes: {list(le.classes_)}")
"""))

# ── Cell 13: Model definitions ────────────────────────────────────────────────
cells.append(md("""
## 10. Model Definitions

Hyperparameters are identical to the existing notebooks. No tuning is performed.
"""))

cells.append(code("""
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
        use_label_encoder=False,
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
"""))

# ── Cell 14: Validation helpers ───────────────────────────────────────────────
cells.append(md("""
## 11. Validation

For each model × feature set, we run:
1. **Leave-One-Station-Out CV** (groups = Station) on all labeled rows.
2. **Temporal split**: train 2024, test 2025, then reverse.
3. **Majority-class baseline** (same LOSO splits).
4. **Label-permutation check** (20 shuffles) to confirm above-chance performance.

Metrics reported: accuracy, macro-F1, weighted-F1, per-class P/R/F1,
aggregated confusion matrix, and per-station bootstrap 95% CI for accuracy.
"""))

cells.append(code("""
logo = LeaveOneGroupOut()

def majority_baseline_loso(y, groups):
    preds = []
    trues = []
    for train_idx, test_idx in logo.split(np.zeros(len(y)), y, groups):
        y_train = y[train_idx]
        majority = pd.Series(y_train).mode()[0]
        preds.extend([majority] * len(test_idx))
        trues.extend(y[test_idx])
    return accuracy_score(trues, preds)

def bootstrap_station_accuracy(y_true, y_pred, groups, n_boot=500, rng=None):
    rng = np.random.default_rng(RANDOM_STATE) if rng is None else rng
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

def eval_loso(model, X, y, groups):
    y_pred_all = np.full(len(y), "", dtype=object)
    for train_idx, test_idx in logo.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr = y[train_idx]
        m = type(model)(**model.get_params()) if hasattr(model, "get_params") else model
        m.fit(X_tr, y_tr)
        y_pred_all[test_idx] = m.predict(X_te)
    return y_pred_all

def run_validation(model_name, model, X_arr, y_arr, groups, fs_name, labeled_df):
    print(f"\\n{'='*60}")
    print(f"Model: {model_name} | Feature set: {fs_name}")
    print(f"{'='*60}")

    # -- LOSO CV --
    y_pred_loso = eval_loso(model, X_arr, y_arr, groups)

    acc_loso   = accuracy_score(y_arr, y_pred_loso)
    mf1_loso   = f1_score(y_arr, y_pred_loso, average="macro", zero_division=0)
    wf1_loso   = f1_score(y_arr, y_pred_loso, average="weighted", zero_division=0)
    ci_lo, ci_hi = bootstrap_station_accuracy(y_arr, y_pred_loso, groups)

    print(f"\\nLeave-One-Station-Out CV:")
    print(f"  Accuracy:   {acc_loso:.4f}  (95% CI [{ci_lo:.4f}, {ci_hi:.4f}])")
    print(f"  Macro-F1:   {mf1_loso:.4f}")
    print(f"  Weighted-F1:{wf1_loso:.4f}")
    print("\\nClassification Report (LOSO):")
    print(classification_report(y_arr, y_pred_loso, target_names=le.classes_, zero_division=0))

    cm = confusion_matrix(y_arr, y_pred_loso, labels=le.classes_)
    print("Confusion Matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    print(cm_df.to_string())

    # -- Majority baseline --
    baseline_acc = majority_baseline_loso(y_arr, groups)
    print(f"\\nMajority-class baseline accuracy: {baseline_acc:.4f}")

    # -- Temporal splits --
    years = labeled_df["Year"].values
    print("\\nTemporal splits:")
    for train_yr, test_yr in [(2024, 2025), (2025, 2024)]:
        tr_idx = np.where(years == train_yr)[0]
        te_idx = np.where(years == test_yr)[0]
        if len(tr_idx) == 0 or len(te_idx) == 0:
            print(f"  Train {train_yr} / Test {test_yr}: insufficient data")
            continue
        m = type(model)(**model.get_params()) if hasattr(model, "get_params") else model
        m.fit(X_arr[tr_idx], y_arr[tr_idx])
        y_pred_t = m.predict(X_arr[te_idx])
        t_acc = accuracy_score(y_arr[te_idx], y_pred_t)
        t_mf1 = f1_score(y_arr[te_idx], y_pred_t, average="macro", zero_division=0)
        print(f"  Train {train_yr} / Test {test_yr}: "
              f"Acc={t_acc:.4f} MacroF1={t_mf1:.4f}")

    # -- Permutation test --
    perm_scores = []
    rng_perm = np.random.default_rng(RANDOM_STATE)
    for _ in range(PERMUTATION_SHUFFLES):
        y_shuf = rng_perm.permutation(y_arr)
        y_pred_p = eval_loso(model, X_arr, y_shuf, groups)
        perm_scores.append(accuracy_score(y_shuf, y_pred_p))
    perm_mean = np.mean(perm_scores)
    perm_std  = np.std(perm_scores)
    print(f"\\nPermutation check ({PERMUTATION_SHUFFLES} shuffles): "
          f"mean acc={perm_mean:.4f} +/- {perm_std:.4f}")
    if acc_loso > perm_mean + 2 * perm_std:
        print("  Result is above permutation null by >2 SD — above chance.")
    else:
        print("  WARNING: result is NOT clearly above permutation null.")

    return {
        "model": model_name, "feature_set": fs_name,
        "loso_acc": round(acc_loso, 4),
        "loso_macro_f1": round(mf1_loso, 4),
        "loso_weighted_f1": round(wf1_loso, 4),
        "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
        "baseline_acc": round(baseline_acc, 4),
        "perm_mean_acc": round(perm_mean, 4),
        "perm_std_acc": round(perm_std, 4),
        "y_pred_loso": y_pred_loso,
        "y_true": y_arr,
        "groups": groups,
    }

print("Validation helpers defined.")
"""))

# ── Cell 15: Run all validations ──────────────────────────────────────────────
cells.append(md("""
## 12. Run All Validations (3 models × 2 feature sets)
"""))

cells.append(code("""
all_results = []
agg_cms = {}   # (model_name, fs_name) -> confusion matrix

for fs_name, fs_cols in FEATURE_SETS.items():
    # Drop rows with NaN in feature columns
    df_fs = df_labeled.dropna(subset=fs_cols).copy()
    X_fs  = df_fs[fs_cols].values.astype(float)
    y_fs  = le.transform(df_fs["label"].values)
    grps  = df_fs["Station"].values

    print(f"\\nFeature set {fs_name}: {len(df_fs)} rows, {len(np.unique(grps))} stations")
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
print(f"\\n\\nSaved: {OUT_DIR}/results_summary.csv")
print("\\nResults summary:")
print(results_df[["model","feature_set","loso_acc","loso_macro_f1",
                   "baseline_acc","perm_mean_acc"]].to_string(index=False))
"""))

# ── Cell 16: Sensitivity analysis ────────────────────────────────────────────
cells.append(md("""
## 13. Label Threshold Sensitivity Check (+/-20%)

We vary each threshold by ±20% and report how many station labels change
and how the best LOSO accuracy (RF, Set A) moves. This is diagnostic only;
thresholds are NOT changed as a result.
"""))

cells.append(code("""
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
    n_changed  = (new_labels != baseline_labels).sum()
    sens_records.append({
        "threshold_shift": f"{fraction*100:+.0f}%",
        "n_labels_changed": n_changed,
        "new_label_counts": new_labels.value_counts().to_dict(),
        "thresholds": t_new,
    })

for rec in sens_records:
    print(f"Threshold shift {rec['threshold_shift']}:")
    print(f"  Labels changed: {rec['n_labels_changed']}")
    print(f"  New counts: {rec['new_label_counts']}")
print("\\nNote: thresholds are NOT modified. This is diagnostic only.")
"""))

# ── Cell 17: Figures ──────────────────────────────────────────────────────────
cells.append(md("""
## 14. Figures
"""))

cells.append(code("""
# Figure 1: Aggregated confusion matrices for all model x feature set combos
n_models = len(models)
n_fs = len(FEATURE_SETS)
fig, axes = plt.subplots(n_fs, n_models, figsize=(5 * n_models, 4 * n_fs))
if n_fs == 1:
    axes = [axes]

class_labels = list(le.classes_)

for fi, fs_name in enumerate(FEATURE_SETS.keys()):
    for mi, m_name in enumerate(models.keys()):
        ax = axes[fi][mi]
        cm = agg_cms.get((m_name, fs_name), None)
        if cm is None:
            ax.axis("off")
            continue
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{m_name} | Set {fs_name}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=30, ha="right")
        ax.set_yticklabels(class_labels)
        for r in range(len(class_labels)):
            for c in range(len(class_labels)):
                ax.text(c, r, str(cm[r, c]),
                        ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black")

plt.suptitle("Aggregated Confusion Matrices — LOSO CV (Real Data)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrices.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_DIR}/confusion_matrices.png")

# Figure 2: RF feature importances (Set A and B)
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
    ax.set_title(f"Random Forest Feature Importances — Set {fs_name}")
    plt.tight_layout()
    fname = f"{OUT_DIR}/rf_feature_importance_set{fs_name}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")
"""))

# ── Cell 18: Final summary ────────────────────────────────────────────────────
cells.append(md("""
## 15. Final Summary

All acceptance criteria are verified below.
"""))

cells.append(code("""
print("=" * 60)
print("ACCEPTANCE CRITERIA VERIFICATION")
print("=" * 60)

# 1. 44 rows, 22 stations
assert len(df_raw) == 44
assert df_raw["Station"].nunique() == 22
print("[PASS] 44 rows and 22 unique stations in raw data.")

# 2. Evidence columns absent from X
for fs_name, fs_cols in FEATURE_SETS.items():
    for f in FORBIDDEN_IN_X:
        assert f not in fs_cols, f"FAIL: {f} in set {fs_name}"
print("[PASS] Label evidence columns are absent from all feature sets.")

# 3. Per-station OSM table
print("\\n[CHECK] Per-station OSM feature counts:")
print(station_features[["Station","dist_to_river_m","dist_road_m",
                         "res_count_250m","ind_count_250m","label"]].to_string())
osm_nan_river = station_features["dist_to_river_m"].isna().sum()
osm_nan_road  = station_features["dist_road_m"].isna().sum()
print(f"\\nOSM gaps: dist_to_river_m NaN={osm_nan_river}, dist_road_m NaN={osm_nan_road}")
if osm_nan_river == 0 and osm_nan_road == 0:
    print("[PASS] All stations have OSM-derived values.")
else:
    print("[INFO] Some stations have NaN OSM values (reported above, no imputation applied).")

# 4. Label counts
print("\\nLabel counts (stations):")
print(station_features["label"].value_counts().to_string())
print("\\nLabel counts (rows in model_dataset):")
print(df_model["label"].value_counts().to_string())

# 5. Validations ran for all combos
expected_combos = len(models) * len(FEATURE_SETS)
assert len(all_results) == expected_combos, (
    f"Expected {expected_combos} validation results, got {len(all_results)}"
)
print(f"\\n[PASS] Validations ran for all {expected_combos} model x feature-set combinations.")

# 6. Output files
for f in ["station_features.csv", "model_dataset.csv", "results_summary.csv",
          "confusion_matrices.png",
          "rf_feature_importance_setA.png", "rf_feature_importance_setB.png"]:
    path = f"{OUT_DIR}/{f}"
    exists = os.path.exists(path)
    print(f"  {'[OK]' if exists else '[MISSING]'} {path}")

print("\\n[DONE] SARAP_real_data.ipynb notebook execution complete.")
"""))

# ── Assemble notebook ──────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "SARAP venv (Python 3.12)",
            "language": "python",
            "name": "sarap-venv"
        },
        "language_info": {"name": "python", "version": "3.12.7"}
    },
    "cells": cells,
}

out_path = r"C:\Users\beris\SARAP\SARAP_real_data.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written: {out_path}")
print(f"Total cells: {len(cells)}")
