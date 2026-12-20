"""Section 0. Configuration

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

import os
from pathlib import Path
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---------------- Area-specific settings ----------------
AREA_NAME  = "Tarkwa Area"
AREA_SLUG  = "tarkwa"
RASTER_DIR = "../Geophysics/Layers/"   # folder holding the eight GeoTIFF layers

# Predictor ORDER is authoritative. Files are matched by the
# file-name prefix in front of the "tarkwa" token (case-insensitive), e.g. K_Th_Tarkwa.tif -> "k_th".
PREDICTOR_ORDER = ["AS", "RTE_Inv", "LD", "K", "eTh", "eU", "K_eTh", "eU_eTh"]
RASTER_KEY = {"AS": "as", "RTE_Inv": "rte_inv", "LD": "ld", "K": "k",
              "eTh": "th", "eU": "u", "K_eTh": "k_th", "eU_eTh": "u_th"}

def match_rasters(folder, order, key):
    tifs = [f for f in os.listdir(folder) if f.lower().endswith((".tif", ".tiff"))]
    pref = {}
    for f in tifs:
        low = Path(f).stem.lower(); i = low.find("tarkwa")
        if i > 0:
            pref.setdefault(low[:i].rstrip("_"), []).append(f)
    out = {}
    for p in order:
        hits = pref.get(key[p].lower(), [])
        if len(hits) != 1:
            raise ValueError(f"{p}: prefix '{key[p]}' matched {hits}. Prefixes found: {sorted(pref)}. "
                             f"Folder: {os.path.abspath(folder)}")
        out[p] = hits[0]
    print("Raster-to-predictor mapping (order-safe):")
    for p in order:
        print(f"    {p:<8s} <- {out[p]}")
    return out

RESAMPLE_FACTOR = 1             # 1 = native 100 m grid

# ---- Point sets (supply your own files, not distributed) ----
GEOCHEM_FILE   = "../Points/gold_geochemistry.shp"   # 1,920 geochemical sites, 'Au_ppb' column in ppb
POSITIVE_QUERY = "Au_ppb > 50"      # the 81 gold occurrences
LOW_QUERY      = "Au_ppb <= 50"     # measured gold lows, independent validation only. None to skip
STERILE_FILE   = "../Points/pseudo_absences.shp"   # generated pseudo-absences
STERILE_QUERY  = "Target == 0"  # the 81 generated pseudo-absences (benchmark negatives). None to skip
LABEL_X, LABEL_Y, LABEL_CRS = None, None, None   # only needed if a CSV is used
BOUNDARY_FILE  = None           # optional study-area polygon
BLOCK_SIZE_M   = 3000           # spatial CV block size (study area about 292 km2)
NEG_BUFFER_M   = 500            # exclusion buffer used to generate the pseudo-absences
OUT_DIR        = "../Exports/Tarkwa_OneClass_PU/"
GEOLOGY_FILE   = None          # path to geological-unit polygons, e.g. "../Geology/Tarkwa_geology.shp"
GEOLOGY_FIELD  = "Unit"                          # attribute holding the unit name
LINEAMENT_FILE = None          # optional mapped lineaments / faults (lines)
LD_NAME        = "LD"          # predictor name of lineament density
TARGET_MIN_AREA_KM2 = 0.10     # smallest target kept (10 cells at 100 m)
NEAR_KNOWN_KM  = 1.0           # targets within this distance of an occurrence are "near-known"
LEAD_MODELS    = ["OC-SVM", "Bagging-PU", "MaxEnt", "Isolation Forest", "KNN benchmark", "NB benchmark"]
BASELINE       = "KNN benchmark"   # benchmark drawn as the reference curve in the figures
# ---- Dual-control module ----
CONTROL_GROUPS = {"Structural/magnetic": ["LD", "AS", "RTE_Inv"],
                  "Radiometric/alteration": ["K", "eTh", "eU", "K_eTh", "eU_eTh"]}   # exactly two groups
DUAL_MODEL     = "Bagging-PU"  # model mapped on each predictor group (must be in LEAD_MODELS)
# ---- Benchmark settings, fixed before this analysis by a spatial grid search ----
KNN_PARAMS     = dict(n_neighbors=11, p=1, weights="distance")
NB_PARAMS      = dict(var_smoothing=0.1)

# ---------------- Modelling settings (shared defaults, change only if needed) ----------------
N_FOLDS        = 5          # outer spatial folds (reduced automatically if too few occupied blocks)
N_INNER        = 3          # inner spatial folds for tuning OC-SVM and MaxEnt
N_BG_TRAIN     = 20000      # unlabeled / background cells used to fit PU, MaxEnt and unsupervised models
N_BG_EVAL      = 20000      # disjoint random area sample used to rank held-out occurrences
#OCSVM_NU       = [0.05, 0.1, 0.2, 0.3, 0.5]
#OCSVM_GAMMA    = [0.03, 0.1, 0.3, 1.0, 3.0]   # gamma = value / number of features
OCSVM_NU       = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
OCSVM_GAMMA    = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]   # gamma = value / number of features
OCSVM_PCA_VAR  = None       # e.g. 0.95 to run OC-SVM on principal components (useful with many layers)
GMM_MAX_COMPONENTS = 3
PU_BAGS        = 200        # bags for Bagging-PU
EN_UNLABELED   = 5000       # unlabeled cells for the Elkan-Noto classifier
MAXENT_BG      = 10000      # background points for MaxEnt
#MAXENT_BETA    = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
MAXENT_BETA    = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MAXENT_FEATURES = ["linear", "quadratic", "hinge"]
N_BOOT         = 2000       # block-bootstrap replicates
CLASS_BREAKS   = [0.60, 0.80, 0.90, 0.95]  # area percentiles separating VL, L, M, H, VH (60/20/10/5/5 % of area)
AGREE_TOP      = 0.90       # agreement map counts methods placing a cell in the top 10 % of the area
PI_BG          = 5000       # area cells used in permutation importance
PI_REPEATS     = 10
CHUNK          = 250000     # cells per prediction chunk (lower it if memory is short)
CMAP           = "Spectral_r"   # map colour scale. Use "Greys" for fully monochrome maps
FIG_DPI        = 300
RANDOM_STATE   = 42
# ---------------- Target extraction and characterisation ----------------
TARGET_MAP     = "Consensus"   # map used for classes, characterisation and targets (any model name or "Consensus")
TARGET_MIN_PCT = 0.90          # targets = connected cells in the top 10 % of the area
HIGH_LD_PCT    = 0.75          # "high lineament density" = LD in the top 25 % of the area
LINEAMENT_BUFFER_M = 250       # reports the share of each target within this distance of a mapped lineament
BLOCK_SENS_FACTORS = [0.5, 2.0]   # block sizes (x BLOCK_SIZE_M) for the sensitivity test
GEO_CMAP       = "tab20"       # colours for geological units on the target map (use "Greys" for monochrome)

# Geology settings (classified raster with its .vat.dbf attribute table beside it)
GEOLOGY_FILE   = "../Geology/Geology_Tarkwa.tif"
GEOLOGY_FIELD  = "GEO_SYMBOL"   # field in the raster attribute table holding the unit codes
# Display names for the unit codes. CONFIRM against the legend of your geological map.
GEOLOGY_LABELS = {"tab": "Banket (tab)", "tak": "Kawere (tak)", "tah": "Huni (tah)",
                  "tat": "Tarkwa Phyllite (tat)", "tadg": "Dolerite and gabbro sills (tadg)",
                  "bvm": "Birimian metavolcanics (bvm)"}


## For a vector
#GEOLOGY_FILE  = "../Geology/Geology_Tarkwa.shp"
#GEOLOGY_FIELD = "GEO_SYMBOL"

# ---------------- Settings read from the .env file ----------------
# Any setting above can be overridden by a line of the same name in .env.
from aux_func import apply_env_overrides
apply_env_overrides(globals())

PREDICTORS = match_rasters(RASTER_DIR, PREDICTOR_ORDER, RASTER_KEY)
if GEOLOGY_FILE:
    print("Geology file found:", Path(GEOLOGY_FILE).exists(),
          "| attribute table found:", Path(str(GEOLOGY_FILE) + ".vat.dbf").exists())
