"""
aux_func.py
===========
Support functions for the Tarkwa one-class and positive-unlabelled prospectivity workflow.

* get_config() and apply_env_overrides() read the .env file and pass its settings to the workflow.
* display() prints tables when the workflow runs as a script instead of in Jupyter.
* summary_statistics() writes distributional summaries of the eight evidential layers.
* compare_to_published() checks a finished run against the values reported in the manuscript.
* make_synthetic() writes a small synthetic dataset in the input formats the workflow expects.

None of these functions changes the analysis. The analysis itself is in workflow/s00 to s29.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd

ENV_PATH = ".env"          # set by tarkwa_mpm.run(env=...)
HERE = Path(__file__).resolve().parent


# =============================================================================
# 1. CONFIGURATION FROM .env
# =============================================================================
def _parse(value: str):
    """Turn a .env string into a Python value. Numbers, lists, dicts, True/False and None are
    evaluated literally. Anything else (paths, queries) is kept as a string."""
    v = value.strip()
    if v == "":
        return None
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def get_config(env_path: str | None = None) -> dict:
    """Read the .env file and return its settings as a dictionary of Python values."""
    import dotenv
    path = env_path or ENV_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Copy .env.example to .env and edit the paths before running.")
    return {k: _parse(v) for k, v in dotenv.dotenv_values(path).items() if v is not None}


def apply_env_overrides(ns: dict, env_path: str | None = None) -> dict:
    """Override the defaults set in workflow/s00_configuration.py with the values in .env.
    Only names that s00 already defines can be overridden, so a misspelt key is reported
    instead of being ignored."""
    cfg = get_config(env_path)
    unknown = [k for k in cfg if k not in ns]
    if unknown:
        raise KeyError(f"Unknown setting(s) in {env_path or ENV_PATH}: {unknown}. "
                       "Use the names defined in workflow/s00_configuration.py.")
    ns.update(cfg)
    print(f"Settings read from {env_path or ENV_PATH}: {', '.join(cfg)}")
    return cfg


# =============================================================================
# 2. DISPLAY OUTSIDE JUPYTER
# =============================================================================
def display(obj):
    """Stand-in for IPython's display() when the workflow runs as a script."""
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display as _d
            return _d(obj)
    except ImportError:
        pass
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print(obj.to_string())
    else:
        print(obj)


# =============================================================================
# 3. SUMMARY STATISTICS OF THE EVIDENTIAL LAYERS (no confidential values)
# =============================================================================
def summary_statistics(raster_dir: str | None = None, out_dir: str | None = None) -> pd.DataFrame:
    """Mean, SD, minimum, 5th, 50th and 95th percentiles and maximum of each GeoTIFF layer
    (Table S1 of the manuscript). Only the airborne layers are read, not the point data."""
    import rasterio
    cfg = get_config()
    raster_dir = raster_dir or cfg.get("RASTER_DIR")
    rows = []
    for f in sorted(Path(raster_dir).glob("*.tif*")):
        with rasterio.open(f) as r:
            a = r.read(1).astype("float64")
            if r.nodata is not None:
                a[a == r.nodata] = np.nan
        a = a[np.isfinite(a) & (np.abs(a) < 1e29)]
        rows.append({"Layer": f.stem, "Cells": a.size, "Mean": a.mean(), "SD": a.std(ddof=1),
                     "Minimum": a.min(), "5th percentile": np.percentile(a, 5),
                     "Median": np.median(a), "95th percentile": np.percentile(a, 95), "Maximum": a.max()})
    tab = pd.DataFrame(rows)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        tab.to_csv(Path(out_dir) / "layer_summary_statistics.csv", index=False)
    return tab


# =============================================================================
# 4. CHECK A RUN AGAINST THE PUBLISHED VALUES
# =============================================================================
def compare_to_published(out_dir: str, tol: float = 0.0005,
                         expected_csv: str | Path = HERE / "expected_results.csv") -> pd.DataFrame:
    """Compare the tables of a finished run with the values reported in the manuscript
    (expected_results.csv). A value passes if it lies within tol of the published value.
    The check is meaningful only for a run on the original data."""
    exp = pd.read_csv(expected_csv, keep_default_na=False)
    tabdir = Path(out_dir) / "tables"
    rows = []
    for _, e in exp.iterrows():
        f = tabdir / e.table
        got = np.nan
        if f.exists():
            t = pd.read_csv(f)
            if e.filter_column:
                t = t[t[e.filter_column] == e.filter_value]
            hit = t[t[e.key_column] == e.key_value]
            if len(hit):
                got = float(hit.iloc[0][e.column])
        ok = np.isfinite(got) and abs(got - float(e.value)) <= tol
        rows.append({"Table": e.table, "Row": e.key_value, "Column": e.column,
                     "Published": float(e.value), "This run": got, "Match": "yes" if ok else "NO"})
    res = pd.DataFrame(rows)
    n_ok = (res.Match == "yes").sum()
    print(f"\n{n_ok} of {len(res)} published values reproduced within {tol}.")
    if n_ok < len(res):
        print("Values that differ:")
        display(res[res.Match == "NO"])
    return res


# =============================================================================
# 5. SYNTHETIC DATA (demonstration without the proprietary inputs)
# =============================================================================
def make_synthetic(out_dir: str = "synthetic_demo", seed: int = 0, nrow: int = 130, ncol: int = 170,
                   cell: float = 100.0, x0: float = 600000.0, y0: float = 590000.0) -> dict:
    """Write eight synthetic GeoTIFF layers, a geochemical point file, a pseudo-absence file and a
    geology polygon file in the formats the workflow reads. The data are random and are NOT
    representative of the Tarkwa data. They reproduce the workflow, not the results."""
    import rasterio
    import geopandas as gpd
    from rasterio.transform import from_origin
    from shapely.geometry import Point, box

    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "layers").mkdir(parents=True, exist_ok=True)
    (out / "points").mkdir(exist_ok=True)
    (out / "geology").mkdir(exist_ok=True)
    crs = "EPSG:32630"
    tr = from_origin(x0, y0, cell, cell)
    yy, xx = np.mgrid[0:nrow, 0:ncol]
    xs = x0 + (xx + 0.5) * cell
    ys = y0 - (yy + 0.5) * cell

    # a north-south mineralised corridor with smooth random background
    def smooth(sigma):
        from scipy.ndimage import gaussian_filter
        f = gaussian_filter(rng.normal(size=(nrow, ncol)), sigma)
        return (f - f.mean()) / f.std()
    corridor = np.exp(-((xx - ncol * 0.45) / (ncol * 0.06)) ** 2)
    k = np.clip(30 + 10 * smooth(6) + 15 * corridor, 5, None)
    th = np.clip(18 + 6 * smooth(8), 3, None)
    u = np.clip(14 + 3 * smooth(5), 3, None)
    layers = {
        "AS": np.abs(0.05 + 0.03 * smooth(3) + 0.04 * corridor),
        "RTE_Inv": -31690 + 30 * smooth(10),
        "LD": 120 + 25 * smooth(4) + 30 * corridor,
        "K": k, "Th": th, "U": u, "K_Th": k / th, "U_Th": u / th,
    }
    for name, a in layers.items():
        prof = dict(driver="GTiff", height=nrow, width=ncol, count=1, dtype="float32",
                    crs=crs, transform=tr, nodata=-99999.0)
        with rasterio.open(out / "layers" / f"{name}_tarkwa.tif", "w", **prof) as dst:
            dst.write(a.astype("float32"), 1)

    # geochemical sites: dense along the corridor, gold in ppb, highs mostly inside it
    n_sites = 735
    w = (0.15 + corridor).ravel(); w /= w.sum()
    idx = rng.choice(nrow * ncol, size=n_sites, replace=False, p=w)
    cx, cy = xs.ravel()[idx], ys.ravel()[idx]
    au = np.exp(rng.normal(2.0, 1.2, n_sites) + 3.5 * corridor.ravel()[idx] * rng.random(n_sites))
    gpd.GeoDataFrame({"Au_ppb": au}, geometry=[Point(a, b) for a, b in zip(cx, cy)], crs=crs) \
        .to_file(out / "points" / "gold_geochemistry.shp")

    # pseudo-absences at least 500 m from gold highs and from each other
    hi = np.c_[cx, cy][au > 50]
    pts = []
    while len(pts) < 81:
        p = np.array([rng.uniform(x0, x0 + ncol * cell), rng.uniform(y0 - nrow * cell, y0)])
        if np.min(np.hypot(*(hi - p).T)) >= 500 and all(np.hypot(*(p - q)) >= 500 for q in pts):
            pts.append(p)
    gpd.GeoDataFrame({"Target": np.zeros(len(pts), int)}, geometry=[Point(*p) for p in pts], crs=crs) \
        .to_file(out / "points" / "pseudo_absences.shp")

    # five geological units as north-south strips
    edges = np.linspace(x0, x0 + ncol * cell, 6)
    units = ["tak", "tab", "tah", "tat", "bvm"]
    gpd.GeoDataFrame({"GEO_SYMBOL": units},
                     geometry=[box(edges[i], y0 - nrow * cell, edges[i + 1], y0) for i in range(5)],
                     crs=crs).to_file(out / "geology" / "geology.shp")

    paths = {"RASTER_DIR": str(out / "layers") + "/",
             "GEOCHEM_FILE": str(out / "points" / "gold_geochemistry.shp"),
             "STERILE_FILE": str(out / "points" / "pseudo_absences.shp"),
             "GEOLOGY_FILE": str(out / "geology" / "geology.shp")}
    print(f"Synthetic data written to {out.resolve()}. In .env set:")
    for k_, v in paths.items():
        print(f"  {k_}={v}")
    return paths
