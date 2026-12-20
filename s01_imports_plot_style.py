"""Section 1. Imports and plotting style

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

import os, glob, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.features import rasterize
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon, rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.svm import OneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score

try:
    import elapid
    HAVE_ELAPID = True
except ImportError:
    HAVE_ELAPID = False
    print("elapid not installed (pip install elapid). MaxEnt falls back to the "
          "infinitely weighted logistic regression formulation.")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": FIG_DPI,
    "axes.edgecolor": "black", "axes.linewidth": 0.8,
})

OUT = Path(OUT_DIR)
for sub in ["figures", "tables", "rasters"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(RANDOM_STATE)
T0 = time.time()
print("Output folder:", OUT.resolve())

# ### 1a. Publication figure settings
# Every figure saved from here on is written for the journal: 600 dpi, Arial lettering, no title inside the figure (the caption carries it), panels lettered (a), (b), ... in reading order, and a tight frame so that no axis label is cut off. Every map also receives coordinates in degrees, minutes and seconds (WGS 84), a scale bar and a north arrow. The maps stay in UTM zone 30N, and the DMS ticks are placed at round longitudes and latitudes. The grid convergence at Tarkwa is about 0.1 degree, so grid north and true north differ by less than the width of the arrow. Tick labels appear on the outer panels of multi-panel maps only, and the scale bar and arrow move to a free corner when a legend is in the way. Set `PUBLICATION_FIGURES = False` to keep the on-screen titles in the saved files.

import re
import matplotlib.figure as _mfig
from string import ascii_lowercase

FIG_DPI = 600
PUBLICATION_FIGURES = True
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "savefig.dpi": FIG_DPI})
# Journal type sizes. Main figures are drawn at most 17.5 cm (6.9 in) wide so that lettering stays at 7 to 9 pt in print.
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7.5})

def label_panels(fig, min_frac=0.3):
    """Put (a), (b), (c) ... in front of the title of every panel, left to right and row by row.
    Colour bars, empty panels and small insets are skipped. A figure with one panel is left unchanged."""
    fig.canvas.draw()
    axs = [a for a in fig.get_axes()
           if a.get_visible() and a.axison and a.get_label() != "<colorbar>" and not hasattr(a, "_colorbar")]
    seen, uniq = set(), []                                  # twin axes share a frame: keep the first only
    for a in axs:
        key = tuple(np.round(a.get_position().bounds, 4))
        if key not in seen:
            seen.add(key); uniq.append(a)
    axs = uniq
    if len(axs) < 2:
        return
    pos = {a: a.get_position() for a in axs}
    big = max(p.width * p.height for p in pos.values())
    axs = [a for a in axs if pos[a].width * pos[a].height >= min_frac * big]
    if len(axs) < 2:
        return
    axs.sort(key=lambda a: -pos[a].y1)
    tol = 0.5 * min(pos[a].height for a in axs)
    rows = []
    for a in axs:
        if rows and abs(pos[rows[-1][0]].y1 - pos[a].y1) < tol:
            rows[-1].append(a)
        else:
            rows.append([a])
    order = [a for r in rows for a in sorted(r, key=lambda a: pos[a].x0)]
    for k, a in enumerate(order):
        lab = f"({ascii_lowercase[k]})"
        t = a.title if a.title.get_text() else (a._left_title if a._left_title.get_text() else None)
        if t is None:
            a.set_title(lab, loc="left", fontsize=8.5)
        else:
            t.set_text(lab + " " + re.sub(r"^\([a-z]\)\s*", "", t.get_text()))


# ---------------- Map furniture: DMS coordinates, scale bar and north arrow on every map ----------------
import matplotlib.ticker as mticker
from matplotlib.patches import Polygon, Rectangle
from rasterio.warp import transform as _warp_xy

MAP_FURNITURE = True
MAP_LOG = []                                     # which figure got how many furnished maps (checked in Section 28)

def _grid_box():
    left, top = transform.c, transform.f
    return left, left + W * transform.a, top + H * transform.e, top     # left, right, bottom, top

def _is_map(ax):
    """A map is an axes whose limits lie on the study-area grid (projected metres), not a chart."""
    if "transform" not in globals() or not ax.get_visible() or hasattr(ax, "_colorbar"):
        return False
    l, r, b, t = _grid_box(); w, h = r - l, t - b
    x0_, x1_ = sorted(ax.get_xlim()); y0_, y1_ = sorted(ax.get_ylim())
    return (x0_ >= l - 0.25 * w and x1_ <= r + 0.25 * w and y0_ >= b - 0.25 * h and y1_ <= t + 0.25 * h
            and (x1_ - x0_) > 0.2 * w and (y1_ - y0_) > 0.2 * h)

def _dms(v, kind, step_min):
    hemi = ("E" if v >= 0 else "W") if kind == "lon" else ("N" if v >= 0 else "S")
    a = abs(v) + 1e-9; d = int(a); m_f = (a - d) * 60; m = int(m_f); s = round((m_f - m) * 60)
    if s == 60:
        m, s = m + 1, 0
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m:02d}'{s:02d}\"{hemi}"

def _nice_step(span_deg, n=4):
    for st in [0.25, 0.5, 1, 2, 2.5, 5, 10, 15, 30, 60]:          # minutes
        if span_deg * 60 / st <= n + 1:
            return st
    return 60

def _geo_ticks(ax, show_x, show_y, fs):
    x0_, x1_ = ax.get_xlim(); y0_, y1_ = ax.get_ylim()
    xm, ym = 0.5 * (x0_ + x1_), 0.5 * (y0_ + y1_)
    lons, lats = _warp_xy(crs, "EPSG:4326", [x0_, x1_, xm, xm], [ym, ym, y0_, y1_])
    lo_lon, hi_lon = sorted(lons[:2]); lo_lat, hi_lat = sorted(lats[2:])
    bb_ = ax.get_window_extent(); dpi_ = ax.figure.dpi
    per_lab = 0.13 * fs + 0.1                                   # inches needed per DMS label at this type size
    nx_ = max(1, int(bb_.width / dpi_ / per_lab) - 1); ny_ = max(1, int(bb_.height / dpi_ / per_lab) - 1)
    sx = _nice_step(hi_lon - lo_lon, nx_) / 60; sy = _nice_step(hi_lat - lo_lat, ny_) / 60
    tl = np.arange(np.ceil(lo_lon / sx) * sx, hi_lon, sx); ta = np.arange(np.ceil(lo_lat / sy) * sy, hi_lat, sy)
    lat_mid = 0.5 * (lo_lat + hi_lat); lon_mid = 0.5 * (lo_lon + hi_lon)
    xs = np.array(_warp_xy("EPSG:4326", crs, list(tl), [lat_mid] * len(tl))[0])
    ys = np.array(_warp_xy("EPSG:4326", crs, [lon_mid] * len(ta), list(ta))[1])
    kx = (xs - x0_) / (x1_ - x0_); ky = (ys - y0_) / (y1_ - y0_)
    okx = (kx > 0.06) & (kx < 0.94); oky = (ky > 0.06) & (ky < 0.94)      # no labels crowding a corner
    xs, tl, ys, ta = xs[okx], tl[okx], ys[oky], ta[oky]
    ax.set_axis_on()
    ax.set_xticks(xs); ax.set_yticks(ys)
    ax.set_xticklabels([_dms(v, "lon", sx * 60) for v in tl] if show_x else [])
    ax.set_yticklabels([_dms(v, "lat", sy * 60) for v in ta] if show_y else [])
    ax.set_xlim(x0_, x1_); ax.set_ylim(y0_, y1_)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(labelsize=fs, direction="out", length=2.5, width=0.6)
    if show_y:
        for lab in ax.get_yticklabels():
            lab.set_rotation(90); lab.set_verticalalignment("center")

def _legend_box(ax):
    lg = ax.get_legend()
    if lg is None:
        return None
    bb = lg.get_window_extent().transformed(ax.transAxes.inverted())
    return bb.x0, bb.x1, bb.y0, bb.y1

def _free(corner_box, lb):
    if lb is None:
        return True
    x0_, x1_, y0_, y1_ = corner_box
    return x1_ < lb[0] or x0_ > lb[1] or y1_ < lb[2] or y0_ > lb[3]


def _artist_points(ax):
    """Axes-fraction positions covered by the vector content of a map. Outlines are densified along
    their edges and labels are spread over their extent, so a corner is scored by the area its
    features cover rather than by how many vertices they happen to have."""
    pts = []
    to_ax = ax.transData + ax.transAxes.inverted()
    def _dense(xy_ax, step=0.004):
        xy_ax = np.asarray(xy_ax, float)
        xy_ax = xy_ax[np.isfinite(xy_ax).all(1)]
        if len(xy_ax) < 2:
            return xy_ax
        seg = np.diff(xy_ax, axis=0); n = np.maximum(1, np.ceil(np.hypot(*seg.T) / step).astype(int))
        n = np.minimum(n, 400)
        out = [xy_ax[:1]]
        for a_, d_, k_ in zip(xy_ax[:-1], seg, n):
            out.append(a_ + d_ * (np.arange(1, k_ + 1)[:, None] / k_))
        return np.vstack(out)
    for ln in ax.lines:
        if ln.get_transform() == ax.transData:
            pts.append(_dense(to_ax.transform(np.asarray(ln.get_xydata(), float))))
    for col in ax.collections:
        off = np.asarray(col.get_offsets(), float)
        if off.ndim == 2 and len(off) > 1:
            pts.append(to_ax.transform(off))
        else:
            for p in col.get_paths()[:5000]:
                for poly in p.to_polygons(closed_only=False):
                    if len(poly):
                        pts.append(_dense(to_ax.transform(poly)))
    for t in ax.texts:
        if t.get_transform() == ax.transData and t.get_text():
            cx, cy = to_ax.transform(np.atleast_2d(np.asarray(t.get_position(), float)))[0]
            gx, gy = np.meshgrid(np.linspace(-0.02, 0.02, 5), np.linspace(-0.012, 0.012, 3))
            pts.append(np.c_[cx + gx.ravel(), cy + gy.ravel()])
    pts = [p for p in pts if p.ndim == 2 and p.shape[1] == 2 and len(p)]
    if not pts:
        return np.empty((0, 2))
    P = np.vstack(pts)
    return P[np.isfinite(P).all(1)]

def _count_in(P, box, cell=0.01):
    """Number of occupied 0.01 x 0.01 cells (axes fraction) inside the box."""
    x0_, x1_, y0_, y1_ = box
    q = P[(P[:, 0] >= x0_) & (P[:, 0] <= x1_) & (P[:, 1] >= y0_) & (P[:, 1] <= y1_)]
    return len(np.unique(np.floor(q / cell).astype(int), axis=0)) if len(q) else 0

def _best_box(P, candidates, blocked):
    """Pick the candidate box with the fewest map features, avoiding legends and furniture already placed."""
    best, score = None, None
    for k, box in enumerate(candidates):
        if any(not _free(box, b) for b in blocked if b is not None):
            continue
        s = _count_in(P, box) * 10 + k                 # fewest features, then preference order
        if score is None or s < score:
            best, score = box, s
    return best if best is not None else candidates[0]

def _north_arrow(ax, fs, lb):
    size = 0.10
    P, blocked = lb
    cands = [(x - 0.05, x + 0.05, y - size - 0.01, y + 0.06) for x, y in [(0.07, 0.90), (0.93, 0.90), (0.07, 0.30), (0.93, 0.30)]]
    box = _best_box(P, cands, blocked)
    x, y = 0.5 * (box[0] + box[1]), box[3] - 0.06
    tip, base, half = (x, y), y - size, 0.30 * size; notch = base + 0.25 * size
    kw = dict(transform=ax.transAxes, ec="black", lw=0.6, zorder=8, clip_on=False)
    ax.add_patch(Polygon([tip, (x - half, base), (x, notch)], closed=True, fc="black", **kw))
    ax.add_patch(Polygon([tip, (x + half, base), (x, notch)], closed=True, fc="white", **kw))
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=fs + 1,
            fontweight="bold", zorder=8)

def _scale_bar(ax, fs, lb):
    x0_, x1_ = ax.get_xlim(); y0_, y1_ = ax.get_ylim()
    width_km = abs(x1_ - x0_) * M_PER_UNIT / 1000
    L_km = max([v for v in [0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100] if v <= 0.3 * width_km] or [0.5])
    frac = L_km * 1000 / M_PER_UNIT / abs(x1_ - x0_)
    P, blocked = lb
    starts = [(0.05, 0.04), (0.93 - frac, 0.04), (0.05, 0.86), (0.93 - frac, 0.86)]
    cands = [(fx - 0.02, fx + frac + 0.05, fy - 0.02, fy + 0.08) for fx, fy in starts]
    box = _best_box(P, cands, blocked)
    fx, fy = box[0] + 0.02, box[2] + 0.02
    hh = 0.018
    kw = dict(transform=ax.transAxes, ec="black", lw=0.6, zorder=8, clip_on=False)
    ax.add_patch(Rectangle((fx - 0.02, fy - 0.02), frac + 0.07, 0.10, transform=ax.transAxes,
                           fc="white", ec="none", alpha=0.6, zorder=7))
    ax.add_patch(Rectangle((fx, fy), frac / 2, hh, fc="black", **kw))
    ax.add_patch(Rectangle((fx + frac / 2, fy), frac / 2, hh, fc="white", **kw))
    for xv, tx in [(fx, "0"), (fx + frac / 2, f"{L_km / 2:g}"), (fx + frac, f"{L_km:g} km")]:
        ax.text(xv, fy + hh + 0.01, tx, transform=ax.transAxes, ha="center", va="bottom", fontsize=fs - 0.5, zorder=8)
    return box


OCC_LEGEND = True
def _occ_label():
    return globals().get("OCC_LABEL") or f"Known gold occurrences (n = {N_POS} cells)"

def _occ_collection(ax):
    """The scatter layer of an axes whose points are the known occurrence cells, if any."""
    if "pos_xy" not in globals() or not len(pos_xy):
        return None
    tree = cKDTree(pos_xy); tol = 0.75 * abs(transform.a)
    for col in ax.collections:
        off = np.asarray(col.get_offsets())
        if off.ndim != 2 or len(off) < 0.8 * len(pos_xy) or len(off) > 1.2 * len(pos_xy):
            continue
        if np.mean(tree.query(off)[0] <= tol) >= 0.9:
            return col
    return None

def _has_occ_entry(ax):
    lg = ax.get_legend()
    return lg is not None and any("occurrence" in t.get_text().lower() for t in lg.get_texts())

def add_occurrence_legend(fig, maps):
    """Name the known occurrences in the legend: per map for a single map, once below the figure otherwise."""
    occ = {a: _occ_collection(a) for a in maps}
    occ = {a: c for a, c in occ.items() if c is not None and not _has_occ_entry(a)}
    if not occ or any(_has_occ_entry(a) for a in maps):
        return
    if len(maps) == 1:
        a, c = next(iter(occ.items()))
        lg = a.get_legend()
        if lg is None:
            a.legend(handles=[c], labels=[_occ_label()], loc="lower right", fontsize=7, framealpha=0.85, markerscale=1.5)
        else:
            hs = list(getattr(lg, "legend_handles", getattr(lg, "legendHandles", [])))
            ls = [t.get_text() for t in lg.get_texts()]
            kw = dict(markerscale=1.5, loc=lg._loc, fontsize=lg.get_texts()[0].get_fontsize() if ls else 7, framealpha=0.85)
            if lg.get_title().get_text():
                kw["title"] = lg.get_title().get_text()
            if lg._bbox_to_anchor is not None:
                kw["bbox_to_anchor"] = lg.get_bbox_to_anchor().transformed(a.transAxes.inverted()).bounds[:2]
            a.legend(handles=hs + [c], labels=ls + [_occ_label()], **kw)
    else:
        c = next(iter(occ.values()))
        fig.legend(handles=[c], labels=[_occ_label()], loc="upper center", bbox_to_anchor=(0.5, 0.0),
                   fontsize=8, frameon=False, markerscale=1.5)

def add_map_furniture(fig):
    """DMS graticule ticks, scale bar and north arrow on every map axes of a figure.
    Tick labels are kept on the outer panels only (left column for latitude, bottom row for longitude)."""
    maps = [a for a in fig.get_axes() if _is_map(a) and not getattr(a, "_furnished", False)]
    if not maps:
        return 0
    if OCC_LEGEND:
        add_occurrence_legend(fig, maps)
    fig.canvas.draw()
    pos = {a: a.get_position() for a in maps}
    fs = 6 if len(maps) > 4 else 7
    tol_y = 0.5 * min(p.height for p in pos.values()); tol_x = 0.5 * min(p.width for p in pos.values())
    for a in maps:
        p = pos[a]
        same_row = [b for b in maps if abs(pos[b].y1 - p.y1) < tol_y]
        same_col = [b for b in maps if abs(pos[b].x0 - p.x0) < tol_x]
        show_y = p.x0 <= min(pos[b].x0 for b in same_row) + 1e-6
        show_x = p.y0 <= min(pos[b].y0 for b in same_col) + 1e-6
        _geo_ticks(a, show_x, show_y, fs)
        lgb = _legend_box(a)
        P = _artist_points(a)
        sb = _scale_bar(a, fs, (P, [lgb]))
        _north_arrow(a, fs, (P, [lgb, sb]))
        a._furnished = True
    return len(maps)



import matplotlib.text as _mtext
from matplotlib.category import StrCategoryFormatter as _StrCat
DISPLAY_NAMES = {                       # names in the figures follow the manuscript (tables are not changed)
    "GMM density": "Gaussian mixture", "Elkan-Noto RF": "Elkan and Noto RF",
    "Structural/magnetic": "Structural and magnetic", "Radiometric/alteration": "Radiometric",
    "Banket (tab)": "Banket Series (tab)", "Kawere (tak)": "Kawere Group (tak)", "Huni (tah)": "Huni Sandstone (tah)",
    "RTE_Inv": "RTE Inv", "K_eTh": "K/eTh", "eU_eTh": "eU/eTh",
}
def _rename(t):
    for a_, b_ in DISPLAY_NAMES.items():
        t = t.replace(a_, b_)
    return t

def _apply_display_names(fig):
    for t in fig.findobj(_mtext.Text):
        txt = t.get_text()
        if txt and _rename(txt) != txt:
            t.set_text(_rename(txt))
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            fm = axis.get_major_formatter()
            if getattr(fm, "_renamed", False):
                continue
            if isinstance(fm, (mticker.FixedFormatter, mticker.FuncFormatter, _StrCat)):   # text tick labels
                nf = mticker.FuncFormatter(lambda x, pos, _f=fm: _rename(str(_f(x, pos))))
                nf._renamed = True
                axis.set_major_formatter(nf)

def _main_axes(fig):
    axs = [a for a in fig.get_axes() if a.get_visible() and a.axison and a.get_label() != "<colorbar>" and not hasattr(a, "_colorbar")]
    seen, out = set(), []
    for a in axs:
        key = tuple(np.round(a.get_position().bounds, 4))
        if key not in seen:
            seen.add(key); out.append(a)
    return out

def _strip_single_title(fig):
    """A figure with one panel carries no title: the caption does that job."""
    m = _main_axes(fig)
    if len(m) == 1:
        for t in (m[0].title, m[0]._left_title, m[0]._right_title):
            t.set_text("")

if not hasattr(_mfig.Figure, "_savefig_original"):
    _mfig.Figure._savefig_original = _mfig.Figure.savefig

def _publication_savefig(self, fname, *args, **kwargs):
    if PUBLICATION_FIGURES:
        if getattr(self, "_suptitle", None) is not None:
            self._suptitle.set_text("")                       # the caption carries the title
        for ax in self.get_axes():
            for t in (ax.title, ax._left_title, ax._right_title):
                if t.get_text().startswith(AREA_NAME):        # single-panel figure titles
                    t.set_text("")
        if MAP_FURNITURE:
            n_maps = add_map_furniture(self)
            MAP_LOG.append({"Figure": Path(str(fname)).stem, "Maps with furniture": n_maps})
        _apply_display_names(self)
        _strip_single_title(self)
        label_panels(self)
        kwargs.setdefault("bbox_inches", "tight"); kwargs.setdefault("pad_inches", 0.05)
    kwargs.setdefault("dpi", FIG_DPI)
    return _mfig.Figure._savefig_original(self, fname, *args, **kwargs)

_mfig.Figure.savefig = _publication_savefig
print(f"Publication figures: {PUBLICATION_FIGURES} ({FIG_DPI} dpi, Arial, no internal titles, lettered panels)")
print(f"Map furniture: {MAP_FURNITURE} (DMS coordinates, scale bar and north arrow on every map)")
