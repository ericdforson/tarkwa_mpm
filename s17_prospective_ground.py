"""Section 17. What characterises the prospective ground? Geology, lineament density and predictors

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
cls_full = np.digitize(pct_full[TARGET_MAP], CLASS_BREAKS).astype("int8")      # 0 VL ... 4 VH
hv = cls_full >= 3; vh = cls_full == 4
AREA_KM2 = N_CELLS * CELL_AREA_KM2
geo_full, unit_names = None, None
_labels = globals().get("GEOLOGY_LABELS", {}) or {}                           # optional display names

if GEOLOGY_FILE and str(GEOLOGY_FILE).lower().endswith((".tif", ".tiff")):
    # ---- classified geology RASTER: majority (mode) resampling onto the predictor grid ----
    with rasterio.open(GEOLOGY_FILE) as gs:
        gsrc = gs.read(1).astype("int32")
        gnod = gs.nodata if gs.nodata is not None else -9999
        gdst = np.zeros((H, W), dtype="int32")
        reproject(gsrc, gdst, src_transform=gs.transform, src_crs=gs.crs, dst_transform=transform,
                  dst_crs=crs, src_nodata=gnod, dst_nodata=0, resampling=Resampling.mode)
    vat = Path(str(GEOLOGY_FILE) + ".vat.dbf")                                # ArcGIS attribute table
    lut = {}
    if vat.exists():
        t_ = gpd.read_file(vat)
        if GEOLOGY_FIELD in t_.columns:
            lut = dict(zip(t_["Value"].astype(int), t_[GEOLOGY_FIELD].astype(str).str.strip()))
        else:
            print(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not in the raster attribute table {list(t_.columns)}. Codes used.")
    else:
        print("No .vat.dbf attribute table beside the raster. Unit codes are shown as numbers.")
    codes = sorted(int(v) for v in np.unique(gdst) if v > 0)
    units = [lut.get(c, str(c)) for c in codes]
    remap = np.zeros(max(codes) + 1, dtype=int); remap[codes] = np.arange(1, len(codes) + 1)
    geo_full = remap[gdst.ravel()[flat_idx]]
    del gdst, gsrc

elif GEOLOGY_FILE:
    # ---- geology POLYGONS (shapefile, GeoPackage, GeoJSON): each cell takes the unit at its centre ----
    geo = gpd.read_file(GEOLOGY_FILE).to_crs(crs)
    if GEOLOGY_FIELD not in geo.columns:
        raise ValueError(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not found. Columns are {list(geo.columns)}")
    units = sorted(geo[GEOLOGY_FIELD].dropna().astype(str).str.strip().unique())
    code = {u: i + 1 for i, u in enumerate(units)}
    shapes = [(g, code[str(u).strip()]) for g, u in zip(geo.geometry, geo[GEOLOGY_FIELD])
              if g is not None and pd.notna(u)]
    ggrid = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, dtype="int32")
    geo_full = ggrid.ravel()[flat_idx]
    del ggrid

if geo_full is not None:
    unit_names = np.array(["Unmapped"] + [_labels.get(u, u) for u in units], dtype=object)
    n_un = int((geo_full == 0).sum())
    print("Geological units on the grid (cells):",
          dict(zip(unit_names[1:], np.bincount(geo_full, minlength=len(unit_names))[1:].tolist())))
    if n_un:
        print(f"  {n_un} valid cells ({100 * n_un / N_CELLS:.1f}%) fall outside the geology and are 'Unmapped'.")

    gdf_ = pd.DataFrame({"u": geo_full, "hv": hv, "vh": vh, "p": pct_full[TARGET_MAP]})
    g = gdf_.groupby("u")
    idx_u = g.size().index.values
    occ_u = np.bincount(geo_full[pos_ids], minlength=len(unit_names))
    geo_tab = pd.DataFrame({
        "Geological unit": unit_names[idx_u],
        "Area (km2)": g.size().values * CELL_AREA_KM2,
        "Area share (%)": 100 * g.size().values / N_CELLS,
        "H+VH area (km2)": g.hv.sum().values * CELL_AREA_KM2,
        "Unit share of all H+VH (%)": 100 * g.hv.sum().values / max(hv.sum(), 1),
        "H+VH share of unit (%)": 100 * g.hv.mean().values,
        "Enrichment H+VH": g.hv.mean().values / hv.mean(),
        "Enrichment VH": g.vh.mean().values / vh.mean(),
        "Occurrences": occ_u[idx_u],
        "Occurrences per 100 km2": 100 * occ_u[idx_u] / (g.size().values * CELL_AREA_KM2),
        "Mean percentile": g.p.mean().values,
    }).sort_values("Enrichment H+VH", ascending=False)
    geo_tab.to_csv(OUT / "tables" / "T10_geology_vs_prospectivity.csv", index=False)
    sub = rng.choice(N_CELLS, size=min(100000, N_CELLS), replace=False)
    ct = pd.crosstab(cls_full[sub], geo_full[sub])
    chi2 = chi2_contingency(ct)[0]
    cramer_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    print(f"Cramér's V (prospectivity class vs geological unit, {len(sub):,} cells): {cramer_v:.3f}")
    display(geo_tab.round(2))

    gt = geo_tab[geo_tab["Area share (%)"] >= 0.5].sort_values("Enrichment H+VH")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(gt) + 1.4))
    ax.barh(gt["Geological unit"].astype(str), gt["Enrichment H+VH"], color="0.7", edgecolor="black", lw=0.5)
    ax.axvline(1, color="black", ls="--", lw=0.8)
    for yv, (e, o) in enumerate(zip(gt["Enrichment H+VH"], gt["Occurrences"])):
        ax.text(e, yv, f"  n={o}", va="center", fontsize=7)
    ax.set_xlabel("Enrichment of High + Very high prospectivity (1 = proportional to area)")
    ax.set_title(f"{AREA_NAME}: geological control on prospectivity ({TARGET_MAP})")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "F9_geology_enrichment.png"); plt.show()
else:
    print("GEOLOGY_FILE not set: geological-domain analysis skipped.")

# #### If geology source was a raster

from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
cls_full = np.digitize(pct_full[TARGET_MAP], CLASS_BREAKS).astype("int8")      # 0 VL ... 4 VH
hv = cls_full >= 3; vh = cls_full == 4
AREA_KM2 = N_CELLS * CELL_AREA_KM2
geo_full, unit_names = None, None
if GEOLOGY_FILE and str(GEOLOGY_FILE).lower().endswith((".tif", ".tiff")):
    # classified geology raster: majority (mode) resampling onto the predictor grid
    with rasterio.open(GEOLOGY_FILE) as gs:
        gsrc = gs.read(1).astype("int32")
        gnod = gs.nodata if gs.nodata is not None else -9999
        gdst = np.zeros((H, W), dtype="int32")
        reproject(gsrc, gdst, src_transform=gs.transform, src_crs=gs.crs, dst_transform=transform,
                  dst_crs=crs, src_nodata=gnod, dst_nodata=0, resampling=Resampling.mode)
    vat = Path(str(GEOLOGY_FILE) + ".vat.dbf")
    lut = {}
    if vat.exists():
        t_ = gpd.read_file(vat)
        if GEOLOGY_FIELD in t_.columns:
            lut = dict(zip(t_["Value"].astype(int), t_[GEOLOGY_FIELD].astype(str).str.strip()))
        else:
            print(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not in the raster attribute table {list(t_.columns)}. Codes used.")
    codes = sorted(int(v) for v in np.unique(gdst) if v > 0)
    sym = [lut.get(c, str(c)) for c in codes]
    units = [GEOLOGY_LABELS.get(u, u) for u in sym]
    remap = np.zeros(max(codes) + 1, dtype=int); remap[codes] = np.arange(1, len(codes) + 1)
    geo_full = remap[gdst.ravel()[flat_idx]]
    unit_names = np.array(["Unmapped"] + units, dtype=object)
    print("Geological units on the grid:", dict(zip(units, np.bincount(geo_full, minlength=len(unit_names))[1:])))
    del gdst, gsrc
elif GEOLOGY_FILE:
    geo = gpd.read_file(GEOLOGY_FILE).to_crs(crs)
    if GEOLOGY_FIELD not in geo.columns:
        raise ValueError(f"GEOLOGY_FIELD '{GEOLOGY_FIELD}' not found. Columns are {list(geo.columns)}")
    units = sorted(geo[GEOLOGY_FIELD].dropna().astype(str).unique())
    code = {u: i + 1 for i, u in enumerate(units)}
    shapes = [(g, code[str(u)]) for g, u in zip(geo.geometry, geo[GEOLOGY_FIELD]) if g is not None and pd.notna(u)]
    ggrid = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, dtype="int32")
    geo_full = ggrid.ravel()[flat_idx]
    unit_names = np.array(["Unmapped"] + units, dtype=object)
    del ggrid

if geo_full is not None:
    gdf_ = pd.DataFrame({"u": geo_full, "hv": hv, "vh": vh, "p": pct_full[TARGET_MAP]})
    g = gdf_.groupby("u")
    idx_u = g.size().index.values
    occ_u = np.bincount(geo_full[pos_ids], minlength=len(unit_names))
    geo_tab = pd.DataFrame({
        "Geological unit": unit_names[idx_u],
        "Area (km2)": g.size().values * CELL_AREA_KM2,
        "Area share (%)": 100 * g.size().values / N_CELLS,
        "H+VH area (km2)": g.hv.sum().values * CELL_AREA_KM2,
        "Unit share of all H+VH (%)": 100 * g.hv.sum().values / max(hv.sum(), 1),
        "H+VH share of unit (%)": 100 * g.hv.mean().values,
        "Enrichment H+VH": g.hv.mean().values / hv.mean(),
        "Enrichment VH": g.vh.mean().values / vh.mean(),
        "Occurrences": occ_u[idx_u],
        "Occurrences per 100 km2": 100 * occ_u[idx_u] / (g.size().values * CELL_AREA_KM2),
        "Mean percentile": g.p.mean().values,
    }).sort_values("Enrichment H+VH", ascending=False)
    geo_tab.to_csv(OUT / "tables" / "T10_geology_vs_prospectivity.csv", index=False)
    sub = rng.choice(N_CELLS, size=min(100000, N_CELLS), replace=False)
    ct = pd.crosstab(cls_full[sub], geo_full[sub])
    chi2 = chi2_contingency(ct)[0]
    cramer_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    print(f"Cramér's V (prospectivity class vs geological unit, {len(sub):,} cells): {cramer_v:.3f}")
    display(geo_tab.round(2))

    gt = geo_tab[geo_tab["Area share (%)"] >= 0.5].sort_values("Enrichment H+VH")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(gt) + 1.4))
    ax.barh(gt["Geological unit"].astype(str), gt["Enrichment H+VH"], color="0.7", edgecolor="black", lw=0.5)
    ax.axvline(1, color="black", ls="--", lw=0.8)
    for yv, (e, o) in enumerate(zip(gt["Enrichment H+VH"], gt["Occurrences"])):
        ax.text(e, yv, f"  n={o}", va="center", fontsize=7)
    ax.set_xlabel("Enrichment of High + Very high prospectivity (1 = proportional to area)")
    ax.set_title(f"{AREA_NAME}: geological control on prospectivity ({TARGET_MAP})")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "F9_geology_enrichment.png"); plt.show()
else:
    print("GEOLOGY_FILE not set: geological-domain analysis skipped.")

# #### Units with no occurrences

low_u = np.bincount(geo_full[low_ids], minlength=len(unit_names))
smp = pd.DataFrame({"Geological unit": unit_names, "Occurrence cells": occ_u,
                    "Measured-low cells": low_u}).iloc[1:]
smp["Sampled cells"] = smp["Occurrence cells"] + smp["Measured-low cells"]
smp["Occurrence share of sampled cells (%)"] = (100 * smp["Occurrence cells"] / smp["Sampled cells"].replace(0, np.nan)).round(1)
smp.to_csv(OUT / "tables" / "T10a_sampling_by_geological_unit.csv", index=False)
display(smp)

# ### Lineament density (LD) of the prospective ground
# A cell has **high LD** when its LD lies in the top `1 - HIGH_LD_PCT` of the study area. The tables report how
# much of the prospective ground has high LD and, where geology is available, in which units the
# prospective, high-LD ground lies.

ld_tab = None
if LD_NAME in names:
    ld = X_all[:, names.index(LD_NAME)]
    ld_pct = (rankdata(ld) / N_CELLS).astype("float32")
    high_ld = ld_pct >= HIGH_LD_PCT
    rows_ = []
    for c in range(5):
        m_ = cls_full == c
        rows_.append({"Class": labels[c], "Area (km2)": m_.sum() * CELL_AREA_KM2,
                      "Median LD": np.median(ld[m_]), "Mean LD percentile": ld_pct[m_].mean(),
                      "High-LD share of class (%)": 100 * high_ld[m_].mean()})
    ld_tab = pd.DataFrame(rows_)
    ld_tab.to_csv(OUT / "tables" / "T11_LD_by_class.csv", index=False)
    both = hv & high_ld
    sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
    kw = kruskal(*[ld[sub][cls_full[sub] == c] for c in range(5) if (cls_full[sub] == c).sum() > 5])
    mw = mannwhitneyu(ld[pos_ids], ld[bg_eval], alternative="two-sided")
    print(f"High-LD cells: LD >= area percentile {HIGH_LD_PCT:.2f}")
    print(f"H+VH ground with high LD: {both.sum()*CELL_AREA_KM2:.1f} km2 "
          f"({100*both.sum()/max(hv.sum(),1):.1f}% of H+VH, expected {100*(1-HIGH_LD_PCT):.0f}% if unrelated)")
    print(f"Kruskal-Wallis LD across classes: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
    print(f"LD at occurrences vs area: median {np.median(ld[pos_ids]):.3g} vs {np.median(ld[bg_eval]):.3g}, "
          f"Mann-Whitney p = {mw.pvalue:.2e}")
    display(ld_tab.round(3))
    if geo_full is not None:
        d_ = pd.DataFrame({"u": geo_full, "both": both, "hv": hv})
        gb = d_.groupby("u")
        ld_geo = pd.DataFrame({"Geological unit": unit_names[gb.size().index.values],
                               "H+VH and high-LD area (km2)": gb.both.sum().values * CELL_AREA_KM2,
                               "H+VH area (km2)": gb.hv.sum().values * CELL_AREA_KM2})
        ld_geo["High-LD share of unit H+VH (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / ld_geo["H+VH area (km2)"].replace(0, np.nan)
        ld_geo["Share of all H+VH high-LD ground (%)"] = 100 * ld_geo["H+VH and high-LD area (km2)"] / max(both.sum() * CELL_AREA_KM2, 1e-9)
        ld_geo = ld_geo.sort_values("H+VH and high-LD area (km2)", ascending=False)
        ld_geo.to_csv(OUT / "tables" / "T12_highLD_prospective_by_geology.csv", index=False)
        display(ld_geo.round(2))
else:
    print(f"LD_NAME '{LD_NAME}' is not among the predictors: lineament-density analysis skipped.")



ld_df = pd.DataFrame({"Unit": unit_names[geo_full], "LD": ld, "H+VH": hv})
print("Median LD by geological unit (whole area)")
display(ld_df.groupby("Unit")["LD"].median().round(1).sort_values())
hosts = ["Banket (tab)", "Kawere (tak)"]
print("Median LD inside the host units, prospective (True) versus not (False)")
display(ld_df[ld_df.Unit.isin(hosts)].groupby(["Unit", "H+VH"])["LD"].median().unstack().round(1))
print("Median LD at occurrence cells versus measured-low cells, by host unit")
display(pd.DataFrame({u: {"Occurrences": np.median(ld[pos_ids][unit_names[geo_full[pos_ids]] == u]),
                          "Measured lows": np.median(ld[low_ids][unit_names[geo_full[low_ids]] == u])}
                      for u in hosts}).round(1))

# #### Test the occurrence and low differences before writing them up

from scipy.stats import mannwhitneyu
for u in hosts:
    a = ld[pos_ids][unit_names[geo_full[pos_ids]] == u]
    b = ld[low_ids][unit_names[geo_full[low_ids]] == u]
    r = mannwhitneyu(a, b, alternative="two-sided")
    print(f"{u:14s} occurrences n={len(a):3d}  lows n={len(b):3d}  "
          f"median {np.median(a):.1f} vs {np.median(b):.1f}  Mann-Whitney p = {r.pvalue:.4f}")

# ### Predictor signature of each prospectivity class
# Median standardised value (z-score against the study area) of every predictor per class, with
# Kruskal-Wallis tests. Box plots use a random sample of cells.

sub = rng.choice(N_CELLS, size=min(30000, N_CELLS), replace=False)
Zs = S(X_all[sub]); cs = cls_full[sub]
sig = pd.DataFrame({labels[c]: np.median(Zs[cs == c], axis=0) for c in range(5) if (cs == c).any()}, index=names)
sig["Kruskal-Wallis p"] = [kruskal(*[Zs[cs == c, j] for c in range(5) if (cs == c).sum() > 5]).pvalue for j in range(B)]
sig.to_csv(OUT / "tables" / "T13_predictor_signature_by_class.csv")
display(sig.round(3))
nc = 4; nr = int(np.ceil(B / nc))
fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.6 * nr), squeeze=False, layout="constrained")
for j, ax in enumerate(axes.flat):
    if j >= B:
        ax.axis("off"); continue
    ax.boxplot([Zs[cs == c, j] for c in range(5)], showfliers=False, widths=0.6,
               medianprops=dict(color="black"), patch_artist=True,
               boxprops=dict(facecolor="0.85", edgecolor="black", lw=0.6))
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["VL", "L", "M", "H", "VH"], fontsize=8)
    ax.set_title(names[j], fontsize=9); ax.axhline(0, color="0.6", lw=0.5, ls=":")
fig.supylabel("Standardised value (z)")
fig.suptitle(f"{AREA_NAME}: predictor distributions by prospectivity class ({TARGET_MAP})")
fig.savefig(OUT / "figures" / "F10_predictors_by_class.png"); plt.show()

# #### To show it matches the raw data, compare the occurrences with the measured lows directly. This cell does that:

z_occ, z_low = S(X_all[pos_ids]), S(X_all[low_ids])
display(pd.DataFrame({"Occurrences": np.median(z_occ, 0), "Measured lows": np.median(z_low, 0),
                      "Area": 0.0}, index=names).round(2))

# #### Test all eight predictors:

from scipy.stats import mannwhitneyu
rows = []
for j, n in enumerate(names):
    r = mannwhitneyu(z_occ[:, j], z_low[:, j], alternative="two-sided")
    rows.append({"Predictor": n, "Median occurrences": np.median(z_occ[:, j]),
                 "Median lows": np.median(z_low[:, j]), "Mann-Whitney p": r.pvalue})
sig_ol = pd.DataFrame(rows)
sig_ol.to_csv(OUT / "tables" / "T13a_occurrences_vs_measured_lows.csv", index=False)
display(sig_ol.round(4))
