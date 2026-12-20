"""Section 18. Exploration targets: extraction and characterisation

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

from scipy import ndimage
from rasterio.features import shapes as rio_shapes
from shapely.geometry import shape as shp_shape

sel = np.zeros(H * W, dtype=bool); sel[flat_idx] = pct_full[TARGET_MAP] >= TARGET_MIN_PCT
lab_grid, nlab = ndimage.label(sel.reshape(H, W), structure=np.ones((3, 3), dtype=int))
lab_flat = lab_grid.ravel()[flat_idx]
sizes = np.bincount(lab_flat, minlength=nlab + 1) * CELL_AREA_KM2
keep = np.flatnonzero(sizes >= TARGET_MIN_AREA_KM2); keep = keep[keep > 0]
remap = np.zeros(nlab + 1, dtype=int);
order = keep[np.argsort(-sizes[keep])]
remap[order] = np.arange(1, len(order) + 1)
tid_flat = remap[lab_flat]                                  # 0 = not a target
tid_grid = np.zeros(H * W, dtype="int32"); tid_grid[flat_idx] = tid_flat; tid_grid = tid_grid.reshape(H, W)
N_T = len(order)
print(f"{N_T} targets (>= {TARGET_MIN_AREA_KM2} km2) from {nlab} patches above percentile {TARGET_MIN_PCT}")
write_tif(OUT / "rasters" / f"{AREA_SLUG}_target_ids.tif", tid_flat.astype("float32"))

lin_dist = None
if LINEAMENT_FILE:
    lin = gpd.read_file(LINEAMENT_FILE).to_crs(crs)
    lgrid = rasterize([(g, 1) for g in lin.geometry if g is not None], out_shape=(H, W), transform=transform,
                      fill=0, dtype="uint8", all_touched=True)
    lin_dist = (ndimage.distance_transform_edt(lgrid == 0) * abs(transform.a) * M_PER_UNIT).ravel()[flat_idx]

in_t = np.flatnonzero(tid_flat > 0)
tx, ty = cell_xy(rows_all[in_t], cols_all[in_t])
d_occ, _ = cKDTree(pos_xy).query(np.c_[tx, ty])
agree_lab = np.sum([pct_full[n][in_t] >= TARGET_MIN_PCT for n in LABEL_MODELS], axis=0) / len(LABEL_MODELS)
cell_df = pd.DataFrame({"tid": tid_flat[in_t], "pct": pct_full[TARGET_MAP][in_t], "agree_lab": agree_lab,
                        "agree": agree[in_t] / len(unc_models), "unc": unc[in_t], "novel": mess[in_t] < 0,
                        "x": tx, "y": ty, "d_occ_km": d_occ * M_PER_UNIT / 1000})
if LD_NAME in names:
    cell_df["ld"] = ld[in_t]; cell_df["ld_pct"] = ld_pct[in_t]; cell_df["high_ld"] = high_ld[in_t]
if geo_full is not None:
    cell_df["unit"] = unit_names[geo_full[in_t]]
if lin_dist is not None:
    cell_df["lin_m"] = lin_dist[in_t]
gb = cell_df.groupby("tid")
T = pd.DataFrame({"Target": gb.size().index.values, "Area (km2)": gb.size().values * CELL_AREA_KM2,
                  "Centroid X": gb.x.mean().values, "Centroid Y": gb.y.mean().values,
                  "Mean percentile": gb.pct.mean().values, "Max percentile": gb.pct.max().values,
                  "Agreement fraction": gb.agree_lab.mean().values,
                  "All-method agreement": gb.agree.mean().values, "Cross-method SD": gb.unc.mean().values,
                  "Extrapolation share": gb.novel.mean().values})
if LD_NAME in names:
    T["Mean LD"] = gb.ld.mean().values
    T["Mean LD percentile"] = gb.ld_pct.mean().values
    T["High-LD share"] = gb.high_ld.mean().values
    T["LD class"] = np.where(T["Mean LD percentile"] >= HIGH_LD_PCT, "High LD",
                    np.where(T["Mean LD percentile"] >= 0.5, "Moderate LD", "Low LD"))
if geo_full is not None:
    dom = {t: s.value_counts(normalize=True) for t, s in gb.unit}
    T["Dominant unit"] = [dom[t].index[0] for t in T.Target]
    T["Dominant unit share"] = [dom[t].iloc[0] for t in T.Target]
    T["Second unit"] = [dom[t].index[1] if len(dom[t]) > 1 else "" for t in T.Target]
    T["Units crossed"] = [len(dom[t]) for t in T.Target]
if lin_dist is not None:
    T["Mean distance to lineament (m)"] = gb.lin_m.mean().values
    T[f"Share within {LINEAMENT_BUFFER_M} m of lineament"] = gb.lin_m.apply(lambda v: np.mean(v <= LINEAMENT_BUFFER_M)).values
occ_in = np.bincount(tid_flat[pos_ids], minlength=N_T + 1)
T["Occurrences inside"] = occ_in[T.Target]
if N_NEG:
    T["Pseudo-absences inside"] = np.bincount(tid_flat[neg_ids], minlength=N_T + 1)[T.Target]
T["Measured lows inside"] = np.bincount(tid_flat[low_ids], minlength=N_T + 1)[T.Target] if N_LOW else 0
T["Nearest occurrence (km)"] = gb.d_occ_km.min().values
T["Status"] = np.where(T["Occurrences inside"] > 0, "Known",
              np.where(T["Nearest occurrence (km)"] <= NEAR_KNOWN_KM, "Near-known", "Greenfield"))
barren = (T["Occurrences inside"] == 0) & (T["Measured lows inside"] >= 3)
T["Sampled barren"] = barren
T["Tier"] = np.where((T["Agreement fraction"] >= 0.6) & (T["Extrapolation share"] < 0.2) & ~barren, "Tier 1",
            np.where((T["Agreement fraction"] >= 0.4) & (T["Extrapolation share"] < 0.5), "Tier 2", "Tier 3"))
ll = gpd.GeoSeries(gpd.points_from_xy(T["Centroid X"], T["Centroid Y"]), crs=crs).to_crs("EPSG:4326")
T["Longitude"] = ll.x.values; T["Latitude"] = ll.y.values
T = T.sort_values(["Tier", "Agreement fraction", "Mean percentile"], ascending=[True, False, False])
T["Rank"] = np.arange(1, len(T) + 1)

zt = pd.DataFrame(S(X_all[in_t]), columns=names); zt["tid"] = tid_flat[in_t]
profile = zt.groupby("tid").mean().loc[T.Target]
profile.index = [f"T{t}" for t in T.Target]
profile.to_csv(OUT / "tables" / "T15_target_predictor_profiles_z.csv")
(OUT / "targets").mkdir(exist_ok=True)
T.to_csv(OUT / "tables" / "T14_exploration_targets.csv", index=False)

polys = [(shp_shape(gm), int(v)) for gm, v in rio_shapes(tid_grid, mask=tid_grid > 0, transform=transform)]
tg = gpd.GeoDataFrame({"Target": [v for _, v in polys]}, geometry=[gm for gm, _ in polys], crs=crs).dissolve("Target").reset_index()
tg = tg.merge(T, on="Target")
tg.to_file(OUT / "targets" / f"{AREA_SLUG}_targets.gpkg", driver="GPKG")
print(f"Targets by tier: {T.Tier.value_counts().to_dict()}  |  status: {T.Status.value_counts().to_dict()}")
display(T.round(3).head(25))

# #### Check the geology and LD of the greenfield targets. The table truncated those columns. Run:

cols = ["Rank", "Target", "Tier", "Status", "Area (km2)", "Dominant unit", "Dominant unit share",
        "Mean LD percentile", "Agreement fraction", "Extrapolation share", "Nearest occurrence (km)"]
display(T[[c for c in cols if c in T.columns]].round(3))

fig, ax = plt.subplots(figsize=(5.4, 4.6))
if geo_full is not None:
    gplot = to_grid(geo_full.astype("float32")); gplot[gplot == 0] = np.nan
    cm_ = plt.get_cmap(GEO_CMAP, len(unit_names) - 1)
    ax.imshow(gplot, extent=ext, cmap=cm_, vmin=0.5, vmax=len(unit_names) - 0.5, alpha=0.55, interpolation="nearest")
    from matplotlib.patches import Patch
    present = np.unique(geo_full[geo_full > 0])
    ax.legend(handles=[Patch(facecolor=cm_(u - 1), alpha=0.55, label=unit_names[u]) for u in present],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, title="Geology", frameon=False)
else:
    ax.imshow(to_grid(pct_full[TARGET_MAP]), extent=ext, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
tg.boundary.plot(ax=ax, color="black", lw=0.9)
for t, x_, y_, tier in zip(T.Target, T["Centroid X"], T["Centroid Y"], T.Tier):
    if tier != "Tier 3" or N_T <= 60:
        ax.text(x_, y_, f"T{t}", fontsize=6.5 if N_T > 30 else 7, ha="center", va="center", fontweight="bold" if tier == "Tier 1" else "normal",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
ax.scatter(pos_xy[:, 0], pos_xy[:, 1], s=8, marker="^", facecolor="white", edgecolor="black", lw=0.5, label="Gold occurrences")
ax.set_title(f"{AREA_NAME}: exploration targets ({TARGET_MAP} ≥ {TARGET_MIN_PCT:.2f} percentile)")
ax.ticklabel_format(useOffset=False, style="plain"); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(OUT / "figures" / "F11_targets_on_geology.png", bbox_inches="tight"); plt.show()

top = profile.head(min(20, len(profile)))
fig, ax = plt.subplots(figsize=(0.55 * B + 2.5, 0.32 * len(top) + 1.5))
im = ax.imshow(top.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(B)); ax.set_xticklabels(names, rotation=45, ha="right")
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index)
for i in range(top.shape[0]):
    for j in range(B):
        v = top.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 1.3 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="Mean z-score in target")
ax.set_title("Predictor profile of the highest-ranked targets")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F12_target_profiles.png"); plt.show()
