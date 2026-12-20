"""Section 21. Module B. Which way recovers which control? (dual-control analysis)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

grp_cols = {}
for gname, members in CONTROL_GROUPS.items():
    miss = [m for m in members if m not in names]
    if miss:
        raise ValueError(f"CONTROL_GROUPS '{gname}' lists {miss}, which are not predictor names {names}")
    grp_cols[gname] = [names.index(m) for m in members]
gnames = list(grp_cols)

grp_res = {"All predictors": (oof, oof_neg, oof_low)}
for gname, cols in grp_cols.items():
    t = time.time(); grp_res[gname] = cv_eval(LEAD_MODELS, cols)
    print(f"{gname}: spatial CV done ({time.time()-t:.0f}s)")
rows_ = []
for gname, (o_, on_, ol_) in grp_res.items():
    for n in LEAD_MODELS:
        ci = block_boot(o_[n], g_pos, np.mean)
        d = {"Predictor set": gname, "Model": n, "AUC (presence-bg)": o_[n].mean(), "CI low": ci[0], "CI high": ci[1]}
        if N_LOW:
            d["ROC AUC vs measured lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[o_[n], ol_[n]])
        if N_NEG:
            d["ROC AUC vs pseudo-absences"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[o_[n], on_[n]])
        rows_.append(d)
grp_tab = pd.DataFrame(rows_)
full_auc = grp_tab[grp_tab["Predictor set"] == "All predictors"].set_index("Model")["AUC (presence-bg)"]
grp_tab["Recovery ratio"] = [(a - 0.5) / max(full_auc[m] - 0.5, 1e-9) for a, m in zip(grp_tab["AUC (presence-bg)"], grp_tab.Model)]
grp_tab.to_csv(OUT / "tables" / "T18_group_only_CV.csv", index=False)
display(grp_tab.pivot(index="Model", columns="Predictor set", values="AUC (presence-bg)").round(3))

# group permutation importance on final models
rng_gpi = np.random.default_rng(RANDOM_STATE)    # own generator, so T19 does not depend on the cells run before
gpi = {}
for n, m in final.items():
    base_auc = auc_of(m, Xcomb); row = {}
    for gname, cols in grp_cols.items():
        d = []
        for rpt in range(PI_REPEATS):
            Xc = Xcomb.copy(); pr = rng_gpi.permutation(len(Xc)); Xc[:, cols] = Xc[pr][:, cols]
            d.append(base_auc - auc_of(m, Xc))
        row[gname] = np.mean(d)
    gpi[n] = row
gpi = pd.DataFrame(gpi).T
gpi["Structural share of group importance"] = gpi[gnames[0]].clip(lower=0) / gpi[gnames].clip(lower=0).sum(axis=1).replace(0, np.nan)
gpi.to_csv(OUT / "tables" / "T19_group_permutation_importance.csv")
display(gpi.round(3))

fig, axs = plt.subplots(2, 1, figsize=(6.9, 7.2), layout="constrained")
sets = list(grp_res); w = 0.8 / len(sets); hatch = ["", "///", "..."]; fc = ["0.25", "0.65", "white"]
for i, sname in enumerate(sets):
    v = grp_tab[grp_tab["Predictor set"] == sname].set_index("Model").loc[LEAD_MODELS]
    xx = np.arange(len(LEAD_MODELS)) + (i - (len(sets) - 1) / 2) * w
    axs[0].bar(xx, v["AUC (presence-bg)"], w, color=fc[i % 3], hatch=hatch[i % 3], edgecolor="black", lw=0.6, label=sname)
    axs[0].errorbar(xx, v["AUC (presence-bg)"], yerr=[v["AUC (presence-bg)"] - v["CI low"], v["CI high"] - v["AUC (presence-bg)"]],
                    fmt="none", ecolor="black", capsize=2, lw=0.7)
axs[0].set_xticks(range(len(LEAD_MODELS))); axs[0].set_xticklabels(LEAD_MODELS, rotation=20, ha="right")
axs[0].axhline(0.5, color="0.5", ls=":"); axs[0].set_ylim(0.4, 1.0); axs[0].set_ylabel("Spatial-CV AUC (presence-background)")
axs[0].legend(fontsize=7); axs[0].set_title("Group-only spatial cross-validation")
mods = list(gpi.index); xx = np.arange(len(mods))
for i, gname in enumerate(gnames):
    axs[1].bar(xx + (i - 0.5) * 0.38, gpi[gname], 0.38, color=fc[i % 3], hatch=hatch[(i + 1) % 3], edgecolor="black", lw=0.6, label=gname)
axs[1].set_xticks(xx); axs[1].set_xticklabels(mods, rotation=30, ha="right"); axs[1].axhline(0, color="black", lw=0.6)
axs[1].set_ylabel("Fall in AUC when the group is shuffled"); axs[1].legend(fontsize=7)
axs[1].set_title("Group permutation importance (final models)")
fig.suptitle(f"{AREA_NAME}: structural versus radiometric control by method")
fig.savefig(OUT / "figures" / "F15_dual_control_recovery.png"); plt.show()

cls_d, grid_d = MODELS[DUAL_MODEL]
grp_pct = {}
for gname, cols in grp_cols.items():
    prm = tune(cls_d, grid_d, Xp[:, cols], g_pos, DUAL_MODEL, Xbg[:, cols], Xev[:, cols])[0] if grid_d else {}
    m = cls_d(**prm).fit(Xp[:, cols], Xbg[:, cols], {"pos_xy": pos_xy, "Xn": Xn[:, cols] if N_NEG else None})
    s_ = np.empty(N_CELLS, "float32")
    for i in range(0, N_CELLS, CHUNK):
        s_[i:i + CHUNK] = m.score(S(X_all[i:i + CHUNK])[:, cols])
    grp_pct[gname] = (rankdata(s_) / N_CELLS).astype("float32")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_{DUAL_MODEL.replace('-', '').replace(' ', '_')}_{gname.split('/')[0].strip().replace(' ', '_')}_only_percentile.tif", grp_pct[gname])
sA, sB = (grp_pct[g] >= 0.90 for g in gnames)
dual = np.select([sA & sB, sA & ~sB, ~sA & sB], [3, 1, 2], 0).astype("int8")   # 3 both, 1 structural, 2 radiometric
write_tif(OUT / "rasters" / f"{AREA_SLUG}_dual_control_class.tif", dual.astype("float32"))
cat_names = ["Neither", f"{gnames[0]} only", f"{gnames[1]} only", "Both (dual control)"]
dual_tab = pd.DataFrame({"Category": cat_names,
                         "Area (km2)": [np.sum(dual == c) * CELL_AREA_KM2 for c in range(4)],
                         "Area share (%)": [100 * np.mean(dual == c) for c in range(4)],
                         "Occurrences (fit)": [int(np.sum(dual[pos_ids] == c)) for c in range(4)]})
# held-out version: group-only spatial-CV percentiles of DUAL_MODEL (Section 21, test 1)
hA, hB = (grp_res[g][0][DUAL_MODEL] >= 0.90 for g in gnames)
dual_ho = np.select([hA & hB, hA & ~hB, ~hA & hB], [3, 1, 2], 0)
dual_tab.insert(3, "Occurrences (held-out)", [int(np.sum(dual_ho == c)) for c in range(4)])
if N_LOW:
    dual_tab["Measured lows"] = [int(np.sum(dual[low_ids] == c)) for c in range(4)]
dual_tab["Held-out occurrences per 100 km2"] = 100 * dual_tab["Occurrences (held-out)"] / dual_tab["Area (km2)"].replace(0, np.nan)
dual_tab.to_csv(OUT / "tables" / "T20_dual_control_zones.csv", index=False)
display(dual_tab.round(2))

fig, axd_ = plt.subplot_mosaic([["a", "b"], ["c", "c"]], figsize=(6.9, 6.9), layout="constrained")
axs = np.array([axd_["a"], axd_["b"], axd_["c"]], dtype=object)
for ax, gname in zip(axs[:2], gnames):
    im = ax.imshow(to_grid(grp_pct[gname]), extent=ext, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"{DUAL_MODEL}: {gname} only")
fig.colorbar(im, ax=axs[:2].tolist(), shrink=0.8, label="Area percentile")
DUAL_COLS = ["white", "#56B4E9", "#E69F00", "#B2182B"]   # neither, structural only, radiometric only, both
cm4 = plt.matplotlib.colors.ListedColormap(DUAL_COLS)
axs[2].imshow(to_grid(dual.astype("float32")), extent=ext, cmap=cm4, vmin=-0.5, vmax=3.5, interpolation="nearest")
from matplotlib.patches import Patch
axs[2].legend(handles=[Patch(facecolor=c, edgecolor="black", label=l) for c, l in zip(DUAL_COLS, cat_names)],
              loc="lower left", fontsize=7, framealpha=0.9)
axs[2].set_title("Top-10% zones by control")
for ax in axs:
    ax.scatter(pos_xy[:, 0], pos_xy[:, 1], s=8, marker="^", facecolor="white", edgecolor="black", lw=0.5)
    ax.ticklabel_format(useOffset=False, style="plain"); ax.tick_params(labelsize=7)
fig.savefig(OUT / "figures" / "F16_dual_control_maps.png"); plt.show()

# control support of each exploration target
if N_T:
    tsel = tid_flat > 0
    cs_ = pd.DataFrame({"Target": tid_flat[tsel], gnames[0]: grp_pct[gnames[0]][tsel], gnames[1]: grp_pct[gnames[1]][tsel]}).groupby("Target").mean()
    T = T.drop(columns=[c for c in T.columns if c.startswith("Mean pct ")], errors="ignore")
    T[f"Mean pct {gnames[0]}"] = cs_.loc[T.Target, gnames[0]].values
    T[f"Mean pct {gnames[1]}"] = cs_.loc[T.Target, gnames[1]].values
    a_, b_ = T[f"Mean pct {gnames[0]}"] >= 0.8, T[f"Mean pct {gnames[1]}"] >= 0.8
    T["Control support"] = np.select([a_ & b_, a_, b_], ["Dual", gnames[0], gnames[1]], "Combined only")
    T.to_csv(OUT / "tables" / "T14_exploration_targets.csv", index=False)
    tg = tg[["Target", "geometry"]].merge(T, on="Target"); tg.to_file(OUT / "targets" / f"{AREA_SLUG}_targets.gpkg", driver="GPKG")
    print("Targets by control support:", T["Control support"].value_counts().to_dict())
    display(T[["Rank", "Target", "Tier", "Status", "Area (km2)"] +
              [c for c in ["LD class", "Dominant unit"] if c in T.columns] +
              [f"Mean pct {gnames[0]}", f"Mean pct {gnames[1]}", "Control support"]].round(3).head(25))

lA, lB = (grp_res[g][2][DUAL_MODEL] >= 0.90 for g in gnames)
dual_lo = np.select([lA & lB, lA & ~lB, ~lA & lB], [3, 1, 2], 0)
dual_tab["Measured lows (held-out)"] = [int(np.sum(dual_lo == c)) for c in range(4)]
dual_tab["Occurrence share of sampled cells, held-out (%)"] = (
    100 * dual_tab["Occurrences (held-out)"] /
    (dual_tab["Occurrences (held-out)"] + dual_tab["Measured lows (held-out)"]).replace(0, np.nan))
dual_tab.to_csv(OUT / "tables" / "T20_dual_control_zones.csv", index=False)
display(dual_tab.round(2))
