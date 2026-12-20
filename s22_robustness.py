"""Section 22. Robustness checks

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

import platform, sklearn, scipy, rasterio as _rio, geopandas as _gpd, matplotlib as _mpl
print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__, "| scipy", scipy.__version__, "| rasterio", _rio.__version__,
      "| geopandas", _gpd.__version__, "| matplotlib", _mpl.__version__,
      "| elapid", (elapid.__version__ if HAVE_ELAPID else "not installed"))

# ---------- 2. Supervised benchmarks with repeated pseudo-absence draws ----------
N_DRAWS = 20
BENCHES = ["KNN benchmark", "NB benchmark", "RF benchmark"]
b_ = BLOCK_SIZE_M / M_PER_UNIT
blk = lambda xy: (np.floor((xy[:, 0] - x0) / b_).astype(int) * 100000 + np.floor((xy[:, 1] - y0) / b_).astype(int))
b2f = {g_pos[i]: k for k, (tr, te) in enumerate(folds) for i in te}
all_xy = np.c_[cell_xy(rows_all, cols_all)]
d_occ_all = cKDTree(pos_xy).query(all_xy)[0] * M_PER_UNIT
far_cells = np.flatnonzero(d_occ_all >= NEG_BUFFER_M)

def draw_pseudo_absences(seed, n=N_POS):
    """Random cells at least NEG_BUFFER_M from every occurrence and from each other (the rule used for the original pseudo-absences)."""
    r = np.random.default_rng(seed); picked = []
    for c in r.permutation(far_cells):
        if picked and np.min(np.hypot(*(all_xy[picked] - all_xy[c]).T)) * M_PER_UNIT < NEG_BUFFER_M:
            continue
        picked.append(c)
        if len(picked) == n:
            break
    return np.array(picked)

rows_draw = []
for s in range(N_DRAWS):
    ids = draw_pseudo_absences(1000 + s)
    Xd = S(X_all[ids]); bd = blk(all_xy[ids])
    fd = np.array([b2f.get(b, b % K) for b in bd])           # fold of each new pseudo-absence
    o_d = cv_eval(BENCHES, neg_override=lambda k, tr: Xd[fd != k])[0]
    for n in BENCHES:
        rows_draw.append({"draw": s + 1, "Model": n, "AUC": o_d[n].mean(),
                          "Bagging-PU minus benchmark": oof["Bagging-PU"].mean() - o_d[n].mean()})
    print(f"draw {s+1}/{N_DRAWS} done")
draws = pd.DataFrame(rows_draw)
draws.to_csv(OUT / "tables" / "T21_benchmarks_repeated_pseudoabsence_draws.csv", index=False)
summ = draws.groupby("Model").agg(AUC_mean=("AUC", "mean"), AUC_sd=("AUC", "std"), AUC_min=("AUC", "min"), AUC_max=("AUC", "max"),
                                  diff_mean=("Bagging-PU minus benchmark", "mean"), diff_min=("Bagging-PU minus benchmark", "min"),
                                  diff_max=("Bagging-PU minus benchmark", "max"))
summ.to_csv(OUT / "tables" / "T21_summary.csv")
print(f"Bagging-PU AUC (no pseudo-absences used) = {oof['Bagging-PU'].mean():.3f}")
display(summ.round(3))

# ---------- 3. Block-bootstrap CIs of the recovery ratios ----------
rb = np.random.default_rng(RANDOM_STATE); ug = np.unique(g_pos); idx_by = {g: np.flatnonzero(g_pos == g) for g in ug}
draws_idx = [np.concatenate([idx_by[g] for g in rb.choice(ug, len(ug), replace=True)]) for _ in range(N_BOOT)]
rr_rows = []
for gname in gnames:
    for n in LEAD_MODELS:
        full, grp = grp_res["All predictors"][0][n], grp_res[gname][0][n]
        vals = [(grp[i].mean() - 0.5) / (full[i].mean() - 0.5) for i in draws_idx if full[i].mean() > 0.5]
        rr_rows.append({"Group": gname, "Model": n, "Recovery ratio": (grp.mean() - 0.5) / (full.mean() - 0.5),
                        "CI low": np.percentile(vals, 2.5), "CI high": np.percentile(vals, 97.5)})
rr = pd.DataFrame(rr_rows); rr.to_csv(OUT / "tables" / "T22_recovery_ratio_CI.csv", index=False)
display(rr.round(3))
