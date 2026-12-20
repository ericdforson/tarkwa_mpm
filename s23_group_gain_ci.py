"""Section 23. Block-bootstrap intervals of the AUC gain from combining predictor groups

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

rb = np.random.default_rng(RANDOM_STATE)
ug = np.unique(g_pos)
idx_by = {g: np.flatnonzero(g_pos == g) for g in ug}
draws_idx = [np.concatenate([idx_by[g] for g in rb.choice(ug, len(ug), replace=True)]) for _ in range(N_BOOT)]

rows = []
for n in LEAD_MODELS:
    full = grp_res["All predictors"][0][n]
    grp = {g: grp_res[g][0][n] for g in gnames}
    for g in gnames:
        d = [full[i].mean() - grp[g][i].mean() for i in draws_idx]
        rows.append({"Model": n, "Comparison": f"All minus {g}",
                     "Gain": full.mean() - grp[g].mean(),
                     "CI low": np.percentile(d, 2.5), "CI high": np.percentile(d, 97.5),
                     "Share of draws with gain > 0": np.mean(np.array(d) > 0)})
    # gain over the better single group, chosen within each bootstrap draw
    d = [full[i].mean() - max(grp[g][i].mean() for g in gnames) for i in draws_idx]
    best = max(gnames, key=lambda g: grp[g].mean())
    rows.append({"Model": n, "Comparison": "All minus better group",
                 "Gain": full.mean() - grp[best].mean(),
                 "CI low": np.percentile(d, 2.5), "CI high": np.percentile(d, 97.5),
                 "Share of draws with gain > 0": np.mean(np.array(d) > 0)})

gain = pd.DataFrame(rows)
gain.to_csv(OUT / "tables" / "T23_group_gain_CI.csv", index=False)
display(gain.round(3))
