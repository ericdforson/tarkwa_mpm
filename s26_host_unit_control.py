"""Section 26. Structural versus radiometric control within each host unit

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

if geo_full is None or "grp_res" not in globals():
    print("Skipped: needs the geology of Section 17 and the group-only CV of Section 21.")
else:
    occ_unit = unit_names[geo_full[pos_ids]]
    hosts_ = list(pd.Series(occ_unit).value_counts().index[:2])
    print("Host units:", hosts_)
    rows_h = []
    for u in hosts_:
        sel = occ_unit == u; gu = g_pos[sel]
        ubk = np.unique(gu); ib = {b: np.flatnonzero(gu == b) for b in ubk}
        rr = np.random.default_rng(RANDOM_STATE)
        bidx = [np.concatenate([ib[b] for b in rr.choice(ubk, len(ubk), replace=True)]) for _ in range(N_BOOT)]
        for n in LEAD_MODELS:
            pa = grp_res["All predictors"][0][n][sel]
            pg = {g: grp_res[g][0][n][sel] for g in gnames}
            a_all = pa.mean(); a_g = {g: pg[g].mean() for g in gnames}
            rec = {g: (a_g[g] - 0.5) / (a_all - 0.5) if a_all > 0.5 else np.nan for g in gnames}
            bs_rec = {g: [] for g in gnames}; bs_gain = {g: [] for g in gnames}; bs_diff = []
            for bi in bidx:
                A = pa[bi].mean(); G = {g: pg[g][bi].mean() for g in gnames}
                for g in gnames:
                    bs_gain[g].append(A - G[g])
                    bs_rec[g].append((G[g] - 0.5) / (A - 0.5) if A > 0.55 else np.nan)
                bs_diff.append(bs_rec[gnames[0]][-1] - bs_rec[gnames[1]][-1])
            d = {"Host unit": u, "Model": n, "Occurrence cells": int(sel.sum()), "Blocks": len(ubk), "AUC, all layers": a_all}
            for g in gnames:
                s_ = g.split("/")[0].strip()
                d.update({f"AUC, {s_} only": a_g[g], f"Recovery, {s_}": rec[g],
                          f"Recovery, {s_}, CI low": np.nanpercentile(bs_rec[g], 2.5), f"Recovery, {s_}, CI high": np.nanpercentile(bs_rec[g], 97.5),
                          f"Gain over {s_}": a_all - a_g[g],
                          f"Gain over {s_}, CI low": np.nanpercentile(bs_gain[g], 2.5), f"Gain over {s_}, CI high": np.nanpercentile(bs_gain[g], 97.5)})
            d["Recovery difference (structural minus radiometric)"] = rec[gnames[0]] - rec[gnames[1]]
            d["Difference CI low"] = np.nanpercentile(bs_diff, 2.5); d["Difference CI high"] = np.nanpercentile(bs_diff, 97.5)
            rows_h.append(d)
    host_tab = pd.DataFrame(rows_h)
    host_tab["Ratio interpretable (AUC all layers at least 0.6)"] = host_tab["AUC, all layers"] >= 0.6
    host_tab.to_csv(OUT / "tables" / "T26a_dual_control_by_host_unit.csv", index=False)
    display(host_tab.round(3))

    if "dual_ho" in globals():
        zt = pd.crosstab(pd.Series(occ_unit, name="Host unit"),
                         pd.Series(np.array(cat_names)[dual_ho], name="Held-out zone")).reindex(columns=cat_names, fill_value=0)
        zt.to_csv(OUT / "tables" / "T26b_heldout_dual_zones_by_host_unit.csv")
        display(zt)
        from scipy.stats import fisher_exact, chi2_contingency
        zh = zt.loc[[h for h in hosts_ if h in zt.index]]          # the two host units analysed above
        if len(zh) == 2 and cat_names[-1] in zh.columns:
            d_ = zh[cat_names[-1]].values; n_ = zh.sum(axis=1).values
            _, p_f = fisher_exact([[d_[0], n_[0] - d_[0]], [d_[1], n_[1] - d_[1]]])
            keep_ = zh.columns[zh.sum(axis=0) > 0]
            chi_, p_c, dof_, _ = chi2_contingency(zh[keep_].values)
            zt_test = pd.DataFrame([
                {"Test": "Fisher exact, dual-control zone against the other zones", "Statistic": np.nan, "df": np.nan, "p": p_f},
                {"Test": "Chi-square, all zones", "Statistic": chi_, "df": dof_, "p": p_c}])
            zt_test.to_csv(OUT / "tables" / "T26c_zone_tests_by_host_unit.csv", index=False)
            display(zt_test.round(4))

    s0, s1 = (g.split("/")[0].strip() for g in gnames)
    fig, axs = plt.subplots(1, len(hosts_), figsize=(6.2 * len(hosts_), 4.2), sharey=True, layout="constrained", squeeze=False)
    F22_MODELS = [m for m in LEAD_MODELS if MODELS[m][0].uses_labels]    # recovery ratios of unsupervised models are unstable
    xx = np.arange(len(F22_MODELS)); w = 0.36
    for ax, u in zip(axs[0], hosts_):
        d_ = host_tab[host_tab["Host unit"] == u].set_index("Model").reindex(F22_MODELS)
        for j, (s_, fc, hh) in enumerate([(s0, "0.3", ""), (s1, "white", "///")]):
            y = d_[f"Recovery, {s_}"]
            ax.bar(xx + (j - 0.5) * w, y, w, color=fc, edgecolor="black", hatch=hh, label=s_,
                   yerr=[np.clip(y - d_[f"Recovery, {s_}, CI low"], 0, None), np.clip(d_[f"Recovery, {s_}, CI high"] - y, 0, None)], capsize=2, error_kw=dict(lw=0.8))
        ax.axhline(1, color="0.4", ls="--", lw=0.8)
        ax.set_xticks(xx); ax.set_xticklabels(F22_MODELS, rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{u} (n = {int(d_['Occurrence cells'].iloc[0])}, {int(d_['Blocks'].iloc[0])} blocks)", fontsize=9)
        ax.grid(axis="y", color="0.9")
    axs[0][0].set_ylabel("Recovery ratio (1 = group alone matches all layers)")
    axs[0][0].legend(fontsize=8)
    fig.savefig(OUT / "figures" / "F22_dual_control_by_host_unit.png"); plt.show()
