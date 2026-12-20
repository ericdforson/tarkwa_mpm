"""Section 19. Sensitivity to the spatial block size

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

bs_rows = []
for fct in [1.0] + list(BLOCK_SENS_FACTORS):
    bm = BLOCK_SIZE_M * fct
    r_ = make_folds(bm)
    if r_ is None:
        print(f"Block {bm/1000:.1f} km: fewer than 3 occupied blocks, skipped"); continue
    fl_, gp_, gn_, fn_, nb_, gl_, flo_ = r_
    o_ = {n: oof[n] for n in LEAD_MODELS} if fct == 1.0 else cv_eval(LEAD_MODELS, fold_set=(fl_, gp_, fn_, flo_))[0]
    for n in LEAD_MODELS:
        ci = block_boot(o_[n], gp_, np.mean)
        bs_rows.append({"Block size (km)": bm / 1000, "Folds": len(fl_), "Model": n, "AUC": o_[n].mean(),
                        "CI low": ci[0], "CI high": ci[1], "Captured in top 10% area": np.mean(1 - o_[n] <= 0.10)})
    print(f"Block {bm/1000:.1f} km done")
bs_tab = pd.DataFrame(bs_rows)
bs_tab.to_csv(OUT / "tables" / "T16_block_size_sensitivity.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4))
for i, n in enumerate(LEAD_MODELS):
    d_ = bs_tab[bs_tab.Model == n].sort_values("Block size (km)")
    ls, col, mk = [("-", "#0072B2", "o"), ("--", "#D55E00", "s"), (":", "#009E73", "^"), ("-.", "#CC79A7", "D"),
                       ((0, (5, 1)), "black", "v"), ((0, (3, 1, 1, 1)), "0.45", "P")][i % 6]
    ax.errorbar(d_["Block size (km)"], d_["AUC"], yerr=[d_["AUC"] - d_["CI low"], d_["CI high"] - d_["AUC"]],
                ls=ls, color=col, marker=mk or "D", capsize=3, label=n)
ax.set_xscale("log"); ax.set_xticks(sorted(bs_tab["Block size (km)"].unique()))
ax.set_xticklabels([f"{v:g}" for v in sorted(bs_tab["Block size (km)"].unique())]); ax.minorticks_off()
ax.set_xlabel("Spatial block size (km)"); ax.set_ylabel("Spatial-CV AUC (presence-background)")
ax.legend(); ax.grid(color="0.9"); ax.set_title(f"{AREA_NAME}: block-size sensitivity")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F13_block_size_sensitivity.png"); plt.show()
bs_tab.pivot(index="Model", columns="Block size (km)", values="AUC").round(3)
