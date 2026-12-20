"""Section 14. Permutation importance (final models)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

ev_sub = Xev[rng.choice(len(Xev), size=min(PI_BG, len(Xev)), replace=False)]
Xcomb = np.r_[Xp, ev_sub]
def auc_of(m, Xc):
    s = m.score(Xc); return percentile_vs(s[:N_POS], np.sort(s[N_POS:])).mean()
imp = {}
for n, m in final.items():
    base_auc = auc_of(m, Xcomb); drops = []
    for j in range(B):
        d = []
        for rpt in range(PI_REPEATS):
            Xc = Xcomb.copy(); Xc[:, j] = rng.permutation(Xc[:, j]); d.append(base_auc - auc_of(m, Xc))
        drops.append(np.mean(d))
    imp[n] = drops
imp = pd.DataFrame(imp, index=names)
imp.to_csv(OUT / "tables" / "T8_permutation_importance.csv")
nc = 4; nr = int(np.ceil(len(imp.columns) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 0.28 * B * nr + 1.6 * nr), squeeze=False)
for ax, n in zip(axes.flat, imp.columns):
    v = imp[n].sort_values()
    ax.barh(v.index, v.values, color="0.7", edgecolor="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.6); ax.set_title(n, fontsize=10); ax.tick_params(labelsize=8)
for ax in axes.flat[len(imp.columns):]:
    ax.axis("off")
fig.supxlabel("Mean drop in AUC when the predictor is permuted")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F7_permutation_importance.png"); plt.show()
imp.round(3)
