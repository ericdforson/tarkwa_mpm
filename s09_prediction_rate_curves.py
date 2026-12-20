"""Section 9. Prediction-rate curves (held-out occurrences) and AUC summary

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

T_GRID = np.linspace(0, 1, 201)
cap = lambda p: np.array([np.mean(1 - p <= v) for v in T_GRID])
# Okabe-Ito colour-blind-safe colours. Line styles and markers are kept so curves stay distinct in greyscale print.
styles = [("-", "#0072B2", None), ("--", "#D55E00", "o"), (":", "#009E73", "s"), ("-.", "#CC79A7", "^")]
fig, axes = plt.subplots(3, 2, figsize=(6.9, 9.0))
ways = ["1. One-class", "2. PU learning", "3. Presence-background", "4. Unsupervised"]
for ax, wname in zip(axes.flat[:4], ways):
    members = [n for n in MODELS if way_of[n] == wname]
    for i, n in enumerate(members):
        ls, col, mk = styles[i % 4]
        ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4,
                label=f"{n} (AUC {oof[n].mean():.3f})")
    ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8,
            label=f"{BASELINE} (AUC {oof[BASELINE].mean():.3f})")
    ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1, label="Random")
    ax.set_title(f"Way {wname}"); ax.legend(loc="lower right")
ax = axes.flat[4]
best = perf[~perf.Model.isin(BENCH)].sort_values("AUC (presence-bg)", ascending=False).head(4).Model
for i, n in enumerate(best):
    ls, col, mk = styles[i % 4]
    ax.plot(T_GRID, cap(oof[n]), ls=ls, color=col, marker=mk, markevery=20, ms=4, lw=1.4, label=n)
ax.plot(T_GRID, cap(oof[BASELINE]), color="0.6", lw=2.2, alpha=0.8, label=BASELINE)
ax.plot([0, 1], [0, 1], color="0.7", ls=(0, (1, 2)), lw=1)
ax.set_title("Best four versus benchmark"); ax.legend(loc="lower right")
for ax in axes.flat[:5]:
    ax.set_xlabel("Fraction of area selected")
    ax.set_ylabel("Fraction of occurrences captured")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(color="0.9", lw=0.5)
ax = axes.flat[5]
pp = perf.sort_values("AUC (presence-bg)")
yy = np.arange(len(pp))
ax.barh(yy, pp["AUC (presence-bg)"], color="0.75", edgecolor="black", lw=0.6)
ax.errorbar(pp["AUC (presence-bg)"], yy, xerr=[pp["AUC (presence-bg)"] - pp["AUC 95% CI low"],
            pp["AUC 95% CI high"] - pp["AUC (presence-bg)"]], fmt="none", ecolor="black", capsize=2, lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(pp.Model); ax.axvline(0.5, color="0.5", ls=":")
ax.set_xlim(max(0.3, pp["AUC 95% CI low"].min() - 0.05), 1.0)
ax.set_xlabel("AUC (presence-background, 95% CI)")
ax.set_title("AUC summary")
fig.suptitle(f"{AREA_NAME}: prediction-rate curves from {K}-fold spatial cross-validation", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "figures" / "F2_prediction_rate_curves.png", bbox_inches="tight"); plt.show()
