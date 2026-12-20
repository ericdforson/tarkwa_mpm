"""Section 12. Map agreement between methods (Spearman correlation of area percentiles)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

sub = rng.choice(N_CELLS, size=min(50000, N_CELLS), replace=False)
corr = pd.DataFrame({n: pct_full[n][sub] for n in show}).corr(method="spearman")
corr.to_csv(OUT / "tables" / "T6_map_correlation_spearman.csv")
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(corr.values, cmap="Greys", vmin=-1, vmax=1)
ax.set_xticks(range(len(show))); ax.set_xticklabels(show, rotation=45, ha="right")
ax.set_yticks(range(len(show))); ax.set_yticklabels(show)
for i in range(len(show)):
    for j in range(len(show)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.4 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
ax.set_title("Agreement between prospectivity maps")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F6_map_correlation.png"); plt.show()
