"""Section 11. Prospectivity maps (area percentiles)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

ext = [transform.c, transform.c + transform.a * W, transform.f + transform.e * H, transform.f]
show = list(MODELS) + ["Consensus"]
nc = 3; nr = int(np.ceil(len(show) / nc))
fig, axes = plt.subplots(nr, nc, figsize=(6.9, 2.05 * nr), squeeze=False, layout="constrained")
for ax, n in zip(axes.flat, show):
    im = ax.imshow(to_grid(pct_full[n]), extent=ext, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.scatter(pos_xy[:, 0], pos_xy[:, 1], s=7, facecolor="white", edgecolor="black", lw=0.5)
    ax.set_title(f"{n}", fontsize=8); ax.tick_params(labelsize=6)
    ax.ticklabel_format(useOffset=False, style="plain")
for ax in axes.flat[len(show):]:
    ax.axis("off")
cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6)
cb.set_label("Prospectivity percentile (share of area ranked lower)")
fig.suptitle(f"{AREA_NAME}: one-class, PU, presence-background and unsupervised prospectivity")
fig.savefig(OUT / "figures" / "F4_prospectivity_maps.png", bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(6.2, 5))
nmod = len(POS_ONLY)
cm = plt.get_cmap("Greys", nmod + 1)
im = ax.imshow(to_grid(agree), extent=ext, cmap=cm, vmin=-0.5, vmax=nmod + 0.5, interpolation="nearest")
ax.scatter(pos_xy[:, 0], pos_xy[:, 1], s=9, facecolor="white", edgecolor="black", lw=0.6)
cb = fig.colorbar(im, ax=ax, ticks=range(nmod + 1), shrink=0.85)
cb.set_label(f"Number of methods ranking the cell in the top {int(round((1-AGREE_TOP)*100))}% of the area")
ax.set_title(f"{AREA_NAME}: cross-method agreement"); ax.ticklabel_format(useOffset=False, style="plain")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F5_agreement_map.png"); plt.show()
