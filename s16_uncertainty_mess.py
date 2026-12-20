"""Section 16. Cross-method uncertainty and extrapolation risk (MESS)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

unc_models = list(POS_ONLY)
_mean = np.zeros(N_CELLS, "float64")
for n in unc_models:
    _mean += pct_full[n]
_mean /= len(unc_models)
unc = np.zeros(N_CELLS, "float64")
for n in unc_models:
    unc += (pct_full[n] - _mean) ** 2
unc = np.sqrt(unc / len(unc_models)).astype("float32"); del _mean
write_tif(OUT / "rasters" / f"{AREA_SLUG}_crossmethod_SD.tif", unc)

ref_occ = X_all[pos_ids]
mess = np.full(N_CELLS, np.inf, dtype="float32")
mod_var = np.zeros(N_CELLS, dtype="int16")          # most dissimilar variable
for j in range(B):
    s_ = np.sort(ref_occ[:, j]); mn, mx = s_[0], s_[-1]; rj = (mx - mn) if mx > mn else 1.0
    for i in range(0, N_CELLS, CHUNK):
        v = X_all[i:i + CHUNK, j]
        f = 100.0 * np.searchsorted(s_, v, "left") / len(s_)
        sim = np.where(f == 0, (v - mn) / rj * 100, np.where(f <= 50, 2 * f,
              np.where(f < 100, 2 * (100 - f), (mx - v) / rj * 100))).astype("float32")
        seg = mess[i:i + CHUNK]; segv = mod_var[i:i + CHUNK]
        upd = sim < seg
        seg[upd] = sim[upd]; segv[upd] = j
write_tif(OUT / "rasters" / f"{AREA_SLUG}_MESS.tif", mess)
novel = mess < 0
print(f"Cells outside the occurrence envelope (MESS < 0): {novel.mean()*100:.1f}% of the area")
mod_tab = (pd.Series(np.array(names)[mod_var[novel]]).value_counts(normalize=True) * 100).round(1)
mod_tab.rename("Share of novel cells (%)").to_csv(OUT / "tables" / "T9_MESS_most_dissimilar_variable.csv")
print("Most dissimilar variable in novel cells (%):"); print(mod_tab.to_string())

fig, axs = plt.subplots(2, 1, figsize=(5.6, 8.6), layout="constrained")
im = axs[0].imshow(to_grid(unc), extent=ext, cmap="Greys", interpolation="nearest")
fig.colorbar(im, ax=axs[0], shrink=0.85, label="SD of area percentiles across methods")
axs[0].set_title("Cross-method uncertainty")
from matplotlib.colors import TwoSlopeNorm
im = axs[1].imshow(to_grid(np.clip(mess, -50, 100)), extent=ext, cmap="RdBu", norm=TwoSlopeNorm(vmin=-50, vcenter=0, vmax=100),
                   interpolation="nearest")
fig.colorbar(im, ax=axs[1], shrink=0.85, label="MESS (negative = outside occurrence envelope)")
axs[1].set_title("Extrapolation risk (MESS)")
for ax in axs:
    ax.scatter(pos_xy[:, 0], pos_xy[:, 1], s=7, facecolor="white", edgecolor="black", lw=0.5)
    ax.ticklabel_format(useOffset=False, style="plain"); ax.tick_params(labelsize=7)
fig.savefig(OUT / "figures" / "F8_uncertainty_MESS.png"); plt.show()

pc = pct_full["Consensus"]
for lab, lo, hi in [("Very low", 0, .60), ("Low", .60, .80), ("Moderate", .80, .90),
                    ("High", .90, .95), ("Very high", .95, 1.01)]:
    sel = (pc >= lo) & (pc < hi)
    print(f"{lab:10s} {100 * novel[sel].mean():5.1f}% of the class lies outside the occurrence envelope")
