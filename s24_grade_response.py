"""Section 24. Does held-out prospectivity follow assay grade?

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

if "bh" not in globals():
    def bh(p):
        """Benjamini and Hochberg adjusted p values."""
        p = np.asarray(p, float); n = len(p); o = np.argsort(p)
        q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty(n); out[o] = np.minimum(q, 1); return out
AU_FIELD = globals().get("AU_FIELD", "Au_ppb")
GRADE_BINS = [0, 10, 25, 50, 150, 500, np.inf]          # ppb
GRADE_MODELS = ["Bagging-PU", "MaxEnt", "OC-SVM", "Consensus", "Isolation Forest"] + BENCH
if AU_FIELD not in geo_pts.columns:
    raise ValueError(f"AU_FIELD '{AU_FIELD}' is not a column of {GEOCHEM_FILE}: {list(geo_pts.columns)}")

# highest assay in every sampled cell
_r, _c = rasterio.transform.rowcol(transform, geo_pts.geometry.x.values, geo_pts.geometry.y.values)
_r, _c = np.asarray(_r), np.asarray(_c)
_ok = (_r >= 0) & (_r < H) & (_c >= 0) & (_c < W)
_flat = _r[_ok] * W + _c[_ok]
_pos = np.searchsorted(flat_idx, _flat); _pos = np.clip(_pos, 0, N_CELLS - 1)
_hit = flat_idx[_pos] == _flat
cell_au = pd.Series(pd.to_numeric(geo_pts[AU_FIELD], errors="coerce").values[_ok][_hit]).groupby(_pos[_hit]).max()
au_pos = cell_au.reindex(pos_ids).values
au_low = cell_au.reindex(low_ids).values if N_LOW else np.array([])
print(f"Grades found for {np.isfinite(au_pos).sum()} of {N_POS} occurrence cells and {np.isfinite(au_low).sum()} of {N_LOW} low cells")

au_s = np.r_[au_pos, au_low]
g_s = np.r_[g_pos, g_low] if N_LOW else g_pos.copy()
lg = np.log10(np.clip(au_s, 0.5, None))
is_low = np.r_[np.zeros(N_POS, bool), np.ones(N_LOW, bool)]
ub_ = np.unique(g_s); idx_by_ = {b: np.flatnonzero(g_s == b) for b in ub_}
rb_ = np.random.default_rng(RANDOM_STATE)
boot_idx = [np.concatenate([idx_by_[b] for b in rb_.choice(ub_, len(ub_), replace=True)]) for _ in range(N_BOOT)]

def rho_ci(p, sel):
    base = np.flatnonzero(sel & np.isfinite(au_s) & np.isfinite(p))
    r0 = spearmanr(lg[base], p[base])[0]
    bs = []
    for bi in boot_idx:
        b2 = bi[np.isin(bi, base)]
        if len(b2) > 10:
            bs.append(spearmanr(lg[b2], p[b2])[0])
    bs = np.array(bs)
    return r0, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), boot_p(bs), len(base)

rows_r, rows_b = [], []
labels_bin = [f"{GRADE_BINS[i]:g} to {GRADE_BINS[i+1]:g} ppb" if np.isfinite(GRADE_BINS[i+1]) else f"above {GRADE_BINS[i]:g} ppb"
              for i in range(len(GRADE_BINS) - 1)]
bin_of = np.digitize(au_s, GRADE_BINS[1:-1], right=True)
for n in GRADE_MODELS:
    p = np.r_[oof[n], oof_low[n]] if N_LOW else oof[n]
    for sname, sel in [("All sampled cells", np.ones(len(p), bool)), ("Measured lows only (at or below 50 ppb)", is_low)]:
        if sel.sum() < 20:
            continue
        r0, lo_, hi_, pp, nn = rho_ci(p, sel)
        rows_r.append({"Model": n, "Cells": sname, "n": nn, "Spearman rho": r0, "CI low": lo_, "CI high": hi_, "Bootstrap p": pp})
    for b in range(len(labels_bin)):
        sel = (bin_of == b) & np.isfinite(au_s)
        if sel.sum():
            rows_b.append({"Model": n, "Grade class": labels_bin[b], "Cells": int(sel.sum()),
                           "Mean held-out percentile": np.mean(p[sel]), "Share in top 10% of area": np.mean(p[sel] >= 0.90)})
rho_tab = pd.DataFrame(rows_r)
rho_tab["BH q"] = bh(rho_tab["Bootstrap p"].clip(lower=1.0 / N_BOOT).values)
bin_tab = pd.DataFrame(rows_b)
rho_tab.to_csv(OUT / "tables" / "T24a_grade_vs_heldout_percentile.csv", index=False)
bin_tab.to_csv(OUT / "tables" / "T24b_heldout_percentile_by_grade_class.csv", index=False)
display(rho_tab.round(3)); display(bin_tab.pivot(index="Grade class", columns="Model", values="Mean held-out percentile").reindex(labels_bin).round(3))

styles_g = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ((0, (5, 1)), "v"), ((0, (1, 1)), "P"), ((0, (3, 1, 1, 1)), "X"), ((0, (5, 5)), "*")]
fig, axs = plt.subplots(2, 1, figsize=(6.9, 6.6), layout="constrained")
xx = np.arange(len(labels_bin))
for (ls, mk), n in zip(styles_g, GRADE_MODELS):
    d_ = bin_tab[bin_tab.Model == n].set_index("Grade class").reindex(labels_bin)
    axs[0].plot(xx, d_["Mean held-out percentile"], ls=ls, marker=mk, color="black", mfc="white", label=n)
    axs[1].plot(xx, d_["Share in top 10% of area"], ls=ls, marker=mk, color="black", mfc="white", label=n)
cnt = bin_tab.drop_duplicates("Grade class").set_index("Grade class").reindex(labels_bin)["Cells"]
for ax, yl in zip(axs, ["Mean held-out area percentile", "Share of cells in the top 10 % of the area"]):
    ax.axvline(2.5, color="0.5", ls=":")
    ax.set_xticks(xx); ax.set_xticklabels([f"{l}\n(n = {int(c)})" for l, c in zip(labels_bin, cnt.fillna(0))], fontsize=7)
    ax.set_xlabel("Highest gold assay in the cell"); ax.set_ylabel(yl); ax.grid(axis="y", color="0.9")
    tr_ = ax.get_xaxis_transform()
    ax.text(2.42, 0.98, "Measured lows", transform=tr_, ha="right", va="top", fontsize=8)
    ax.text(2.58, 0.98, "Occurrences", transform=tr_, ha="left", va="top", fontsize=8)
axs[1].axhline(0.10, color="0.6", ls="--", lw=0.8)
axs[0].legend(fontsize=7, ncol=2, loc="lower right")
fig.savefig(OUT / "figures" / "F20_grade_response.png"); plt.show()
