"""Section 10. Final models on all occurrences, full-area prediction and GeoTIFF export

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

def predict_full(m):
    out = np.empty(N_CELLS, dtype="float32")
    for i in range(0, N_CELLS, CHUNK):
        out[i:i + CHUNK] = m.score(S(X_all[i:i + CHUNK]))
    return out

def to_grid(v):
    g = np.full(H * W, np.nan, dtype="float32"); g[flat_idx] = v
    return g.reshape(H, W)

def write_tif(path, v):
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs,
                transform=transform, nodata=np.nan, compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(to_grid(v), 1)

final, pct_full, tune_tabs = {}, {}, {}
ctx_all = {"pos_xy": pos_xy, "Xn": Xn if N_NEG else None}
for n, (cls, grid) in MODELS.items():
    t = time.time(); prm = {}
    if grid:
        prm, tab = tune(cls, grid, Xp, g_pos, n)
        tune_tabs[n] = tab; tab.to_csv(OUT / "tables" / f"T5_sensitivity_{n.replace(' ', '_')}.csv", index=False)
    final[n] = unsup[n] if n in unsup else cls(**prm).fit(Xp, Xbg, ctx_all)
    s = predict_full(final[n])
    pct_full[n] = (rankdata(s, method="average") / N_CELLS).astype("float32")
    slug = n.replace(" ", "_").replace("-", "")
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_score.tif", s)
    write_tif(OUT / "rasters" / f"{AREA_SLUG}_{slug}_percentile.tif", pct_full[n])
    print(f"{n:17s} {json.dumps(prm):40s} mapped in {time.time()-t:.0f}s")

pct_full["Consensus"] = (rankdata(np.mean([pct_full[n] for n in LABEL_MODELS], axis=0)) / N_CELLS).astype("float32")
agree = np.sum([pct_full[n] >= AGREE_TOP for n in POS_ONLY], axis=0).astype("float32")
write_tif(OUT / "rasters" / f"{AREA_SLUG}_Consensus_percentile.tif", pct_full["Consensus"])
write_tif(OUT / "rasters" / f"{AREA_SLUG}_agreement_count_top{int(round((1-AGREE_TOP)*100))}pct.tif", agree)

# ### Hyper-parameter sensitivity (spatial CV on all occurrences)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
if "OC-SVM" in tune_tabs:
    tb = tune_tabs["OC-SVM"].pivot(index="nu", columns="gamma_mult", values="inner CV AUC")
    im = axs[0].imshow(tb.values, cmap="Greys", aspect="auto", vmin=tb.values.min(), vmax=tb.values.max())
    axs[0].set_xticks(range(tb.shape[1])); axs[0].set_xticklabels(tb.columns)
    axs[0].set_yticks(range(tb.shape[0])); axs[0].set_yticklabels(tb.index)
    for i in range(tb.shape[0]):
        for j in range(tb.shape[1]):
            v = tb.values[i, j]
            axs[0].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if v > tb.values.mean() else "black")
    axs[0].set_xlabel("γ multiplier (γ = multiplier / n features)"); axs[0].set_ylabel("ν")
    axs[0].set_title("OC-SVM spatial-CV AUC"); fig.colorbar(im, ax=axs[0], shrink=0.8)
if "MaxEnt" in tune_tabs:
    tb = tune_tabs["MaxEnt"]
    axs[1].errorbar(tb["beta"], tb["inner CV AUC"], yerr=tb["sd"], color="black", marker="o", capsize=3)
    axs[1].set_xscale("log"); axs[1].set_xticks(tb["beta"]); axs[1].set_xticklabels([f"{b:g}" for b in tb["beta"]])
    axs[1].minorticks_off(); axs[1].set_xlabel("β regularisation multiplier")
    axs[1].set_ylabel("Spatial-CV AUC"); axs[1].set_title("MaxEnt sensitivity"); axs[1].grid(color="0.9")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F3_hyperparameter_sensitivity.png"); plt.show()
