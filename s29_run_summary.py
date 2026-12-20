"""Run summary

Writes run_summary.json and lists the outputs.
"""

summary = {
    "area": AREA_NAME, "predictors": names, "valid cells": int(N_CELLS),
    "cell area m2": round(CELL_AREA_KM2 * 1e6, 2), "occurrence cells": int(N_POS),
    "pseudo-absence cells (benchmark negatives)": int(N_NEG),
    "measured-low cells (independent validation)": int(N_LOW), "spatial folds": int(K),
    "block size m": BLOCK_SIZE_M, "background train": int(len(bg_train)), "background eval": int(len(bg_eval)),
    "maxent backend": ("elapid " + elapid.__version__) if HAVE_ELAPID else "IWLR fallback",
    "Elkan-Noto c": round(en.c, 4), "targets": int(N_T),
    "targets by tier": {k: int(v) for k, v in T.Tier.value_counts().items()} if N_T else {}, "runtime minutes": round((time.time() - T0) / 60, 1),
}
with open(OUT / "run_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary, indent=2))
display(perf.sort_values("AUC (presence-bg)", ascending=False).round(3))

# Where are the outputs?
print("All outputs are in:", OUT.resolve())
for sub in ["tables", "figures", "figures_tiff_submission", "rasters", "targets"]:
    files = sorted((OUT / sub).glob("*")) if (OUT / sub).exists() else []
    print(f"\n{sub} ({len(files)} files)")
    for f in files:
        print("  ", f.name)
