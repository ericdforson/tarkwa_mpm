"""Section 8. Performance table and paired comparisons

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

way_of = {n: MODELS[n][0].way for n in MODELS}; way_of["Consensus"] = "Consensus"
rows = []
for n, p in oof.items():
    d = {"Way": way_of[n], "Model": n, **summarise(p, g_pos)}
    if N_LOW:
        d["AUC vs measured lows"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_LOW)], np.r_[p, oof_low[n]])
    if N_NEG:
        d["AUC vs pseudo-absences"] = roc_auc_score(np.r_[np.ones(N_POS), np.zeros(N_NEG)], np.r_[p, oof_neg[n]])
    d["Fold AUC sd"] = fold_tab.query("model == @n")["AUC"].std()
    rows.append(d)
perf = pd.DataFrame(rows)
perf.to_csv(OUT / "tables" / "T3_performance_spatialCV.csv", index=False)

prow = []
for bname in BENCH:
    base = oof[bname]
    for n, p in oof.items():
        if n == bname:
            continue
        dist = block_boot(p - base, g_pos, np.mean, return_dist=True)
        prow.append({"Benchmark": bname, "Model": n, "AUC difference": (p - base).mean(),
                     "95% CI low": np.nanpercentile(dist, 2.5), "95% CI high": np.nanpercentile(dist, 97.5),
                     "Bootstrap p": boot_p(dist)})
paired = pd.DataFrame(prow)
paired.to_csv(OUT / "tables" / "T4_paired_vs_benchmarks.csv", index=False)
display(perf.round(3))
display(paired[paired.Benchmark == BASELINE].round(3))
print(f"Full paired table (all {len(BENCH)} benchmarks) saved to T4. {len(prow)} comparisons in total, "
      f"so read individual p-values with care.")

# ### 8a. Why do the models separate occurrences from measured lows so weakly?
#
# Section 8 shows a large gap between the two kinds of negatives. Held-out occurrences are ranked well above a
# random sample of the study area and above the generated pseudo-absences (AUC about 0.85 to 0.93), but only
# slightly above the measured gold lows (Au at or below 50 ppb, AUC about 0.50 to 0.64). This holds for the
# negative-free models and the supervised benchmarks alike. Two diagnostics test the likely explanation, which is
# that geochemical sampling was concentrated on prospective ground, so the measured lows share the geological and
# geophysical setting of the occurrences.
#
# 1. **Position of each point set in the area ranking.** The mean held-out area percentile of the occurrences,
#    the measured lows and the pseudo-absences. A value of 0.5 is a typical cell of the study area and a value
#    near 1 is the top of the prospectivity map. Measured lows with a high mean percentile were sampled on ground
#    the models already rank as prospective.
# 2. **Discrimination by distance from the nearest occurrence.** The ROC AUC of held-out occurrences against the
#    measured lows in five distance bands (under 0.5 km, 0.5 to 1 km, 1 to 2 km, 2 to 5 km and over 5 km). An AUC
#    that rises with distance means the models separate mineralised ground from distant barren ground but cannot
#    resolve neighbouring samples at the 100 m grid and 400 m flight-line spacing of the airborne data.
#
# Bands with fewer than 10 measured-low cells are not scored.

from sklearn.metrics import roc_auc_score
show_m = ["Bagging-PU", "MaxEnt", "KNN benchmark", "NB benchmark", "Consensus", "Isolation Forest"]

# 1. Where do the measured lows sit in the area ranking? (0.5 = typical cell, 1 = top of the map)
print("Mean area percentile (held out)")
display(pd.DataFrame({n: {"Occurrences": np.mean(oof[n]),
                          "Measured lows": np.nanmean(oof_low[n]),
                          "Pseudo-absences": np.nanmean(oof_neg[n])} for n in show_m}).T.round(3))

# 2. Does discrimination improve for lows farther from any occurrence?
bins = [0, 500, 1000, 2000, 5000, 1e9]
lab = ["<0.5 km", "0.5-1 km", "1-2 km", "2-5 km", ">5 km"]
cat = pd.cut(d_low_occ, bins, labels=lab, right=False)
print("Measured-low cells per distance band:", pd.Series(cat).value_counts().reindex(lab).to_dict())
res = {n: {b: roc_auc_score(np.r_[np.ones(N_POS), np.zeros((cat == b).sum())],
                            np.r_[oof[n], oof_low[n][cat == b]])
           for b in lab if (cat == b).sum() >= 10} for n in show_m}
print("AUC vs measured lows, by distance of the low from the nearest occurrence")
display(pd.DataFrame(res).round(3))

pd.DataFrame({n: {"Occurrences": np.mean(oof[n]), "Measured lows": np.nanmean(oof_low[n]),
                  "Pseudo-absences": np.nanmean(oof_neg[n])} for n in show_m}).T.to_csv(
    OUT / "tables" / "T3a_mean_area_percentile_by_point_set.csv")
pd.DataFrame(res).to_csv(OUT / "tables" / "T3b_AUC_vs_measured_lows_by_distance.csv")
