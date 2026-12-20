"""Section 13. Prospectivity classes by fixed area share

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

labels = ["Very low", "Low", "Moderate", "High", "Very high"]
edges = [0] + list(CLASS_BREAKS) + [1.0000001]
def classify(p):
    return np.digitize(p, edges[1:-1])
area_cls = np.bincount(classify(pct_full["OC-SVM"]), minlength=5) * CELL_AREA_KM2
crow = []
for n in show:
    ho = np.bincount(classify(oof[n]), minlength=5)
    fit = np.bincount(classify(pct_full[n][pos_ids]), minlength=5)
    for c in range(5):
        crow.append({"Model": n, "Class": labels[c],
                     "Area share (%)": round((min(edges[c + 1], 1.0) - edges[c]) * 100, 1),
                     "Area (km2)": area_cls[c], "Held-out occurrences": ho[c],
                     "Held-out %": 100 * ho[c] / N_POS, "Fit occurrences": fit[c]})
cls_tab = pd.DataFrame(crow)
cls_tab.to_csv(OUT / "tables" / "T7_class_capture.csv", index=False)
cls_tab.pivot(index="Model", columns="Class", values="Held-out %")[labels].round(1)
