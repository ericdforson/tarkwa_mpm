"""Section 20. Module A. Validation against measured gold lows and pseudo-absences

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

from sklearn.metrics import roc_curve, average_precision_score
VAL_SETS = {}
if N_LOW:
    VAL_SETS["Measured lows (all)"] = (oof_low, g_low, np.ones(N_LOW, bool))
    far = d_low_occ >= NEG_BUFFER_M
    VAL_SETS[f"Measured lows >= {NEG_BUFFER_M} m from occurrences"] = (oof_low, g_low, far)
    print(f"Measured lows: {N_LOW} cells, {far.sum()} at least {NEG_BUFFER_M} m from an occurrence")
if N_NEG:
    VAL_SETS["Pseudo-absences"] = (oof_neg, g_neg, np.ones(N_NEG, bool))

def roc_boot(pp, pn, gpos, gneg, n=N_BOOT, seed=RANDOM_STATE):
    blocks_all = np.unique(np.r_[gpos, gneg])
    ip = {b: np.flatnonzero(gpos == b) for b in blocks_all}
    ineg = {b: np.flatnonzero(gneg == b) for b in blocks_all}
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        bs = r.choice(blocks_all, size=len(blocks_all), replace=True)
        a = np.concatenate([ip[b] for b in bs]); c = np.concatenate([ineg[b] for b in bs])
        if len(a) > 2 and len(c) > 2:
            out.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(c))], np.r_[pp[a], pn[c]]))
        else:
            out.append(np.nan)                       # keeps draws aligned across models (paired)
    return np.array(out)

rows_, boots = [], {}
for vname, (o_neg, g_n, keep) in VAL_SETS.items():
    for n in oof:
        pp, pn = oof[n], o_neg[n][keep]
        y = np.r_[np.ones(N_POS), np.zeros(len(pn))]; sc = np.r_[pp, pn]
        bt = roc_boot(pp, pn, g_pos, g_n[keep]); boots[(vname, n)] = bt
        d = {"Validation set": vname, "Way": way_of[n], "Model": n, "n negatives": len(pn),
             "ROC AUC": roc_auc_score(y, sc),
             "CI low": np.nanpercentile(bt, 2.5), "CI high": np.nanpercentile(bt, 97.5),
             "Average precision": average_precision_score(y, sc)}
        for t_ in (0.10, 0.20, 0.30):
            tp = np.sum(1 - pp <= t_); fp = np.sum(1 - pn <= t_)
            d[f"Occ. captured top {int(t_*100)}%"] = tp / N_POS
            d[f"Negatives captured top {int(t_*100)}%"] = fp / len(pn)
            if vname.startswith("Measured"):
                d[f"Precision top {int(t_*100)}%"] = tp / max(tp + fp, 1)
        rows_.append(d)
ster_tab = pd.DataFrame(rows_)
for vname in VAL_SETS:
    bb = boots[(vname, BASELINE)]
    for n in oof:
        dd = boots[(vname, n)] - bb
        i = (ster_tab["Validation set"] == vname) & (ster_tab.Model == n)
        ster_tab.loc[i, f"AUC diff vs {BASELINE}"] = (ster_tab.loc[i, "ROC AUC"].values[0] -
            ster_tab.loc[(ster_tab["Validation set"] == vname) & (ster_tab.Model == BASELINE), "ROC AUC"].values[0])
        ster_tab.loc[i, "Diff CI low"] = np.nanpercentile(dd, 2.5)
        ster_tab.loc[i, "Diff CI high"] = np.nanpercentile(dd, 97.5)
        ster_tab.loc[i, "Diff bootstrap p"] = boot_p(dd) if n != BASELINE else np.nan
ster_tab.to_csv(OUT / "tables" / "T17_validation_measured_lows_and_pseudoabsences.csv", index=False)
display(ster_tab.round(3))

if VAL_SETS:
    vname = next(iter(VAL_SETS)); o_neg, g_n, keep = VAL_SETS[vname]
    yv = np.r_[np.ones(N_POS), np.zeros(keep.sum())]
    aucs = ster_tab[ster_tab["Validation set"] == vname].set_index("Model")["ROC AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 7.0), layout="constrained")
    for ax, wname in zip(axes.flat, ways):
        members = [n for n in MODELS if way_of[n] == wname] + (["Consensus"] if wname == "3. Presence-background" else [])
        for i, n in enumerate(members):
            fpr, tpr, _ = roc_curve(yv, np.r_[oof[n], o_neg[n][keep]])
            ls, col, mk = styles[i % 4]
            ax.plot(fpr, tpr, ls=ls, color=col, lw=1.4, label=f"{n} ({aucs[n]:.3f})")
        fpr, tpr, _ = roc_curve(yv, np.r_[oof[BASELINE], o_neg[BASELINE][keep]])
        ax.plot(fpr, tpr, color="0.6", lw=2.2, alpha=0.8, label=f"{BASELINE} ({aucs[BASELINE]:.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", ls=":", lw=1)
        ax.set_title(f"Way {wname}"); ax.set_xlabel("False positive rate (measured lows)")
        ax.set_ylabel("True positive rate (occurrences)"); ax.legend(loc="lower right", fontsize=7)
        ax.set_aspect("equal")
    fig.suptitle(f"{AREA_NAME}: ROC validation against {vname.lower()} (held out by spatial fold)")
    fig.savefig(OUT / "figures" / "F14_validation_ROC.png"); plt.show()
