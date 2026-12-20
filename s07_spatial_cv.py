"""Section 7. Spatial cross-validation (nested tuning for OC-SVM and MaxEnt)

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

oof = {n: np.full(N_POS, np.nan) for n in list(MODELS) + ["Consensus"]}
oof_neg = {n: np.full(N_NEG, np.nan) for n in oof}
oof_low = {n: np.full(N_LOW, np.nan) for n in oof}
fold_rows, chosen = [], []
unsup = {}
for n, (cls, grid) in MODELS.items():
    if not cls.uses_labels:
        t = time.time(); unsup[n] = cls().fit(Xp, Xbg)
        print(f"{n} fitted once ({time.time()-t:.1f}s)")

for k, (tr, te) in enumerate(folds):
    t_fold = time.time()
    ctx = {"pos_xy": pos_xy[tr], "Xn": Xn[fold_neg != k] if N_NEG else None}
    te_neg = np.flatnonzero(fold_neg == k) if N_NEG else np.array([], int)
    te_low = np.flatnonzero(fold_low == k) if N_LOW else np.array([], int)
    cons_te, cons_ev, cons_neg, cons_low = [], [], [], []
    for n, (cls, grid) in MODELS.items():
        if not cls.uses_labels:
            m = unsup[n]
        else:
            prm = {}
            if grid:
                prm, _ = tune(cls, grid, Xp[tr], g_pos[tr], n)
                chosen.append({"fold": k + 1, "model": n, **prm})
            m = cls(**prm).fit(Xp[tr], Xbg, ctx)
        s_ev = m.score(Xev); ref = np.sort(s_ev)
        p_te = percentile_vs(m.score(Xp[te]), ref)
        oof[n][te] = p_te
        if len(te_neg):
            oof_neg[n][te_neg] = percentile_vs(m.score(Xn[te_neg]), ref)
        if len(te_low):
            oof_low[n][te_low] = percentile_vs(m.score(Xl[te_low]), ref)
        fold_rows.append({"fold": k + 1, "model": n, "n held out": len(te), "AUC": p_te.mean()})
        if n in LABEL_MODELS:
            cons_te.append(p_te); cons_ev.append(percentile_vs(s_ev, ref))
            if len(te_neg): cons_neg.append(oof_neg[n][te_neg])
            if len(te_low): cons_low.append(oof_low[n][te_low])
    ref = np.sort(np.mean(cons_ev, axis=0))
    oof["Consensus"][te] = percentile_vs(np.mean(cons_te, axis=0), ref)
    if len(te_neg):
        oof_neg["Consensus"][te_neg] = percentile_vs(np.mean(cons_neg, axis=0), ref)
    if len(te_low):
        oof_low["Consensus"][te_low] = percentile_vs(np.mean(cons_low, axis=0), ref)
    fold_rows.append({"fold": k + 1, "model": "Consensus", "n held out": len(te),
                      "AUC": oof["Consensus"][te].mean()})
    print(f"Fold {k+1}/{K} done in {time.time()-t_fold:.0f}s")

fold_tab = pd.DataFrame(fold_rows)
fold_tab.to_csv(OUT / "tables" / "T1_fold_AUC.csv", index=False)
if chosen:
    pd.DataFrame(chosen).to_csv(OUT / "tables" / "T2_nested_selected_hyperparameters.csv", index=False)
    display(pd.DataFrame(chosen))
pd.DataFrame(oof).assign(x=pos_xy[:, 0], y=pos_xy[:, 1], block=g_pos).to_csv(
    OUT / "tables" / "oof_occurrence_percentiles.csv", index=False)

# ### 7a. Hyper-parameter sensitivity check (all occurrence cells)
#
# The nested spatial cross-validation of Section 7 selected different OC-SVM and MaxEnt settings in different
# folds, and several of the selected values lay at the edge of the original search grids. The grids were
# therefore widened (OC-SVM ν from 0.05 to 0.9 and kernel width multiplier from 0.03 to 10, MaxEnt β from 0.1 to 8)
# and the inner spatial cross-validation was repeated once on all 66 occurrence cells.
#
# The first table gives the inner cross-validation AUC of MaxEnt for each regularisation multiplier β, with its
# standard deviation across folds. The second gives the inner cross-validation AUC of the one-class SVM for every
# combination of ν (rows) and the kernel width multiplier (columns, γ = multiplier divided by the number of predictors).
#
# The check shows whether the selected values lie inside a stable region of the search space. A flat region of
# near-equal AUC means the variation between folds reflects a plateau in performance and not an unstable model.

_, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
_, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
display(tab_me.round(4))
display(tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC").round(3))

# #### This code saves the results into a table

# Hyper-parameter sensitivity on all occurrence cells (inner spatial CV, widened grids)
_, tab_me = tune(MaxEnt, MODELS["MaxEnt"][1], Xp, g_pos, "MaxEnt")
_, tab_oc = tune(OCSVM, MODELS["OC-SVM"][1], Xp, g_pos, "OC-SVM")
oc_grid = tab_oc.pivot(index="nu", columns="gamma_mult", values="inner CV AUC")

tab_me.to_csv(OUT / "tables" / "T2a_MaxEnt_beta_sensitivity.csv", index=False)
oc_grid.to_csv(OUT / "tables" / "T2b_OCSVM_nu_gamma_sensitivity.csv")

print("MaxEnt: inner spatial-CV AUC by regularisation multiplier (beta)")
display(tab_me.round(4))
print("OC-SVM: inner spatial-CV AUC by nu (rows) and kernel width multiplier (columns)")
display(oc_grid.round(3))
