"""Section 6. Evaluation helpers

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

def percentile_vs(s_pts, s_ref_sorted):
    lo = np.searchsorted(s_ref_sorted, s_pts, "left")
    hi = np.searchsorted(s_ref_sorted, s_pts, "right")
    return (lo + hi) / 2.0 / len(s_ref_sorted)

def boyce(p, width=0.1, step=0.01):
    """Continuous Boyce index (Hirzel et al. 2006) on percentiles. Expected frequency of a window is
    its width because area percentiles are uniform by construction."""
    lo = np.arange(0, 1 - width + 1e-9, step)
    ratio = np.array([np.mean((p >= a) & (p < a + width)) / width for a in lo])
    ok = np.isfinite(ratio)
    return spearmanr(lo[ok] + width / 2, ratio[ok])[0] if ok.sum() > 2 else np.nan

def block_boot(values, groups, func, n=N_BOOT, seed=RANDOM_STATE, return_dist=False):
    r = np.random.default_rng(seed); ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in r.choice(ug, size=len(ug), replace=True)])
        out.append(func(values[pick]))
    out = np.asarray(out)
    return out if return_dist else np.nanpercentile(out, [2.5, 97.5])

def boot_p(dist):
    """Two-sided bootstrap p-value for a mean difference of zero (percentile method)."""
    dist = dist[np.isfinite(dist)]
    return float(min(1.0, 2 * min(np.mean(dist <= 0), np.mean(dist >= 0))))

def summarise(p, groups):
    a = 1 - p
    ci = block_boot(p, groups, np.mean)
    return {"AUC (presence-bg)": p.mean(), "AUC 95% CI low": ci[0], "AUC 95% CI high": ci[1],
            "Boyce index": boyce(p), "Captured in top 5% area": np.mean(a <= 0.05),
            "Captured in top 10% area": np.mean(a <= 0.10), "Captured in top 20% area": np.mean(a <= 0.20),
            "Area for 80% capture": np.quantile(a, 0.80)}

def tune(cls, grid, Xp_, g_, label, Xbg_=None, Xev_=None):
    """Inner spatial CV on the training occurrences only. Returns best params and the full table."""
    Xbg_ = Xbg if Xbg_ is None else Xbg_
    Xev_ = Xev if Xev_ is None else Xev_
    k = min(N_INNER, len(np.unique(g_)))
    inner = list(GroupKFold(n_splits=k).split(Xp_, groups=g_))
    rows = []
    for prm in grid:
        aucs = []
        for tr, te in inner:
            m = cls(**prm).fit(Xp_[tr], Xbg_)
            ref = np.sort(m.score(Xev_))
            aucs.append(percentile_vs(m.score(Xp_[te]), ref).mean())
        rows.append({**prm, "inner CV AUC": np.mean(aucs), "sd": np.std(aucs)})
    tab = pd.DataFrame(rows)
    best = grid[int(tab["inner CV AUC"].values.argmax())]
    return best, tab

def cv_eval(model_names, cols=None, fold_set=None, neg_override=None):
    """Spatial CV for a subset of models and predictor columns (same protocol as Section 7).
    fold_set = (folds, g_pos, fold_neg) to use other blocks. neg_override(k, tr) returns scaled negatives
    (all columns) for the benchmarks in fold k. Returns OOF percentiles of occurrences, pseudo-absences
    and measured lows."""
    cols = np.arange(B) if cols is None else np.asarray(cols)
    fl, gp, fn, flo = fold_set if fold_set is not None else (folds, g_pos, fold_neg, fold_low)
    Xp_, Xbg_, Xev_ = Xp[:, cols], Xbg[:, cols], Xev[:, cols]
    Xn_ = Xn[:, cols] if N_NEG else Xn
    Xl_ = Xl[:, cols] if N_LOW else Xl
    o = {n: np.full(N_POS, np.nan) for n in model_names}
    on = {n: np.full(N_NEG, np.nan) for n in model_names}
    ol = {n: np.full(N_LOW, np.nan) for n in model_names}
    cache = {}
    for k, (tr, te) in enumerate(fl):
        te_neg = np.flatnonzero(fn == k) if N_NEG else np.array([], int)
        te_low = np.flatnonzero(flo == k) if N_LOW else np.array([], int)
        ctx = {"pos_xy": pos_xy[tr], "Xn": Xn_[fn != k] if N_NEG else None}
        if neg_override is not None:
            ctx["Xneg"] = neg_override(k, tr)[:, cols]
        for n in model_names:
            cls, grid = MODELS[n]
            if not cls.uses_labels:
                if n not in cache:
                    cache[n] = cls().fit(Xp_, Xbg_)
                m = cache[n]
            else:
                prm = tune(cls, grid, Xp_[tr], gp[tr], n, Xbg_, Xev_)[0] if grid else {}
                m = cls(**prm).fit(Xp_[tr], Xbg_, ctx)
            ref = np.sort(m.score(Xev_))
            o[n][te] = percentile_vs(m.score(Xp_[te]), ref)
            if len(te_neg):
                on[n][te_neg] = percentile_vs(m.score(Xn_[te_neg]), ref)
            if len(te_low):
                ol[n][te_low] = percentile_vs(m.score(Xl_[te_low]), ref)
    return o, on, ol
