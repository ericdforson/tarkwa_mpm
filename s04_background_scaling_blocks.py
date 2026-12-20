"""Section 4. Background samples, scaling and spatial blocks

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

cand = np.setdiff1d(np.arange(N_CELLS), np.r_[pos_ids, neg_ids, low_ids])
perm = rng.permutation(cand)
n_tr = min(N_BG_TRAIN, len(perm) // 2)
bg_train = perm[:n_tr]
bg_eval = perm[n_tr:n_tr + min(N_BG_EVAL, len(perm) - n_tr)]
bg_train_xy = np.c_[cell_xy(rows_all[bg_train], cols_all[bg_train])]

scaler = StandardScaler().fit(X_all[bg_train])
S = lambda A: scaler.transform(A).astype("float32")
Xp = S(X_all[pos_ids]); Xn = S(X_all[neg_ids]) if N_NEG else np.empty((0, B), "float32")
Xbg = S(X_all[bg_train]); Xev = S(X_all[bg_eval])
Xl = S(X_all[low_ids]) if N_LOW else np.empty((0, B), "float32")

x0, y0 = cell_xy(rows_all.min(), cols_all.min())
def make_folds(block_m):
    """Spatial folds from square blocks of side block_m. Pseudo-absences and measured lows follow the fold
    of their block, blocks without occurrences are assigned round-robin. Returns None if fewer than 3
    occupied blocks. Output: folds, block of each occurrence, pseudo-absence and low, fold of each
    pseudo-absence and low, number of occupied blocks."""
    b = block_m / M_PER_UNIT
    bid = lambda xy: (np.floor((xy[:, 0] - x0) / b).astype(int) * 100000 +
                      np.floor((xy[:, 1] - y0) / b).astype(int))
    gp = bid(pos_xy); gn = bid(neg_xy) if N_NEG else np.array([], dtype=int)
    gl = bid(low_xy) if N_LOW else np.array([], dtype=int)
    nb = len(np.unique(gp)); k = min(N_FOLDS, nb)
    if k < 3:
        return None
    fl = list(GroupKFold(n_splits=k).split(gp, groups=gp))
    b2f = {bb: i for i, (_, te) in enumerate(fl) for bb in np.unique(gp[te])}
    for i, bb in enumerate([bb for bb in np.unique(np.r_[gn, gl]) if bb not in b2f]):
        b2f[bb] = i % k
    fn = np.array([b2f[bb] for bb in gn], dtype=int)
    flo = np.array([b2f[bb] for bb in gl], dtype=int)
    return fl, gp, gn, fn, nb, gl, flo

res = make_folds(BLOCK_SIZE_M)
if res is None:
    raise ValueError("Fewer than 3 occupied blocks. Reduce BLOCK_SIZE_M.")
folds, g_pos, g_neg, fold_neg, n_blocks, g_low, fold_low = res
K = len(folds)
if K < N_FOLDS:
    print(f"WARNING: only {n_blocks} occupied blocks, using {K} folds. Consider a smaller BLOCK_SIZE_M.")

print(f"{n_blocks} occupied blocks of {BLOCK_SIZE_M/1000:.1f} km, {K} spatial folds")
print("Held-out occurrences per fold:", [len(te) for _, te in folds])
if N_NEG:
    print("Held-out pseudo-absences per fold:", [int((fold_neg == k).sum()) for k in range(K)])
if N_LOW:
    print("Held-out measured lows per fold:", [int((fold_low == k).sum()) for k in range(K)])

fig, ax = plt.subplots(figsize=(6, 5))
sub = rng.choice(N_CELLS, size=min(60000, N_CELLS), replace=False)
ax.scatter(*cell_xy(rows_all[sub], cols_all[sub]), s=0.2, c="0.85", rasterized=True)
markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
for k, (_, te) in enumerate(folds):
    ax.scatter(pos_xy[te, 0], pos_xy[te, 1], s=22, marker=markers[k % 10], facecolor="white",
               edgecolor="black", linewidth=0.8, label=f"Known gold occurrences, fold {k+1} (n = {len(te)} cells)")
if N_LOW:
    ax.scatter(low_xy[:, 0], low_xy[:, 1], s=2, c="0.6", marker=".", label="Measured lows (validation)")
if N_NEG:
    ax.scatter(neg_xy[:, 0], neg_xy[:, 1], s=10, c="black", marker="x", lw=0.6, label="Pseudo-absences (benchmarks)")
ax.set_title(f"{AREA_NAME}: spatial cross-validation folds")
ax.set_aspect("equal"); ax.legend(loc="best", frameon=True)
ax.ticklabel_format(useOffset=False, style="plain")
fig.tight_layout(); fig.savefig(OUT / "figures" / "F1_spatial_folds.png"); plt.show()
