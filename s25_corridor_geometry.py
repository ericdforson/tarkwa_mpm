"""Section 25. Geometry of the mineralised corridor

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

PROFILE_MODELS = ["Consensus", "Bagging-PU", "MaxEnt"] + BENCH[:1]
STEP_KM = 0.5
_pca = PCA(n_components=2).fit(pos_xy)
u_ = _pca.components_[0]
if u_[1] < 0:
    u_ = -u_                                          # along-strike axis points north
v_ = np.array([u_[1], -u_[0]])                         # across-strike axis, positive to the east of the strike
c0_ = pos_xy.mean(0)
strike_az = (np.degrees(np.arctan2(u_[0], u_[1])) + 360) % 180
print(f"Corridor strike (azimuth of the first principal axis of the occurrence cells): {strike_az:.0f} degrees, "
      f"{100 * _pca.explained_variance_ratio_[0]:.0f} % of the occurrence spread")
xy_all = np.c_[cell_xy(rows_all, cols_all)]
along = (xy_all - c0_) @ u_ * M_PER_UNIT / 1000
across = (xy_all - c0_) @ v_ * M_PER_UNIT / 1000

def profile(coord, name):
    lo, hi = np.floor(coord.min() / STEP_KM) * STEP_KM, np.ceil(coord.max() / STEP_KM) * STEP_KM
    edges = np.arange(lo, hi + STEP_KM, STEP_KM); b = np.digitize(coord, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        sel = b == i
        if sel.sum() < 20:
            continue
        d = {f"{name} distance (km)": 0.5 * (edges[i] + edges[i + 1]), "Area (km2)": sel.sum() * CELL_AREA_KM2,
             "Occurrence cells": int(np.isin(np.flatnonzero(sel), pos_ids).sum()),
             "Measured-low cells": int(np.isin(np.flatnonzero(sel), low_ids).sum()) if N_LOW else 0}
        for n in PROFILE_MODELS:
            d[f"{n} mean percentile"] = float(np.mean(pct_full[n][sel]))
            d[f"{n} share in top 10%"] = float(np.mean(pct_full[n][sel] >= 0.90))
        if "dual" in globals():
            d["Dual-control share"] = float(np.mean(dual[sel] == 3))
        rows.append(d)
    return pd.DataFrame(rows)

prof_x = profile(across, "Across-strike"); prof_a = profile(along, "Along-strike")
prof_x.to_csv(OUT / "tables" / "T25a_across_strike_profile.csv", index=False)
prof_a.to_csv(OUT / "tables" / "T25b_along_strike_profile.csv", index=False)

tg_ = pd.read_csv(OUT / "tables" / "T14_exploration_targets.csv")
txy = np.c_[tg_["Centroid X"].values, tg_["Centroid Y"].values]
tg_pos = pd.DataFrame({"Target": tg_["Target"], "Rank": tg_.get("Rank"), "Tier": tg_.get("Tier"), "Status": tg_.get("Status"),
                       "Area (km2)": tg_.get("Area (km2)"),
                       "Along-strike (km)": (txy - c0_) @ u_ * M_PER_UNIT / 1000,
                       "Across-strike (km)": (txy - c0_) @ v_ * M_PER_UNIT / 1000})
occ_along = (pos_xy - c0_) @ u_ * M_PER_UNIT / 1000
tg_pos["Beyond the sampled strike length"] = (tg_pos["Along-strike (km)"] < occ_along.min()) | (tg_pos["Along-strike (km)"] > occ_along.max())
tg_pos.to_csv(OUT / "tables" / "T25c_target_positions_relative_to_corridor.csv", index=False)
print(f"Occurrences span {occ_along.min():.1f} to {occ_along.max():.1f} km along strike")
display(tg_pos.round(2))

fig, axs = plt.subplots(2, 1, figsize=(6.9, 6.6), layout="constrained")
for ax, pr, col, nm in [(axs[0], prof_x, "Across-strike distance (km)", "across"), (axs[1], prof_a, "Along-strike distance (km)", "along")]:
    x_ = pr[col].values
    for (ls, mk), n in zip([("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")], PROFILE_MODELS):
        ax.plot(x_, pr[f"{n} mean percentile"], ls=ls, marker=mk, ms=3.5, color="black", mfc="white", lw=1, label=n)
    ax.set_ylabel("Mean area percentile"); ax.set_ylim(0, 1); ax.grid(axis="y", color="0.9")
    ax2 = ax.twinx()
    w_ = 0.4 * STEP_KM
    ax2.bar(x_ - w_ / 2, pr["Occurrence cells"], w_, color="0.25", label="Occurrence cells")
    if N_LOW:
        ax2.bar(x_ + w_ / 2, pr["Measured-low cells"], w_, color="0.75", label="Measured-low cells")
    ax2.set_ylabel("Sampled cells per bin")
    tcol = "Across-strike (km)" if nm == "across" else "Along-strike (km)"
    for k_, (_, r) in enumerate(tg_pos.sort_values(tcol).iterrows()):
        yl_ = 0.03 + 0.07 * (k_ % 3)                      # three staggered rows so labels do not overlap
        ax.plot([r[tcol], r[tcol]], [0, yl_ - 0.005], color="black", lw=0.5)
        ax.text(r[tcol], yl_, f"T{int(r.Target)}", ha="center", va="bottom", fontsize=6.5,
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8))
    ax.set_xlabel(col); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.set_title(f"Prospectivity {'across' if nm == 'across' else 'along'} the corridor (strike {strike_az:.0f} degrees)", fontsize=9)
axs[0].legend(h1 + h2, l1 + l2, fontsize=7, ncol=3, loc="upper right")
fig.savefig(OUT / "figures" / "F21_corridor_profiles.png"); plt.show()
