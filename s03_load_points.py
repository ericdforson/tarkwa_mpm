"""Section 3. Load the gold occurrences, the pseudo-absences and the measured gold lows

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

def read_points(path):
    if str(path).lower().endswith(".csv"):
        df = pd.read_csv(path)
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[LABEL_X], df[LABEL_Y]),
                             crs=LABEL_CRS)
    else:
        g = gpd.read_file(path)
    if g.crs is None:
        if LABEL_CRS is None:
            print("WARNING: label file has no CRS. Assuming the raster CRS.")
            g = g.set_crs(crs)
        else:
            g = g.set_crs(LABEL_CRS)
    return g.to_crs(crs)

def select(g, query, what):
    if query is None:
        return g
    try:
        return g.query(query)
    except Exception as e:
        raise ValueError(f"{what} query '{query}' failed ({e}). Columns are {list(g.columns)}")

def points_to_cells(g, label):
    x = g.geometry.x.values / 1.0
    y = g.geometry.y.values / 1.0
    r, c = rasterio.transform.rowcol(transform, x, y)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    ok[ok] = mask[r[ok], c[ok]]
    if (~ok).sum():
        print(f"  {label}: {(~ok).sum()} of {len(ok)} points fall outside the valid raster area "
              f"and are dropped. Check the label CRS if this number is large.")
    flat = np.unique(r[ok] * W + c[ok])
    if len(flat) < ok.sum():
        print(f"  {label}: {ok.sum() - len(flat)} points share a cell with another point (merged).")
    return np.searchsorted(flat_idx, flat)        # positions into X_all

geo_pts = read_points(GEOCHEM_FILE)
print(f"Geochemical sites in {Path(GEOCHEM_FILE).name}: {len(geo_pts)}")
pos_ids = points_to_cells(select(geo_pts, POSITIVE_QUERY, "Positive"), "Gold occurrences")
neg_ids = (points_to_cells(select(read_points(STERILE_FILE), STERILE_QUERY, "Pseudo-absence"), "Pseudo-absences")
           if STERILE_FILE and STERILE_QUERY else np.array([], dtype=int))
neg_ids = np.setdiff1d(neg_ids, pos_ids)
neg_ids = np.sort(np.random.default_rng(RANDOM_STATE).choice(neg_ids, size=min(len(neg_ids), len(pos_ids)), replace=False))
low_ids = (points_to_cells(select(geo_pts, LOW_QUERY, "Measured low"), "Measured gold lows")
           if LOW_QUERY else np.array([], dtype=int))
low_ids = np.setdiff1d(low_ids, pos_ids)          # a cell holding any occurrence counts as positive
N_POS, N_NEG, N_LOW = len(pos_ids), len(neg_ids), len(low_ids)
print(f"Gold-occurrence cells used: {N_POS}")
print(f"Pseudo-absence cells (benchmark negatives and check): {N_NEG}")
print(f"Measured-low cells (independent validation only): {N_LOW}")
if N_POS != 81:
    print(f"NOTE: {N_POS} occurrence cells, not 81. Occurrences sharing a 100 m cell were merged.")
if N_POS < 15:
    raise ValueError("Fewer than 15 occurrence cells. One-class evaluation would be unreliable.")

pos_xy = np.c_[cell_xy(rows_all[pos_ids], cols_all[pos_ids])]
neg_xy = np.c_[cell_xy(rows_all[neg_ids], cols_all[neg_ids])] if N_NEG else np.empty((0, 2))
low_xy = np.c_[cell_xy(rows_all[low_ids], cols_all[low_ids])] if N_LOW else np.empty((0, 2))
d_low_occ = cKDTree(pos_xy).query(low_xy)[0] * M_PER_UNIT if N_LOW else np.array([])
