"""Section 2. Load and stack the evidential layers

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

def _clean(a, nodata):
    a = a.astype("float32")
    if nodata is not None and np.isfinite(nodata):
        a[a == nodata] = np.nan
    a[~np.isfinite(a)] = np.nan
    a[np.abs(a) > 1e29] = np.nan          # Geosoft and ArcGIS dummy values
    return a

def load_stack(raster_dir, predictors, factor=1):
    if predictors is None:
        files = sorted(glob.glob(os.path.join(raster_dir, "*.tif")) +
                       glob.glob(os.path.join(raster_dir, "*.tiff")))
        names = [Path(f).stem for f in files]
    else:
        names = list(predictors.keys())
        files = [os.path.join(raster_dir, predictors[n]) for n in names]
    missing = [f for f in files if not os.path.exists(f)]
    if missing or not files:
        raise FileNotFoundError(f"Missing raster files: {missing or raster_dir}")
    with rasterio.open(files[0]) as ref:
        crs = ref.crs
        h, w = ref.height // factor, ref.width // factor
        transform = ref.transform * ref.transform.scale(ref.width / w, ref.height / h)
    arrs = []
    for f in files:
        with rasterio.open(f) as src:
            same = (src.crs == crs and src.width // factor == w and src.height // factor == h and
                    np.allclose(tuple(src.transform * src.transform.scale(src.width / w, src.height / h)),
                                tuple(transform)))
            if same:
                a = src.read(1, out_shape=(h, w),
                             resampling=Resampling.average if factor > 1 else Resampling.nearest)
                a = _clean(a, src.nodata)
            else:
                srcarr = _clean(src.read(1), src.nodata)
                a = np.full((h, w), np.nan, dtype="float32")
                reproject(srcarr, a, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=transform, dst_crs=crs, src_nodata=np.nan,
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
                print(f"  {Path(f).name}: resampled onto the reference grid")
        arrs.append(a)
    return names, np.stack(arrs), transform, crs

names, stack, transform, crs = load_stack(RASTER_DIR, PREDICTORS, RESAMPLE_FACTOR)
B, H, W = stack.shape
mask = np.all(np.isfinite(stack), axis=0)

if BOUNDARY_FILE:
    bnd = gpd.read_file(BOUNDARY_FILE).to_crs(crs)
    inside = rasterize([(g, 1) for g in bnd.geometry], out_shape=(H, W),
                       transform=transform, fill=0, dtype="uint8").astype(bool)
    mask &= inside

if crs is None:
    raise ValueError("The rasters have no CRS. Assign one in ArcGIS or Oasis Montaj before running.")
if crs.is_geographic:
    lat0 = transform.f + transform.e * H / 2
    M_PER_UNIT = 111320.0 * np.cos(np.deg2rad(lat0))
    print("WARNING: geographic CRS. Distances and areas use a flat-earth approximation. "
          "A projected CRS (e.g. EPSG:32630) is recommended.")
else:
    M_PER_UNIT = 1.0
CELL_AREA_KM2 = abs(transform.a * transform.e - transform.b * transform.d) * M_PER_UNIT ** 2 / 1e6

flat_idx = np.flatnonzero(mask.ravel())          # sorted flat indices of valid cells
X_all = stack.reshape(B, -1)[:, flat_idx].T.astype("float32")
rows_all, cols_all = np.divmod(flat_idx, W)
def cell_xy(r, c):
    return (transform.c + (c + 0.5) * transform.a + (r + 0.5) * transform.b,
            transform.f + (c + 0.5) * transform.d + (r + 0.5) * transform.e)
N_CELLS = len(flat_idx)
del stack

print(f"{B} predictors: {names}")
print(f"Grid {H} x {W}, CRS {crs.to_string()}, cell area {CELL_AREA_KM2*1e6:.1f} m2")
print(f"Valid cells: {N_CELLS:,}  ({N_CELLS*CELL_AREA_KM2:.1f} km2)")
desc = pd.DataFrame(X_all, columns=names).describe(percentiles=[.05, .5, .95]).T
desc.to_csv(OUT / "tables" / "T0_predictor_summary.csv")
desc.round(3)
