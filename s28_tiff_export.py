"""Section 28. TIFF export for submission and resolution check

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

from PIL import Image
Image.MAX_IMAGE_PIXELS = None
FIGS = OUT / "figures"
SUB = OUT / "figures_tiff_submission"; SUB.mkdir(exist_ok=True)
MIN_DPI = 400
PAPER_NO = {"F1_spatial_folds": "2", "F4_prospectivity_maps": "3", "F2_prediction_rate_curves": "4",
            "F14_validation_ROC": "5", "F15_dual_control_recovery": "6", "F16_dual_control_maps": "7",
            "F8_uncertainty_MESS": "8", "F11_targets_on_geology": "9",
            "F3_hyperparameter_sensitivity": "S1", "F6_map_correlation": "S2", "F7_permutation_importance": "S3",
            "F10_predictors_by_class": "S4", "F12_target_profiles": "S5", "F13_block_size_sensitivity": "S6",
            "F20_grade_response": "10", "F21_corridor_profiles": "11", "F22_dual_control_by_host_unit": "S7"}
rows = []
for png in sorted(FIGS.glob("*.png")):
    im = Image.open(png)
    dpi = round(float(im.info.get("dpi", (FIG_DPI, FIG_DPI))[0]))
    rgb = im.convert("RGB") if im.mode != "RGB" else im
    rgb.save(png.with_suffix(".tif"), format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    if png.stem in PAPER_NO:
        rgb.save(SUB / f"Fig_{PAPER_NO[png.stem]}.tif", format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    rows.append({"File": png.stem, "Manuscript figure": PAPER_NO.get(png.stem, "not used"), "Width px": im.width,
                 "Height px": im.height, "dpi": dpi, "Print width (cm)": round(im.width / dpi * 2.54, 1),
                 "At least 400 dpi": dpi >= MIN_DPI})
chk = pd.DataFrame(rows); display(chk)
low_ = chk[~chk["At least 400 dpi"]]
print(f"WARNING: {len(low_)} figure(s) below {MIN_DPI} dpi: {list(low_.File)}" if len(low_)
      else f"All {len(chk)} figures are at least {MIN_DPI} dpi.")
print("Manuscript-numbered TIFFs in:", SUB.resolve(), "(add Fig_1 yourself)")
