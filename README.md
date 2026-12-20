# Tarkwa one-class and positive-unlabelled MPM: reproducibility code

Analysis code for the manuscript "Validating negative-free gold prospectivity models against measured
low-grade assays in the Tarkwa goldfield, Ghana" (Forson and Amponsah, submitted to Natural Resources Research).

Seven models that learn without generated negatives (one-class SVM, Gaussian mixture, Bagging-PU, the
Elkan and Noto classifier, MaxEnt, Isolation Forest and an autoencoder) are compared with three supervised
benchmarks (KNN, Naive Bayes and random forest) under spatial block cross-validation, and every model is
validated against measured low-grade assays.

> **Data.** The geochemical data come from a mine-site geochemical database that is proprietary and was
> used under a confidentiality undertaking, so the data are **not** distributed here. The airborne
> magnetic and radiometric data are available from the Ghana Geological Survey Authority subject to its
> conditions. This repository reproduces the **workflow**, and can generate a **synthetic** dataset for
> demonstration (see below).

## Files
- `tarkwa_mpm.py`: top-level workflow, with `run()`, `reproduce_all()`, `summary_statistics()` and `make_synthetic()`.
- `aux_func.py`: support functions (reading `.env`, checking a run against the published values,
  layer summaries, synthetic data).
- `s00_configuration.py` to `s29_run_summary.py`: the thirty analysis sections, run in order by `tarkwa_mpm.py`.
- `env.example`: template of the `.env` settings file.
- `expected_results.csv`: the key published values that `reproduce_all()` checks.

| Sections | Content |
|---|---|
| s00 to s06 | Settings, data loading, background samples, spatial blocks, model definitions and evaluation helpers |
| s07 to s10 | Spatial cross-validation with nested tuning, performance tables (Tables 3 and 4), final models and maps |
| s11 to s19 | Maps, agreement, classes, permutation importance, Elkan and Noto prior, uncertainty and MESS, geology, targets, block-size sensitivity |
| s20 to s26 | Validation against measured lows, dual-control analysis, robustness checks, grade response, corridor geometry, host-unit control |
| s27 to s29 | Map check, TIFF export for submission, run summary |

## Install
```bash
pip install -r requirements.txt
```

## Configure
Copy `env.example` to a file named `.env` (with the leading dot) and edit the paths:
```bash
cp env.example .env
```
A `.env` file **must** exist in the folder the code is run from. Any setting defined in
`s00_configuration.py` can be overridden by a line of the same name in `.env`.

## Reproduce the published results
```python
import tarkwa_mpm as mpm
ns = mpm.reproduce_all()
```
`reproduce_all()` runs all thirty sections and then **checks the results against the published values**
(Bagging-PU AUC 0.888 and top 10 % capture 57.6 %, benchmark AUCs 0.889 to 0.896, AUCs against the
measured lows of 0.50 to 0.64, the group permutation shares, the repeated pseudo-absence draws and the
host-unit Fisher test). The comparison is written to `tables/check_against_published.csv`.

A partial run is also possible. A section needs every section before it:
```python
ns = mpm.run(stop="s10")            # sections 0 to 10
ns = mpm.run(start="s11", ns=ns)    # continue in the same namespace
```
From the command line, `python tarkwa_mpm.py` is the same as `reproduce_all()`.

Every random step is seeded with the value 42. Sections 0 to 21 took about 17 minutes on a desktop
computer with the published settings.

## Demonstration without the proprietary data
```python
import tarkwa_mpm as mpm
mpm.make_synthetic("synthetic_demo")    # writes synthetic layers, points and geology
```
Point `.env` at `synthetic_demo/` (the paths are printed) and run the workflow. The quick-test settings
at the end of `env.example` shorten the run to a few minutes. **The synthetic data are random and are
NOT representative of the real dataset.** They reproduce the workflow, not the results, so the check
against the published values is expected to fail on them.

## Summary statistics
```python
mpm.summary_statistics(out_dir="outputs")
```
Writes the summary statistics of the eight evidential layers (Table S1). Only the airborne layers are
read, so no confidential values are disclosed.

## Outputs
Written to `OUT_DIR`: `figures/` (PNG and TIFF, 600 dpi), `figures_tiff_submission/` (TIFFs numbered as
in the manuscript), `tables/` (CSV), `rasters/` (GeoTIFF), `targets/` (GeoPackage) and `run_summary.json`.

## Relation to the earlier version
Version 1 of this code was a single Jupyter notebook. This version splits the same notebook into the
section scripts above without changing the logic, settings or seeds. On a test dataset, the scripts
reproduce every table of the notebook to within 2 × 10⁻⁶. One plotting guard was added in s26 so that an
error bar cannot be drawn with a negative length. It does not change any result.

## Tested environment
The published results were produced with Python 3.10.20 and the versions pinned in `requirements.txt`.
Other versions of scikit-learn may give slightly different values. For exact reproduction, use the
pinned versions.

## Licence
MIT. See `LICENSE`.
