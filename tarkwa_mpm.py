"""
tarkwa_mpm.py
=============
Reproducibility module for the one-class and positive-unlabelled gold prospectivity study of the
Tarkwa goldfield, Ghana (Natural Resources Research).

This is a clarity refactor of the analysis notebook. The logic, settings and random seeds are
unchanged. The notebook cells are kept as thirty section scripts (s00 to s29), and run() executes
them in order in one shared namespace, exactly as the notebook was run from top to bottom.

Typical use
-----------
    import tarkwa_mpm as mpm

    # the complete analysis, then a check against the values reported in the manuscript
    ns = mpm.reproduce_all()

    # or a part of it (a section needs every section before it)
    ns = mpm.run(stop="s10")             # sections 0 to 10
    ns = mpm.run(start="s11", ns=ns)     # continue in the same namespace

    # summary statistics of the evidential layers (Table S1)
    mpm.summary_statistics(out_dir="outputs")

    # demonstration without the proprietary data
    mpm.make_synthetic("synthetic_demo")

From the command line
---------------------
    python tarkwa_mpm.py                 # reproduce_all()
    python tarkwa_mpm.py --synthetic     # write the synthetic demonstration data

NOTE ON DATA: the geochemical data are proprietary and were used under a confidentiality
undertaking, so they are not distributed with this code. See README.md.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import aux_func
from aux_func import compare_to_published, make_synthetic, summary_statistics  # noqa: F401

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE / "workflow" if (HERE / "workflow").is_dir() else HERE   # flat layout as on GitHub
SECTIONS = sorted(p.name for p in WORKFLOW.glob("s[0-9][0-9]_*.py"))


def _select(start: str | None, stop: str | None) -> list[str]:
    names = [s[:3] for s in SECTIONS]
    i0 = names.index(start[:3]) if start else 0
    i1 = names.index(stop[:3]) + 1 if stop else len(SECTIONS)
    return SECTIONS[i0:i1]


def run(start: str | None = None, stop: str | None = None, env: str = ".env",
        ns: dict | None = None, close_figures: bool = True) -> dict:
    """Run the workflow sections from start to stop (inclusive), for example run(stop="s10").

    Every section runs in the namespace ns, so variables pass from one section to the next as
    between notebook cells. Pass the returned namespace back in to continue a partial run.
    """
    if not os.path.exists(env):
        raise FileNotFoundError(f"Missing {env}. Copy env.example to .env and edit the paths first.")
    aux_func.ENV_PATH = env
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = {} if ns is None else ns
    ns.setdefault("__name__", "tarkwa_workflow")
    ns.setdefault("display", aux_func.display)
    t_all = time.time()
    for name in _select(start, stop):
        t = time.time()
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        path = WORKFLOW / name
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
        if close_figures:
            plt.close("all")
        print(f"[{name} done in {time.time() - t:.0f} s]")
    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Outputs in {ns.get('OUT_DIR')}")
    return ns


def reproduce_all(env: str = ".env", tol: float = 0.0005) -> dict:
    """Run the complete workflow and compare the key results with the published values
    (expected_results.csv). The comparison is meaningful only on the original data."""
    ns = run(env=env)
    ns["published_check"] = compare_to_published(ns["OUT_DIR"], tol=tol)
    ns["published_check"].to_csv(Path(ns["OUT_DIR"]) / "tables" / "check_against_published.csv", index=False)
    return ns


if __name__ == "__main__":
    if "--synthetic" in sys.argv:
        make_synthetic("synthetic_demo")
    else:
        reproduce_all()
