"""Section 15. Elkan and Noto label frequency and implied prior

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

en = final["Elkan-Noto RF"]
print(f"Label frequency c = P(labelled | deposit-like cell) = {en.c:.3f}")
print(f"Implied deposit-like share of the study area (upper bound) = {en.prior_area*100:.2f}% "
      f"(about {en.prior_area*N_CELLS*CELL_AREA_KM2:.1f} km2)")
print("Caveats. (1) When occurrences and background overlap in feature space, the out-of-bag mean of g over "
      "occurrences underestimates c, so this share is an upper bound rather than an estimate. "
      "(2) It assumes known occurrences are a random sample of all deposit-like cells (the SCAR assumption), "
      "which exploration bias usually violates. Report c and the ranking, not the share, as results.")
