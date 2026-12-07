"""Sensitivity of the K1 conclusions to the scope of multiplicity adjustment.
The pre-specified Holm family is K1–K6 within one dataset and configuration (column K1 p_holm). Here K1 alone is
additionally Holm-adjusted (a) across the six configurations of each dataset and (b) across all 24
dataset–configuration tests.
Usage: python k1_multiplicity.py four_dataset_contrasts.csv out.csv
"""
import sys

import numpy as np
import pandas as pd


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


S = pd.read_csv(sys.argv[1])
out = S[["dataset", "configuration", "K1 delta", "K1 p", "K1 p_holm"]].rename(
    columns={"K1 p": "K1 p (unadjusted)", "K1 p_holm": "Holm K1-K6 within configuration (pre-specified)"})
out["Holm K1 across six configurations"] = np.nan
for d in out.dataset.unique():
    i = out.dataset == d
    out.loc[i, "Holm K1 across six configurations"] = holm(out.loc[i, "K1 p (unadjusted)"])
out["Holm K1 across all 24"] = holm(out["K1 p (unadjusted)"])
out.to_csv(sys.argv[2], index=False, float_format="%.6f")
print(out.round(4).to_string(index=False))
