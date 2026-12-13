"""Within-participant variance of each descriptor explained by its conventional counterpart set, before (P4o on C5)
and after (P4b on CG) gravity separation (log-transformed features centred within participant; pooled least squares
with common coefficients).
Round 12.12 (13 December 2026): features are centred, not z-scored, within participant. Rescaling each participant by
its own standard deviation forces participant-specific coefficients into one pooled fit and lowered R^2 artificially
(e.g. separated R = mean|d_b| / E_b, an exact log-linear function of two CG features, gave 0.86 instead of 1.00).
Usage: python variance_explained.py <wesad_gravity_removal.py> <out.csv> name=features.csv [name=features.csv ...]
"""
import importlib.util
import sys

import numpy as np
import pandas as pd

s = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(s); s.loader.exec_module(g)
rows = []
for arg in sys.argv[3:]:
    ds, f = arg.split("=", 1); d = pd.read_csv(f)
    for base, desc in [("C5", "P4o"), ("CG", "P4b")]:
        cols = g.SETS[base] + g.SETS[desc]
        X = np.log(np.abs(d[cols]) + 1e-12); X["subject"] = d.subject
        Z = X.groupby("subject")[cols].transform(lambda v: v - v.mean())
        A = np.column_stack([np.ones(len(Z)), Z[g.SETS[base]].to_numpy()])
        for c in g.SETS[desc]:
            b, *_ = np.linalg.lstsq(A, Z[c].to_numpy(), rcond=None); r = Z[c].to_numpy() - A @ b
            rows.append({"dataset": ds, "conventional_set": base, "descriptor": c, "R2": 1 - r.var() / Z[c].var()})
pd.DataFrame(rows).to_csv(sys.argv[2], index=False, float_format="%.6f")
print(pd.DataFrame(rows).pivot_table(index=["dataset", "conventional_set"], columns="descriptor", values="R2").round(3))
