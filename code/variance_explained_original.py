"""Main Section 4.1: within-participant variance of the original descriptors and composites explained by C5 (WESAD,
60 s), with features centred within participant: log-transformed (as in the classifiers; main text) and, for the
residual table of the supplement, untransformed.
Rounds 12.12-12.13 (13 December 2026): both branches are centred, not z-scored, within participant (see
variance_explained.py). Usage: python variance_explained_original.py <wesad_gravity_removal.py> <features_w60_fc0.3.csv> <out.csv>"""
import importlib.util, sys
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(s); s.loader.exec_module(g)
d = pd.read_csv(sys.argv[2]); C5 = g.SETS["C5"]
tgt = ["R_o", "V_o", "Vr_o", "H_o", "VHadd_o", "VHabs_o", "VHrel_o", "VHquad_o"]; rows = []
for tr in ["log", "untransformed"]:
    X = d[C5 + tgt].copy()
    if tr == "log":
        X = np.log(np.abs(X) + 1e-12)
    X["subject"] = d.subject
    Z = X.groupby("subject")[C5 + tgt].transform(lambda v: v - v.mean())
    A = np.column_stack([np.ones(len(Z)), Z[C5].to_numpy()])
    for c in tgt:
        b, *_ = np.linalg.lstsq(A, Z[c].to_numpy(), rcond=None); r = Z[c].to_numpy() - A @ b
        rows.append({"transform": tr, "descriptor": c, "R2_on_C5": 1 - r.var() / Z[c].var()})
pd.DataFrame(rows).to_csv(sys.argv[3], index=False, float_format="%.6f"); print(pd.DataFrame(rows).round(3).to_string(index=False))
