"""Convergence check for the external datasets.
(1) Locates every logistic fit that raised a ConvergenceWarning under the v2 settings (L-BFGS, tol 1e-10,
    max_iter 1e5) and records feature set, C and training-set size.
(2) Re-runs each affected feature set with (a) L-BFGS, tol 1e-10, max_iter 1e7 and (b) Newton–Cholesky, tol 1e-10
    (an independent second-order solver for the same strictly convex objective), and compares every participant's
    AUC, Macro F1, selected C and threshold (exact) and log loss with the stored v2 results.
Usage: python convergence_check.py <wesad_gravity_removal.py> <features.csv> <stored per_subject.csv> <out.csv>
"""
import importlib.util
import sys
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

spec = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
df = pd.read_csv(sys.argv[2]); stored = pd.read_csv(sys.argv[3]).set_index(["set", "subject"])
orig_make = g.make_model
CURRENT = {"set": None}; HITS = []


def logged_make(C):
    m = orig_make(C); fit0 = m.fit

    def fit(X, y):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            r = fit0(X, y)
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            HITS.append({"set": CURRENT["set"], "C": C, "n_train": len(y)})
        return r
    m.fit = fit
    return m


g.make_model = logged_make
for name, feats in g.SETS.items():
    CURRENT["set"] = name
    g.loso(df, feats)
hits = pd.DataFrame(HITS)
print("non-converged fits under v2 settings:\n", hits.to_string(index=False) if len(hits) else "none")
g.make_model = orig_make
rows = []
for label, solver in [("lbfgs_maxiter_1e7", dict(solver="lbfgs", tol=1e-10, max_iter=10_000_000)),
                      ("newton_cholesky", dict(solver="newton-cholesky", tol=1e-10, max_iter=10_000))]:
    g.SOLVER = solver
    for name in sorted(set(hits.set)) if len(hits) else []:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            r = g.loso(df, g.SETS[name])
        nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        s = stored.loc[name]
        rows.append({"solver": label, "set": name, "remaining_warnings": nconv,
                     "auc_identical": bool((r.auc.round(12) == s.auc.round(12)).all()),
                     "f1_identical": bool((r.f1.round(12) == s.f1.round(12)).all()),
                     "C_identical": bool((r.C == s.C).all()),
                     "threshold_identical": bool((r.threshold.round(9) == s.threshold.round(9)).all()) if "threshold" in s else None,
                     "max_abs_auc_diff": float((r.auc - s.auc).abs().max()),
                     "max_abs_f1_diff": float((r.f1 - s.f1).abs().max()),
                     "max_abs_logloss_diff": float((r.logloss - s.logloss).abs().max()),
                     "mean_auc": float(r.auc.mean()), "stored_mean_auc": float(s.auc.mean())})
out = pd.DataFrame(rows)
hits.assign(kind="non-converged fit (v2 settings)").to_csv(sys.argv[4].replace(".csv", "_fits.csv"), index=False)
out.to_csv(sys.argv[4], index=False)
print(out.to_string(index=False))
