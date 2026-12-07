"""Threshold-free LOSO check on AffectiveROAD corrected feature caches.
Usage: python -I affectiveroad_auc.py <features.csv> [<features.csv> ...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C5 = ["E", "E_dyn_triax", "sigma_m", "D_abs_Nminus1", "f_dom"]
P4 = ["R_Nminus1", "V_Nminus1", "Vr_Nminus1", "H_same"]
rng = np.random.default_rng(3)
for path in sys.argv[1:]:
    d = pd.read_csv(path)
    print(f"\n{path.split('/')[-1]}: {len(d)} windows, {int(d.y.sum())} positive, subjects {d.subject.nunique()}")
    print(f"  Spearman(H, sigma_m/E) = {spearmanr(d.H_same, d.sigma_m / d.E)[0]:.4f};  "
          f"Spearman(R, D_abs) = {spearmanr(d.R_Nminus1, d.D_abs_Nminus1)[0]:.4f}")
    res = {}
    for name, feats in {"C5": C5, "P4": P4, "C5+P4": C5 + P4}.items():
        aucs = {}
        for s in d.subject.unique():
            te, tr = d[d.subject == s], d[d.subject != s]
            if te.y.nunique() < 2:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", solver="lbfgs", tol=1e-10, max_iter=100000))
            m.fit(tr[feats], tr.y)
            aucs[s] = roc_auc_score(te.y, m.predict_proba(te[feats])[:, 1])
        res[name] = pd.Series(aucs)
        print(f"  {name:<6} mean per-subject AUC {res[name].mean():.3f}  (n={len(aucs)}, per-subject positives "
              f"{d.groupby('subject').y.sum().loc[list(aucs)].min()}-{d.groupby('subject').y.sum().loc[list(aucs)].max()})")
    for a, b in [("C5", "P4"), ("C5", "C5+P4")]:
        diff = (res[b] - res[a]).to_numpy()
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(20000)]
        print(f"  {a} -> {b}: ΔAUC {diff.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
