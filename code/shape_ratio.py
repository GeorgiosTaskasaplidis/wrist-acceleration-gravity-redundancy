"""Test whether the only non-redundant part of the composites is the difference-shape ratio var(d)/mean|d|^2.
Usage: python -I shape_ratio.py <feature_cache_60s.csv>"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d = pd.read_csv(sys.argv[1])
d["kappa"] = d.micro_variance / d.mean_abs_delta_magnitude**2
d["tii_over_H"] = d.tii / (d.spectral_entropy + 1e-12)
print("Spearman(tii/H, kappa)=", round(d[["tii_over_H","kappa"]].corr("spearman").iloc[0,1],4))
C5 = ["energy","dynamic_rms","magnitude_std","mean_abs_delta_magnitude","dominant_frequency"]
P4 = ["smoothness","micro_variance","normalized_micro_variance","spectral_entropy"]
C4 = ["sii","sdi_abs","sdi_rel","tii"]
rng = np.random.default_rng(11)
def loso(feats, z):
    df = d.copy()
    if z: df[feats] = df.groupby("subject")[feats].transform(lambda s: (s-s.mean())/(s.std()+1e-12))
    out = {}
    for s in sorted(df.subject.unique()):
        tr, te = df[df.subject!=s], df[df.subject==s]
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", solver="lbfgs", tol=1e-10, max_iter=100000)).fit(tr[feats], tr.y)
        out[s] = roc_auc_score(te.y, m.predict_proba(te[feats])[:,1])
    return pd.Series(out)
for z in (False, True):
    base = loso(C5, z)
    for name, f in [("C5+kappa", C5+["kappa"]), ("C5+P4+C4", C5+P4+C4), ("C5+tii", C5+["tii"])]:
        r = loso(f, z); diff = (r-base).to_numpy()
        bs = [rng.choice(diff,15).mean() for _ in range(20000)]
        print(f"{'z' if z else 'raw'}  C5 {base.mean():.3f} -> {name} {r.mean():.3f}  Δ {diff.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] W/L {(diff>0).sum()}/{(diff<0).sum()}")
