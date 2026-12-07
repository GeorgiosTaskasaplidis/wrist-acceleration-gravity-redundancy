"""Independent check: do the primary/composite descriptors add information
beyond conventional wrist-ACC features in the archived WESAD 60-s feature cache?

Usage: python -I descriptor_value.py <feature_cache_60s.csv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cache, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(cache)
subjects = sorted(d.subject.unique())

C5 = ["energy", "dynamic_rms", "magnitude_std", "mean_abs_delta_magnitude", "dominant_frequency"]
P4 = ["smoothness", "micro_variance", "normalized_micro_variance", "spectral_entropy"]
C3 = ["sii", "sdi_abs", "sdi_rel"]
C4 = C3 + ["tii"]
MAG_ONLY = ["energy", "magnitude_std", "mean_abs_delta_magnitude", "dominant_frequency"] + P4
ALL = C5 + P4 + C4
RNG = np.random.default_rng(2026)
lines = []


def log(s=""):
    print(s)
    lines.append(s)


# ---------- 1. What the descriptors are numerically in real data ----------
log("== 1. Numerical regime of descriptors in WESAD (438 windows, 60 s) ==")
log(f"energy (E, g): median {d.energy.median():.4f}, range {d.energy.min():.4f}-{d.energy.max():.4f}")
log(f"spectral_entropy H: median {d.spectral_entropy.median():.4f}, range {d.spectral_entropy.min():.4f}-{d.spectral_entropy.max():.4f}")
acdc = d.magnitude_std / d.energy
r, _ = spearmanr(d.spectral_entropy, acdc)
log(f"Spearman(H, magnitude_std/E) = {r:.4f}   -> H tracks the AC/DC power ratio")
for a, b in [("smoothness", "mean_abs_delta_magnitude"), ("normalized_micro_variance", "micro_variance"),
             ("sii", "spectral_entropy"), ("sdi_rel", "sdi_abs"), ("micro_variance", "magnitude_std")]:
    log(f"Spearman({a}, {b}) = {spearmanr(d[a], d[b])[0]:.4f}")
orient_share = 1 - d.magnitude_std ** 2 / d.dynamic_rms ** 2
log(f"Share of triaxial variance NOT visible in magnitude (orientation/rotation): median {orient_share.median():.3f}")

# ---------- 2. Within-subject univariate separability ----------
log("\n== 2. Within-subject AUC per feature (stress vs baseline), mean over 15 subjects ==")
rows = []
for f in ALL:
    aucs = [roc_auc_score(g.y, g[f]) for _, g in d.groupby("subject")]
    aucs = np.array(aucs)
    rows.append({"feature": f, "mean_auc": aucs.mean(), "n_auc_gt_0.5": int((aucs > 0.5).sum()),
                 "mean_|auc-0.5|": np.abs(aucs - 0.5).mean()})
uni = pd.DataFrame(rows).sort_values("mean_|auc-0.5|", ascending=False)
uni.to_csv(out / "univariate_within_subject_auc.csv", index=False)
log(uni.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ---------- 3. LOSO logistic regression for nested feature sets ----------
def loso(features, within_subject_z=False, C=1.0):
    x_all = d[features].to_numpy(float)
    x_all = np.log(np.abs(x_all) + 1e-9) * np.sign(x_all) if False else x_all
    df = d.copy()
    if within_subject_z:
        df[features] = df.groupby("subject")[features].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
    res = {}
    for s in subjects:
        tr, te = df[df.subject != s], df[df.subject == s]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", tol=1e-10, max_iter=100000))
        m.fit(tr[features], tr.y)
        p = m.predict_proba(te[features])[:, 1]
        res[s] = (roc_auc_score(te.y, p), f1_score(te.y, (p >= 0.5).astype(int), average="macro"))
    return pd.DataFrame(res, index=["auc", "f1"]).T


sets = {
    "dynamic_rms only": ["dynamic_rms"],
    "energy only": ["energy"],
    "P4 (primary descriptors)": P4,
    "magnitude-only (no dynamic_rms)": MAG_ONLY,
    "C5 conventional": C5,
    "C5 + P4": C5 + P4,
    "C5 + P4 + C3": C5 + P4 + C3,
    "C5 + P4 + C4": C5 + P4 + C4,
}
log("\n== 3. LOSO logistic regression (C=1, balanced), per-subject AUC and Macro F1@0.5 ==")
results = {}
for zname, z in [("raw features", False), ("within-subject z-scored", True)]:
    log(f"-- {zname} --")
    for name, feats in sets.items():
        r_ = loso(feats, within_subject_z=z)
        results[(zname, name)] = r_
        log(f"{name:<34} AUC {r_.auc.mean():.3f} (min {r_.auc.min():.2f})   F1 {r_.f1.mean():.3f}")


def paired(a, b, label, metric="auc"):
    diff = (b[metric] - a[metric]).to_numpy()
    boots = np.array([RNG.choice(diff, len(diff)).mean() for _ in range(20000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = diff[np.abs(diff) > 1e-12]
    p = wilcoxon(nz).pvalue if len(nz) > 0 else np.nan
    log(f"{label:<52} Δ{metric} {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  SD {diff.std(ddof=1):.4f}  "
        f"W/T/L {(diff>1e-12).sum()}/{(np.abs(diff)<=1e-12).sum()}/{(diff<-1e-12).sum()}  p={p:.3f}")
    return diff


log("\n== 4. Paired incremental contrasts (raw features) ==")
R = lambda n: results[("raw features", n)]
dP = paired(R("C5 conventional"), R("C5 + P4"), "C5 -> C5+P4", "auc")
paired(R("C5 conventional"), R("C5 + P4"), "C5 -> C5+P4", "f1")
paired(R("C5 + P4"), R("C5 + P4 + C3"), "C5+P4 -> +C3", "auc")
paired(R("C5 + P4"), R("C5 + P4 + C4"), "C5+P4 -> +C4", "auc")
paired(R("magnitude-only (no dynamic_rms)"), R("C5 conventional"), "magnitude-only -> C5 (adds dynamic_rms)", "auc")
paired(R("dynamic_rms only"), R("C5 + P4"), "dynamic_rms only -> C5+P4", "auc")

log("\n== 5. Power: minimal detectable paired difference (80% power, two-sided 5%) ==")
for name, diff in [("C5 -> C5+P4 (AUC)", dP)]:
    sd = diff.std(ddof=1)
    log(f"{name}: SD of paired diff {sd:.4f} -> MDE ≈ {2.8*sd/np.sqrt(len(diff)):.4f}")
f1d = (R("C5 + P4").f1 - R("C5 conventional").f1)
log(f"C5 -> C5+P4 (F1): SD {f1d.std(ddof=1):.4f} -> MDE ≈ {2.8*f1d.std(ddof=1)/np.sqrt(15):.4f}")

# ---------- 6. Residual information test ----------
log("\n== 6. Residual information: do P4 predict y after regressing out C5 (within subject)? ==")
z = d.copy()
z[C5 + P4] = z.groupby("subject")[C5 + P4].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
X5 = np.column_stack([np.ones(len(z)), z[C5].to_numpy()])
for f in P4 + C4:
    zz = z[f] if f in P4 else z.groupby("subject")[f].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
    beta, *_ = np.linalg.lstsq(X5, zz.to_numpy(), rcond=None)
    resid = zz.to_numpy() - X5 @ beta
    r2 = 1 - resid.var() / zz.var()
    aucs = [roc_auc_score(z.y[z.subject == s], resid[(z.subject == s).to_numpy()]) for s in subjects]
    log(f"{f:<28} R²(on C5) {r2:.3f}   residual within-subject AUC mean {np.mean(aucs):.3f}, |AUC-0.5| {np.mean(np.abs(np.array(aucs)-0.5)):.3f}")

(out / "descriptor_value_report.txt").write_text("\n".join(lines), encoding="utf-8")
