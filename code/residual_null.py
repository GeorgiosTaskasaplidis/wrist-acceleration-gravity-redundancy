"""Exact re-analysis of the residual-information check of Supplementary Section S4.1 (Table S5), with a proper null.

Procedure: every feature is centred within participant; each descriptor is regressed on C5 (pooled least squares with
intercept, i.e. coefficients common to all participants); the residual is used as a within-participant score.
Round 12.13 (13 December 2026): centred instead of z-scored within participant. Z-scoring each participant separately
forces participant-specific coefficients into one pooled fit and inflates the unexplained variance (see
variance_explained.py). Raw-feature AUCs are unaffected (AUC is invariant to a within-participant affine change).
For each descriptor (and, for comparison, the raw features):
  * participant-level AUC (stress vs baseline);
  * magnitude: mean |AUC - 0.5| compared with a label-permutation null that keeps each participant's own class counts
    (10,000 permutations; one-sided p = proportion of permuted means >= observed);
  * direction: mean AUC, 95% participant-bootstrap interval, two-sided Wilcoxon signed-rank test of AUC - 0.5,
    number of participants with AUC > 0.5.
Under a participant-specific label permutation the residuals (fitted on all windows) are fixed, so the null is exact
for the question "do residual scores separate the classes within participants more than random labelling would?".
Because consecutive windows are serially correlated, the window-label permutation treats windows as exchangeable and
overstates the evidence. A second null keeps the time order: within each participant the windows are ordered by start
sample, and the label sequence (one contiguous baseline block, one contiguous stress block) is shifted circularly
against the score sequence; one shift per participant is drawn independently (10,000 draws over the n_i possible
shifts). This circular-shift null keeps the autocorrelation of the scores and the block structure of the labels.
Usage: python residual_null.py <feature_cache_60s.csv | data/features_w60_fc0.3_baseline_vs_stress.csv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

cache, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(cache)
# The feature tables of wesad_gravity_removal.py name the original descriptors R_o ... VHquad_o; their values equal the
# archived feature_cache_60s.csv columns exactly, so either file can be given.
d = d.rename(columns={"R_o": "smoothness", "V_o": "micro_variance", "Vr_o": "normalized_micro_variance",
                      "H_o": "spectral_entropy", "VHadd_o": "sii", "VHabs_o": "sdi_abs", "VHrel_o": "sdi_rel",
                      "VHquad_o": "tii"})
d = d.sort_values(["subject", "start_sample"], kind="mergesort").reset_index(drop=True)
C5 = ["energy", "dynamic_rms", "magnitude_std", "mean_abs_delta_magnitude", "dominant_frequency"]
P4 = {"smoothness": "R", "micro_variance": "V", "normalized_micro_variance": "Vr", "spectral_entropy": "H"}
C4 = {"sii": "VH_add", "sdi_abs": "VH_abs", "sdi_rel": "VH_rel", "tii": "VH_quad"}
z = d.copy()
cols = C5 + list(P4) + list(C4)
z[cols] = z.groupby("subject")[cols].transform(lambda s: s - s.mean())
X5 = np.column_stack([np.ones(len(z)), z[C5].to_numpy()])
subj = z.subject.to_numpy(); y = z.y.to_numpy().astype(int); S = sorted(z.subject.unique())
idx = {s: np.flatnonzero(subj == s) for s in S}
B = 10_000
rng = np.random.default_rng(20261129)


def auc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# permutation index sets per participant, shared across features (same random labellings for every feature)
perms = {s: np.array([rng.permutation(y[idx[s]]) for _ in range(B)]) for s in S}
shift_draw = {s: rng.integers(0, len(idx[s]), B) for s in S}


def analyse(name, score, kind):
    a = np.array([auc(score[idx[s]], y[idx[s]]) for s in S])
    obs = np.abs(a - 0.5).mean()
    null = np.zeros(B)
    for s in S:
        sc = score[idx[s]]; r = rankdata(sc); P = perms[s]; n1 = P[0].sum(); n0 = P.shape[1] - n1
        null += np.abs(((r[None, :] * P).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5)
    null /= len(S)
    snull = np.zeros(B)
    for s in S:
        sc = score[idx[s]]; lab = y[idx[s]]; n = len(lab)
        per_shift = np.array([abs(auc(sc, np.roll(lab, k)) - 0.5) for k in range(n)])
        snull += per_shift[shift_draw[s]]
    snull /= len(S)
    boot = np.array([rng.choice(a, len(a)).mean() for _ in range(B)])
    return {"feature": name, "kind": kind, "mean_AUC": a.mean(), "AUC_CI_low": np.percentile(boot, 2.5),
            "AUC_CI_high": np.percentile(boot, 97.5), "n_AUC_gt_0.5": int((a > 0.5).sum()),
            "wilcoxon_p_vs_0.5": wilcoxon(a - 0.5).pvalue, "mean_abs_AUC_minus_0.5": obs,
            "null_mean_abs": null.mean(), "null_95th": np.percentile(null, 95), "perm_p_magnitude": (null >= obs).mean(),
            "shift_null_mean_abs": snull.mean(), "shift_null_95th": np.percentile(snull, 95),
            "shift_p_magnitude": (snull >= obs - 1e-12).mean()}


rows = []
for col, lab in {**P4, **C4}.items():
    beta, *_ = np.linalg.lstsq(X5, z[col].to_numpy(), rcond=None)
    resid = z[col].to_numpy() - X5 @ beta
    r2 = 1 - resid.var() / z[col].var()
    rows.append({**analyse(lab, resid, "residual on C5"), "R2_on_C5": r2})
for col, lab in {"energy": "E (raw)", "mean_abs_delta_magnitude": "mean|d| (raw)", **{k: v + " (raw)" for k, v in P4.items()}}.items():
    rows.append(analyse(lab, z[col].to_numpy(), "raw feature"))
T = pd.DataFrame(rows)
T.to_csv(out / "residual_null.csv", index=False, float_format="%.6f")
n_per = pd.Series({s: (int(y[idx[s]].sum()), int(len(idx[s]) - y[idx[s]].sum())) for s in S})
print("windows per participant (stress, baseline):", n_per.to_dict())
print(T.round(4).to_string(index=False))
