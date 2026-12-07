#!/usr/bin/env python3
"""
Gravity-removal test for the R, V, Vr, H descriptors and VH composites (WESAD wrist ACC).

Question: once gravity is separated from the wrist signal, do the descriptors carry
information beyond (a) the conventional features of the paper and (b) the same
conventional features computed on the gravity-free signal, and (c) beyond posture/tilt?

The windowing, labels, scaling (raw/64 -> g) and original feature formulas copy
wesad_tier15_publication_freeze.py exactly, so the original features can be checked
against the archived feature_cache_60s.csv (--check-cache).

Signal variants (filters are run on the whole recording before windowing; label-free):
  orig : paper formulas on |a| (gravity retained)                     -> *_o
  body : a_b = HP(a) per axis, m_b = |a_b|, same formulas on m_b       -> *_b   (PRIMARY)
  hpm  : m_h = HP(|a|), same formulas on m_h                           -> *_h
  tilt : g = a - HP(a); pitch/roll mean & SD and gravity-direction rate (posture proxy)
Also H on the original magnitude with the DC bin excluded (H_noDC).

Pre-specified primary analysis: 60-s windows, 0.3-Hz 4th-order Butterworth high-pass,
zero-phase, contrast K1 = (C5 + CG) -> (C5 + CG + P4b), metric = per-subject ROC AUC.
Everything else (other cutoffs, 30 s, causal filter, F1, log loss) is sensitivity analysis.

Usage (Colab or local; needs numpy, pandas, scipy, scikit-learn):
  python wesad_gravity_removal.py --wesad-root /content/drive/MyDrive/WESAD --out gravity_out \
      [--check-cache feature_cache_60s.csv] [--windows 60 30] [--cutoffs 0.3 0.1 1.0] [--causal] \
      [--task baseline_vs_stress|stress_vs_nonstress]
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.signal import butter, sosfilt, sosfiltfilt
from scipy.stats import entropy, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 32
EPS = 1e-8
ACC_SCALE = 1.0 / 64.0
SUBJECTS = ("S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
            "S10", "S11", "S13", "S14", "S15", "S16", "S17")
PURITY = 0.90
PRIMARY_WINDOW, PRIMARY_CUTOFF = 60, 0.3
EQUIV_MARGIN_AUC = 0.01
N_BOOT = 10000


# ----------------------------------------------------------------------------- data
def resample_labels(labels: np.ndarray, target_length: int) -> np.ndarray:
    """Identical to the paper's code."""
    labels = np.asarray(labels).reshape(-1)
    idx = np.floor((np.arange(target_length) + 0.5) * len(labels) / target_length).astype(int)
    return labels[np.clip(idx, 0, len(labels) - 1)].astype(np.int16)


def load_subject(root: Path, subject: str):
    path = root / subject / f"{subject}.pkl"
    if not path.exists():
        warnings.warn(f"missing {path}")
        return None
    with path.open("rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    acc = np.asarray(data["signal"]["wrist"]["ACC"], dtype=np.float32).astype(np.float64) * ACC_SCALE
    labels = resample_labels(data["label"], len(acc))
    return acc, labels


# ------------------------------------------------------------------------- features
def paper_features(xyz: np.ndarray) -> dict:
    """Exact copy of extract_features() in wesad_tier15_publication_freeze.py."""
    magnitude = np.linalg.norm(xyz, axis=1)
    delta = np.diff(magnitude)
    energy = float(np.sqrt(np.mean(magnitude ** 2)))
    centered = xyz - xyz.mean(axis=0, keepdims=True)
    dynamic_rms = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    magnitude_std = float(np.std(magnitude))
    mean_abs_delta = float(np.mean(np.abs(delta)))
    smoothness = mean_abs_delta / (energy + EPS)
    micro_variance = float(np.var(delta))
    nmv = micro_variance / (energy ** 2 + EPS)
    power = np.abs(np.fft.rfft(magnitude)) ** 2
    freqs = np.fft.rfftfreq(len(magnitude), d=1.0 / FS)
    p_sum = float(power.sum())
    H = 0.0 if p_sum <= EPS else float(entropy(power / p_sum))
    fdom = float(freqs[1 + int(np.argmax(power[1:]))])
    lmv, lnmv = np.log1p(micro_variance), np.log1p(nmv)
    p_ac = power[1:]
    H_noDC = 0.0 if p_ac.sum() <= EPS else float(entropy(p_ac / p_ac.sum()))
    return {
        "energy": energy, "dynamic_rms": dynamic_rms, "magnitude_std": magnitude_std,
        "mean_abs_delta_magnitude": mean_abs_delta, "dominant_frequency": fdom,
        "R_o": smoothness, "V_o": micro_variance, "Vr_o": nmv, "H_o": H,
        "VHadd_o": lmv + H, "VHabs_o": lmv * H / (smoothness + EPS),
        "VHrel_o": lnmv * H / (smoothness + EPS), "VHquad_o": H * nmv / (smoothness ** 2 + EPS),
        "H_noDC": H_noDC,
    }


def scalar_descriptors(m: np.ndarray, suffix: str) -> dict:
    """Paper formulas (Eqs 3, 5, 6, 9, 11-17) applied to an arbitrary scalar sequence m,
    plus the conventional magnitude features computed on the same sequence."""
    d = np.diff(m)
    E = float(np.sqrt(np.mean(m ** 2)))
    mad = float(np.mean(np.abs(d)))
    R = mad / (E + EPS)
    V = float(np.var(d))
    Vr = V / (E ** 2 + EPS)
    power = np.abs(np.fft.rfft(m)) ** 2
    freqs = np.fft.rfftfreq(len(m), d=1.0 / FS)
    ps = float(power.sum())
    H = 0.0 if ps <= EPS else float(entropy(power / ps))
    lV, lVr = np.log1p(V), np.log1p(Vr)
    s = suffix
    return {
        f"E_{s}": E, f"std_{s}": float(np.std(m)), f"mad_{s}": mad,
        f"fdom_{s}": float(freqs[1 + int(np.argmax(power[1:]))]),
        f"R_{s}": R, f"V_{s}": V, f"Vr_{s}": Vr, f"H_{s}": H,
        f"VHadd_{s}": lV + H, f"VHabs_{s}": lV * H / (R + EPS),
        f"VHrel_{s}": lVr * H / (R + EPS), f"VHquad_{s}": H * Vr / (R ** 2 + EPS),
    }


def tilt_features(g: np.ndarray) -> dict:
    """Posture proxy from the low-frequency (gravity) component."""
    gn = g / (np.linalg.norm(g, axis=1, keepdims=True) + EPS)
    pitch = np.arctan2(gn[:, 0], np.sqrt(gn[:, 1] ** 2 + gn[:, 2] ** 2))
    roll = np.arctan2(gn[:, 1], gn[:, 2])
    cosang = np.clip(np.sum(gn[1:] * gn[:-1], axis=1), -1.0, 1.0)
    return {
        "pitch_mean": float(np.mean(pitch)), "roll_sin": float(np.mean(np.sin(roll))),
        "roll_cos": float(np.mean(np.cos(roll))), "pitch_sd": float(np.std(pitch)),
        "roll_sd": float(np.std(np.unwrap(roll))),
        "tilt_rate": float(np.mean(np.arccos(cosang)) * FS),
    }


def subject_rows(subj, acc, labels, window_s, cutoff, causal, task):
    sos = butter(4, cutoff, btype="highpass", fs=FS, output="sos")
    filt = (lambda x: sosfilt(sos, x, axis=0)) if causal else (lambda x: sosfiltfilt(sos, x, axis=0))
    keep = {1, 2} if task == "baseline_vs_stress" else {1, 2, 3}
    win = window_s * FS
    a_body = filt(acc)
    grav = acc - a_body
    m_hp = filt(np.linalg.norm(acc, axis=1))
    rows = []
    for start in range(0, len(acc) - win + 1, win):
        lab = labels[start:start + win]
        maj = int(np.argmax(np.bincount(lab)))
        if maj not in keep or np.mean(lab == maj) < PURITY:
            continue
        sl = slice(start, start + win)
        row = {"subject": subj, "start_sample": start, "condition": maj, "y": int(maj == 2)}
        row.update(paper_features(acc[sl]))
        row.update(scalar_descriptors(np.linalg.norm(a_body[sl], axis=1), "b"))
        row.update(scalar_descriptors(m_hp[sl], "h"))
        row.update(tilt_features(grav[sl]))
        rows.append(row)
    return rows


def tag_of(w, fc, causal, task):
    return f"w{w}_fc{fc:g}{'_causal' if causal else ''}_{task}"


def build_all_tables(root: Path, windows, cutoffs, causal: bool, task: str) -> dict:
    """Load each subject once and compute every (window, cutoff) table."""
    rows = {tag_of(w, fc, causal, task): [] for w in windows for fc in cutoffs}
    for subj in SUBJECTS:
        loaded = load_subject(root, subj)
        if loaded is None:
            continue
        acc, labels = loaded
        counts = []
        for w in windows:
            for fc in cutoffs:
                r = subject_rows(subj, acc, labels, w, fc, causal, task)
                rows[tag_of(w, fc, causal, task)].extend(r)
                counts.append(f"{w}s/{fc:g}Hz:{len(r)}")
        print(f"  {subj}: " + "  ".join(counts), flush=True)
        del acc, labels
    return {k: pd.DataFrame(v) for k, v in rows.items()}


# ------------------------------------------------------------------- feature sets
C5 = ["energy", "dynamic_rms", "magnitude_std", "mean_abs_delta_magnitude", "dominant_frequency"]
P4O = ["R_o", "V_o", "Vr_o", "H_o"]
C4O = ["VHadd_o", "VHabs_o", "VHrel_o", "VHquad_o"]
CG = ["E_b", "std_b", "mad_b", "fdom_b"]            # conventional, gravity-free
P4B = ["R_b", "V_b", "Vr_b", "H_b"]                 # descriptors, gravity-free (primary)
C4B = ["VHadd_b", "VHabs_b", "VHrel_b", "VHquad_b"]
P4H = ["R_h", "V_h", "Vr_h", "H_h"]
CH = ["E_h", "std_h", "mad_h", "fdom_h"]
TILT = ["pitch_mean", "roll_sin", "roll_cos", "pitch_sd", "roll_sd", "tilt_rate"]
SIGNED = set(TILT[:3])  # not log-transformed

SETS = {
    "C5": C5, "C5+P4o": C5 + P4O, "C5+P4o+C4o": C5 + P4O + C4O,
    "C5+CG": C5 + CG, "C5+CG+P4b": C5 + CG + P4B, "C5+CG+P4b+C4b": C5 + CG + P4B + C4B,
    "C5+P4b": C5 + P4B, "C5+CH+P4h": C5 + CH + P4H, "C5+CH": C5 + CH,
    "CG": CG, "CG+P4b": CG + P4B, "P4o": P4O, "P4b": P4B, "TILT": TILT,
    "C5+TILT": C5 + TILT, "C5+CG+TILT": C5 + CG + TILT, "C5+CG+TILT+P4b": C5 + CG + TILT + P4B,
    "C5+H_noDC": C5 + ["H_noDC"],
}
# (label, baseline set, comparison set); K1 is the pre-specified primary contrast.
CONTRASTS = [
    ("K1 primary: descriptors beyond conventional (both gravity-free and original)", "C5+CG", "C5+CG+P4b"),
    ("K2 composites beyond gravity-free descriptors", "C5+CG+P4b", "C5+CG+P4b+C4b"),
    ("K3 gravity-free descriptors beyond paper C5", "C5", "C5+P4b"),
    ("K4 gravity-free descriptors beyond posture", "C5+CG+TILT", "C5+CG+TILT+P4b"),
    ("K5 descriptors in a gravity-free-only world", "CG", "CG+P4b"),
    ("K6 HP-magnitude descriptors beyond HP-magnitude conventional", "C5+CH", "C5+CH+P4h"),
    ("R0 replication: original descriptors beyond C5", "C5", "C5+P4o"),
    ("D1 posture beyond C5", "C5", "C5+TILT"),
    ("D2 DC-free entropy beyond C5", "C5", "C5+H_noDC"),
]
HOLM_FAMILY = {"K1", "K2", "K3", "K4", "K5", "K6"}


# --------------------------------------------------------------------- modelling
# Version 2 (29-Nov-2026): numerically deterministic across library versions.
#  * L-BFGS solved to convergence (tol 1e-10): the L2-regularized logistic loss is strictly
#    convex, so the solution is unique and does not depend on solver internals.
#  * Participant-grouped inner folds are built explicitly (no dependence on GroupKFold internals).
#  * Probabilities are rounded to 1e-6 before thresholding; selection criteria are rounded before
#    comparison, with explicit tie rules (smaller C; threshold closest to 0.5, then lower).
#  * Wilcoxon: zsplit zeros, normal approximation without continuity correction, stated explicitly.
#  * Bootstrap indices drawn with Generator.integers.
SOLVER = dict(solver="lbfgs", tol=1e-10, max_iter=100000)
C_GRID = (0.1, 1.0, 10.0)
THR_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
P_DECIMALS = 6


def transform(df: pd.DataFrame, feats) -> np.ndarray:
    cols = []
    for f in feats:
        x = df[f].to_numpy(float)
        cols.append(x if f in SIGNED else np.log(np.abs(x) + 1e-12))
    return np.column_stack(cols)


def grouped_folds(groups: np.ndarray, k: int = 3):
    """Deterministic participant-grouped folds: participants sorted by (window count desc, id),
    each assigned to the currently smallest fold (lowest index on ties)."""
    ids, counts = np.unique(groups, return_counts=True)
    order = sorted(zip(ids, counts), key=lambda t: (-t[1], str(t[0])))
    load, members = [0] * k, [[] for _ in range(k)]
    for gid, n in order:
        j = min(range(k), key=lambda i: (load[i], i))
        members[j].append(gid)
        load[j] += n
    for j in range(k):
        va = np.isin(groups, members[j])
        yield np.where(~va)[0], np.where(va)[0]


def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", **SOLVER))


def macro_f1(y, pred):
    """Binary Macro F1 identical to sklearn f1_score(average='macro', zero_division=0) when y
    contains both classes (true for every WESAD participant); vectorized for speed."""
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0))
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (f1_pos + f1_neg) / 2


def subject_mean_f1(y, p, groups, thr):
    pred = (p >= thr).astype(int)
    return float(np.mean([macro_f1(y[groups == g], pred[groups == g]) for g in np.unique(groups)]))


def fit_select(X, y, groups):
    """Inner participant-grouped selection of C (out-of-fold log loss) and threshold
    (out-of-fold mean participant Macro F1); final model refitted on all development data."""
    folds = list(grouped_folds(groups, 3))
    best = None
    for C in C_GRID:  # ascending: ties keep the smaller C (stronger regularization)
        oof = np.zeros(len(y))
        for tr, va in folds:
            oof[va] = make_model(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        oof = np.round(oof, P_DECIMALS)
        ll = round(log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7)), 8)
        if best is None or ll < best[0]:
            best = (ll, C, oof)
    _, C, oof = best
    scores = np.array([round(subject_mean_f1(y, oof, groups, t), 9) for t in THR_GRID])
    cand = THR_GRID[scores == scores.max()]
    thr = float(sorted(cand, key=lambda t: (abs(t - 0.5), t))[0])
    return make_model(C).fit(X, y), thr, C


def loso(df: pd.DataFrame, feats) -> pd.DataFrame:
    out = []
    for s in sorted(df.subject.unique()):
        tr, te = df[df.subject != s], df[df.subject == s]
        model, thr, C = fit_select(transform(tr, feats), tr.y.to_numpy(), tr.subject.to_numpy())
        p = np.round(model.predict_proba(transform(te, feats))[:, 1], P_DECIMALS)
        yt = te.y.to_numpy()
        out.append({"subject": s, "auc": roc_auc_score(yt, p),
                    "f1": f1_score(yt, (p >= thr).astype(int), average="macro", zero_division=0),
                    "logloss": log_loss(yt, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]),
                    "C": C, "threshold": thr})
    return pd.DataFrame(out).set_index("subject")


def paired(base: pd.Series, comp: pd.Series, rng) -> dict:
    d = np.round((comp - base).sort_index().to_numpy(), 12)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boots = d[idx].mean(axis=1)
    lo95, hi95 = np.percentile(boots, [2.5, 97.5])
    lo90, hi90 = np.percentile(boots, [5, 95])
    if np.any(d != 0):
        p = float(wilcoxon(d, zero_method="zsplit", correction=False, method="approx").pvalue)
    else:
        p = 1.0
    return {"delta": d.mean(), "ci95_low": lo95, "ci95_high": hi95, "ci90_low": lo90, "ci90_high": hi90,
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
            "p_wilcoxon": p}


def environment() -> dict:
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pipeline_version": "v2-deterministic"}


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wesad-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--windows", nargs="+", type=int, default=[60, 30])
    ap.add_argument("--cutoffs", nargs="+", type=float, default=[0.3, 0.1, 1.0])
    ap.add_argument("--causal", action="store_true", help="causal (sosfilt) instead of zero-phase filtering")
    ap.add_argument("--task", default="baseline_vs_stress", choices=["baseline_vs_stress", "stress_vs_nonstress"])
    ap.add_argument("--check-cache", type=Path, help="archived feature_cache_60s.csv to verify original features")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--features-only", action="store_true",
                    help="only write the feature tables (fast); modelling can be run elsewhere")
    args = ap.parse_args()
    if args.check_cache is not None and not args.check_cache.is_file():
        sys.exit(f"--check-cache file not found: {args.check_cache.resolve()}")
    if not args.wesad_root.is_dir():
        sys.exit(f"--wesad-root not found: {args.wesad_root.resolve()}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    all_contrasts, all_scores, checks = [], [], {}
    print("Building feature tables (each subject loaded once)...", flush=True)
    tables = build_all_tables(args.wesad_root, args.windows, args.cutoffs, args.causal, args.task)
    for tag, df in tables.items():
        if df.empty:
            sys.exit("No windows retained: check --wesad-root.")
        df.to_csv(args.out / f"features_{tag}.csv", index=False)
        print(f"  wrote features_{tag}.csv ({len(df)} windows)", flush=True)
    if args.features_only:
        print(f"\nDone (features only). Files are in {args.out.resolve()}")
        return
    for w in args.windows:
        for fc in args.cutoffs:
            tag = tag_of(w, fc, args.causal, args.task)
            print(f"\n=== {tag} ===", flush=True)
            df = tables[tag]

            if args.check_cache and w == 60 and fc == args.cutoffs[0]:
                ref = pd.read_csv(args.check_cache)
                mapping = {"energy": "energy", "dynamic_rms": "dynamic_rms", "magnitude_std": "magnitude_std",
                           "mean_abs_delta_magnitude": "mean_abs_delta_magnitude", "R_o": "smoothness",
                           "V_o": "micro_variance", "Vr_o": "normalized_micro_variance",
                           "H_o": "spectral_entropy", "dominant_frequency": "dominant_frequency"}
                mrg = df.merge(ref, on=["subject", "start_sample"], suffixes=("", "_ref"))
                maxerr = {k: float(np.max(np.abs(mrg[k] - mrg[v + ("_ref" if v in df.columns else "")])))
                          for k, v in mapping.items()}
                checks = {"windows_here": len(df), "windows_cache": len(ref), "matched": len(mrg),
                          "max_abs_error": maxerr}
                print("cache check:", json.dumps(checks, indent=1))

            scores = {}
            for name, feats in SETS.items():
                scores[name] = loso(df, feats)
                r = scores[name]
                all_scores.append({"tag": tag, "set": name, "n_features": len(feats),
                                   "auc": r.auc.mean(), "f1": r.f1.mean(), "logloss": r.logloss.mean()})
                print(f"  {name:<18} AUC {r.auc.mean():.4f}  F1 {r.f1.mean():.4f}  LL {r.logloss.mean():.4f}",
                      flush=True)
            pd.concat({k: v for k, v in scores.items()}, names=["set"]).to_csv(args.out / f"per_subject_{tag}.csv")

            rows = []
            for label, base, comp in CONTRASTS:
                for metric in ("auc", "f1", "logloss"):
                    res = paired(scores[base][metric], scores[comp][metric], rng)
                    rows.append({"tag": tag, "contrast": label, "id": label.split()[0], "baseline": base,
                                 "comparison": comp, "metric": metric, **res})
            cdf = pd.DataFrame(rows)
            auc_rows = cdf[(cdf.metric == "auc") & cdf.id.isin(HOLM_FAMILY)]
            adj = holm(dict(zip(auc_rows.id, auc_rows.p_wilcoxon)))
            cdf["p_holm_auc_family"] = [adj.get(i) if m == "auc" else np.nan for i, m in zip(cdf.id, cdf.metric)]
            cdf["equivalent_within_margin"] = [
                (lo > -EQUIV_MARGIN_AUC and hi < EQUIV_MARGIN_AUC) if m == "auc" else np.nan
                for lo, hi, m in zip(cdf.ci90_low, cdf.ci90_high, cdf.metric)]
            all_contrasts.append(cdf)

    contrasts = pd.concat(all_contrasts)
    contrasts.to_csv(args.out / "contrasts.csv", index=False)
    pd.DataFrame(all_scores).to_csv(args.out / "summary_scores.csv", index=False)

    lines = ["# Gravity-removal test: summary", "",
             f"Primary: {PRIMARY_WINDOW}-s windows, {PRIMARY_CUTOFF}-Hz high-pass, contrast K1, per-subject AUC.",
             f"Equivalence margin ±{EQUIV_MARGIN_AUC} AUC (90% bootstrap CI). Holm over K1–K6 (AUC).", ""]
    for tag, g in contrasts[contrasts.metric == "auc"].groupby("tag", sort=False):
        lines += [f"## {tag}", "", "| Contrast | ΔAUC | 95% CI | W/T/L | p | Holm p | Equivalent |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            hp = "" if pd.isna(r.p_holm_auc_family) else f"{r.p_holm_auc_family:.3f}"
            lines.append(f"| {r.contrast} | {r.delta:+.4f} | [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | "
                         f"{r.wins}/{r.ties}/{r.losses} | {r.p_wilcoxon:.3f} | {hp} | "
                         f"{'yes' if r.equivalent_within_margin else 'no'} |")
        lines.append("")
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"args": {k: str(v) for k, v in vars(args).items()}, "python": platform.python_version(),
                "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "cache_check": checks,
                "primary": {"window": PRIMARY_WINDOW, "cutoff_hz": PRIMARY_CUTOFF, "contrast": "K1", "metric": "auc"}}
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone. See {args.out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
