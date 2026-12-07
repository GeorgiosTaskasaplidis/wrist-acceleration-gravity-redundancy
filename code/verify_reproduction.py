"""Verify that the stored results are reproduced by the code, and that they are numerically stable.

Usage (from 04_New_Analyses):
    python code/verify_reproduction.py                 # primary configuration (60 s, 0.3 Hz)
    python code/verify_reproduction.py --all           # all six configurations (reproduction only)

Checks
  1. Reproduction: recomputes every feature set with analyze_features' pipeline and compares
     AUC, Macro F1, log loss, selected C and threshold with results/gravity_<cfg>/per_subject.csv.
  2. Stability (primary configuration): repeats every feature set with (a) solver tolerance 1e-12,
     (b) all numeric features multiplied by (1 + 1e-10), (c) permuted rows; AUC, Macro F1, C and thresholds
     must be identical, log loss within 1e-5.
Exit status 0 only if every check passes.
"""
import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFGS = ["w60_fc0.3", "w60_fc0.1", "w60_fc1", "w30_fc0.3", "w30_fc0.1", "w30_fc1"]


def load(path, name, tol=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if tol is not None:
        mod.SOLVER = dict(mod.SOLVER, tol=tol, max_iter=400000)
    return mod


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    a, b = a.sort_index(), b.sort_index()
    return {"max_abs_diff_auc_f1": float(max((a[c] - b[c]).abs().max() for c in ("auc", "f1"))),
            "max_abs_diff_logloss": float((a.logloss - b.logloss).abs().max()),
            "C_changed": int((a.C != b.C).sum()), "threshold_changed": int((a.threshold != b.threshold).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("error", category=__import__("sklearn").exceptions.ConvergenceWarning)
    g = load(HERE / "wesad_gravity_removal.py", "g")
    print("environment:", json.dumps(g.environment()))
    ok = True

    for cfg in (CFGS if args.all else CFGS[:1]):
        df = pd.read_csv(ROOT / "data" / f"features_{cfg}_baseline_vs_stress.csv")
        stored = pd.read_csv(ROOT / "results" / f"gravity_{cfg}" / "per_subject.csv").set_index(["set", "subject"])
        worst = {"max_abs_diff_auc_f1": 0.0, "max_abs_diff_logloss": 0.0, "C_changed": 0, "threshold_changed": 0}
        for name, feats in g.SETS.items():
            r = compare(g.loso(df, feats), stored.loc[name])
            worst = {k: max(worst[k], r[k]) for k in worst}
        passed = worst["max_abs_diff_auc_f1"] < 1e-12 and worst["max_abs_diff_logloss"] < 1e-12 and worst["C_changed"] == 0 and worst["threshold_changed"] == 0
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] reproduction {cfg}: {worst}", flush=True)

    df = pd.read_csv(ROOT / "data" / "features_w60_fc0.3_baseline_vs_stress.csv")
    num = df.select_dtypes("number").columns.difference(["start_sample", "condition", "y"])
    pert = df.copy()
    pert[num] = pert[num] * (1 + 1e-10)
    perm = df.sample(frac=1, random_state=3).reset_index(drop=True)
    gt = load(HERE / "wesad_gravity_removal.py", "gt", tol=1e-12)
    for label, mod, data in [("tolerance 1e-12", gt, df), ("features x(1+1e-10)", g, pert), ("row permutation", g, perm)]:
        worst = {"max_abs_diff_auc_f1": 0.0, "max_abs_diff_logloss": 0.0, "C_changed": 0, "threshold_changed": 0}
        for name, feats in g.SETS.items():
            r = compare(g.loso(df, feats), mod.loso(data, feats))
            worst = {k: max(worst[k], r[k]) for k in worst}
        passed = worst["max_abs_diff_auc_f1"] < 1e-12 and worst["max_abs_diff_logloss"] < 1e-5 and worst["C_changed"] == 0 and worst["threshold_changed"] == 0
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] stability ({label}), all {len(g.SETS)} feature sets: {worst}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
