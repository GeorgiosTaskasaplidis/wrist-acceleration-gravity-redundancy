"""Run the modelling/contrast part of wesad_gravity_removal.py on an existing features CSV.
Usage: python -I analyze_features.py <wesad_gravity_removal.py> <features.csv> <out_dir>
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("g", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
df = pd.read_csv(sys.argv[2])
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261128)
import warnings
warnings.simplefilter("error", category=__import__('sklearn').exceptions.ConvergenceWarning)  # fail loudly

scores = {}
for name, feats in g.SETS.items():
    scores[name] = g.loso(df, feats)
    r = scores[name]
    print(f"{name:<18} AUC {r.auc.mean():.4f}  F1 {r.f1.mean():.4f}  LL {r.logloss.mean():.4f}", flush=True)
pd.concat(scores, names=["set"]).to_csv(out / "per_subject.csv")

rows = []
for label, base, comp in g.CONTRASTS:
    for metric in ("auc", "f1", "logloss"):
        rows.append({"contrast": label, "id": label.split()[0], "metric": metric,
                     **g.paired(scores[base][metric], scores[comp][metric], rng)})
c = pd.DataFrame(rows)
auc = c[(c.metric == "auc") & c.id.isin(g.HOLM_FAMILY)]
adj = g.holm(dict(zip(auc.id, auc.p_wilcoxon)))
c["p_holm"] = [adj.get(i) if m == "auc" else np.nan for i, m in zip(c.id, c.metric)]
c["equiv_pm0.01"] = [(lo > -0.01 and hi < 0.01) if m == "auc" else np.nan
                     for lo, hi, m in zip(c.ci90_low, c.ci90_high, c.metric)]
c.to_csv(out / "contrasts.csv", index=False)
import json, hashlib
(out / "run_manifest.json").write_text(json.dumps({
    "environment": g.environment(), "features_file": Path(sys.argv[2]).name,
    "features_sha256": hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest(),
    "pipeline_sha256": hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
    "bootstrap_seed": 20261128, "n_boot": g.N_BOOT}, indent=2), encoding="utf-8")
pd.set_option("display.width", 250)
for metric in ("auc", "f1", "logloss"):
    print(f"\n--- {metric} ---")
    print(c[c.metric == metric][["id", "delta", "ci95_low", "ci95_high", "wins", "ties", "losses",
                                 "p_wilcoxon", "p_holm", "equiv_pm0.01"]].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
