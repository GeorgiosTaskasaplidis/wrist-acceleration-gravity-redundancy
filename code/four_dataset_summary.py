"""Four-dataset summary tables and figure for the lean Manuscript B (WESAD, PhysioNet, CATSA, AffectiveROAD).
All values are read from the per-dataset result folders produced by analyze_features(.py|_tolerant.py); the
gravity-separation effect G (C5 -> C5+CG) is computed from per_subject.csv exactly as make_tables_figure.py
does for WESAD (10,000 participant bootstrap resamples, rng seed 20261129, configurations in fixed order).

Usage: python four_dataset_summary.py <config.json> <out_dir>
config.json: {"datasets": [{"name": ..., "results": "<dir with {cfg} placeholder>",
                            "features": "<csv with {cfg} placeholder>"}, ...]}
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CFGS = ["w60_fc0.3", "w60_fc0.1", "w60_fc1", "w30_fc0.3", "w30_fc0.1", "w30_fc1"]
LABEL = {c: f"{c[1:3]} s, {c.split('fc')[1]} Hz" for c in CFGS}
cfg = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)


def paired(rng, a, b):
    d = (b - a).sort_index().to_numpy()
    bs = rng.choice(d, (10000, len(d))).mean(axis=1)
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), \
        int((d < -1e-12).sum())


rows, red = [], []
for ds in cfg["datasets"]:
    rng = np.random.default_rng(20261129)
    for c in CFGS:
        rd = Path(ds["results"].format(cfg=c))
        cc = pd.read_csv(rd / "contrasts.csv"); cc = cc[cc.metric == "auc"].set_index("id")
        ps = pd.read_csv(rd / "per_subject.csv").set_index(["set", "subject"])
        auc = ps.auc.groupby(level="set").mean()
        base = {"dataset": ds["name"], "configuration": LABEL[c], "participants": ps.loc["C5"].shape[0]}
        for s in ["C5", "C5+P4o", "P4o", "CG", "P4b", "C5+CG", "C5+CG+P4b", "TILT"]:
            base[f"AUC {s}"] = auc[s]
        for cid in ["K1", "K2", "K3", "K4", "K5", "K6", "R0", "D1"]:
            r = cc.loc[cid]
            base.update({f"{cid} delta": r.delta, f"{cid} lo": r.ci95_low, f"{cid} hi": r.ci95_high,
                         f"{cid} lo90": r.ci90_low, f"{cid} hi90": r.ci90_high,
                         f"{cid} W/T/L": f"{r.wins}/{r.ties}/{r.losses}", f"{cid} p": r.p_wilcoxon,
                         f"{cid} p_holm": r.p_holm})
        # same draw order as make_tables_figure.py (G, then S, then D per configuration)
        for key, a, b in [("G", "C5", "C5+CG"), ("S", "CG", "P4b"), ("D", "P4o", "P4b")]:
            m, lo, hi, w, t, l = paired(rng, ps.loc[a].auc, ps.loc[b].auc)
            base.update({f"{key} delta": m, f"{key} lo": lo, f"{key} hi": hi, f"{key} W/T/L": f"{w}/{t}/{l}"})
        rows.append(base)
        d = pd.read_csv(ds["features"].format(cfg=c))
        r_ = lambda a, b: spearmanr(a, b)[0]
        red.append({"dataset": ds["name"], "configuration": LABEL[c], "windows": len(d),
                    "positive windows": int(d.y.sum()), "participants": d.subject.nunique(),
                    "median E (g)": d.energy.median(), "median E_b (g)": d.E_b.median(),
                    "R~mean|d| (orig)": r_(d.R_o, d.mean_abs_delta_magnitude), "Vr~V (orig)": r_(d.Vr_o, d.V_o),
                    "H~CV (orig)": r_(d.H_o, d.magnitude_std / d.energy),
                    "R~mean|d| (grav-free)": r_(d.R_b, d.mad_b), "Vr~V (grav-free)": r_(d.Vr_b, d.V_b),
                    "H~CV (grav-free)": r_(d.H_b, d.std_b / d.E_b)})
S = pd.DataFrame(rows); R = pd.DataFrame(red)
S.to_csv(out / "four_dataset_contrasts.csv", index=False, float_format="%.6f")
R.to_csv(out / "four_dataset_redundancy.csv", index=False, float_format="%.6f")

# ---- Figure: K1 and G per dataset; primary configuration with 95% CI, other five as small markers
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
names = [d["name"] for d in cfg["datasets"]]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axvspan(-0.01, 0.01, color="#efefef", zorder=0)
ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
for i, n in enumerate(names):
    y0 = len(names) - 1 - i
    for key, col, mk, off, lab in [("K1", BLUE, "o", 0.15, "Gravity-free descriptors added to C5 + CG (K1)"),
                                   ("G", ORANGE, "s", -0.15, "Gravity-free conventional features added to C5")]:
        sub = S[S.dataset == n].set_index("configuration")
        p = sub.loc[LABEL["w60_fc0.3"]]
        ax.errorbar(p[f"{key} delta"], y0 + off, xerr=[[p[f"{key} delta"] - p[f"{key} lo"]], [p[f"{key} hi"] - p[f"{key} delta"]]],
                    fmt=mk, color=col, ecolor=col, elinewidth=1.6, capsize=3, markersize=7,
                    markeredgecolor="white", markeredgewidth=1, zorder=3, label=lab if i == 0 else None)
        others = sub.drop(LABEL["w60_fc0.3"])[f"{key} delta"]
        ax.scatter(others, np.full(len(others), y0 + off), marker=mk, s=16, facecolors="white", edgecolors=col,
                   linewidths=1.0, zorder=4)
ax.set_yticks(range(len(names)), [f"{n}\n(n = {int(S[S.dataset == n].participants.iloc[0])})" for n in reversed(names)])
ax.set_xlabel("Paired change in participant-level AUC")
ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
ax.scatter([], [], marker="o", s=16, facecolors="white", edgecolors=MUTED, linewidths=1.0,
           label="Other five configurations (open markers)")
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
fig.tight_layout()
fig.savefig(out / "Figure3_four_datasets.png", dpi=300, bbox_inches="tight")
fig.savefig(out / "Figure3_four_datasets.pdf", bbox_inches="tight")
print(S[["dataset", "configuration", "AUC C5", "K1 delta", "K1 lo", "K1 hi", "K1 p_holm", "G delta", "G lo", "G hi"]]
      .round(4).to_string(index=False))
print(R.round(4).to_string(index=False))
