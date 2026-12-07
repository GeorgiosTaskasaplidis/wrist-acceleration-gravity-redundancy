"""Build the summary tables and Figure 4 of the revised manuscript from the archived
gravity-removal outputs and feature tables.

Usage (from 04_New_Analyses):  python -I code/make_tables_figure.py data results
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

data, res = Path(sys.argv[1]), Path(sys.argv[2])
CFGS = ["w60_fc0.3", "w60_fc0.1", "w60_fc1", "w30_fc0.3", "w30_fc0.1", "w30_fc1"]
LABEL = {c: f"{c[1:3]} s, {c.split('fc')[1]} Hz" + (" (primary)" if c == "w60_fc0.3" else "") for c in CFGS}
SETS_SHOW = ["C5", "C5+P4o", "P4o", "CG", "P4b", "C5+CG", "C5+CG+P4b", "C5+CG+P4b+C4b", "C5+CG+TILT", "C5+CG+TILT+P4b"]
rng = np.random.default_rng(20261129)


def paired(a, b):
    d = (b - a).sort_index().to_numpy()
    bs = rng.choice(d, (10000, len(d))).mean(axis=1)
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), (d > 1e-12).sum(), (np.abs(d) <= 1e-12).sum(), (d < -1e-12).sum()


# ---- Table: mean AUC / F1 per feature set and configuration
rows = []
for c in CFGS:
    ps = pd.read_csv(res / f"gravity_{c}" / "per_subject.csv").set_index(["set", "subject"])
    for s in SETS_SHOW:
        rows.append({"configuration": LABEL[c], "set": s, "auc": ps.loc[s].auc.mean(), "macro_f1": ps.loc[s].f1.mean()})
sets = pd.DataFrame(rows)
sets.pivot(index="set", columns="configuration", values="auc").loc[SETS_SHOW, [LABEL[c] for c in CFGS]] \
    .to_csv(res / "summary_auc_by_set_and_configuration.csv", float_format="%.4f")
sets.pivot(index="set", columns="configuration", values="macro_f1").loc[SETS_SHOW, [LABEL[c] for c in CFGS]] \
    .to_csv(res / "summary_macroF1_by_set_and_configuration.csv", float_format="%.4f")

# ---- Table: key contrasts across configurations (AUC); K-contrasts read from contrasts.csv
key = []
for c in CFGS:
    cc = pd.read_csv(res / f"gravity_{c}" / "contrasts.csv")
    cc = cc[cc.metric == "auc"].set_index("id")
    ps = pd.read_csv(res / f"gravity_{c}" / "per_subject.csv").set_index(["set", "subject"])
    for cid, name in [("K1", "K1: C5+CG -> C5+CG+P4b (primary)"), ("K2", "K2: + composites"),
                      ("K3", "K3: C5 -> C5+P4b"), ("K4", "K4: beyond tilt"), ("K5", "K5: CG -> CG+P4b"),
                      ("R0", "R0: C5 -> C5+P4o (gravity retained)")]:
        r = cc.loc[cid]
        key.append({"configuration": LABEL[c], "contrast": name, "delta_auc": r.delta, "ci_low": r.ci95_low,
                    "ci_high": r.ci95_high, "W/T/L": f"{r.wins}/{r.ties}/{r.losses}", "p": r.p_wilcoxon,
                    "p_holm": r.p_holm, "equivalent_pm0.01": r["equiv_pm0.01"]})
    for a, b, name in [("C5", "C5+CG", "G: C5 -> C5+CG (gravity-free conventional)"),
                       ("CG", "P4b", "S: CG vs P4b (standalone, gravity-free)"),
                       ("P4o", "P4b", "D: P4o -> P4b (descriptors before/after)")]:
        m, lo, hi, w, t, l = paired(ps.loc[a].auc, ps.loc[b].auc)
        key.append({"configuration": LABEL[c], "contrast": name, "delta_auc": m, "ci_low": lo, "ci_high": hi,
                    "W/T/L": f"{w}/{t}/{l}"})
key = pd.DataFrame(key)
key.to_csv(res / "summary_key_contrasts_auc.csv", index=False, float_format="%.6f")

# ---- Table: redundancy (Spearman) with and without gravity
red = []
for c in CFGS:
    d = pd.read_csv(data / f"features_{c}_baseline_vs_stress.csv")
    r = lambda a, b: spearmanr(a, b)[0]
    red.append({"configuration": LABEL[c],
                "R~mean|d| (orig)": r(d.R_o, d.mean_abs_delta_magnitude), "Vr~V (orig)": r(d.Vr_o, d.V_o),
                "H~CV (orig)": r(d.H_o, d.magnitude_std / d.energy),
                "R~mean|d| (grav-free)": r(d.R_b, d.mad_b), "Vr~V (grav-free)": r(d.Vr_b, d.V_b),
                "H~CV (grav-free)": r(d.H_b, d.std_b / d.E_b),
                "median E (g)": d.energy.median(), "median E_b (g)": d.E_b.median(),
                "median H (orig)": d.H_o.median(), "median H (grav-free)": d.H_b.median()})
pd.DataFrame(red).to_csv(res / "summary_redundancy_spearman.csv", index=False, float_format="%.4f")

# ---- Figure 4
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})

prim = pd.DataFrame(red).iloc[0]
pairs = ["R ~ mean|d|", "Vᵣ ~ V", "H ~ CV"]
orig = [prim["R~mean|d| (orig)"], prim["Vr~V (orig)"], prim["H~CV (orig)"]]
grav = [prim["R~mean|d| (grav-free)"], prim["Vr~V (grav-free)"], prim["H~CV (grav-free)"]]
x = np.arange(3)
axA.bar(x - 0.19, np.abs(orig), 0.36, color=BLUE, label="Gravity retained", edgecolor="white", linewidth=1)
axA.bar(x + 0.19, np.abs(grav), 0.36, color=ORANGE, label="Gravity removed (0.3 Hz)", edgecolor="white", linewidth=1,
        hatch="///")
for i in range(3):
    axA.text(x[i] - 0.19, abs(orig[i]) + 0.02, f"{orig[i]:.4f}", ha="center", va="bottom", fontsize=7, color=INK)
    axA.text(x[i] + 0.19, abs(grav[i]) + 0.02, f"{grav[i]:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
axA.set_xticks(x, pairs)
axA.set_ylim(0, 1.15)
axA.set_ylabel("|Spearman ρ| with conventional counterpart")
axA.yaxis.grid(True, color="#e6e6e6", linewidth=0.6); axA.set_axisbelow(True)
axA.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
axA.set_title("A  Descriptor–feature redundancy (60 s)", loc="left", fontsize=9, color=INK)

order = CFGS
y = np.arange(len(order))[::-1]
for name, col, mk, off, lab in [("K1: C5+CG -> C5+CG+P4b (primary)", BLUE, "o", 0.14, "Adding gravity-free descriptors to C5+CG (K1)"),
                                ("G: C5 -> C5+CG (gravity-free conventional)", ORANGE, "s", -0.14, "Adding gravity-free conventional features to C5")]:
    k = key[key.contrast == name].set_index("configuration").loc[[LABEL[c] for c in order]]
    axB.errorbar(k.delta_auc, y + off, xerr=[k.delta_auc - k.ci_low, k.ci_high - k.delta_auc], fmt=mk, color=col,
                 ms=6, mec="white", mew=1, elinewidth=1.5, capsize=0, label=lab)
axB.axvline(0, color=MUTED, linewidth=0.8)
axB.axvspan(-0.01, 0.01, color="#f0f0f0", zorder=0)
axB.set_yticks(y, [LABEL[c] for c in order])
axB.set_xlabel("Paired Δ participant-level AUC (95% CI)")
axB.xaxis.grid(True, color="#e6e6e6", linewidth=0.6); axB.set_axisbelow(True)
axB.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1)
axB.set_title("B  Incremental value after gravity removal", loc="left", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(res / "Figure3_gravity_redundancy.png", dpi=300, bbox_inches="tight")
fig.savefig(res / "Figure3_gravity_redundancy.pdf", bbox_inches="tight")
print(pd.DataFrame(red).round(4).T.to_string())
print(key.round(4).to_string(index=False))
print(sets.pivot(index="set", columns="configuration", values="auc").round(3).loc[SETS_SHOW].to_string())
