"""Feature tables for CATSA (Mendeley Data 10.17632/g7vbwsxzcy.1, CC BY 4.0), using exactly the feature
functions of wesad_gravity_removal.py. Each participant has four separate 180-s Empatica E4 recordings
(Baseline, Stroop, Logic, Sudoku); ACC.csv has a header ACC_X,ACC_Y,ACC_Z and values in 1/64 g, 32 Hz.
Stress (y = 1): Stroop, Logic, Sudoku; non-stress (y = 0): Baseline.
Because the conditions are separate files, the zero-phase high-pass is applied per file (scipy default
odd padding); non-overlapping windows start at sample 0 of each file.
Usage: python catsa_features.py <wesad_gravity_removal.py> <CATSA dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from physionet_features import FS, load_module  # same directory as this script

CONDS = {"Baseline": 0, "Stroop": 1, "Logic": 1, "Sudoku": 1}


def main():
    g = load_module(sys.argv[1]); root = Path(sys.argv[2]); out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    subs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("Sub")],
                  key=lambda p: int(p.name[3:]))
    for w in (30, 60):
        for fc in (0.3, 0.1, 1.0):
            sos = butter(4, fc, btype="highpass", fs=FS, output="sos")
            rows = []
            for s in subs:
                for cond, y in CONDS.items():
                    acc = pd.read_csv(s / cond / "ACC.csv").to_numpy(float) / 64.0
                    a_body = sosfiltfilt(sos, acc, axis=0); grav = acc - a_body
                    m_hp = sosfiltfilt(sos, np.linalg.norm(acc, axis=1))
                    win = w * FS
                    for start in range(0, len(acc) - win + 1, win):
                        sl = slice(start, start + win)
                        row = {"subject": s.name, "condition": cond, "start_sample": start, "y": y}
                        row.update(g.paper_features(acc[sl]))
                        row.update(g.scalar_descriptors(np.linalg.norm(a_body[sl], axis=1), "b"))
                        row.update(g.scalar_descriptors(m_hp[sl], "h"))
                        row.update(g.tilt_features(grav[sl]))
                        rows.append(row)
            pd.DataFrame(rows).to_csv(out / f"catsa_w{w}_fc{fc:g}.csv", index=False)
            print(w, fc, len(rows), flush=True)


if __name__ == "__main__":
    main()
