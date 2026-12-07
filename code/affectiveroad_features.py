"""Feature tables for AffectiveROAD (Left-wrist Empatica E4 ACC), using exactly the feature functions of
wesad_gravity_removal.py and the labelling convention of the manuscript's EXP09/EXP10 analyses
(affectiveroad_marker_ablation_v2.py + Stage-2 Colab corrections):
  - ACC.csv inside <n>-E4-Drv<n>/Left*.zip (first in sorted order), two header rows skipped, 32 Hz, 1/64 g;
  - Annot_E4_Left.csv positions are 4-Hz indices: sample = int(value / 4 * 32);
  - Rest -> 0, City/Hwy -> 1, Z -> 2; positive class = Z, negative = Rest + City/Hwy;
  - non-overlapping windows; label purity and labelled fraction >= 0.90;
  - drives mapped to participants with the manuscript's DRIVER_MAPPING (9 participants).
Gravity separation: 4th-order Butterworth high-pass, zero-phase, on each whole drive recording.
Usage: python affectiveroad_features.py <wesad_gravity_removal.py> <E4 dir> <out_dir>
"""
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from physionet_features import FS, load_module

DRIVER_MAPPING = {"Drv1": "D1", "Drv8": "D1", "Drv12": "D1", "Drv2": "D2", "Drv6": "D2", "Drv10": "D8",
                  "Drv13": "D8", "Drv3": "D3", "Drv4": "D4", "Drv5": "D5", "Drv7": "D7", "Drv9": "D9",
                  "Drv11": "D11"}
PURITY = 0.90


def drive_zip(root: Path, drive_id: str) -> Path:
    m = [p for p in root.iterdir() if p.is_dir() and re.search(r"-" + re.escape(drive_id) + r"$", p.name)]
    assert len(m) == 1, (drive_id, m)
    return sorted(m[0].glob("Left*.zip"))[0]


def read_acc(zp: Path) -> np.ndarray:
    with zipfile.ZipFile(zp) as z:
        raw = z.read("ACC.csv")
    return pd.read_csv(io.BytesIO(raw), header=None).iloc[2:].to_numpy(np.float64)[:, :3] / 64.0


def labels_for(row: pd.Series, n: int) -> np.ndarray:
    lab = np.full(n, -1, dtype=np.int64)
    cols = list(row.index)
    for i, col in enumerate(cols):
        if "Start" not in col or i + 1 >= len(cols):
            continue
        end_col = col.replace("Start", "End")
        # pandas renames duplicated headers (City2_Start.1 ...); the End column follows its Start column
        nxt = cols[i + 1]
        if not nxt.startswith(end_col.split(".")[0]):
            continue
        if pd.isna(row[col]) or pd.isna(row[nxt]):
            continue
        s = int((float(row[col]) / 4.0) * FS); e = int((float(row[nxt]) / 4.0) * FS)
        v = 0 if "Rest" in col else 1 if ("City" in col or "Hwy" in col) else 2 if "Z" in col else None
        if v is None:
            continue
        s = max(0, min(s, n)); e = max(s, min(e, n))
        lab[s:e] = v
    return lab


def main():
    g = load_module(sys.argv[1]); root = Path(sys.argv[2]); out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(root / "Annot_E4_Left.csv").set_index("Drive-id")
    streams = {}
    for d in ann.index:
        acc = read_acc(drive_zip(root, d))
        streams[d] = (acc, labels_for(ann.loc[d], len(acc)))
    for w in (30, 60):
        for fc in (0.3, 0.1, 1.0):
            sos = butter(4, fc, btype="highpass", fs=FS, output="sos")
            rows = []
            for d, (acc, lab) in streams.items():
                a_body = sosfiltfilt(sos, acc, axis=0); grav = acc - a_body
                m_hp = sosfiltfilt(sos, np.linalg.norm(acc, axis=1))
                win = w * FS
                for start in range(0, len(acc) - win + 1, win):
                    lw = lab[start:start + win]; valid = lw[lw >= 0]
                    if len(valid) == 0:
                        continue
                    vals, cnt = np.unique(valid, return_counts=True); dom = int(vals[np.argmax(cnt)])
                    if np.mean(valid == dom) < PURITY or len(valid) / len(lw) < PURITY:
                        continue
                    sl = slice(start, start + win)
                    row = {"subject": DRIVER_MAPPING[d], "drive": d, "start_sample": start,
                           "segment": {0: "Rest", 1: "City_Hwy", 2: "Z"}[dom], "y": int(dom == 2)}
                    row.update(g.paper_features(acc[sl]))
                    row.update(g.scalar_descriptors(np.linalg.norm(a_body[sl], axis=1), "b"))
                    row.update(g.scalar_descriptors(m_hp[sl], "h"))
                    row.update(g.tilt_features(grav[sl]))
                    rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv(out / f"ar_w{w}_fc{fc:g}.csv", index=False)
            print(w, fc, len(df), df.subject.nunique(), int(df.y.sum()), flush=True)


if __name__ == "__main__":
    main()
