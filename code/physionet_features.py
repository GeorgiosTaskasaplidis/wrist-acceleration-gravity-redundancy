"""Feature tables for the PhysioNet 'Wearable Device Dataset from Induced Stress and Structured Exercise
Sessions' v1.0.1 (Hongn et al. 2025), using exactly the feature functions of wesad_gravity_removal.py.

Stress-protocol phases follow the authors' notebook (Wearable_Dataset.ipynb, graph_multiple), with
r = tag offsets in seconds from the ACC start (notebook index k = r[k-1]):
  v1 (Sxx, 13 tags): baseline r0-r1 | Stroop r2-r3 | rest r3-r4 | TMCT r4-r5 | rest r5-r6 |
                     real opinion r6-r7 | opposite opinion r8-r9 | subtraction r10-r11
  v2 (fxx, 9 tags):  baseline r0-r1 | TMCT r1-r2 | rest r2-r3 | real opinion r3-r4 |
                     opposite opinion r5-r6 | rest r6-r7 | subtraction r7-r8
Stress (y = 1): Stroop, TMCT, opinions, subtraction. Non-stress (y = 0): baseline and rests.
Exercise sessions (AEROBIC, ANAEROBIC): all windows between the first and last tag (y = -1; evaluation only).
data_constraints.txt: S02 ACC rows from 49,545 duplicated -> truncated; f14 = f14_b (tags; f14_a has no tags);
split exercise files (S11_a/b, S16_a/b) are processed separately under one participant id.

Usage: python physionet_features.py <wesad_gravity_removal.py> <Wearable_Dataset dir> <out_dir> [--windows 30 60]
       [--cutoffs 0.3 0.1 1.0]
"""
import argparse
import datetime as dt
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 32
S02_LAST_ROW = 49_543  # data rows before the duplicated block (row 49,545 in the file incl. 2 header rows)


def load_module(path):
    spec = importlib.util.spec_from_file_location("g", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_acc(folder: Path, pid: str):
    with open(folder / "ACC.csv") as fh:
        start = fh.readline().split(",")[0].strip()
        fs = float(fh.readline().split(",")[0])
    assert fs == FS, (folder, fs)
    acc = pd.read_csv(folder / "ACC.csv", header=None, skiprows=2).to_numpy(float) / 64.0
    if pid == "S02":
        acc = acc[:S02_LAST_ROW]
    return dt.datetime.strptime(start, "%Y-%m-%d %H:%M:%S"), acc


def read_tags(folder: Path, t0):
    p = folder / "tags.csv"
    if not p.exists() or p.stat().st_size == 0:
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            t = dt.datetime.strptime(line.split(".")[0], "%Y-%m-%d %H:%M:%S")
            out.append((t - t0).total_seconds())
    return out


def stress_segments(pid, r):
    if pid.startswith("S"):
        assert len(r) == 13, (pid, len(r))
        return [("baseline", r[0], r[1], 0), ("stroop", r[2], r[3], 1), ("rest1", r[3], r[4], 0),
                ("tmct", r[4], r[5], 1), ("rest2", r[5], r[6], 0), ("opinion_real", r[6], r[7], 1),
                ("opinion_opposite", r[8], r[9], 1), ("subtract", r[10], r[11], 1)]
    assert len(r) == 9, (pid, len(r))
    return [("baseline", r[0], r[1], 0), ("tmct", r[1], r[2], 1), ("rest1", r[2], r[3], 0),
            ("opinion_real", r[3], r[4], 1), ("opinion_opposite", r[5], r[6], 1), ("rest2", r[6], r[7], 0),
            ("subtract", r[7], r[8], 1)]


def windows_from(g, pid, session, acc, segments, window_s, cutoff):
    sos = butter(4, cutoff, btype="highpass", fs=FS, output="sos")
    a_body = sosfiltfilt(sos, acc, axis=0)
    grav = acc - a_body
    m_hp = sosfiltfilt(sos, np.linalg.norm(acc, axis=1))
    win = window_s * FS
    rows = []
    for name, t_start, t_end, y in segments:
        s0, s1 = int(round(t_start * FS)), min(int(round(t_end * FS)), len(acc))
        for start in range(s0, s1 - win + 1, win):
            sl = slice(start, start + win)
            row = {"subject": pid, "session": session, "segment": name, "start_sample": start, "y": y}
            row.update(g.paper_features(acc[sl]))
            row.update(g.scalar_descriptors(np.linalg.norm(a_body[sl], axis=1), "b"))
            row.update(g.scalar_descriptors(m_hp[sl], "h"))
            row.update(g.tilt_features(grav[sl]))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--windows", nargs="+", type=int, default=[30, 60])
    ap.add_argument("--cutoffs", nargs="+", type=float, default=[0.3, 0.1, 1.0])
    a = ap.parse_args()
    g = load_module(a.module)
    a.out.mkdir(parents=True, exist_ok=True)
    tables = {(w, fc): {"stress": [], "exercise": []} for w in a.windows for fc in a.cutoffs}
    log = []
    for folder in sorted((a.root / "STRESS").iterdir()):
        pid = folder.name
        if pid == "f14_a":
            continue
        t0, acc = read_acc(folder, pid)
        r = read_tags(folder, t0)
        segs = stress_segments(pid, r)
        pid = pid.replace("_b", "")
        for (w, fc) in tables:
            tables[(w, fc)]["stress"] += windows_from(g, pid, "STRESS", acc, segs, w, fc)
        log.append({"subject": pid, "session": "STRESS", "n_tags": len(r),
                    **{f"{n}_s": round(e - s) for n, s, e, _ in segs}})
    for session in ("AEROBIC", "ANAEROBIC"):
        for folder in sorted((a.root / session).iterdir()):
            t0, acc = read_acc(folder, folder.name)
            r = read_tags(folder, t0)
            if len(r) < 2:
                continue
            pid = folder.name.split("_")[0]
            for (w, fc) in tables:
                tables[(w, fc)]["exercise"] += windows_from(g, pid, session, acc, [("exercise", r[0], r[-1], -1)], w, fc)
            log.append({"subject": pid, "session": session, "n_tags": len(r), "protocol_s": round(r[-1] - r[0])})
    for (w, fc), t in tables.items():
        pd.DataFrame(t["stress"]).to_csv(a.out / f"pn_stress_w{w}_fc{fc:g}.csv", index=False)
        pd.DataFrame(t["exercise"]).to_csv(a.out / f"pn_exercise_w{w}_fc{fc:g}.csv", index=False)
    pd.DataFrame(log).to_csv(a.out / "segment_log.csv", index=False)
    print("done", {k: (len(v["stress"]), len(v["exercise"])) for k, v in tables.items()})


if __name__ == "__main__":
    main()
