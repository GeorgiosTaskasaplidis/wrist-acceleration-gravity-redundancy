"""Compare a fresh re-run of all external dataset-configuration analyses with the packaged results.
Usage: python verify_external.py <packaged external dir> <rerun dir> <out summary.csv>
(rerun dir layout: <dataset>/<configuration>/{per_subject.csv, contrasts.csv})
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pkg, rerun, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = []
for ds in ["physionet", "catsa", "affectiveroad"]:
    for c in ["w60_fc0.3", "w60_fc0.1", "w60_fc1", "w30_fc0.3", "w30_fc0.1", "w30_fc1"]:
        a = pd.read_csv(pkg / ds / "results" / c / "per_subject.csv")
        b = pd.read_csv(rerun / ds / c / "per_subject.csv")
        ca = pd.read_csv(pkg / ds / "results" / c / "contrasts.csv")
        cb = pd.read_csv(rerun / ds / c / "contrasts.csv")
        num = ca.select_dtypes("number").columns
        diff = float(np.nanmax(np.abs(ca[num].to_numpy(float) - cb[num].to_numpy(float))))
        rows.append({"dataset": ds, "configuration": c, "rows": len(a), "per_subject_identical": bool(a.equals(b)),
                     "max_abs_per_subject_diff": float(np.nanmax(np.abs(a.select_dtypes("number").to_numpy(float)
                                                                         - b.select_dtypes("number").to_numpy(float)))),
                     "contrasts_identical": bool(diff == 0 and ca.drop(columns=num).equals(cb.drop(columns=num))),
                     "max_abs_contrast_diff": diff})
S = pd.DataFrame(rows); out.parent.mkdir(parents=True, exist_ok=True); S.to_csv(out, index=False)
print(S.to_string(index=False))
