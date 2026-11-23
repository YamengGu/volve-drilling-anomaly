"""Choose ResidualEWMA settings using the calibration period only.

The calibration period is split again: its first 55% sets the alarm threshold
(1 false alarm per 12 h), faults are injected into the remaining 45%. The
test period is never touched here.

Usage: python scripts/tune_on_calibration.py "3h,10min,4" "1h,10min,none" ...
       (window, guard, exclude_z)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_benchmark import (calibrate_threshold, drilling_hours, known_fault_mask,  # noqa: E402
                           split_periods, within)
from volve_anomaly.data import load_well  # noqa: E402
from volve_anomaly.detectors import ResidualEWMA  # noqa: E402
from volve_anomaly.downlink import detect_downlinks, downlink_mask  # noqa: E402
from volve_anomaly.evaluate import alarms_from_score, match_events  # noqa: E402
from volve_anomaly.injection import plan_and_inject  # noqa: E402

TRIALS = 20
KINDS = ["washout", "pack_off", "plugged_nozzle", "torque_buildup"]

df = load_well(ROOT / "data" / "raw")
df["downlink"] = downlink_mask(df, detect_downlinks(df))
df["known_fault"] = known_fault_mask(df.index)
_, cal, _ = split_periods(df)
t = df.index[(df.segment >= 0) & ~df.downlink & (df.index >= cal[0]) & (df.index < cal[1])]
mid = t[int(len(t) * 0.55)]
thp, injp = (cal[0], mid), (mid, cal[1])
out_path = ROOT / "reports" / "tuning_calibration_only.json"
results = json.loads(out_path.read_text()) if out_path.exists() else {}
for arg in sys.argv[1:]:
    w, g, ex = arg.split(",")
    det = ResidualEWMA(window=w, guard=g, exclude_z=None if ex == "none" else float(ex))
    det.fit(df[df.index < cal[1]], thp)
    th = calibrate_threshold(within(det.score(df), thp), drilling_hours(df, thp), 1.0, 3)
    rows = []
    for seed in range(TRIALS):
        inj, ev = plan_and_inject(df, injp, np.random.default_rng(1000 + seed), kinds=KINDS)
        r, _ = match_events(alarms_from_score(within(det.score(inj), injp), th, 3), ev)
        rows += r
    d = pd.DataFrame(rows)
    results[arg] = {"recall": round(d.detected.mean(), 3),
                    "by_kind": d.groupby("kind").detected.mean().round(2).to_dict(), "n_events": len(d)}
    print(arg, results[arg], flush=True)
    out_path.write_text(json.dumps(results, indent=2))
