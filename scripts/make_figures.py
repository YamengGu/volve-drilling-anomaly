"""Figures + real-data alarm review. Run after run_benchmark.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmark import (  # noqa: E402
    KNOWN_REAL_FAULTS,
    PERSIST,
    known_fault_mask,
    split_periods,
    within,
)

from volve_anomaly import plots  # noqa: E402
from volve_anomaly.data import load_messages, load_well  # noqa: E402
from volve_anomaly.detectors import ResidualEWMA, SensorQC  # noqa: E402
from volve_anomaly.downlink import detect_downlinks, downlink_mask  # noqa: E402
from volve_anomaly.evaluate import alarms_from_score  # noqa: E402
from volve_anomaly.injection import plan_and_inject  # noqa: E402

FIG = ROOT / "reports" / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_well(ROOT / "data" / "raw")
    eps = detect_downlinks(df)
    df["downlink"] = downlink_mask(df, eps)
    df["known_fault"] = known_fault_mask(df.index)
    msgs = load_messages(ROOT / "data" / "raw" / "F-1C_messages.json")
    bench = json.loads((ROOT / "reports" / "F-1C" / "benchmark.json").read_text())
    warm, cal, test = split_periods(df)

    # 1. downlinks vs driller log, one stand
    plots.plot_downlinks(df, eps, msgs, pd.Timestamp("2013-08-23 12:55", tz="UTC"),
                         pd.Timestamp("2013-08-23 15:00", tz="UTC"), FIG / "01_downlinks.png")

    # 2. the real frozen-SPP fault
    qc = SensorQC().fit(df[df.index < cal[1]])
    qc_alarms = alarms_from_score(qc.score(df), 0.5, 1)
    a, b, _ = KNOWN_REAL_FAULTS["F-1C"][0]
    a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
    hit = qc_alarms[(qc_alarms.start <= b) & (qc_alarms.end >= a)]
    same = df.spp_bar.diff().abs() < 1e-9
    run = same.groupby((~same).cumsum()).cumsum()
    longest_end = run.loc[a:b].idxmax()
    frozen = (longest_end - pd.Timedelta(seconds=5 * int(run.loc[longest_end])), longest_end)
    plots.plot_real_frozen(df, msgs, hit.start.min() if len(hit) else None,
                           pd.Timestamp("2013-08-25 05:00", tz="UTC"), pd.Timestamp("2013-08-25 07:00", tz="UTC"),
                           frozen, FIG / "02_real_frozen_spp.png")

    # 3. two injected examples with the model's expected value
    det = ResidualEWMA().fit(df[df.index < cal[1]], cal)
    th = bench["thresholds"]["Residual model + EWMA"]
    examples = []
    for kind, ch, ylabel, title in [("washout", "spp_bar", "SPP (bar)", "Injected washout: slow pressure loss"),
                                    ("pack_off", "torque_knm", "Torque (kN·m)", "Injected pack-off: torque surge")]:
        for seed in range(50):
            inj, evs = plan_and_inject(df, test, np.random.default_rng(seed), kinds=[kind])
            ev = evs[0]
            if ev.magnitude < 0.07:
                continue
            score = det.score(inj)
            pad = pd.Timedelta("25min")
            win = slice(ev.start - pad, ev.end + pd.Timedelta("10min"))
            if not (score.loc[ev.start:ev.end] > th).any():
                continue
            pred = det.last_pred[ch].reindex(df.index)
            w = inj.loc[win]
            examples.append(dict(title=title, t=w.index, actual=w[ch].where(w.segment >= 0),
                                 original=df.loc[win, ch].where(w.segment >= 0),
                                 expected=pred.loc[win], score=score.loc[win], th=th,
                                 ev=(ev.start, ev.end), ylabel=ylabel))
            break
    plots.plot_injected_examples(examples, FIG / "03_injected_examples.png")

    # 4-5. benchmark summaries
    recall = pd.DataFrame(bench["recall_pct"]).T
    plots.plot_recall_table(recall, FIG / "04_recall_by_fault_type.png")
    events = pd.read_csv(ROOT / "reports" / "F-1C" / "benchmark_events.csv")
    size_rng = {"washout": (0.03, 0.15), "pack_off": (0.03, 0.15),
                "plugged_nozzle": (0.02, 0.12), "torque_buildup": (0.10, 0.50)}
    plots.plot_recall_by_size(events, "Residual model + EWMA", size_rng, FIG / "05_recall_by_size.png")

    # 6. ablation with 95% CIs
    abl = {}
    for name, label in [("none", "Full method"), ("no_exclusion", "No anomaly exclusion in refits"),
                        ("no_downlink_mask", "No downlink recognition"),
                        ("no_op_guard", "No operating-point guard")]:
        p = ROOT / "reports" / "F-1C" / ("benchmark.json" if name == "none" else f"ablation_{name}/benchmark.json")
        if p.exists():
            b = json.loads(p.read_text())
            k = "Residual + QC (full system)"
            abl[label] = (b["recall_pct"][k]["overall"], b["recall_95ci_wilson"][k]["overall"],
                          b["false_alarms_per_12h_clean_test"][k])
    plots.plot_ablation(abl, FIG / "06_ablation.png")

    # Real-data alarm review: every alarm the full system raises on clean data
    s = det.score(df)
    rows = []
    for name, per in [("calibration", cal), ("test", test)]:
        al = alarms_from_score(within(s, per), th, PERSIST)
        for _, r in al.iterrows():
            near = msgs[(msgs.time >= r.start - pd.Timedelta("20min")) & (msgs.time <= r.end + pd.Timedelta("10min"))]
            chs = det.last_channel_score.loc[r.start:r.end].max()
            rows.append({"period": name, "start": r.start, "end": r.end,
                         "minutes": round((r.end - r.start).total_seconds() / 60, 1),
                         "channel": chs.idxmax(), "bit_depth_m": round(float(df.loc[r.start, "bit_depth_m"]), 1),
                         "driller_log_nearby": " | ".join(near.text.str[:60])})
    pd.DataFrame(rows).to_csv(ROOT / "reports" / "real_data_alarm_review.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
