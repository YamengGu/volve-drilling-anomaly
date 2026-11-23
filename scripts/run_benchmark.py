"""Benchmark detectors on Volve F-1 C drilling data with injected faults.

1. Load real data, regularise to 5 s, mark steady drilling and RSS downlinks.
2. Split steady-drilling time chronologically:
       warm-up (first 3.5 h)  ->  calibration  ->  test
   Thresholds are set on the clean calibration period so every detector gets
   the same false-alarm budget (1 per 12 h of drilling).
3. Repeat N times: inject one of each fault type at random places in the test
   period, run all detectors, score event-level recall / delay / false alarms.

Usage:  python scripts/run_benchmark.py [--trials 30]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volve_anomaly.data import WELLS, load_messages, load_well  # noqa: E402
from volve_anomaly.detectors import (  # noqa: E402
    IsolationForestDetector,
    ResidualEWMA,
    RollingZScore,
    SensorQC,
)
from volve_anomaly.downlink import detect_downlinks, downlink_mask, match_to_messages  # noqa: E402
from volve_anomaly.evaluate import alarms_from_score, calibrate_threshold, match_events  # noqa: E402
from volve_anomaly.injection import TYPES, plan_and_inject  # noqa: E402

# A real sensor fault found in the original data (see README): standpipe pressure
# repeats one value (198.56 bar) for ~37 min, during which the driller logged an
# RSS downlink at 05:54 that is absent from the pressure trace. Kept out of the
# injection areas and false-alarm counts; reported separately as a real catch.
KNOWN_REAL_FAULTS = {
    "F-1C": [("2013-08-25 05:40", "2013-08-25 06:20", "SPP sensor frozen")],
    "F-5": [],
}
ABLATIONS = {
    "none": "full method",
    "no_downlink_mask": "downlinks not recognised",
    "no_exclusion": "model also learns from samples it already flagged",
    "no_op_guard": "no operating-point guard / fallback",
}
FA_PER_12H = 1.0
PERSIST = 3  # 15 s
REPORTS = ROOT / "reports"


def drilling_hours(df, period):
    m = (df["segment"] >= 0) & ~df["downlink"] & (df.index >= period[0]) & (df.index < period[1])
    return m.sum() * 5 / 3600


def split_periods(df):
    t = df.index[(df["segment"] >= 0) & ~df["downlink"]]
    cum = np.arange(len(t)) * 5 / 3600
    warm_end = t[np.searchsorted(cum, 3.5)]
    cal_end = t[np.searchsorted(cum, 3.5 + (cum[-1] - 3.5) * 0.45)]
    return (t[0], warm_end), (warm_end, cal_end), (cal_end, t[-1] + pd.Timedelta("5s"))


def known_fault_mask(index, well="F-1C") -> pd.Series:
    m = pd.Series(False, index=index)
    for a, b, _ in KNOWN_REAL_FAULTS[well]:
        m.loc[pd.Timestamp(a, tz="UTC"): pd.Timestamp(b, tz="UTC")] = True
    return m


def drop_known(alarms: pd.DataFrame, well="F-1C") -> pd.DataFrame:
    """Alarms overlapping a confirmed real fault are true detections, not false alarms."""
    keep = np.ones(len(alarms), bool)
    for a, b, _ in KNOWN_REAL_FAULTS[well]:
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        keep &= ~((alarms["start"] <= b) & (alarms["end"] >= a)).to_numpy()
    return alarms[keep]


def caught_known(alarms: pd.DataFrame, well="F-1C") -> dict:
    out = {}
    for a, b, name in KNOWN_REAL_FAULTS[well]:
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        hit = alarms[(alarms["start"] <= b) & (alarms["end"] >= a)]
        out[name] = str(hit["start"].min()) if len(hit) else None
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a proportion, in percent."""
    if n == 0:
        return [np.nan, np.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def poisson_rate_ci(count: int, hours: float) -> list[float]:
    """Exact 95% CI for an alarm rate, per 12 h."""
    from scipy.stats import chi2
    lo = chi2.ppf(0.025, 2 * count) / 2 if count > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * count + 2) / 2
    return [round(lo / hours * 12, 2), round(hi / hours * 12, 2)]


def within(s: pd.Series, period) -> pd.Series:
    return s[(s.index >= period[0]) & (s.index < period[1])]


def combined(res_score, res_th, qc_score):
    """Residual model OR sensor QC, on a common 0/1+ scale (threshold 1)."""
    a = (res_score / res_th).fillna(0)
    return np.maximum(a, qc_score.fillna(0) * 2).where(res_score.notna() | qc_score.notna())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--well", default="F-1C", choices=list(KNOWN_REAL_FAULTS))
    ap.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    args = ap.parse_args()
    well = args.well
    out_dir = REPORTS / well if args.ablation == "none" else REPORTS / well / f"ablation_{args.ablation}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_well(ROOT / "data" / "raw", well=well)
    episodes = detect_downlinks(df)
    df["downlink"] = downlink_mask(df, episodes)
    if args.ablation == "no_downlink_mask":
        df["downlink"] = False
    df["known_fault"] = known_fault_mask(df.index, well)
    msg_path = ROOT / "data" / "raw" / f"{well}_messages.json"
    dl_report = {"episodes_detected": int(len(episodes)), "note": "no driller log for this well"}
    if msg_path.exists():
        msgs = load_messages(msg_path)
        drill_idx = df.index[df["rig_state"] == 1]
        dl_report = match_to_messages(episodes, msgs, (drill_idx[0], drill_idx[-1]))
    episodes.to_csv(out_dir / "downlinks_detected.csv", index=False)
    print("downlinks:", dl_report)
    res_kw = {"exclude_z": None} if args.ablation == "no_exclusion" else \
        {"op_guard": False} if args.ablation == "no_op_guard" else {}

    warm, cal, test = split_periods(df)
    cal_h, test_h = drilling_hours(df, cal), drilling_hours(df, test)
    print(f"calibration {cal[0]} -> {cal[1]} ({cal_h:.1f} h drilling)")
    print(f"test        {test[0]} -> {test[1]} ({test_h:.1f} h drilling)")

    # --- fit + calibrate on clean data ----------------------------------------
    cal_df = df[df.index < cal[1]]
    dets = {
        "Rolling z-score": RollingZScore(),
        "Isolation Forest": IsolationForestDetector().fit(df[(df.index >= cal[0]) & (df.index < cal[1])]),
        "Residual model + EWMA": ResidualEWMA(**res_kw).fit(df[df.index < cal[1]], cal),
    }
    qc = SensorQC().fit(df[df.index < cal[1]])
    print("QC limits:", qc.max_step, qc.max_flat)
    clean_scores = {k: d.score(df) for k, d in dets.items()}
    clean_scores["Sensor QC rules"] = qc.score(df)
    thresholds = {k: calibrate_threshold(within(clean_scores[k], cal), cal_h, FA_PER_12H, PERSIST)
                  for k in dets}
    # QC rules are fixed physical limits, not tuned
    thresholds["Sensor QC rules"] = 0.5
    clean_scores["Residual + QC (full system)"] = combined(
        clean_scores["Residual model + EWMA"], thresholds["Residual model + EWMA"],
        clean_scores["Sensor QC rules"])
    thresholds["Residual + QC (full system)"] = 1.0
    del cal_df

    # Without downlink awareness: what would the same detectors do?
    no_dl = df.assign(downlink=False)
    naive_fa = {}
    for k, d in dets.items():
        s = within(d.score(no_dl), test)
        naive_fa[k] = round(len(drop_known(alarms_from_score(s, thresholds[k], PERSIST), well)) / test_h * 12, 1)

    clean_alarms = {k: alarms_from_score(within(s, test), thresholds[k], PERSIST)
                    for k, s in clean_scores.items()}
    clean_fa = {k: round(len(drop_known(a, well)) / test_h * 12, 2) for k, a in clean_alarms.items()}
    clean_fa_ci = {k: poisson_rate_ci(len(drop_known(a, well)), test_h) for k, a in clean_alarms.items()}
    real_catch = {k: caught_known(a, well) for k, a in clean_alarms.items()}
    print("real frozen-SPP fault caught at:", real_catch)
    print("clean-test false alarms / 12 h:", clean_fa)

    # --- injection trials -----------------------------------------------------
    rows, fa_rows = [], []
    for seed in range(args.trials):
        rng = np.random.default_rng(seed)
        inj, events = plan_and_inject(df, test, rng)
        assert not any(inj.loc[e.start:e.end, "known_fault"].any() for e in events)
        sc = {k: d.score(inj) for k, d in dets.items()}
        sc["Sensor QC rules"] = qc.score(inj)
        sc["Residual + QC (full system)"] = combined(
            sc["Residual model + EWMA"], thresholds["Residual model + EWMA"], sc["Sensor QC rules"])
        for k, s in sc.items():
            alarms = drop_known(alarms_from_score(within(s, test), thresholds[k], PERSIST), well)
            res, n_fa = match_events(alarms, events)
            for r in res:
                rows.append({"trial": seed, "detector": k, **r})
            fa_rows.append({"trial": seed, "detector": k, "false_alarms": n_fa})
        print(f"trial {seed + 1}/{args.trials} done ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    fa = pd.DataFrame(fa_rows)
    res.to_csv(out_dir / "benchmark_events.csv", index=False)

    order = ["Rolling z-score", "Isolation Forest", "Residual model + EWMA",
             "Sensor QC rules", "Residual + QC (full system)"]
    recall = (res.pivot_table(index="detector", columns="kind", values="detected", aggfunc="mean")
              .reindex(index=order, columns=TYPES) * 100).round(0)
    recall["overall"] = (res.groupby("detector")["detected"].mean().reindex(order) * 100).round(1)
    delay = res[res.detected].pivot_table(index="detector", columns="kind", values="delay_min",
                                          aggfunc="median").reindex(index=order, columns=TYPES).round(1)
    fa_rate = (fa.groupby("detector")["false_alarms"].mean() / test_h * 12).reindex(order).round(2)
    g = res.groupby(["detector", "kind"])["detected"]
    recall_ci = {d: {k: wilson(int(g.sum()[(d, k)]), int(g.count()[(d, k)])) for k in TYPES}
                 for d in order}
    for d in order:
        x = res[res.detector == d]["detected"]
        recall_ci[d]["overall"] = wilson(int(x.sum()), len(x))

    # detection rate vs fault size (relative change of the affected channel)
    size_rng = {"washout": (0.03, 0.15), "pack_off": (0.03, 0.15),
                "plugged_nozzle": (0.02, 0.12), "torque_buildup": (0.10, 0.50)}
    proc = res[res["kind"].isin(size_rng)].copy()
    proc["size_bin"] = [
        ["small", "medium", "large"][min(int(3 * (m - size_rng[k][0]) / (size_rng[k][1] - size_rng[k][0])), 2)]
        for k, m in zip(proc["kind"], proc["magnitude"], strict=False)]
    by_size = (proc.pivot_table(index="detector", columns="size_bin", values="detected", aggfunc="mean")
               .reindex(index=order, columns=["small", "medium", "large"]) * 100).round(0)

    summary = {
        "ablation": {args.ablation: ABLATIONS[args.ablation]},
        "data": {"well": WELLS[well], "steady_drilling_hours_total": round(float(
            ((df.segment >= 0) & ~df.downlink).sum() * 5 / 3600), 1),
            "calibration_hours": round(cal_h, 1), "test_hours": round(test_h, 1),
            "calibration_period": [str(cal[0]), str(cal[1])], "test_period": [str(test[0]), str(test[1])]},
        "downlink_detection_vs_driller_log": dl_report,
        "false_alarm_budget_per_12h": FA_PER_12H,
        "thresholds": {k: round(float(v), 4) for k, v in thresholds.items()},
        "trials": args.trials,
        "recall_pct": recall.to_dict(orient="index"),
        "recall_95ci_wilson": recall_ci,
        "process_fault_recall_by_size_pct": by_size.to_dict(orient="index"),
        "size_bins": {k: [f"{v[0] + i * (v[1] - v[0]) / 3:.0%}-{v[0] + (i + 1) * (v[1] - v[0]) / 3:.0%}"
                          for i in range(3)] for k, v in size_rng.items()},
        "median_delay_min": delay.to_dict(orient="index"),
        "false_alarms_per_12h_during_trials": fa_rate.to_dict(),
        "false_alarms_per_12h_clean_test": clean_fa,
        "false_alarms_per_12h_clean_test_95ci": clean_fa_ci,
        "false_alarms_per_12h_clean_test_if_downlinks_not_recognised": naive_fa,
        "real_frozen_spp_fault_first_alarm": real_catch,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nRecall (%)\n", recall.to_string())
    print("\nProcess-fault recall by size (%)\n", by_size.to_string())
    print("\nMedian delay (min)\n", delay.to_string())
    print("\nFalse alarms / 12 h\n", fa_rate.to_string())
    print("\nWithout downlink recognition, FA / 12 h:", naive_fa)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
