"""Recognise rotary-steerable (RSS) downlinks in standpipe pressure.

To steer the AutoTrak rotary-steerable tool, the driller sends commands
down the mud column by diverting flow through a bypass: standpipe pressure
drops by tens of bar in a coded pattern for a few minutes, while the flow-in
reading (computed from pump strokes) stays constant. To a naive detector a
downlink looks exactly like a sudden loss of pressure, i.e. a washout or a
twist-off, but it is a routine, planned operation.

Signature used here (all thresholds in field units):

* SPP falls more than ``drop_bar`` below its trailing 20-min median
* the fall is abrupt: one minute earlier SPP was still near the baseline
  (a washout erodes pressure gradually instead)
* pressure recovers to baseline within ``max_minutes`` (a washout or a
  twist-off does not recover)

In live use, the last rule means an abrupt pressure drop is held for up to
``max_minutes`` before alarming. If pressure has not recovered by then, it is
not a downlink.
"""
from __future__ import annotations

import pandas as pd

from .data import DRILLING, STEADY_MIN_FLOW_LPM


def detect_downlinks(df: pd.DataFrame, drop_bar: float = 15.0, max_minutes: float = 10.0,
                     merge_gap: str = "2min", recover_bar: float = 5.0) -> pd.DataFrame:
    """Return a table of downlink episodes (start, end, depth, min pressure drop)."""
    pumping = (df["rig_state"] == DRILLING) & (df["flow_lpm"] > STEADY_MIN_FLOW_LPM)
    spp = df.loc[pumping, "spp_bar"].dropna()
    if spp.empty:
        return pd.DataFrame(columns=["start", "end", "duration_min", "max_drop_bar", "depth_m"])
    base = spp.rolling("20min", min_periods=24).median()
    low = spp < base - drop_bar
    run_id = (low != low.shift()).cumsum()[low]
    raw = [(g.index[0], g.index[-1]) for _, g in run_id.groupby(run_id)]

    merged: list[list[pd.Timestamp]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] <= pd.Timedelta(merge_gap):
            merged[-1][1] = e
        else:
            merged.append([s, e])

    rows = []
    for s, e in merged:
        dur = (e - s).total_seconds() / 60
        b0 = base.loc[:s].iloc[-1]
        before = spp.loc[s - pd.Timedelta("90s"): s - pd.Timedelta("30s")]
        after = spp.loc[e + pd.Timedelta("15s"): e + pd.Timedelta("2min")]
        abrupt = len(before) > 0 and before.median() > b0 - recover_bar
        recovered = len(after) > 0 and after.median() > b0 - recover_bar
        if dur <= max_minutes and abrupt and recovered:
            rows.append({
                "start": s, "end": e, "duration_min": round(dur, 2),
                "max_drop_bar": round(float(b0 - spp.loc[s:e].min()), 1),
                "depth_m": round(float(df.loc[s, "bit_depth_m"]), 1),
            })
    return pd.DataFrame(rows)


def downlink_mask(df: pd.DataFrame, episodes: pd.DataFrame, pad: str = "30s") -> pd.Series:
    m = pd.Series(False, index=df.index)
    for s, e in zip(episodes["start"], episodes["end"], strict=False):
        m.loc[s - pd.Timedelta(pad): e + pd.Timedelta(pad)] = True
    return m


def match_to_messages(episodes: pd.DataFrame, messages: pd.DataFrame, period: tuple,
                      tolerance: str = "15min") -> dict:
    """Agreement between detected downlinks and driller 'DLK' log entries."""
    tol = pd.Timedelta(tolerance)
    dlk = messages[messages["text"].str.contains(r"\bDLK\b", regex=True)]
    dlk = dlk[(dlk["time"] >= period[0]) & (dlk["time"] <= period[1])]
    ep_hit = [((dlk["time"] >= s - tol) & (dlk["time"] <= e + tol)).any()
              for s, e in zip(episodes["start"], episodes["end"], strict=False)]
    msg_hit = [((episodes["start"] - tol <= t) & (episodes["end"] + tol >= t)).any()
               for t in dlk["time"]]
    return {
        "episodes_detected": int(len(episodes)),
        "episodes_with_DLK_message_within_15min": int(sum(ep_hit)),
        "DLK_messages_in_period": int(len(dlk)),
        "DLK_messages_with_detected_episode": int(sum(msg_hit)),
        "precision_vs_log": round(sum(ep_hit) / max(len(episodes), 1), 3),
        "recall_vs_log": round(sum(msg_hit) / max(len(dlk), 1), 3),
    }
