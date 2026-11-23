"""Turn anomaly scores into alarms and score them at the event level."""
from __future__ import annotations

import numpy as np
import pandas as pd


def alarms_from_score(score: pd.Series, threshold: float, persist: int = 3,
                      merge_gap: str = "2min") -> pd.DataFrame:
    """Alarm = score above threshold for ``persist`` consecutive samples.

    Nearby alarm runs are merged into one alarm *event*: what an operator
    would experience as a single alert.
    """
    s = score.dropna()
    above = s > threshold
    run = (above != above.shift()).cumsum()
    counts = above.groupby(run).transform("sum")
    pos = above.groupby(run).cumcount() + 1
    fired = above & (pos >= persist) & (counts >= persist)
    if not fired.any():
        return pd.DataFrame(columns=["start", "end"])
    t = fired[fired].index
    starts, ends = [t[0]], []
    for prev, cur in zip(t[:-1], t[1:], strict=False):
        if cur - prev > pd.Timedelta(merge_gap):
            ends.append(prev)
            starts.append(cur)
    ends.append(t[-1])
    return pd.DataFrame({"start": starts, "end": ends})


def calibrate_threshold(score: pd.Series, hours: float, fa_per_12h: float = 1.0,
                        persist: int = 3) -> float:
    """Lowest threshold whose alarm count on clean data is within the budget.

    Comparing detectors at a fixed false-alarm budget is the only fair way to
    compare them: any detector can catch everything if it may alarm all day.
    """
    budget = fa_per_12h * hours / 12.0
    s = score.dropna()
    if s.empty:
        return np.inf
    cands = np.unique(np.quantile(s, np.linspace(0.90, 1.0, 400)))
    for th in cands:
        if len(alarms_from_score(s, th, persist)) <= budget:
            return float(th)
    return float(s.max()) + 1e-9


def match_events(alarms: pd.DataFrame, events, tolerance: str = "5min",
                 aftermath: str = "60min") -> tuple[list[dict], int]:
    """Event detected if an alarm is active between its onset and end + tolerance.

    Injected faults end abruptly (a real washout does not heal), and the
    sudden return to normal can itself trigger an alarm. Alarms that start
    within ``aftermath`` after an event are therefore neither detections nor
    false alarms. Returns per-event results and the number of false alarms.
    """
    tol, after = pd.Timedelta(tolerance), pd.Timedelta(aftermath)
    used = np.zeros(len(alarms), bool)
    rows = []
    for ev in events:
        hit = (alarms["start"] <= ev.end + tol) & (alarms["end"] >= ev.start)
        used |= hit.to_numpy()
        used |= ((alarms["start"] > ev.end) & (alarms["start"] <= ev.end + after)).to_numpy()
        first = alarms.loc[hit, "start"].min() if hit.any() else pd.NaT
        delay = max((first - ev.start).total_seconds() / 60, 0.0) if hit.any() else np.nan
        rows.append({"kind": ev.kind, "detected": bool(hit.any()), "delay_min": delay,
                     "channel": ev.channel, "magnitude": ev.magnitude, "start": ev.start})
    return rows, int((~used).sum())
