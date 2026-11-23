"""Inject realistic drilling problems and sensor faults into real data.

The Volve F-1 C section was drilled without any logged incidents, so there are
no labelled faults to evaluate against. The standard remedy is a controlled
benchmark: take real, clean sensor data and superimpose the signatures that
known failure modes leave on surface channels, with randomised size,
duration and location. Detectors are then scored on whether they find them.

Signatures (on top of the real signal, so real noise and real operational
variability remain). Sizes are drawn from wide ranges so that results can be
reported as detection rate *versus fault size*, rather than depending on one
arbitrary choice of magnitude:

==================  ==================================================  ==========
type                what happens                                        channels
==================  ==================================================  ==========
washout             hole in the drill string erodes: SPP declines       SPP (-3..-15 %)
                    gradually at constant flow, does not recover
pack_off            cuttings pack around the BHA: SPP and torque        SPP (+3..15 %),
                    jump up and become erratic for a few minutes        torque (~3x)
plugged_nozzle      a bit nozzle plugs: SPP steps up and stays up       SPP (+2..12 %)
torque_buildup      poor hole cleaning / tight hole: torque creeps up   torque (+10..50 %)
sensor_freeze       a transmitter hangs and repeats its last value      SPP or torque
sensor_spikes       intermittent wiring: isolated single-sample spikes  SPP or torque
==================  ==================================================  ==========
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TYPES = ["washout", "pack_off", "plugged_nozzle", "torque_buildup", "sensor_freeze", "sensor_spikes"]


@dataclass
class Event:
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    channel: str
    magnitude: float


def _ramp(n: int, n_ramp: int) -> np.ndarray:
    r = np.ones(n)
    n_ramp = max(1, min(n_ramp, n))
    r[:n_ramp] = np.linspace(0, 1, n_ramp, endpoint=False) + 1.0 / n_ramp
    return r


def inject(df: pd.DataFrame, kind: str, idx: pd.DatetimeIndex, rng: np.random.Generator) -> Event:
    """Modify ``df`` in place over the rows ``idx``; return the event description."""
    n = len(idx)
    if kind == "washout":
        frac = rng.uniform(0.03, 0.15)
        shape = _ramp(n, int(n * rng.uniform(0.6, 0.8)))
        df.loc[idx, "spp_bar"] *= 1 - frac * shape
        return Event(kind, idx[0], idx[-1], "spp_bar", frac)
    if kind == "pack_off":
        a = rng.uniform(0.03, 0.15)
        b = a * rng.uniform(2.5, 3.5)  # torque reacts ~3x more than SPP in relative terms
        shape = _ramp(n, max(2, n // 4))
        jitter = 1 + 0.5 * rng.standard_normal(n).clip(-2, 2) * shape
        df.loc[idx, "spp_bar"] *= 1 + a * shape * jitter
        df.loc[idx, "torque_knm"] *= 1 + b * shape * jitter
        return Event(kind, idx[0], idx[-1], "spp_bar+torque_knm", a)
    if kind == "plugged_nozzle":
        frac = rng.uniform(0.02, 0.12)
        df.loc[idx, "spp_bar"] *= 1 + frac * _ramp(n, 3)
        return Event(kind, idx[0], idx[-1], "spp_bar", frac)
    if kind == "torque_buildup":
        frac = rng.uniform(0.10, 0.50)
        df.loc[idx, "torque_knm"] *= 1 + frac * _ramp(n, int(n * 0.75))
        return Event(kind, idx[0], idx[-1], "torque_knm", frac)
    if kind == "sensor_freeze":
        ch = rng.choice(["spp_bar", "torque_knm"])
        df.loc[idx, ch] = df.loc[idx[0], ch]
        return Event(kind, idx[0], idx[-1], ch, 0.0)
    if kind == "sensor_spikes":
        ch = rng.choice(["spp_bar", "torque_knm"])
        k = int(rng.integers(3, 7))
        pos = np.sort(rng.choice(n, size=min(k, n), replace=False))
        sign = rng.choice([-1, 1], size=len(pos))
        df.loc[idx[pos], ch] *= 1 + sign * rng.uniform(0.3, 0.6, size=len(pos))
        return Event(kind, idx[0], idx[-1], ch, float(k))
    raise ValueError(kind)


DURATION_MIN = {  # (min, max) minutes
    "washout": (25, 40), "pack_off": (2, 5), "plugged_nozzle": (15, 25),
    "torque_buildup": (15, 25), "sensor_freeze": (5, 15), "sensor_spikes": (2, 3),
}


def plan_and_inject(df: pd.DataFrame, period: tuple, rng: np.random.Generator,
                    kinds=TYPES, step_s: int = 5, spacing: str = "60min") -> tuple[pd.DataFrame, list[Event]]:
    """Place one event of each kind at random in ``period``, inside single stands.

    Events never overlap, never straddle a connection or a downlink, and are
    separated by ``spacing`` so their alarms cannot be confused.
    """
    out = df.copy()
    elig = (out["segment"] >= 0) & ~out.get("downlink", False) & ~out.get("known_fault", False)
    elig &= (out.index >= period[0]) & (out.index <= period[1])
    events: list[Event] = []
    taken: list[tuple] = []
    for kind in rng.permutation(list(kinds)):
        lo, hi = DURATION_MIN[kind]
        n = int(rng.uniform(lo, hi) * 60 / step_s)
        for _ in range(500):
            i = int(rng.integers(0, len(out) - n))
            win = out.index[i: i + n]
            if not elig.iloc[i: i + n].all():
                continue
            if out["segment"].iloc[i] != out["segment"].iloc[i + n - 1]:
                continue
            gap = pd.Timedelta(spacing)
            if any(win[0] < e + gap and win[-1] > s - gap for s, e in taken):
                continue
            events.append(inject(out, kind, win, rng))
            taken.append((win[0], win[-1]))
            break
    return out, events
