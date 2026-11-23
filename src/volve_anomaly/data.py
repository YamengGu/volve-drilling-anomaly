"""Load the Volve F-1 C real-time drilling data and put it on a regular grid.

Source: Equinor's Volve data release ("WITSML Realtime drilling data"),
wellbore NO 15/9-F-1 C, Baker Hughes surface logs, August 2013, as converted
to a canonical channel table by the open-source DrillDash project (MIT).
Raw values are SI; this module converts to the units drillers actually use.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# SI -> field units commonly used on the rig floor (metric)
UNITS = {
    "spp": ("spp_bar", 1e-5, "bar"),            # standpipe pressure, Pa -> bar
    "flow_in": ("flow_lpm", 60000.0, "L/min"),   # m3/s -> L/min
    "rpm": ("rpm", 60.0, "rpm"),                 # rev/s -> rev/min
    "torque": ("torque_knm", 1e-3, "kN·m"),
    "wob": ("wob_t", 1 / 9806.65, "t"),          # N -> metric tonnes-force
    "hookload": ("hookload_t", 1 / 9806.65, "t"),
    "rop": ("rop_mh", 3600.0, "m/h"),
    "bit_depth": ("bit_depth_m", 1.0, "m"),
    "hole_depth": ("hole_depth_m", 1.0, "m"),
    "mw_in": ("mud_weight_kgm3", 1.0, "kg/m³"),
    "pit_vol": ("pit_volume_m3", 1.0, "m³"),
}
CHANNELS = [v[0] for v in UNITS.values()]
UNIT_LABEL = {v[0]: v[2] for v in UNITS.values()}

# Baker Hughes RigActivityCode mapped to states (see DrillDash map_rig_code)
RIG_STATES = {0: "No data", 1: "Rotary drilling", 2: "Slide drilling", 3: "In slips",
              4: "Run in hole", 5: "Pull out of hole", 6: "Reaming", 7: "Circulating", 8: "Static"}
DRILLING = 1


def load_raw(path: str | Path = "data/raw/F-1C_drilling.parquet") -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["time"] = pd.to_datetime(d["t"], unit="ms", utc=True)
    return d.set_index("time").sort_index()


def to_field_units(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for si, (name, factor, _) in UNITS.items():
        out[name] = raw[si].astype("float64") * factor
    if (raw["rig_state_rig"] > 0).any():
        # Baker Hughes wells carry the rig's own activity code: use it
        out["rig_state"] = raw["rig_state_rig"].astype("int8")
    else:
        # SLB / Geoservices wells have no rig code: use the rule-based state
        # DrillDash derives from surface channels (same state numbering)
        out["rig_state"] = raw["rig_state"].astype("int8")
    return out


def regularize(df: pd.DataFrame, freq: str = "5s") -> pd.DataFrame:
    """Resample to a fixed grid: channel means; state = most common in the bin.

    Bins with no samples (logger gaps) stay NaN / state 0 rather than being
    filled, so gaps are visible to QC and are never mistaken for flat signals.
    """
    num = df[CHANNELS].resample(freq).mean()
    state = df["rig_state"].resample(freq).agg(lambda s: s.mode().iat[0] if len(s) else 0)
    out = num.assign(rig_state=state.astype("int8"))
    return out


STEADY_MIN_FLOW_LPM = 1500.0
STEADY_MIN_RPM = 60.0
RAMP_SKIP_S = 180  # SPP is still climbing ~2.5 min after pumps come up


def steady_drilling_mask(df: pd.DataFrame) -> pd.Series:
    """Rotary drilling with pumps and rotation at working rates.

    Pump/rotary ramp-ups after each connection are hydraulically transient and
    not what an SPP/torque model should be judged on, so they are excluded.
    """
    return (
        (df["rig_state"] == DRILLING)
        & (df["flow_lpm"] > STEADY_MIN_FLOW_LPM)
        & (df["rpm"] > STEADY_MIN_RPM)
        & df[["spp_bar", "torque_knm", "wob_t", "bit_depth_m"]].notna().all(axis=1)
    )


def drilling_segments(df: pd.DataFrame, min_len: int = 1) -> pd.Series:
    """Label contiguous runs of steady drilling (roughly one stand between connections)."""
    is_drill = steady_drilling_mask(df)
    seg = (is_drill != is_drill.shift()).cumsum()
    seg = seg.where(is_drill)
    sizes = seg.map(seg.value_counts())
    seg = seg.where(sizes >= min_len)
    # drop the first RAMP_SKIP_S of each segment (pumps and torque still settling)
    step = int(pd.Timedelta(df.index.freq or "5s").total_seconds())
    pos = seg.groupby(seg).cumcount()
    seg = seg.where(pos >= RAMP_SKIP_S // step)
    codes = pd.factorize(seg, sort=True)[0]
    return pd.Series(np.where(codes >= 0, codes, -1), index=df.index, name="segment")


def load_messages(path: str | Path = "data/raw/F-1C_messages.json") -> pd.DataFrame:
    """Driller / mud-logger remarks (WITSML ``message`` objects)."""
    m = pd.DataFrame(json.loads(Path(path).read_text()))
    m["time"] = pd.to_datetime(m["t"], unit="ms", utc=True)
    m["text"] = m["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    return m[["time", "md", "text"]].sort_values("time").reset_index(drop=True)


WELLS = {
    "F-1C": "NO 15/9-F-1 C (Baker Hughes, 2013, 8½in section)",
    "F-5": "NO 15/9-F-5 (SLB/Geoservices, 2007, top-hole section)",
}
# F-5 was logged every ~4.9 s, so ~9% of 5-s bins are empty; bridging one
# empty bin stops those gaps from splitting every stand into fragments.
FILL_EMPTY_BINS = {"F-1C": 0, "F-5": 1}


def load_well(raw_dir: str | Path = "data/raw", well: str = "F-1C", freq: str = "5s") -> pd.DataFrame:
    raw = load_raw(Path(raw_dir) / f"{well}_drilling.parquet")
    df = regularize(to_field_units(raw), freq)
    k = FILL_EMPTY_BINS.get(well, 0)
    if k:
        empty = df["spp_bar"].isna()
        df[CHANNELS] = df[CHANNELS].ffill(limit=k)
        df["rig_state"] = (df["rig_state"].where(~empty).ffill(limit=k).fillna(0).astype("int8"))
    df["segment"] = drilling_segments(df)
    return df
