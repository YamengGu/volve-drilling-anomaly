"""Anomaly detectors. Each exposes ``fit(df)`` and ``score(df) -> pd.Series``.

All detectors are *causal*: the score at time t only uses data up to t, so
they could run live on a rig data stream. Scores are only produced on steady
drilling samples (``segment >= 0``); everything else is NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MONITORED = ["spp_bar", "torque_knm"]


def _drilling(df: pd.DataFrame) -> pd.Series:
    """Samples a detector should judge: steady drilling, not inside an RSS downlink."""
    m = df["segment"] >= 0
    if "downlink" in df:
        m &= ~df["downlink"]
    return m


class RollingZScore:
    """Baseline: how far is each channel from its own trailing 30-min mean?

    This is essentially what a fixed SCADA-style alarm with an adaptive
    baseline does. It knows nothing about *why* a channel moved, so a planned
    change in flow rate looks the same as a washout.
    """

    name = "Rolling z-score"

    def __init__(self, window: str = "30min", channels=MONITORED, halflife: str = "3min"):
        self.window, self.channels, self.halflife = window, channels, pd.Timedelta(halflife)

    def fit(self, df):
        return self

    def score(self, df) -> pd.Series:
        m = _drilling(df)
        x = df.loc[m, self.channels]
        mu = x.rolling(self.window, min_periods=60).mean().shift(1)
        sd = x.rolling(self.window, min_periods=60).std().shift(1)
        z = ((x - mu) / sd.clip(lower=1e-6))
        z = z.ewm(halflife=self.halflife, times=z.index).mean()  # same smoothing as the others
        return z.abs().max(axis=1).reindex(df.index)


class IsolationForestDetector:
    """Baseline: multivariate outlier score over the drilling parameter space."""

    name = "Isolation Forest"
    features = ["spp_bar", "torque_knm", "flow_lpm", "rpm", "wob_t", "hookload_t", "rop_mh"]

    def __init__(self, seed: int = 0, halflife: str = "3min"):
        self.seed, self.halflife = seed, pd.Timedelta(halflife)

    def fit(self, df):
        x = df.loc[_drilling(df), self.features].dropna()
        self.scaler = StandardScaler().fit(x)
        self.model = IsolationForest(n_estimators=300, random_state=self.seed).fit(
            self.scaler.transform(x))
        return self

    def score(self, df) -> pd.Series:
        m = _drilling(df) & df[self.features].notna().all(axis=1)
        s = -self.model.score_samples(self.scaler.transform(df.loc[m, self.features]))
        s = pd.Series(s, index=df.index[m])
        s = s.ewm(halflife=self.halflife, times=s.index).mean()  # same smoothing as the others
        return s.reindex(df.index)


class ResidualEWMA:
    """Physics-informed residual monitoring.

    For each monitored channel an *expected value* is predicted from the
    drilling parameters that drive it:

    * standpipe pressure ~ flow, flow², RPM, WOB, bit depth, mud weight
      (pressure losses scale roughly with flow^1.8 and with string length)
    * surface torque ~ WOB, RPM, bit depth, ROP, flow

    The regression is refit every ``refit`` on a trailing window of steady
    drilling that ends ``guard`` before now, skipping samples whose residual
    was already anomalous (|z| > 4). Together these stop a slowly developing
    problem (e.g. a washout) from being absorbed into the baseline, while
    the trailing window lets the baseline follow normal changes with depth,
    mud properties and BHA wear without any manual retuning.

    Standardised residuals are smoothed with an EWMA (3-min half-life,
    restarted at each new stand) and the score is the largest |EWMA| across
    channels. A CUSUM was tried first but accumulated small, harmless
    stand-to-stand model biases over long stands; the EWMA stays bounded.
    """

    name = "Residual model + EWMA"
    inputs = {
        "spp_bar": ["flow_lpm", "flow2", "rpm", "wob_t", "bit_depth_m", "mud_weight_kgm3"],
        "torque_knm": ["wob_t", "rpm", "bit_depth_m", "rop_mh", "flow_lpm"],
    }

    # noise floors so a near-perfect fit in a quiet window can't make tiny wiggles look huge
    sigma_floor = {"spp_bar": 1.0, "torque_knm": 0.3}
    guarded = ["flow_lpm", "rpm"]
    op_margin = 0.03

    # window / guard / half-life were chosen by injecting faults into the
    # *calibration* period only (see README); the test period was not used
    def __init__(self, window="3h", guard="30min", refit="10min", halflife="3min",
                 min_train: int = 360, exclude_z: float | None = 4.0, op_guard: bool = True):
        self.window, self.guard, self.refit = pd.Timedelta(window), pd.Timedelta(guard), pd.Timedelta(refit)
        self.halflife, self.min_train = pd.Timedelta(halflife), min_train
        self.exclude_z = np.inf if exclude_z is None else exclude_z
        self.op_guard = op_guard

    @staticmethod
    def _features(df):
        f = df.copy()
        f["flow2"] = (f["flow_lpm"] / 1000.0) ** 2
        f["mud_weight_kgm3"] = f["mud_weight_kgm3"].fillna(f["mud_weight_kgm3"].median())
        f["rop_mh"] = f["rop_mh"].clip(0, 100).fillna(0)
        return f

    def residual_z(self, df) -> pd.DataFrame:
        """Standardised residual per monitored channel (causal)."""
        f = self._features(df)
        d = f[_drilling(f)]
        out = pd.DataFrame(np.nan, index=d.index, columns=list(self.inputs))
        pred = pd.DataFrame(np.nan, index=d.index, columns=list(self.inputs))
        fallback = pd.DataFrame(False, index=d.index, columns=list(self.inputs))
        recent_med = d[list(self.inputs)].rolling("10min", min_periods=12, closed="left").median()
        recent_op = d[["flow_lpm", "rpm"]].rolling("10min", min_periods=12, closed="left").median()
        t0 = d.index[0]
        refit_times = pd.date_range(t0, d.index[-1] + self.refit, freq=self.refit)
        for ch, cols in self.inputs.items():
            for a, b in zip(refit_times[:-1], refit_times[1:], strict=False):
                pred_rows = d.loc[a: b - pd.Timedelta("1ns")]
                if pred_rows.empty:
                    continue
                train = d.loc[a - self.guard - self.window: a - self.guard, cols + [ch]]
                # don't learn from samples already judged anomalous, otherwise a
                # slowly developing fault is absorbed into the baseline
                prev_z = out.loc[train.index, ch]
                train = train[~(prev_z.abs() > self.exclude_z)].dropna()
                if len(train) < self.min_train:
                    continue
                model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[cols], train[ch])
                res_train = train[ch] - model.predict(train[cols])
                mad = np.median(np.abs(res_train - np.median(res_train))) * 1.4826
                sigma = max(mad, self.sigma_floor[ch])
                ok = pred_rows[cols].notna().all(axis=1)
                # operating-point guard: if the driller has moved flow or RPM
                # outside what the window has seen, the regression would be
                # extrapolating, so withhold the score until it has re-learned
                for c in (self.guarded if self.op_guard else []):
                    lo, hi = train[c].min(), train[c].max()
                    span = self.op_margin * max(abs(lo), abs(hi))
                    ok &= pred_rows[c].between(lo - span, hi + span)
                if ok.any():
                    yhat = model.predict(pred_rows.loc[ok, cols])
                    r = pred_rows.loc[ok, ch] - yhat
                    out.loc[r.index, ch] = (r / sigma).to_numpy()
                    pred.loc[r.index, ch] = yhat
                steady = ((pred_rows["flow_lpm"] - recent_op.loc[pred_rows.index, "flow_lpm"]).abs()
                          <= 0.01 * recent_op.loc[pred_rows.index, "flow_lpm"]) & \
                         ((pred_rows["rpm"] - recent_op.loc[pred_rows.index, "rpm"]).abs() <= 3)
                if (~ok & steady).any():
                    # fallback while the model re-learns: deviation from the
                    # channel's own recent level (trailing 10-min median), only
                    # if flow and RPM have been steady (else a set-point change
                    # would look like a fault)
                    fb = pred_rows.index[~ok & steady]
                    out.loc[fb, ch] = ((pred_rows.loc[fb, ch] - recent_med.loc[fb, ch]) / sigma).to_numpy()
                    pred.loc[fb, ch] = recent_med.loc[fb, ch].to_numpy()
                    fallback.loc[fb, ch] = True
        self.fallback_frac = fallback.mean().round(3).to_dict()
        self.last_pred = pred  # expected value of each channel (for plots)
        return out

    def _ewma(self, df) -> pd.DataFrame:
        z = self.residual_z(df).clip(-25, 25)  # limit the pull of single-sample glitches
        seg = df.loc[z.index, "segment"]
        # EWMA of the standardised residual, restarted at every new stand
        ew = z.groupby(seg.values).transform(
            lambda c: c.ewm(halflife=self.halflife, times=c.index).mean())
        self.last_z = z
        return ew

    def fit(self, df, period=None):
        """Learn a per-channel scale for the EWMA on clean data.

        Torque is far noisier than SPP; without this, one shared threshold is
        dominated by whichever channel happens to be noisiest.
        """
        ew = self._ewma(df).abs()
        if period is not None:
            ew = ew[(ew.index >= period[0]) & (ew.index < period[1])]
        self.scale = ew.quantile(0.99).clip(lower=1e-3)
        return self

    def score(self, df) -> pd.Series:
        ew = self._ewma(df).abs()
        if hasattr(self, "scale"):
            ew = ew / self.scale
        self.last_channel_score = ew
        return ew.max(axis=1).reindex(df.index)


class SensorQC:
    """Rule-based data-quality checks for faults a residual model can't see.

    * frozen sensor: a channel repeats exactly the same value for longer than
      it ever does in clean data
    * spike: a one-sample jump larger than any seen in clean data

    Limits are learned from the clean calibration period (with a safety
    margin) instead of being hand-set. Hand-set limits misfire here: flow-in
    is computed from pump strokes and is legitimately constant for hours,
    while surface torque is so noisy that a 10 kN·m jump in 5 s is normal.
    """

    name = "Sensor QC rules"
    channels = ["spp_bar", "torque_knm"]

    def __init__(self, step_margin: float = 1.25, flat_margin: float = 1.5, min_flat: int = 24):
        self.step_margin, self.flat_margin, self.min_flat = step_margin, flat_margin, min_flat

    @staticmethod
    def _runs(x: pd.Series) -> pd.Series:
        same = x.diff().abs() < 1e-9
        return same.groupby((~same).cumsum()).cumsum()

    def _prep(self, df):
        m = _drilling(df)
        # diffs only between consecutive judged samples of the same stand
        same_seg = df["segment"].eq(df["segment"].shift()) & m & m.shift(fill_value=False)
        return m, same_seg

    def fit(self, df):
        m, same_seg = self._prep(df)
        self.max_step, self.max_flat = {}, {}
        for ch in self.channels:
            d = df[ch].diff().abs().where(same_seg)
            self.max_step[ch] = float(d.max()) * self.step_margin
            run = self._runs(df.loc[m, ch])
            self.max_flat[ch] = max(int(run.max() * self.flat_margin), self.min_flat)
        return self

    def score(self, df) -> pd.Series:
        m, same_seg = self._prep(df)
        flags = pd.Series(0.0, index=df.index)
        for ch in self.channels:
            step = (df[ch].diff().abs() > self.max_step[ch]) & same_seg
            run = self._runs(df.loc[m, ch]).reindex(df.index, fill_value=0)
            flags = np.maximum(flags, (step | (run > self.max_flat[ch])).astype(float))
        return flags.where(m)
