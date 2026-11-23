import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volve_anomaly.detectors import ResidualEWMA, SensorQC  # noqa: E402
from volve_anomaly.downlink import detect_downlinks  # noqa: E402
from volve_anomaly.evaluate import alarms_from_score, match_events  # noqa: E402
from volve_anomaly.injection import Event, inject  # noqa: E402
from volve_anomaly.witsml import read_log_chunk  # noqa: E402


def synthetic_drilling(hours=6, seed=0):
    """Steady drilling: SPP ~ flow^2 + depth, torque ~ WOB, with noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=int(hours * 720), freq="5s", tz="UTC")
    n = len(idx)
    depth = 3000 + np.arange(n) * 5 / 3600 * 20  # 20 m/h
    wob = 8 + rng.normal(0, 1, n)
    flow = np.full(n, 2365.0)
    df = pd.DataFrame({
        "flow_lpm": flow, "rpm": 160 + rng.normal(0, 1, n), "wob_t": wob,
        "bit_depth_m": depth, "hole_depth_m": depth, "rop_mh": 20 + rng.normal(0, 2, n),
        "mud_weight_kgm3": 1280.0, "hookload_t": 140 - wob,
        "spp_bar": 120 + 0.02 * (depth - 3000) + 0.00001 * flow ** 2 + rng.normal(0, 0.8, n),
        "torque_knm": 5 + 1.2 * wob + rng.normal(0, 1.0, n),
        "rig_state": np.int8(1),
    }, index=idx)
    stand = (np.arange(n) // 1080)  # 90-min stands
    df["segment"] = stand
    df["downlink"] = False
    return df


def test_witsml_reader_parses_real_volve_excerpt():
    df, header = read_log_chunk(ROOT / "tests" / "fixtures" / "volve_F-9_GenTime_excerpt.xml")
    assert header["well"] == "NO 15/9-F-9"
    assert header["curves"]["PUMP"]["unit"] == "Pa"
    assert len(df) == 20 and df.index.tz is not None
    assert df["TORQUE_AVG"].isna().sum() == 1  # the -999.25 null was converted


def test_alarm_requires_persistence_and_merges():
    idx = pd.date_range("2024-01-01", periods=100, freq="5s")
    s = pd.Series(0.0, index=idx)
    s.iloc[10:12] = 5   # too short (2 samples)
    s.iloc[30:40] = 5   # alarm
    s.iloc[45:50] = 5   # within 2 min -> merged with the previous one
    a = alarms_from_score(s, 1.0, persist=3)
    assert len(a) == 1
    assert a.start.iloc[0] == idx[32] and a.end.iloc[0] == idx[49]


def test_match_events_aftermath_is_not_false_alarm():
    t = pd.date_range("2024-01-01", periods=4, freq="h")
    ev = [Event("washout", t[0], t[0] + pd.Timedelta("30min"), "spp_bar", 0.1)]
    alarms = pd.DataFrame({"start": [t[0] + pd.Timedelta("10min"), t[0] + pd.Timedelta("50min"), t[3]],
                           "end": [t[0] + pd.Timedelta("20min"), t[0] + pd.Timedelta("55min"), t[3]]})
    res, n_fa = match_events(alarms, ev)
    assert res[0]["detected"] and res[0]["delay_min"] == pytest.approx(10)
    assert n_fa == 1  # only the alarm 3 h later is false


def test_downlink_detector_finds_abrupt_recovering_drop_but_not_washout():
    df = synthetic_drilling(hours=2)
    i0 = 600
    df.iloc[i0:i0 + 48, df.columns.get_loc("spp_bar")] -= 50  # 4-min downlink
    j0 = 1000
    ramp = np.linspace(0, 30, 200)
    df.iloc[j0:j0 + 200, df.columns.get_loc("spp_bar")] -= ramp  # gradual washout
    df.iloc[j0 + 200:, df.columns.get_loc("spp_bar")] -= 30
    ep = detect_downlinks(df)
    assert len(ep) == 1
    assert abs((ep.start.iloc[0] - df.index[i0]).total_seconds()) <= 10


def test_injection_washout_lowers_spp_gradually():
    df = synthetic_drilling(hours=1)
    before = df.spp_bar.copy()
    idx = df.index[100:400]
    ev = inject(df, "washout", idx, np.random.default_rng(1))
    ratio = df.loc[idx, "spp_bar"] / before.loc[idx]
    assert ratio.iloc[0] > 0.99 and ratio.iloc[-1] == pytest.approx(1 - ev.magnitude)
    assert (df.drop(idx).spp_bar == before.drop(idx)).all()


def test_residual_detector_is_causal():
    """Changing the future must not change any past score."""
    df = synthetic_drilling(hours=6)
    det = ResidualEWMA(window="1h", guard="10min")
    base = det.score(df)
    cut = df.index[3000]
    future = df.copy()
    future.loc[cut:, "spp_bar"] += 40
    after = det.score(future)
    pd.testing.assert_series_equal(base.loc[: cut - pd.Timedelta("1s")],
                                   after.loc[: cut - pd.Timedelta("1s")])


def test_residual_detector_flags_injected_shift():
    df = synthetic_drilling(hours=6)
    det = ResidualEWMA(window="1h", guard="10min").fit(df.iloc[:2500])
    clean = det.score(df)
    bad = df.copy()
    sl = bad.index[3300:3500]  # inside one stand
    bad.loc[sl, "spp_bar"] += 12
    s = det.score(bad)
    assert s.loc[sl].max() > 3 * clean.loc[sl].max()


def test_sensor_qc_learns_limits_and_flags_freeze():
    df = synthetic_drilling(hours=3)
    qc = SensorQC().fit(df.iloc[:1500])
    assert (qc.score(df) > 0).sum() == 0
    frozen = df.copy()
    frozen.iloc[2000:2100, frozen.columns.get_loc("torque_knm")] = frozen.torque_knm.iloc[2000]
    flags = qc.score(frozen)
    assert flags.iloc[2000:2100].max() == 1 and flags.iloc[:1990].max() == 0


def test_wilson_interval_and_poisson_rate_ci():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_benchmark import poisson_rate_ci, wilson

    lo, hi = wilson(15, 30)
    assert lo < 50 < hi and hi - lo == pytest.approx(33.6, abs=1)
    assert wilson(30, 30)[1] == 100.0
    lo, hi = poisson_rate_ci(0, 12)
    assert lo == 0 and hi == pytest.approx(3.69, abs=0.01)
