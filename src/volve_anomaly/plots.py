"""Figures for the README (static PNG, one consistent palette)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
BAND, BAND_WARN = "#cde2fb", "#fbdccb"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 130,
})


def _time_axis(ax, fmt="%H:%M"):
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _shade(ax, spans, color, label=None):
    for i, (a, b) in enumerate(spans):
        ax.axvspan(a, b, color=color, lw=0, label=label if i == 0 else None, zorder=0)


def plot_downlinks(df, episodes, messages, start, end, path):
    w = df.loc[start:end]
    ep = episodes[(episodes.end >= start) & (episodes.start <= end)]
    spans = list(zip(ep.start, ep.end, strict=False))
    dlk = messages[messages.text.str.contains(r"\bDLK\b") & messages.time.between(start, end)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    _shade(a1, spans, BAND, "Detected downlink")
    a1.plot(w.index, w.spp_bar, color=INK, lw=1.1, label="Standpipe pressure")
    for t in dlk.time:
        a1.axvline(t, color=ORANGE, lw=1.4, ls="--")
    a1.plot([], [], color=ORANGE, ls="--", lw=1.4, label="Driller log: 'DLK' (downlink sent)")
    a1.set_ylabel("SPP (bar)")
    a1.set_title("Pressure drops at constant flow are steering commands, not faults")
    a1.legend(loc="lower left", ncols=3, fontsize=9)
    _shade(a2, spans, BAND)
    a2.plot(w.index, w.flow_lpm, color=BLUE, lw=1.4)
    a2.set_ylabel("Flow in (L/min)")
    a2.set_ylim(w.flow_lpm.min() - 200, w.flow_lpm.max() + 200)
    _time_axis(a2)
    a2.set_xlabel(f"{pd.Timestamp(start):%d %b %Y} (UTC)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_real_frozen(df, messages, qc_alarm, start, end, frozen, path):
    w = df.loc[start:end]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    _shade(a1, [frozen], BAND_WARN, "SPP repeats 198.56 bar")
    a1.plot(w.index, w.spp_bar, color=INK, lw=1.1, label="Standpipe pressure")
    m = messages[messages.time.between(start, end) & messages.text.str.contains("DLK")]
    for t in m.time:
        a1.axvline(t, color=ORANGE, ls="--", lw=1.4)
    a1.plot([], [], color=ORANGE, ls="--", lw=1.4, label="Downlink logged, but invisible in SPP")
    if qc_alarm is not None:
        a1.axvline(qc_alarm, color=BLUE, lw=2)
        a1.plot([], [], color=BLUE, lw=2, label="QC alarm: frozen sensor")
    a1.set_ylabel("SPP (bar)")
    a1.set_title("A real sensor fault in the Volve data: standpipe pressure froze for ~37 min")
    a1.legend(loc="lower left", fontsize=9, ncols=3)
    lo, hi = np.nanpercentile(w.spp_bar, [1, 99.5])
    a1.set_ylim(lo - 3, hi + 3)
    _shade(a2, [frozen], BAND_WARN)
    a2.plot(w.index, w.torque_knm, color=BLUE, lw=0.9)
    a2.set_ylabel("Torque (kN·m)")
    _time_axis(a2)
    a2.set_xlabel(f"{pd.Timestamp(start):%d %b %Y} (UTC), other sensors keep reporting normally")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_injected_examples(examples, path):
    """examples: list of dicts with keys title, t, actual, original, expected, score, th, ev, ylabel."""
    fig, axes = plt.subplots(2, len(examples), figsize=(11, 5.2), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]})
    for j, ex in enumerate(examples):
        a1, a2 = axes[0, j], axes[1, j]
        _shade(a1, [ex["ev"]], BAND_WARN, "Injected fault")
        a1.plot(ex["t"], ex["original"], color=GRID, lw=2.4, label="Original signal")
        a1.plot(ex["t"], ex["actual"], color=INK, lw=1.0, label="With fault")
        a1.plot(ex["t"], ex["expected"], color=BLUE, lw=1.6, ls="--", label="Model's expected value")
        a1.set_title(ex["title"])
        a1.set_ylabel(ex["ylabel"])
        if j == 0:
            a1.legend(loc="lower left", fontsize=8.5)
        _shade(a2, [ex["ev"]], BAND_WARN)
        a2.plot(ex["t"], ex["score"], color=VIOLET, lw=1.4)
        a2.axhline(ex["th"], color=ORANGE, lw=1.2, ls="--")
        a2.text(ex["t"][-1], ex["th"], "alarm threshold ", color=INK2, fontsize=8, va="bottom", ha="right")
        a2.set_ylabel("Anomaly score")
        _time_axis(a2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_recall_table(recall: pd.DataFrame, path):
    cols = ["washout", "pack_off", "plugged_nozzle", "torque_buildup", "sensor_freeze", "sensor_spikes", "overall"]
    labels = ["Washout", "Pack-off", "Plugged\nnozzle", "Torque\nbuild-up",
              "Sensor\nfreeze", "Sensor\nspikes", "Overall"]
    r = recall[cols]
    fig, ax = plt.subplots(figsize=(10, 3.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(r.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = r.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9.5,
                    color="white" if v > 60 else INK, fontweight="bold" if j == r.shape[1] - 1 else None)
    ax.set_xticks(range(len(cols)), labels, fontsize=9)
    ax.set_yticks(range(r.shape[0]), r.index)
    ax.axvline(len(cols) - 1.5, color=SURFACE, lw=4)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Share of injected faults detected (same false-alarm budget for every detector)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_recall_by_size(events: pd.DataFrame, detector: str, size_rng: dict, path):
    d = events[(events.detector == detector) & events.kind.isin(size_rng)].copy()
    colors = {"washout": BLUE, "pack_off": ORANGE, "plugged_nozzle": AQUA, "torque_buildup": VIOLET}
    names = {"washout": "Washout (SPP drop)", "pack_off": "Pack-off (SPP)",
             "plugged_nozzle": "Plugged nozzle (SPP rise)", "torque_buildup": "Torque build-up (torque)"}
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for k, (lo, hi) in size_rng.items():
        x = d[d.kind == k]
        edges = np.linspace(lo, hi, 4)
        b = np.clip(np.digitize(x.magnitude, edges[1:-1]), 0, 2)
        rec = x.groupby(b).detected.mean() * 100
        mids = [(edges[i] + edges[i + 1]) / 2 * 100 for i in rec.index]
        ax.plot(mids, rec.values, "o-", color=colors[k], lw=2, ms=6, label=names[k])
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 40], ["3%", "5%", "10%", "20%", "40%"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Fault size (relative change in the affected channel)")
    ax.set_ylabel("Detected (%)")
    ax.set_ylim(-3, 103)
    ax.set_title(f"{detector}: detection rate vs fault size")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ablation(abl: dict, path):
    """abl: label -> (recall %, [lo, hi] 95% CI, clean false alarms / 12 h)."""
    labels = list(abl)[::-1]
    vals = [abl[k][0] for k in labels]
    lo = [abl[k][0] - abl[k][1][0] for k in labels]
    hi = [abl[k][1][1] - abl[k][0] for k in labels]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = [BLUE if k == "Full method" else "#9ec5f4" for k in labels]
    ax.barh(labels, vals, color=colors, height=0.55, xerr=[lo, hi],
            error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for y, k in enumerate(labels):
        ax.text(abl[k][1][1] + 1.5, y, f"{abl[k][0]:.0f}%   ({abl[k][2]:.1f} false alarms / 12 h)",
                va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Injected faults detected, held-out test (%), with 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_title("Ablation: each component earns its place")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
