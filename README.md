# Anomaly Detection in Real-Time Drilling Data (Equinor Volve Field)

Detecting drilling problems and sensor faults in surface drilling data from Equinor's
public **Volve** dataset (wellbore NO 15/9-F-1 C, 8½" section, 2,601 → 3,682 m MD, Aug 2013).
The data is 5-second standpipe pressure, torque, flow, RPM, WOB and hookload.

The section was drilled without a logged incident, so there are no labels. The project uses
two ways to evaluate instead:

1. **Real events, checked against the driller's log.** 255 timestamped rig-floor remarks
   (WITSML `message` objects) are used to confirm or explain everything the detectors find.
2. **A controlled benchmark.** Realistic washouts, pack-offs, plugged nozzles, torque build-ups
   and sensor faults are injected into held-out real data. Every detector is then scored at
   the **same false-alarm budget** (1 per 12 h of drilling).

## Key findings

**1. Most "pressure anomalies" are steering commands.** The rotary-steerable tool is
controlled by *downlinks*: coded ~40–75 bar drops in standpipe pressure (SPP) lasting
~4 min, at constant flow. A rule that looks for abrupt, self-recovering drops found
**53 events; 49 (92%) have a "DLK" (downlink) entry in the driller's log within 15 min**,
and 49 of 56 logged downlinks were found. Without recognising downlinks, the residual
detector raised **8.6 false alarms per 12 h** instead of 1.5.

![Downlinks](reports/figures/01_downlinks.png)

**2. A real sensor fault in the public dataset.** On 25 Aug 05:42–06:19 the SPP channel
repeats exactly 198.56 bar for ~37 min while torque, hookload and flow keep reporting
normally. The driller logged a downlink at 05:54 that is **absent from the pressure
trace**, which confirms the transmitter (or its data link) was frozen. The data-quality rules
flagged it **2 min after onset**. The statistical baselines only reacted 37 min later, when the
signal came back.

![Frozen SPP](reports/figures/02_real_frozen_spp.png)

**3. Physics-informed residuals beat generic anomaly detection by a wide margin.**

![Recall by fault type](reports/figures/04_recall_by_fault_type.png)

| Held-out test period (23.7 h drilling), 30 trials × 6 fault types | Detected (95% CI) | Median delay | False alarms / 12 h, clean data (95% CI) |
|---|---:|---:|---:|
| Rolling z-score on each channel | 6% (3–10%) | – | 0.5 (0.0–2.8) |
| Isolation Forest (7 drilling parameters) | 0% (0–2%) | – | 0.0 (0.0–1.9) |
| Residual model + EWMA | 51% (44–58%) | 3–14 min | 1.5 (0.3–4.4) |
| **Residual model + sensor QC (full system)** | **71% (64–77%)** | **1–14 min** | **1.5 (0.3–4.4)** |

Detection CIs are Wilson score intervals over 180 injected faults. False-alarm CIs are exact
Poisson intervals. With only 3 real false alarms in 23.7 h, the false-alarm rate is only loosely
pinned down (0.3–4.4 per 12 h). More drilling hours would be needed to narrow it.

* Process faults of medium and large size (washout or pack-off ≥ 7% SPP change, plugged nozzle
  ≥ 5%, torque build-up ≥ 23%): **90–95% detected**. Small ones (3–7% SPP): 33%.
* Isolation Forest scores *unusual operating points* (a new RPM, a different flow rate),
  not faults. A 10% pressure loss at normal parameters doesn't look isolated in 7-D
  parameter space. Rolling z-scores fail because their baseline follows a slow fault,
  and because every set-point change looks like an anomaly to them.

![Recall vs size](reports/figures/05_recall_by_size.png)

**4. Every alarm on the clean test data has a known explanation.** There are 3 alarms in 23.7 h.
Two sit on downlinks: one my rule missed because it ran into a connection, and one is the
pressure-recovery tail just after a recognised downlink. The third is torque after the
driller raised RPM from 80 to 160 and halved WOB mid-stand
([`reports/real_data_alarm_review.csv`](reports/real_data_alarm_review.csv)).

**5. Every design choice is tested by removing it (ablation, same 180 injected faults).**

![Ablation](reports/figures/06_ablation.png)

Because all variants see exactly the same faults, McNemar's exact test on the paired outcomes is
the right comparison ([`reports/F-1C/ablation_mcnemar.json`](reports/F-1C/ablation_mcnemar.json)):

| Removed component | Faults caught only with it / only without it | p |
|---|---:|---:|
| Operating-point guard | 79 / 0 | 3×10⁻²⁴ |
| Downlink recognition | 68 / 8 | 6×10⁻¹³ |
| Not learning from already-flagged samples | 19 / 0 | 4×10⁻⁶ |

Without downlink recognition, thresholds must rise above the downlinks, so washout detection
collapses from 77% to 3%.

**6. Generalization to a second well: an honest negative result.** The same code and settings
were run, untuned, on **NO 15/9-F-5**. It was drilled in 2007 by a different service company (SLB), as a
shallow top-hole section in seawater mud: ~50% higher flow, much lower torque, no rig activity
code (DrillDash's rule-based rig states are used instead) and no driller log.

| F-5, test period 11.2 h | Detected (95% CI) | False alarms / 12 h, clean data (95% CI) |
|---|---:|---:|
| Rolling z-score | 0% | 0.0 (0–3.9) |
| Isolation Forest | 23% | 25.7 (16–38) |
| **Full system** | **39% (32–47%)** | **11.8 (5.9–21)** |

The method **does not transfer as-is**. Thresholds set on F-5's first 9 hours were exceeded ~12
times per 12 h later on. Every one of those alarms falls in a window where the driller was moving flow
(≈3,400 ↔ 4,000 L/min) or RPM (100 ↔ 160) within minutes. That is normal top-hole practice, but it
breaks the model's assumption of steady drilling between set-point changes, and torque variability
doubles in the deeper half. I report this rather than retune on F-5's test data, which
would be leakage. The next step is to mask set-point transients explicitly (not just new operating
points), and to recalibrate thresholds with a rolling window instead of a fixed calibration
period. Results: [`reports/F-5/benchmark.json`](reports/F-5/benchmark.json).

## How the detector works

![Injected examples](reports/figures/03_injected_examples.png)

1. **Steady-drilling filter.** Uses the rig's own activity code (rotary drilling), pumps above
   1,500 L/min and RPM above 60, and skips the first 3 min of each stand while pumps ramp up.
2. **Downlink recognition.** Looks for an SPP drop of more than 15 bar below the trailing 20-min median
   that is *abrupt* and *recovers within 10 min*. A washout erodes pressure gradually and
   doesn't recover, so it isn't masked (unit-tested).
3. **Expected-value models**, refit every 10 min on the trailing 3 h of drilling,
   ending 30 min before now (all causal, so it could run live):
   * SPP ~ flow, flow², RPM, WOB, bit depth, mud weight (ridge regression)
   * torque ~ WOB, RPM, bit depth, ROP, flow
   * samples that were already anomalous (|z| > 4) are **not learned from**. Without this, a slow
     washout is absorbed into the baseline (calibration recall 17% → 61%).
   * **operating-point guard.** If the driller moves flow or RPM outside what the window has
     seen, the regression would be extrapolating. The score then falls back to
     "deviation from the last 10 min", and only while flow and RPM are steady.
4. **Scoring.** The standardised residual is smoothed with an EWMA (3-min half-life, reset each
   stand). Each channel is scaled by its own clean-data spread, because torque is far noisier than
   SPP (≈15% vs <1% sample-to-sample). An alarm needs 15 s above the threshold.
5. **Sensor QC rules** cover what a residual can't see. A frozen sensor reports a plausible value, so
   the rules check for (a) a value repeating longer than ever seen in clean data and (b) a one-sample
   jump larger than ever seen in clean data. Limits are learned, not hand-set.
   Hand-set limits misfire here: flow-in is computed from pump strokes and is legitimately constant
   for hours, while a 10 kN·m torque jump in 5 s is normal.

## Evaluation protocol

* Chronological split of steady drilling: 3.5 h warm-up → **calibration** (19.4 h) → **test** (23.7 h).
* Thresholds for every detector are set on clean calibration data at **1 false alarm per 12 h**.
* Model settings (window, guard, exclusion) were chosen by injecting faults into the
  calibration period only ([`reports/tuning_calibration_only.json`](reports/tuning_calibration_only.json)).
  During development the test period was run while debugging the pipeline, but the final settings
  were picked only by calibration results, never by test scores.
* Fault sizes are drawn from wide ranges (washout 3–15% SPP, torque build-up 10–50%, …) so results
  are reported as detection rate vs size, not tied to one chosen magnitude.
* Each injected fault ends abruptly, which is unrealistic (a washout doesn't heal), so alarms in the
  60 min after an event count neither as hits nor as false alarms. The confirmed real frozen-SPP fault is
  excluded from injection placement and false-alarm counts, and reported separately.

## Limitations

* Validated on one 1,080 m section of one well. It doesn't yet generalize to top-hole drilling
  with frequent set-point changes (finding 6).
* Injected faults are idealised signatures on top of real data. Real washouts and pack-offs are
  messier, and a field validation would need wells with logged incidents. The full Volve
  release has these (e.g. Daily Drilling Reports), but it isn't reachable from my build environment.
* Small faults (3–5% SPP) are near the model's noise floor. The downlink mask needs a longer
  post-downlink pad and a rule for downlinks that overlap a connection; those are the two downlink-related
  false alarms above.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_benchmark.py                          # ~6 min: F-1 C, 30 injection trials
python scripts/run_benchmark.py --well F-5               # second well, same settings
for a in no_downlink_mask no_exclusion no_op_guard; do    # ablations
  python scripts/run_benchmark.py --ablation $a; done
python scripts/ablation_stats.py                         # paired McNemar tests
python scripts/make_figures.py                           # figures + real-data alarm review
python -m pytest -q tests                                # 9 tests incl. causality + real WITSML excerpt
ruff check src scripts tests                             # lint (also run in CI)
```

```
├── data/raw/                F-1 C and F-5 drilling channels (parquet) + F-1 C driller messages
├── src/volve_anomaly/
│   ├── data.py              load, SI → field units, 5-s grid, steady-drilling stands
│   ├── downlink.py          RSS downlink recognition + agreement with driller log
│   ├── detectors.py         rolling z-score, Isolation Forest, residual model + EWMA, sensor QC
│   ├── injection.py         realistic fault signatures for the benchmark
│   ├── evaluate.py          alarms, threshold calibration at a fixed false-alarm budget, matching
│   ├── witsml.py            WITSML 1.4.1 log reader for the raw Volve XML release
│   └── plots.py
├── scripts/                 run_benchmark.py, tune_on_calibration.py, ablation_stats.py, make_figures.py
├── tests/                   unit tests (+ an excerpt of a raw Volve WITSML file)
└── reports/                 F-1C/ (main + ablation_*/), F-5/, alarm review, figures
```

## Data and credits

* **Equinor Volve Data Village** ([equinor.com/energy/volve-data-sharing](https://www.equinor.com/energy/volve-data-sharing)),
  released by Equinor and the Volve licence partners under the Equinor Open Data Licence.
  This repo uses the "WITSML Realtime drilling data" for wellbores 15/9-F-1 C and 15/9-F-5.
* The canonical channel tables (`data/raw/`) were produced from that WITSML by the open-source
  [DrillDash](https://github.com/Sky370/DrillDash) project (MIT). The test fixture is an excerpt of a
  raw Volve WITSML file for well F-9, from [f0nzie/volve-drilling](https://github.com/f0nzie/volve-drilling).
