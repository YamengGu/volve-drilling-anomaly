# Data

| File | What | Source |
|---|---|---|
| `raw/F-1C_drilling.parquet` | ~191k rows, ~3 s surface drilling channels (SI units) for wellbore NO 15/9-F-1 C, 22–28 Aug 2013, incl. the Baker Hughes `RigActivityCode` | Equinor Volve "WITSML Realtime drilling data", converted to a canonical table by [DrillDash](https://github.com/Sky370/DrillDash) (MIT) |
| `raw/F-1C_messages.json` | 255 timestamped rig-floor / mud-logger remarks (WITSML `message` objects) | same |
| `raw/F-1C_bha.json` | bottom-hole assembly description | same |
| `raw/F-5_drilling.parquet` | ~59k rows, ~5 s surface drilling channels for wellbore NO 15/9-F-5, 17–20 Dec 2007 (SLB/Geoservices; no rig activity code, so DrillDash's rule-based rig state is used) | same |
| `../tests/fixtures/volve_F-9_GenTime_excerpt.xml` | 20 rows × 7 curves of a raw WITSML 1.4.1 log, well F-9 | raw Volve XML via [f0nzie/volve-drilling](https://github.com/f0nzie/volve-drilling) |

Volve data © Equinor and the Volve licence partners, released under the Equinor Open Data
Licence: https://www.equinor.com/energy/volve-data-sharing

Channel mapping used by `src/volve_anomaly/data.py` (SI → field units):
SPP Pa → bar, flow m³/s → L/min, RPM rev/s → rpm, torque N·m → kN·m, WOB/hookload N → t, ROP m/s → m/h.
