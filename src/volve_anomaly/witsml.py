"""Minimal, dependency-free reader for WITSML 1.4.1 ``log`` objects.

The Volve release stores each real-time log as a folder of XML chunks
(``00001.xml``, ``00002.xml`` ...). Each chunk carries ``logCurveInfo``
headers (mnemonic, unit, description) and a ``logData`` block whose
``<data>`` rows are comma-separated values in ``<mnemonicList>`` order.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

NS = {"w": "http://www.witsml.org/schemas/1series"}


def read_log_chunk(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Parse one WITSML log XML file -> (data frame, curve metadata)."""
    root = ET.parse(path).getroot()
    log = root.find("w:log", NS)
    null = log.findtext("w:nullValue", default="-999.25", namespaces=NS)
    meta = {}
    for ci in log.findall("w:logCurveInfo", NS):
        meta[ci.findtext("w:mnemonic", namespaces=NS)] = {
            "unit": ci.findtext("w:unit", default="", namespaces=NS),
            "description": ci.findtext("w:curveDescription", default="", namespaces=NS),
        }
    ld = log.find("w:logData", NS)
    cols = ld.findtext("w:mnemonicList", namespaces=NS).split(",")
    rows = [r.text.split(",") for r in ld.findall("w:data", NS)]
    df = pd.DataFrame(rows, columns=cols)
    index_col = log.findtext("w:indexCurve", namespaces=NS) or cols[0]
    df[index_col] = pd.to_datetime(df[index_col], utc=True, errors="coerce")
    for c in df.columns:
        if c != index_col:
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    df = df.replace(float(null), np.nan).set_index(index_col)
    df.index.name = "time"
    header = {
        "well": log.findtext("w:nameWell", namespaces=NS),
        "log_name": log.findtext("w:name", namespaces=NS),
        "service_company": log.findtext("w:serviceCompany", namespaces=NS),
        "curves": meta,
    }
    return df, header


def read_log_folder(folder: str | Path) -> tuple[pd.DataFrame, dict]:
    """Concatenate all chunks of one log, sorted and de-duplicated by time."""
    files = sorted(Path(folder).glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"No WITSML xml chunks in {folder}")
    frames, header = [], {}
    for f in files:
        df, h = read_log_chunk(f)
        frames.append(df)
        header = header or h
        header["curves"].update(h["curves"])
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out[out.index.notna()], header
