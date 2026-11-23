"""Paired significance of the ablations (McNemar's exact test).

Every ablation run injects exactly the same faults (same seeds), so each
fault is either caught by both variants, by neither, or by only one. Only the
discordant pairs carry information about which variant is better.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
K = "Residual + QC (full system)"


def load(name):
    p = ROOT / "reports" / "F-1C" / ("benchmark_events.csv" if name == "none"
                                     else f"ablation_{name}/benchmark_events.csv")
    d = pd.read_csv(p)
    return d[d.detector == K].set_index(["trial", "kind"])["detected"]


def main():
    full = load("none")
    out = {}
    for name in ("no_exclusion", "no_downlink_mask", "no_op_guard"):
        other = load(name).reindex(full.index)
        only_full = int((full & ~other).sum())
        only_other = int((~full & other).sum())
        p = binomtest(only_full, only_full + only_other, 0.5).pvalue if only_full + only_other else 1.0
        out[name] = {"caught_only_by_full_method": only_full, "caught_only_by_ablation": only_other,
                     "mcnemar_exact_p": float(f"{p:.2g}")}
        print(name, out[name])
    (ROOT / "reports" / "F-1C" / "ablation_mcnemar.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
