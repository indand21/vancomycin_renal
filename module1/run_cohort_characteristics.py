"""Characteristics of the two simulated cohorts.

The virtual cohort is regenerated from its fixed seed; the mock cohort is read from
data/example_icu35 through the data loader. Writes results/module1_sim/cohort_characteristics.csv.

Run:  python module1/run_cohort_characteristics.py        (about a minute)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.cohort import generate_virtual_cohort  # noqa: E402
from module1.data_io import load_clinical_dataset_with_issues  # noqa: E402
from module1.run_sim_study import nonstationary_mask  # noqa: E402

OUT_DIR = ROOT / "results" / "module1_sim"


def med(x, nd=1) -> str:
    """Median (5th to 95th percentile)."""
    x = np.asarray(x, dtype=float)
    lo, m, hi = np.percentile(x, [5, 50, 95])
    return f"{m:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def main() -> pd.DataFrame:
    rows = []

    pts = generate_virtual_cohort()
    n = len(pts)
    d35 = pts[0].obs_vanc_t >= 48.0
    changing = nonstationary_mask(pts)
    rows += [
        ("Patients", "Virtual cohort", str(n)),
        ("Age, years", "Virtual cohort", med([p.age_yr for p in pts], 0)),
        ("Women, n (%)", "Virtual cohort", f"{sum(p.is_female for p in pts)} ({100 * np.mean([p.is_female for p in pts]):.0f})"),
        ("Weight, kg", "Virtual cohort", med([p.weight_kg for p in pts])),
        ("Baseline serum creatinine, mg/dL", "Virtual cohort", med([p.obs_scr_mg_L[0] / 10.0 for p in pts], 2)),
        ("Baseline GFR, mL/min", "Virtual cohort", med([p.gfr_true_L_h[0] * 1000.0 / 60.0 for p in pts], 0)),
        ("Vancomycin concentrations per patient", "Virtual cohort", str(len(pts[0].obs_vanc_t))),
        ("Concentrations from 48 h, all patients", "Virtual cohort", str(int(d35.sum()) * n)),
        ("Clearance changed by at least 25% between day 1 and days 4 to 5, n (%)", "Virtual cohort",
         f"{int(changing.sum())} ({100 * changing.mean():.0f})"),
    ]

    recs, _, _ = load_clinical_dataset_with_issues(ROOT / "data" / "example_icu35", apply_plan_exclusions=True)
    pat = pd.read_csv(ROOT / "data" / "example_icu35" / "patients.csv")
    n_post = sum(int(np.sum(np.asarray(r.vanc_t) >= 48.0)) for r in recs)
    rows += [
        ("Patients", "Mock cohort", str(len(recs))),
        ("Age, years", "Mock cohort", med(pat.age_yr, 0)),
        ("Women, n (%)", "Mock cohort", f"{int((pat.sex == 'F').sum())} ({100 * (pat.sex == 'F').mean():.0f})"),
        ("Weight, kg", "Mock cohort", med(pat.dry_weight_kg)),
        ("Baseline serum creatinine, mg/dL", "Mock cohort", med([r.scr_mg_L[0] / 10.0 for r in recs], 2)),
        ("Baseline GFR, mL/min", "Mock cohort", "not recorded in the files"),
        ("Vancomycin concentrations per patient", "Mock cohort", med([len(r.vanc_t) for r in recs], 0)),
        ("Concentrations from 48 h, all patients", "Mock cohort", str(n_post)),
        ("Clearance changed by at least 25% between day 1 and days 4 to 5, n (%)", "Mock cohort",
         "24 (69), from each patient's own fit (calibration report)"),
    ]
    df = pd.DataFrame(rows, columns=["Characteristic", "Cohort", "Value"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "cohort_characteristics.csv", index=False)
    return df


if __name__ == "__main__":
    print(main().to_string(index=False))
