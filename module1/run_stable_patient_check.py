"""What the sepsis assumption does to a patient who is not septic.

A constructed patient with stable chronic kidney disease: serum creatinine 2.4 mg/dL on four
consecutive days and cystatin C 3.1 mg/L on three, both flat, on vancomycin. Nothing in the data
says that filtration is changing. The estimator is run three ways:

  1. as in the primary analysis (creatinine generation expected to fall by 20% with sepsis);
  2. with no sepsis-related fall assumed (pre-specified sensitivity analysis);
  3. with the GFR process reverting to the patient's own level (pre-specified sensitivity analysis).

The apparent change in GFR between the first and last hour is written to
results/module1_sim/stable_patient_sepsis_assumption.csv.

Run:  python module1/run_stable_patient_check.py        (a few seconds)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import module1.calibrate as cal  # noqa: E402
from module1.calibrate import PRIOR_POP  # noqa: E402
from module1.data_io import PatientRecord  # noqa: E402
from module1.equations import bsa_mosteller  # noqa: E402

OUT_DIR = ROOT / "results" / "module1_sim"

FIT_KWARGS = dict(use_day1_tdm=False, compute_laplace=True, tol=1e-8)


def stable_ckd_record() -> PatientRecord:
    """A 55-year-old man of 60 kg with flat creatinine (2.4 mg/dL) and cystatin C (3.1 mg/L) over 72 h.

    Vancomycin 1000 mg, then 750 mg daily, each over 1 h. Albumin 30 g/L, no fluid accumulation,
    no secretion blocker, no corticosteroid, typical muscle mass, no urine collection and no
    vancomycin level: only the two renal markers inform the fit.
    """
    horizon_h, weight_kg, height_cm = 72, 60.0, 165.0
    t_1h = np.arange(0.0, horizon_h + 1.0, 1.0)
    r_inf = np.zeros(2 * horizon_h)                       # mg/h on a 0.5-h grid
    for start_h, dose_mg in ((0.0, 1000.0), (24.0, 750.0), (48.0, 750.0)):
        i0 = int(round(start_h / 0.5))
        r_inf[i0:i0 + 2] = dose_mg / 1.0                  # a 1-h infusion fills two half-hour steps
    return PatientRecord(
        patient_id="stable_ckd", cohort_type="constructed", age_yr=55.0, is_female=False,
        weight_kg=weight_kg, height_cm=height_cm, bsa_m2=bsa_mosteller(weight_kg, height_cm),
        muscle_proxy_type="ratio", muscle_ratio_obs=1.0,
        horizon_h=horizon_h, rrt_censored=False, identifiability_regime="Regime_3_Minimal_Core_CysC",
        r_inf_05h_mg_h=r_inf,
        t_grid_1h=t_1h, cfb_1h_L=np.zeros_like(t_1h), alb_1h_g_L=np.full_like(t_1h, 30.0),
        piptazo_1h=np.zeros_like(t_1h), steroid_1h_pred_eq=np.zeros_like(t_1h), has_cfb=True, has_alb=True,
        scr_t=np.array([0.0, 24.0, 48.0, 72.0]), scr_mg_L=np.full(4, 24.0),
        cysc_t=np.array([0.0, 48.0, 72.0]), cysc_mg_L=np.full(3, 3.1),
        ucr_windows=[], ucr_mg=np.array([]), ucr_sigma=np.array([]),
        vanc_t=np.array([]), vanc_mg_L=np.array([]),
    )


def gfr_fall_pct(fit) -> float:
    """Apparent fall in GFR between the first and the last hour of the fit, in percent."""
    return (1.0 - float(fit.gfr_1h_L_h[-1]) / float(fit.gfr_1h_L_h[0])) * 100.0


def main() -> pd.DataFrame:
    rec = stable_ckd_record()

    def row(setting: str, fit) -> dict:
        g0, g1 = float(fit.gfr_1h_L_h[0]), float(fit.gfr_1h_L_h[-1])
        return {
            "Setting": setting,
            "GFR_first_hour_mL_min": g0 * 1000.0 / 60.0,
            "GFR_last_hour_mL_min": g1 * 1000.0 / 60.0,
            "Apparent_GFR_fall_pct": gfr_fall_pct(fit),
        }

    rows = [row("Primary analysis (sepsis-related fall in creatinine generation assumed)",
                cal.fit_patient_record(rec, PRIOR_POP, **FIT_KWARGS))]
    with cal.estimator_setting(delta_sep_prior=cal.DELTA_SEP_NONE):
        rows.append(row("No sepsis-related fall in creatinine generation assumed",
                        cal.fit_patient_record(rec, PRIOR_POP, **FIT_KWARGS)))
    with cal.estimator_setting(gfr_revert_to="patient"):
        rows.append(row("GFR process reverts to the patient's own level",
                        cal.fit_patient_record(rec, PRIOR_POP, **FIT_KWARGS)))
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "stable_patient_sepsis_assumption.csv", index=False)
    return df


if __name__ == "__main__":
    print(main().round(2).to_string(index=False))
