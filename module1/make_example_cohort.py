"""Generate a realistic shifted N=35 mock Indian ICU 5-CSV dataset for Step 4 dry-run testing.

Introduces deliberate hospital-specific shifts relative to literature priors:
  - V1_70 = 46.0 L (+31% septic capillary leak vs prior 35.0 L)
  - kappa_tub = 1.02 (-11% vs prior 1.15)
  - g_cr_cohort_scale = 0.85 (-15% lower baseline Cr generation in critically ill ICU vs healthy donors)
Plus realistic clinical missingness & hospital messiness:
  - Alternate-day CysC (Days 0, 2, 4) in ~85% of patients; absent in ~15%
  - Single Day-1 timed 6-h urine Cr in ~65% of patients (~15% non-Foley)
  - MUAC proxy in ~85% of patients (missing in ~15%)
  - 2 patients right-censored for RRT initiation (at 60 h and 78 h)
  - Rich ICU Day 1 (2 h, 6 h, 11.5 h) + Days 2-5 vancomycin sampling
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.cohort import PHENOTYPE_PROBS, PHENOTYPES, _make_gfr_trajectory_fn
from module1.data_io import MUSCLE_REF_MEDIANS
from module1.equations import (
    PRIORS,
    bsa_mosteller,
    build_vanc_infusion_schedule,
    cr_secretion_fraction,
    fu_vancomycin,
    steroid_cysc_multiplier,
    vancomycin_cl,
)


MOCK_TRUE_SHIFT = {
    "kappa_tub": 1.02,
    "v1_70": 46.0,
    "v2_70": 50.0,
    "q_70": 3.22,
    # omega_gfr has no true value here: GFR(t) follows smooth phenotype curves, not an AR(1)
    # process, so there is nothing for the calibration to "recover".
    "omega_gfr": None,
    "g_cr_cohort_scale": 0.85,
}


DEFAULT_PK_TIMES = (2.0, 6.0, 11.5, 35.5, 50.0, 59.5, 83.5, 98.0, 107.5)


def generate_example_icu35(
    out_dir: Path | str,
    n_patients: int = 35,
    seed: int = 3509,
    true_shift: dict | None = None,
    pk_times: tuple = DEFAULT_PK_TIMES,
    cysc_days: tuple = (0, 2, 4),
    p_cysc: float = 0.86,
    urine_windows: tuple = ((6.0, 12.0),),
    p_urine: float = 0.68,
    p_muscle: float = 0.86,
    include_rrt_censoring: bool = True,
) -> Path:
    """Write a mock cohort in the 5-CSV contract.

    With the default arguments the output is the shipped example cohort (same random stream).
    The sampling arguments exist so that a cohort containing every candidate measurement can
    be generated and then thinned into alternative designs (module1/run_design_study.py).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ts = dict(MOCK_TRUE_SHIFT if true_shift is None else true_shift)

    pt_rows, dose_rows, lab_rows, urine_rows, conmed_rows = [], [], [], [], []

    for i in range(n_patients):
        pid = f"ICU_{i + 1:03d}"
        phenotype = str(rng.choice(PHENOTYPES, p=PHENOTYPE_PROBS))
        is_female = bool(rng.random() < 0.43)
        age_yr = float(np.clip(rng.normal(52.0, 14.0), 20.0, 80.0))
        height_cm = float(np.clip(rng.normal(155.0 if is_female else 167.0, 6.5), 140.0, 185.0))
        weight_kg = float(np.clip(rng.normal(53.0 if is_female else 61.0, 9.5), 38.0, 86.0))
        bsa_m2 = bsa_mosteller(weight_kg, height_cm)

        is_low_muscle = bool(rng.random() < 0.50)
        m_true = float(np.clip(rng.normal(0.70, 0.10), 0.50, 0.85)) if is_low_muscle else float(np.clip(rng.normal(1.02, 0.10), 0.85, 1.25))
        has_muscle_obs = bool(rng.random() < p_muscle)
        ref_muac = MUSCLE_REF_MEDIANS["MUAC_cm"][1 if is_female else 0]
        muac_obs = float(m_true * math.exp(rng.normal(0.0, 0.06)) * ref_muac) if has_muscle_obs else np.nan

        # 2 patients initiated on SLED/CRRT mid-course (tested for automatic right-censoring)
        rrt_start_h = (60.0 if i == 5 else (78.0 if i == 19 else np.nan)) if include_rrt_censoring else np.nan

        pt_rows.append({
            "patient_id": pid,
            "cohort_type": "rich_icu",
            "age_yr": round(age_yr, 1),
            "sex": "F" if is_female else "M",
            "dry_weight_kg": round(weight_kg, 1),
            "height_cm": round(height_cm, 1),
            "muscle_proxy_type": "MUAC_cm" if has_muscle_obs else "none",
            "muscle_proxy_value": round(muac_obs, 1) if has_muscle_obs else "",
            "rrt_start_h": rrt_start_h if not np.isnan(rrt_start_h) else "",
        })

        # Shifted hospital ground-truth physiology
        g_cr_per_kg = PRIORS.g_cr_female_mg_kg_h if is_female else PRIORS.g_cr_male_mg_kg_h
        g_cr_0 = ts["g_cr_cohort_scale"] * g_cr_per_kg * weight_kg * (m_true ** 0.85) * math.exp(float(rng.normal(0.0, 0.14)))
        delta_sep = float(rng.uniform(0.06, 0.32))
        k_sep = 1.0 / float(rng.uniform(36.0, 72.0))
        eta_sec = float(rng.normal(0.0, 0.20))

        on_piptazo = bool(rng.random() < 0.45)
        pip_start = float(rng.choice([0.0, 12.0])) if on_piptazo else 999.0
        theta_block = float(np.clip(rng.normal(0.50, 0.09), 0.25, 0.75)) if on_piptazo else 0.0
        if on_piptazo:
            conmed_rows.append({
                "patient_id": pid,
                "drug_class": "piptazo",
                "start_h": pip_start,
                "end_h": 120.0,
                "daily_dose_mg": 13500.0,
            })

        on_steroid = bool(rng.random() < 0.35)
        dex_mg = 6.0 if on_steroid else 0.0
        pred_eq_kg = (dex_mg * 6.67) / weight_kg if on_steroid else 0.0
        if on_steroid:
            conmed_rows.append({
                "patient_id": pid,
                "drug_class": "steroid_dex",
                "start_h": 0.0,
                "end_h": 120.0,
                "daily_dose_mg": dex_mg,
            })

        cfb_max = float(rng.uniform(1.8, 7.0))
        cfb_tau = float(rng.uniform(30.0, 60.0))
        alb_0 = float(np.clip(rng.normal(27.0, 5.0), 16.0, 39.0))
        alb_drop = float(rng.uniform(1.0, 5.0))

        g_cys_0 = PRIORS.g_cysc_ref_mg_h_173 * (bsa_m2 / 1.73) * math.exp(float(rng.normal(0.0, 0.14)))
        cl_nr_cys = PRIORS.cl_nr_cysc_ref_L_h_173 * (bsa_m2 / 1.73) * math.exp(float(rng.normal(0.0, 0.20)))

        kappa_i = ts["kappa_tub"] * math.exp(float(rng.normal(0.0, 0.11)))
        v1_0 = ts["v1_70"] * (weight_kg / 70.0) * math.exp(float(rng.normal(0.0, 0.18)))
        v2_i = ts["v2_70"] * (weight_kg / 70.0) * math.exp(float(rng.normal(0.0, 0.18)))
        q_i = ts["q_70"] * ((weight_kg / 70.0) ** 0.75) * math.exp(float(rng.normal(0.0, 0.14)))
        eta_fu = float(rng.normal(0.0, 0.12))

        phi_tbw = PRIORS.phi_tbw_female if is_female else PRIORS.phi_tbw_male
        v_cr_0 = phi_tbw * weight_kg
        v_cys_0 = PRIORS.phi_ecw * weight_kg
        gfr_fn = _make_gfr_trajectory_fn(phenotype, bsa_m2, rng)
        r_inf = build_vanc_infusion_schedule(weight_kg, n_hours=120, dt_h=1.0)

        # Record dosing rows
        for dh in range(0, 120, 12):
            dose_rows.append({
                "patient_id": pid,
                "start_h": float(dh),
                "duration_h": 1.0,
                "dose_mg": float(r_inf[dh]),
            })

        def cfb_fn(t: float) -> float:
            return 0.0 if t <= 0.0 else cfb_max * (1.0 - math.exp(-t / cfb_tau))

        def alb_fn(t: float) -> float:
            return alb_0 if t <= 0.0 else max(14.0, alb_0 - alb_drop * (1.0 - math.exp(-t / 48.0)))

        def pip_fn(t: float) -> float:
            return 0.0 if (not on_piptazo or t < pip_start) else 1.0 - math.exp(-(t - pip_start) / 4.0)

        def ster_fn(t: float) -> float:
            if not on_steroid or t < 0.0:
                return 1.0
            full_m = float(steroid_cysc_multiplier(pred_eq_kg))
            return 1.0 + (full_m - 1.0) * (1.0 - math.exp(-t / 12.0))

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            a_cr, a_cys, a1, a2, _ = y
            gfr = gfr_fn(t)
            cfb = cfb_fn(t)
            alb = alb_fn(t)
            v_cr = v_cr_0 + PRIORS.gamma_fb_cr * cfb
            v_cys = v_cys_0 + PRIORS.gamma_fb_cysc * cfb
            g_cr = g_cr_0 * (1.0 - delta_sep * (1.0 - math.exp(-k_sep * max(t, 0.0))))
            cl_sec = gfr * float(cr_secretion_fraction(gfr, bsa_m2)) * math.exp(eta_sec) * (1.0 - theta_block * pip_fn(t))
            cl_cr_ren = gfr + cl_sec
            c_cr = a_cr / v_cr
            da_cr = g_cr - (cl_cr_ren + PRIORS.cl_nr_cr_L_h) * c_cr
            c_cys = a_cys / v_cys
            da_cys = g_cys_0 * ster_fn(t) - (PRIORS.s_cysc * gfr + cl_nr_cys) * c_cys
            fu = float(fu_vancomycin(alb, eta_fu=eta_fu))
            cl_v = float(vancomycin_cl(gfr, fu, weight_kg, kappa_i))
            r = float(r_inf[int(math.floor(t))]) if (0.0 <= t < 120.0) else 0.0
            c1 = a1 / v1_0
            da1 = r - (cl_v + q_i) * c1 + (q_i / v2_i) * a2
            da2 = q_i * c1 - (q_i / v2_i) * a2
            d_ucr = cl_cr_ren * c_cr if t >= 0.0 else 0.0
            return np.array([da_cr, da_cys, da1, da2, d_ucr])

        gfr_m24 = gfr_fn(-24.0)
        f_m24 = float(cr_secretion_fraction(gfr_m24, bsa_m2)) * math.exp(eta_sec)
        y_m24 = np.array([
            (g_cr_0 / (gfr_m24 * (1.0 + f_m24) + PRIORS.cl_nr_cr_L_h)) * v_cr_0,
            (g_cys_0 / (PRIORS.s_cysc * gfr_m24 + cl_nr_cys)) * v_cys_0,
            0.0,
            0.0,
            0.0,
        ])
        y0 = solve_ivp(rhs, (-24.0, 0.0), y_m24, method="RK45", rtol=1e-7, atol=1e-9).y[:, -1]
        y0[4] = 0.0

        # Rich ICU PK sampling times + daily labs
        pk_times_arr = np.array(pk_times, dtype=float)
        eval_t = np.unique(np.concatenate([np.arange(0.0, 121.0, 1.0), pk_times_arr]))
        breaks = sorted(set([0.0, 120.0] + [float(h) for d in range(0, 120, 12) for h in (d, d + 1)]))

        y_map = {0.0: y0.copy()}
        yc = y0
        for b0, b1 in zip(breaks[:-1], breaks[1:]):
            seg = eval_t[(eval_t > b0) & (eval_t <= b1)]
            if len(seg) == 0:
                seg = np.array([b1])
            sol = solve_ivp(rhs, (b0, b1), yc, t_eval=seg, method="RK45", rtol=1e-7, atol=1e-9)
            for ti, yi in zip(sol.t, sol.y.T):
                y_map[float(ti)] = yi.copy()
            yc = sol.y[:, -1].copy()

        # Export daily SCr, CFB, Albumin (alternate days), CysC (Panel D: Days 0,2,4 in ~85% of pts)
        has_cysc = bool(rng.random() < p_cysc)
        for day in range(6):
            th = float(day * 24)
            v_cr_t = v_cr_0 + PRIORS.gamma_fb_cr * cfb_fn(th)
            scr_val_mg_dL = (y_map[th][0] / v_cr_t / 10.0) * math.exp(float(rng.normal(0.0, 0.05)))
            lab_rows.append({
                "patient_id": pid, "time_h": th, "analyte": "scr_mg_dL",
                "value": round(scr_val_mg_dL, 2), "assay_method": "enzymatic", "blq_flag": 0,
            })
            lab_rows.append({
                "patient_id": pid, "time_h": th, "analyte": "cfb_L",
                "value": round(cfb_fn(th), 2), "assay_method": "chart", "blq_flag": 0,
            })
            if day in (0, 2, 4):
                # Mix g/dL unit on even patients to exercise automatic unit standardization
                alb_val = alb_fn(th)
                if i % 2 == 0:
                    lab_rows.append({
                        "patient_id": pid, "time_h": th, "analyte": "alb_g_dL",
                        "value": round(alb_val / 10.0, 2), "assay_method": "bcg", "blq_flag": 0,
                    })
                else:
                    lab_rows.append({
                        "patient_id": pid, "time_h": th, "analyte": "alb_g_L",
                        "value": round(alb_val, 1), "assay_method": "bcg", "blq_flag": 0,
                    })
            if has_cysc and day in cysc_days:
                v_cys_t = v_cys_0 + PRIORS.gamma_fb_cysc * cfb_fn(th)
                cys_val = (y_map[th][1] / v_cys_t) * math.exp(float(rng.normal(0.0, 0.06)))
                lab_rows.append({
                    "patient_id": pid, "time_h": th, "analyte": "cysc_mg_L",
                    "value": round(cys_val, 2), "assay_method": "petia", "blq_flag": 0,
                })

        # Day-1 timed 6-h urine collection in ~68% of patients (15% non-Foley)
        for u_start, u_end in urine_windows:
            if rng.random() < p_urine:
                foley = 0 if rng.random() < 0.15 else 1
                sig_u = 0.22 if foley == 1 else 0.35
                true_mg = float(y_map[float(u_end)][4] - y_map[float(u_start)][4])
                obs_mg = true_mg * math.exp(float(rng.normal(0.0, sig_u)))
                vol_mL = float(rng.uniform(250.0, 750.0))
                ucr_mg_dL = obs_mg * 100.0 / vol_mL
                urine_rows.append({
                    "patient_id": pid, "start_h": float(u_start), "end_h": float(u_end),
                    "urine_vol_mL": round(vol_mL, 0), "ucr_mg_dL": round(ucr_mg_dL, 1),
                    "foley_present": foley,
                })

        # Rich ICU vancomycin samples
        for tp in pk_times_arr:
            c_true = float(y_map[float(tp)][2] / v1_0)
            sd_v = math.sqrt((0.07 * c_true) ** 2 + 0.30 ** 2)
            c_obs = max(0.8, c_true + float(rng.normal(0.0, sd_v)))
            lab_rows.append({
                "patient_id": pid, "time_h": float(tp), "analyte": "vanc_mg_L",
                "value": round(c_obs, 2), "assay_method": "lcms", "blq_flag": 0,
            })

    pd.DataFrame(pt_rows).to_csv(out_dir / "patients.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(out_dir / "dosing.csv", index=False)
    pd.DataFrame(lab_rows).to_csv(out_dir / "labs_biomarkers.csv", index=False)
    pd.DataFrame(urine_rows).to_csv(out_dir / "urine_collections.csv", index=False)
    pd.DataFrame(conmed_rows).to_csv(out_dir / "conmeds.csv", index=False)
    (out_dir / "_mock_ground_truth_params.json").write_text(json.dumps(ts, indent=2), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    p = generate_example_icu35(ROOT / "data" / "example_icu35")
    print(f"Generated realistic shifted N=35 mock ICU dataset in: {p}")
