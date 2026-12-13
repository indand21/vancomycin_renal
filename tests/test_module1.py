"""Automated unit and scientific validation tests for Module 1."""

from __future__ import annotations

import math
import numpy as np
from scipy.integrate import solve_ivp

from module1.cohort import simulate_virtual_patient
from module1.equations import (
    PRIORS,
    bsa_mosteller,
    build_vanc_infusion_schedule,
    ckd_epi_2021_cr_cysc_L_h,
    ckd_epi_2021_cr_L_h,
    cockcroft_gault_L_h,
    cr_secretion_fraction,
    ekfc_indian_cr_L_h,
    fu_vancomycin,
    integrate_1comp_exact,
    integrate_2comp_vanc_exact,
    vancomycin_cl,
)
from module1.estimator import VOI_PANELS, fit_module1_patient


def test_section6_physiological_sanity_checks():
    """Verify exact steady-state reproduction of Section 6.2 in Module1_Latent_Renal_State_Spec.md."""
    wt, bsa = 60.0, 1.65
    gfr_norm = 4.80  # 80 mL/min
    g_cr_m = PRIORS.g_cr_male_mg_kg_h * wt
    cl_cr = gfr_norm * (1.0 + PRIORS.f_sec_0) + PRIORS.cl_nr_cr_L_h
    scr_mg_dL = (g_cr_m / cl_cr) / 10.0
    assert 0.60 <= scr_mg_dL <= 0.70

    # Pip-tazo 50% inhibition of tubular secretion raises SCr ~8% (Miano et al. 2022)
    cl_cr_pip = gfr_norm * (1.0 + PRIORS.f_sec_0 * (1.0 - PRIORS.theta_block_piptazo)) + PRIORS.cl_nr_cr_L_h
    pct_rise = ((g_cr_m / cl_cr_pip) / (g_cr_m / cl_cr) - 1.0) * 100.0
    assert 7.0 <= pct_rise <= 9.5

    # Cystatin C anuric ceiling matches Sjostrom et al. (2005): ~5.56 vs observed 5.74 +/- 1.15 mg/L
    g_cys = PRIORS.g_cysc_ref_mg_h_173 * (bsa / 1.73)
    cl_nr_cys = PRIORS.cl_nr_cysc_ref_L_h_173 * (bsa / 1.73)
    c_cys_anuric = g_cys / cl_nr_cys
    assert 5.4 <= c_cys_anuric <= 5.7

    # Hypoalbuminaemia lowers total AUC24 while keeping free AUC24 nearly invariant
    fu_30 = float(fu_vancomycin(30.0))
    fu_20 = float(fu_vancomycin(20.0))
    cl_30 = float(vancomycin_cl(gfr_norm, fu_30, wt))
    cl_20 = float(vancomycin_cl(gfr_norm, fu_20, wt))
    tot_auc_30, tot_auc_20 = 2000.0 / cl_30, 2000.0 / cl_20
    free_auc_30, free_auc_20 = fu_30 * tot_auc_30, fu_20 * tot_auc_20
    assert tot_auc_20 < tot_auc_30 * 0.93
    assert abs(free_auc_20 - free_auc_30) / free_auc_30 < 0.03


def test_creatinine_mass_conservation_under_fluid_loading():
    """Positive fluid balance expands V_cr and dilutes C_cr while conserving creatinine mass."""
    # Zero generation and zero clearance -> total mass A_cr must remain strictly constant
    a0 = 360.0  # mg
    gen = np.zeros(24)
    k_elim = np.zeros(24)
    a_traj = integrate_1comp_exact(a0, gen, k_elim, dt_h=1.0)
    assert np.allclose(a_traj, a0, atol=1e-12)
    v_cr = 36.0 + np.linspace(0.0, 6.0, 25)
    c_cr = a_traj / v_cr
    assert c_cr[-1] < c_cr[0]  # fluid dilution reduces concentration
    assert math.isclose(c_cr[-1] * v_cr[-1], a0, rel_tol=1e-12)


def test_exact_2comp_integrator_matches_rk45():
    """Verify closed-form 2-compartment matrix exponential matches scipy RK45 within <0.1%."""
    r_inf_1h = build_vanc_infusion_schedule(60.0, n_hours=48, dt_h=1.0)
    r_inf_05 = np.repeat(r_inf_1h, 2)
    cl_val, v1_val, v2_val, q_val = 3.8, 30.0, 40.0, 3.0

    a1_fast, a2_fast = integrate_2comp_vanc_exact(
        r_inf_mg_h=r_inf_05,
        cl_L_h=np.full(len(r_inf_05), cl_val),
        v1_L=np.full(len(r_inf_05), v1_val),
        v2_L=v2_val,
        q_L_h=q_val,
        dt_h=0.5,
    )

    def rhs(t, y, r):
        k10 = cl_val / v1_val
        k12 = q_val / v1_val
        k21 = q_val / v2_val
        return [r - (k10 + k12) * y[0] + k21 * y[1], k12 * y[0] - k21 * y[1]]

    y_curr = np.array([0.0, 0.0])
    for h in range(48):
        sol = solve_ivp(rhs, (h, h + 1.0), y_curr, args=(r_inf_1h[h],), method="RK45", rtol=1e-9, atol=1e-11)
        y_curr = sol.y[:, -1]
        assert math.isclose(a1_fast[2 * (h + 1)], y_curr[0], rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(a2_fast[2 * (h + 1)], y_curr[1], rel_tol=1e-3, abs_tol=1e-3)


def test_clinical_egfr_equations_behavior():
    """Check Indian overestimation by Western CKD-EPI Cr vs Indian EKFC and CysC."""
    bsa = bsa_mosteller(60.0, 167.0)
    # Typical Indian healthy male: SCr 0.65 mg/dL, CysC 1.15 mg/L, age 45 -> true GFR ~4.8 L/h
    egfr_ckd_cr = ckd_epi_2021_cr_L_h(0.65, 45.0, False, bsa)
    egfr_ekfc_in = ekfc_indian_cr_L_h(0.65, 45.0, False, bsa)
    egfr_crcys = ckd_epi_2021_cr_cysc_L_h(0.65, 1.15, 45.0, False, bsa)
    cg = cockcroft_gault_L_h(0.65, 45.0, 60.0, False)
    assert egfr_ckd_cr > egfr_ekfc_in  # Western CKD-EPI Cr overestimates relative to Indian EKFC
    assert egfr_ckd_cr > egfr_crcys    # Adding CysC corrects low-muscle Cr overestimation
    assert cg > 4.0


def test_voi_monotonic_uncertainty_reduction_and_recovery():
    """Smoke test: Full Panel E reduces posterior uncertainty and improves GFR accuracy over Panel A."""
    rng = np.random.default_rng(42)
    pts = [simulate_virtual_patient(i, rng) for i in range(6)]
    sd_a, sd_e = [], []
    err_a, err_e = [], []
    for pt in pts:
        res_a = fit_module1_patient(pt, VOI_PANELS["Panel_A_SCr_only"], compute_laplace=True)
        res_e = fit_module1_patient(pt, VOI_PANELS["Panel_E_Full"], compute_laplace=True)
        assert res_a.auc24_log_sd is not None and res_e.auc24_log_sd is not None
        sd_a.append(float(np.mean(res_a.auc24_log_sd)))
        sd_e.append(float(np.mean(res_e.auc24_log_sd)))
        err_a.append(float(np.median(np.abs(res_a.gfr_hat_L_h - pt.gfr_true_L_h) / pt.gfr_true_L_h)))
        err_e.append(float(np.median(np.abs(res_e.gfr_hat_L_h - pt.gfr_true_L_h) / pt.gfr_true_L_h)))
    assert np.mean(sd_e) < np.mean(sd_a)
    assert np.mean(err_e) < np.mean(err_a)


def test_virtual_cohort_estimator_is_the_real_record_estimator():
    """One forward model: fitting a virtual patient is fitting its clinical record with
    module1.calibrate.fit_patient_record, and estimator.py holds no biomarker model of its own."""
    import inspect

    import numpy as np

    import module1.estimator as est
    from module1.calibrate import PRIOR_POP, fit_patient_record
    from module1.cohort import generate_virtual_cohort

    patient = generate_virtual_cohort(3, seed=17)[1]
    for panel in (est.VOI_PANELS["Panel_E_Full"], est.PANEL_ULLAH_CR_ONLY, est.PANEL_M1B_ALT_CYSC_TDM_FORECAST):
        virtual = est.fit_module1_patient(patient, panel, compute_laplace=True)
        rec = est.record_from_virtual_patient(patient, panel)
        direct = fit_patient_record(
            rec, PRIOR_POP, use_day1_tdm=panel.use_day1_tdm, compute_laplace=True, info_cutoff_h=panel.info_cutoff_h
        )
        assert np.array_equal(virtual.gfr_hat_L_h, direct.gfr_1h_L_h), panel.name
        assert np.array_equal(virtual.cl_vanc_hat_L_h, direct.cl_1h_L_h), panel.name
        assert np.allclose(virtual.c_vanc_tdm_hat_mg_L, direct.vanc_pred_mg_L, rtol=1e-12), panel.name
        assert np.array_equal(virtual.gfr_log_sd, direct.gfr_log_sd_knots), panel.name

    # What a panel switches off never reaches the estimator
    cr_only = est.record_from_virtual_patient(patient, est.PANEL_ULLAH_CR_ONLY)
    assert cr_only.muscle_ratio_obs is None and len(cr_only.cysc_t) == 0
    assert not np.any(cr_only.cfb_1h_L) and not np.any(cr_only.piptazo_1h) and not np.any(cr_only.steroid_1h_pred_eq)
    assert np.all(cr_only.alb_1h_g_L == 30.0)

    source = inspect.getsource(est)
    for own_model_marker in ("integrate_1comp_exact", "least_squares(", "cr_secretion_fraction"):
        assert own_model_marker not in source, own_model_marker
