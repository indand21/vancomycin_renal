"""Module 1 on the virtual cohort: observation panels, the adapter to the state estimator, and Tier 1-4 benchmarks.

There is one Module 1 forward model and one estimator: module1.calibrate.fit_patient_record. A
simulated patient is converted to the same PatientRecord a clinical dataset produces, with the
measurements and covariates the panel allows, and fitted by that function at the literature
priors. Everything the simulation studies report about Module 1 is therefore a statement about
the code that will run on patient data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .calibrate import PRIOR_POP, fit_patient_record, truncate_record_at
from .cohort import VirtualPatient
from .data_io import PatientRecord
from .equations import (
    DAY1_TDM_CUTOFF_H,
    EST,
    PRIORS,
    ckd_epi_2021_cr_cysc_L_h,
    ckd_epi_2021_cr_L_h,
    cockcroft_gault_L_h,
    ekfc_indian_cr_L_h,
    fu_vancomycin,
    integrate_2comp_vanc_exact,
    kinetic_egfr_chen_L_h,
    steroid_cysc_multiplier,
    vancomycin_cl,
)

# 12-hour knots over [0, 120] h -> 11 knots
KNOT_TIMES = np.arange(0.0, 121.0, 12.0)
N_KNOTS = len(KNOT_TIMES)  # 11
T_GRID_1H = np.arange(0.0, 121.0, 1.0)
T_GRID_05H = np.arange(0.0, 120.5, 0.5)


@dataclass(frozen=True)
class ObservationPanel:
    name: str
    scr_days: Tuple[int, ...]          # indices into obs_scr_t [0..5]
    cysc_days: Tuple[int, ...]         # indices into obs_cysc_t [0..5]
    ucr_indices: Tuple[int, ...]       # indices into obs_ucr_windows (0=Day1, 1=Day3)
    use_muscle_proxy: bool = True
    use_fluid_balance: bool = True
    use_albumin_fu: bool = True
    use_piptazo_flag: bool = True
    use_steroid_flag: bool = True
    use_day1_tdm: bool = False         # if True, assimilate Day 1 vancomycin (t=2.0, 11.5 h)
    # True-forecast mode: nothing measured after this time is used. Biomarker observations
    # after the cutoff are dropped and covariates (fluid balance, albumin, drug flags) are
    # carried forward from their value at the cutoff. None = nowcast with concurrent data.
    info_cutoff_h: Optional[float] = None


VOI_PANELS: Dict[str, ObservationPanel] = {
    "Panel_A_SCr_only": ObservationPanel(
        name="Panel_A_SCr_only",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(),
        ucr_indices=(),
        use_muscle_proxy=False,
    ),
    "Panel_B_SCr_Day0CysC": ObservationPanel(
        name="Panel_B_SCr_Day0CysC",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(0,),
        ucr_indices=(),
        use_muscle_proxy=True,
    ),
    "Panel_C1_SCr_AltDayCysC": ObservationPanel(
        name="Panel_C1_SCr_AltDayCysC",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(0, 2, 4),
        ucr_indices=(),
        use_muscle_proxy=True,
    ),
    "Panel_C2_SCr_DailyCysC": ObservationPanel(
        name="Panel_C2_SCr_DailyCysC",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(0, 1, 2, 3, 4, 5),
        ucr_indices=(),
        use_muscle_proxy=True,
    ),
    "Panel_D_AltCysC_Day1Urine": ObservationPanel(
        name="Panel_D_AltCysC_Day1Urine",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(0, 2, 4),
        ucr_indices=(0,),
        use_muscle_proxy=True,
    ),
    "Panel_E_Full": ObservationPanel(
        name="Panel_E_Full",
        scr_days=(0, 1, 2, 3, 4, 5),
        cysc_days=(0, 1, 2, 3, 4, 5),
        ucr_indices=(0, 1),
        use_muscle_proxy=True,
    ),
}

# Tier 3c comparator: Ullah et al. (2021) style Cr-only dynamic ODE (no CysC, no CFB, no pip-tazo, no Alb fu)
PANEL_ULLAH_CR_ONLY = ObservationPanel(
    name="Tier3c_Ullah_CrODE",
    scr_days=(0, 1, 2, 3, 4, 5),
    cysc_days=(),
    ucr_indices=(0, 1),
    use_muscle_proxy=False,
    use_fluid_balance=False,
    use_albumin_fu=False,
    use_piptazo_flag=False,
    use_steroid_flag=False,
)

# Module 1b post-Day-1-TDM digital twin panels
PANEL_M1B_ALT_CYSC_TDM = ObservationPanel(
    name="Module1b_AltCysC_TDM",
    scr_days=(0, 1, 2, 3, 4, 5),
    cysc_days=(0, 2, 4),
    ucr_indices=(),
    use_muscle_proxy=True,
    use_day1_tdm=True,
)

PANEL_M1B_FULL_TDM = ObservationPanel(
    name="Module1b_Full_TDM",
    scr_days=(0, 1, 2, 3, 4, 5),
    cysc_days=(0, 1, 2, 3, 4, 5),
    ucr_indices=(0, 1),
    use_muscle_proxy=True,
    use_day1_tdm=True,
)

# Hypothesis 1b as worded ("predict held-out Day 3-5 concentrations from Day 1 TDM and
# Day 1-2 biomarkers"): a genuine forecast in which nothing measured after 48 h is used.
# Beyond 48 h the latent GFR follows the AR(1) prior alone.
FORECAST_CUTOFF_H = 48.0
PANEL_M1B_ALT_CYSC_TDM_FORECAST = ObservationPanel(
    name="Module1b_AltCysC_TDM_Forecast48h",
    scr_days=(0, 1, 2, 3, 4, 5),
    cysc_days=(0, 2, 4),
    ucr_indices=(),
    use_muscle_proxy=True,
    use_day1_tdm=True,
    info_cutoff_h=FORECAST_CUTOFF_H,
)


@dataclass
class PredictionResult:
    method: str
    pid: int
    gfr_hat_L_h: np.ndarray            # length 121 (t=0..120 h)
    cl_vanc_hat_L_h: np.ndarray        # length 121
    c_vanc_tdm_hat_mg_L: np.ndarray    # length 8 at patient.obs_vanc_t
    auc24_total_hat: np.ndarray        # length 5 (Days 1..5)
    auc24_free_hat: np.ndarray         # length 5 (Days 1..5)
    cl_daily_hat: np.ndarray           # length 5
    # Optional latent state estimates & Laplace uncertainty
    g_cr_0_hat: float = float("nan")
    delta_sep_hat: float = float("nan")
    f_sec_mult_hat: float = float("nan")
    gfr_log_sd: Optional[np.ndarray] = None        # length 11 at knots
    converged: bool = True                         # False if the MAP optimiser hit its evaluation cap
    auc24_log_sd: Optional[np.ndarray] = None      # length 5 (dose uncertainty metric for VoI!)


def _propagate_vanc_pk(
    patient: VirtualPatient,
    cl_1h: np.ndarray,
    fu_1h: np.ndarray,
    eta_v1: float = 0.0,
    eta_v2: float = 0.0,
    max_h: int = 120,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate 2-compartment vancomycin PK on 0.5-h grid up to max_h hours.

    Returns: (c_tot_05h, c_free_05h, auc24_tot, auc24_free)
    """
    n_steps = max_h * 2
    t_mid = np.arange(n_steps, dtype=np.float64) * 0.5 + 0.25
    cl_mid = np.interp(t_mid, T_GRID_1H, cl_1h)
    v1_val = PRIORS.v1_L_70 * (patient.weight_kg / 70.0) * math.exp(eta_v1)
    v2_val = PRIORS.v2_L_70 * (patient.weight_kg / 70.0) * math.exp(eta_v2)
    q_val = PRIORS.q_L_h_70 * ((patient.weight_kg / 70.0) ** 0.75)

    # Expand 1-h infusion schedule to 0.5-h steps (exact because infusions are 1 h)
    r_inf_05 = np.repeat(patient.r_inf_mg_h[:max_h], 2)
    v1_arr = np.full(n_steps, v1_val, dtype=np.float64)

    a1, _ = integrate_2comp_vanc_exact(
        r_inf_mg_h=r_inf_05,
        cl_L_h=cl_mid,
        v1_L=v1_arr,
        v2_L=v2_val,
        q_L_h=q_val,
        dt_h=0.5,
    )
    c_tot = a1 / v1_val
    fu_05 = np.interp(T_GRID_05H[: n_steps + 1], T_GRID_1H, fu_1h)
    c_free = c_tot * fu_05

    n_days = max_h // 24
    auc_tot = np.zeros(n_days, dtype=np.float64)
    auc_free = np.zeros(n_days, dtype=np.float64)
    for d in range(n_days):
        i0, i1 = d * 48, (d + 1) * 48 + 1
        auc_tot[d] = float(np.trapezoid(c_tot[i0:i1], dx=0.5))
        auc_free[d] = float(np.trapezoid(c_free[i0:i1], dx=0.5))

    return c_tot, c_free, auc_tot, auc_free


def _sample_vanc_at_tdm(c_tot_05h: np.ndarray, tdm_times: np.ndarray) -> np.ndarray:
    idx = np.round(tdm_times * 2.0).astype(int)
    return c_tot_05h[idx]


# ---------------------------------------------------------------------------
# Module 1 state estimator on a virtual patient
# ---------------------------------------------------------------------------
def record_from_virtual_patient(patient: VirtualPatient, panel: ObservationPanel) -> PatientRecord:
    """The simulated patient as a clinical record, holding only what the panel allows the estimator to see.

    Measurements not in the panel are left out; covariates the panel switches off are replaced by
    the same neutral values a missing covariate gets in a clinical dataset (no fluid balance,
    albumin 30 g/L, no secretion blocker, no steroid, no muscle proxy).

    Steroids: the simulated truth ramps the cystatin C multiplier in over 12 h from time zero. The
    record carries the effective dose that gives exactly that multiplier, because the record's
    steroid column is defined as a dose already ramped in (module1/data_io.py).
    """
    n = len(T_GRID_1H)
    cfb = np.asarray(patient.cfb_L, dtype=np.float64) if panel.use_fluid_balance else np.zeros(n)
    alb = np.asarray(patient.alb_g_L, dtype=np.float64) if panel.use_albumin_fu else np.full(n, 30.0)
    pip = np.asarray(patient.piptazo_active, dtype=np.float64) if panel.use_piptazo_flag else np.zeros(n)
    ster_eff = np.zeros(n)
    if panel.use_steroid_flag:
        for i in range(n):
            dose = float(patient.steroid_dose[i])
            if dose > 0.0:
                mult = 1.0 + (float(steroid_cysc_multiplier(dose)) - 1.0) * (1.0 - math.exp(-i / 12.0))
                if mult > 1.0:
                    ster_eff[i] = PRIORS.d_pred_thr_mg_kg_d + (mult - 1.0) / PRIORS.theta_steroid_slope

    scr_idx = np.array(panel.scr_days, dtype=int)
    cys_idx = np.array(panel.cysc_days, dtype=int)
    ucr_idx = list(panel.ucr_indices)
    return PatientRecord(
        patient_id=str(patient.pid), cohort_type="virtual", age_yr=float(patient.age_yr), is_female=bool(patient.is_female),
        weight_kg=float(patient.weight_kg), height_cm=float(patient.height_cm), bsa_m2=float(patient.bsa_m2),
        muscle_proxy_type="ratio", muscle_ratio_obs=float(patient.muscle_ratio_obs) if panel.use_muscle_proxy else None,
        horizon_h=120, rrt_censored=False, identifiability_regime="",
        r_inf_05h_mg_h=np.repeat(np.asarray(patient.r_inf_mg_h[:120], dtype=np.float64), 2),
        t_grid_1h=T_GRID_1H.copy(), cfb_1h_L=cfb, alb_1h_g_L=alb, piptazo_1h=pip, steroid_1h_pred_eq=ster_eff,
        has_cfb=bool(panel.use_fluid_balance), has_alb=bool(panel.use_albumin_fu),
        scr_t=np.asarray(patient.obs_scr_t[scr_idx], dtype=np.float64),
        scr_mg_L=np.asarray(patient.obs_scr_mg_L[scr_idx], dtype=np.float64),
        cysc_t=np.asarray(patient.obs_cysc_t[cys_idx], dtype=np.float64) if len(cys_idx) else np.zeros(0),
        cysc_mg_L=np.asarray(patient.obs_cysc_mg_L[cys_idx], dtype=np.float64) if len(cys_idx) else np.zeros(0),
        ucr_windows=[(float(patient.obs_ucr_windows[k][0]), float(patient.obs_ucr_windows[k][1])) for k in ucr_idx],
        ucr_mg=np.array([patient.obs_ucr_mg[k] for k in ucr_idx], dtype=np.float64),
        ucr_sigma=np.full(len(ucr_idx), EST.sigma_log_ucr, dtype=np.float64),
        vanc_t=np.asarray(patient.obs_vanc_t, dtype=np.float64),
        vanc_mg_L=np.asarray(patient.obs_vanc_mg_L, dtype=np.float64),
    )


def fit_module1_patient(
    patient: VirtualPatient,
    panel: ObservationPanel,
    compute_laplace: bool = True,
) -> PredictionResult:
    """Fit a virtual patient with Module 1's estimator (module1.calibrate.fit_patient_record) at the
    literature priors, using the measurements and covariates of `panel`, and derive the daily AUCs."""
    rec = record_from_virtual_patient(patient, panel)
    fit = fit_patient_record(
        rec, PRIOR_POP, use_day1_tdm=panel.use_day1_tdm, compute_laplace=compute_laplace,
        info_cutoff_h=panel.info_cutoff_h,
    )
    n_dim = len(fit.z_map)
    gfr_1h = fit.gfr_1h_L_h
    cl_1h = fit.cl_1h_L_h
    eta_kappa, eta_v1, eta_v2 = fit.eta_pk
    # Unbound fraction as the estimator knew it (albumin carried forward from the information cutoff)
    rec_known = rec if panel.info_cutoff_h is None else truncate_record_at(rec, panel.info_cutoff_h)
    fu_1h = fu_vancomycin(rec_known.alb_1h_g_L)

    c_tot_05, _, auc_tot, auc_free = _propagate_vanc_pk(patient, cl_1h, fu_1h, eta_v1=eta_v1, eta_v2=eta_v2, max_h=120)
    c_tdm_hat = _sample_vanc_at_tdm(c_tot_05, patient.obs_vanc_t)
    cl_daily = np.array([float(np.mean(cl_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)])

    gfr_log_sd = None
    auc_log_sd = None
    if compute_laplace:
        cov = fit.z_cov
        gfr_log_sd = np.sqrt(np.maximum(np.diag(cov)[:N_KNOTS], 1e-8))

        # Propagate posterior covariance to log(AUC24) via linear sensitivity (delta method).
        # Only the GFR knots (and the PK random effects when Day-1 TDM is used) affect AUC24.
        log_auc0 = np.log(np.maximum(auc_tot, 1.0))
        J_auc = np.zeros((5, n_dim), dtype=np.float64)
        active_idx = list(range(N_KNOTS)) + ([18, 19, 20] if panel.use_day1_tdm else [])
        for j in active_idx:
            zp = fit.z_map.copy()
            zp[j] += 1e-3
            lg_p = np.clip(zp[:N_KNOTS], math.log(0.20), math.log(18.0))
            gfr_p = np.exp(np.interp(T_GRID_1H, KNOT_TIMES, lg_p))
            ek_p = float(zp[18]) if panel.use_day1_tdm else 0.0
            ev1_p = float(zp[19]) if panel.use_day1_tdm else 0.0
            ev2_p = float(zp[20]) if panel.use_day1_tdm else 0.0
            cl_p = vancomycin_cl(gfr_p, fu_1h, patient.weight_kg, PRIORS.kappa_tub_vanc * math.exp(ek_p))
            _, _, auc_p, _ = _propagate_vanc_pk(patient, cl_p, fu_1h, ev1_p, ev2_p, max_h=120)
            J_auc[:, j] = (np.log(np.maximum(auc_p, 1.0)) - log_auc0) / 1e-3

        var_auc_renal = np.diag(J_auc @ cov @ J_auc.T)
        # Unobserved PK IIV variance (kappa + fu residual) when pre-TDM
        unobs_pk_var = 0.0 if panel.use_day1_tdm else (0.12 ** 2 + 0.06 ** 2)
        auc_log_sd = np.sqrt(np.maximum(var_auc_renal + unobs_pk_var, 1e-6))

    return PredictionResult(
        method=panel.name,
        pid=patient.pid,
        gfr_hat_L_h=gfr_1h,
        cl_vanc_hat_L_h=cl_1h,
        c_vanc_tdm_hat_mg_L=c_tdm_hat,
        auc24_total_hat=auc_tot,
        auc24_free_hat=auc_free,
        cl_daily_hat=cl_daily,
        g_cr_0_hat=fit.g_cr_0_mg_h,
        delta_sep_hat=0.45 / (1.0 + math.exp(-max(min(float(fit.z_map[12]), 10.0), -10.0))),
        f_sec_mult_hat=math.exp(float(fit.z_map[13])),
        gfr_log_sd=gfr_log_sd,
        auc24_log_sd=auc_log_sd,
        converged=bool(fit.converged),
    )


def fit_module1_realtime(
    patient: VirtualPatient,
    panel: ObservationPanel,
    min_t: float = FORECAST_CUTOFF_H,
    name: str = "Module1b_AltCysC_TDM_RealTime",
) -> PredictionResult:
    """Real-time (filtered) prediction: each TDM sample at or after min_t is predicted using only
    what had been measured up to the hour of that sample. This is what a clinician could compute
    before the level is drawn; the ordinary panels use biomarkers through Day 5 and so see the
    future of every Day 3-4 sample.

    Only c_vanc_tdm_hat_mg_L is assembled sample by sample. The other fields are those of the
    fit with information up to min_t and are not meaningful summaries of the real-time method.
    """
    base = fit_module1_patient(patient, replace(panel, info_cutoff_h=min_t, name=name), compute_laplace=False)
    conc = base.c_vanc_tdm_hat_mg_L.copy()
    for j, t in enumerate(patient.obs_vanc_t):
        if t >= min_t:
            cut = float(math.floor(t))
            if cut > min_t:
                fit_t = fit_module1_patient(patient, replace(panel, info_cutoff_h=cut, name=name), compute_laplace=False)
                conc[j] = fit_t.c_vanc_tdm_hat_mg_L[j]
    return replace(base, c_vanc_tdm_hat_mg_L=conc)


# ---------------------------------------------------------------------------
# Tier 1-3 Empirical & Static Clinical Benchmarks
# ---------------------------------------------------------------------------
def _eval_gfr_trajectory_benchmark(
    patient: VirtualPatient, method_name: str, gfr_1h: np.ndarray
) -> PredictionResult:
    """Evaluate any GFR(t) trajectory through the exact same fair 2-comp vancomycin PK backbone."""
    # Standard clinical PopPK does not dynamically adjust unbound fraction for albumin
    fu_ref = np.full(121, float(fu_vancomycin(30.0)), dtype=np.float64)
    cl_1h = vancomycin_cl(gfr_1h, fu_ref, patient.weight_kg)
    c_tot_05, _, auc_tot, auc_free = _propagate_vanc_pk(patient, cl_1h, fu_ref, max_h=120)
    c_tdm_hat = _sample_vanc_at_tdm(c_tot_05, patient.obs_vanc_t)
    cl_daily = np.array([float(np.mean(cl_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)])
    return PredictionResult(
        method=method_name,
        pid=patient.pid,
        gfr_hat_L_h=gfr_1h,
        cl_vanc_hat_L_h=cl_1h,
        c_vanc_tdm_hat_mg_L=c_tdm_hat,
        auc24_total_hat=auc_tot,
        auc24_free_hat=auc_free,
        cl_daily_hat=cl_daily,
    )


def run_tier1_to_3_benchmarks(patient: VirtualPatient) -> Dict[str, PredictionResult]:
    scr_mg_dL = patient.obs_scr_mg_L / 10.0
    cysc_mg_L = patient.obs_cysc_mg_L
    t_days = patient.obs_scr_t  # [0, 24, 48, 72, 96, 120]

    # Tier 1a: Cockcroft-Gault (converted from CrCl -> GFR using baseline secretion factor 1.18 for fairness)
    cg_daily = np.array([
        cockcroft_gault_L_h(scr_mg_dL[d], patient.age_yr, patient.weight_kg, patient.is_female)
        / (1.0 + PRIORS.f_sec_0)
        for d in range(6)
    ])
    gfr_cg = np.interp(T_GRID_1H, t_days, cg_daily)

    # Tier 1b: CKD-EPI Cr (2021)
    ckd_cr_daily = np.array([
        ckd_epi_2021_cr_L_h(scr_mg_dL[d], patient.age_yr, patient.is_female, patient.bsa_m2)
        for d in range(6)
    ])
    gfr_ckd_cr = np.interp(T_GRID_1H, t_days, ckd_cr_daily)

    # Tier 2a: CKD-EPI Cr-CysC (2021)
    ckd_crcys_daily = np.array([
        ckd_epi_2021_cr_cysc_L_h(
            scr_mg_dL[d], cysc_mg_L[d], patient.age_yr, patient.is_female, patient.bsa_m2
        )
        for d in range(6)
    ])
    gfr_ckd_crcys = np.interp(T_GRID_1H, t_days, ckd_crcys_daily)

    # Tier 2b: Indian-recalibrated EKFC (Yadav 2026)
    ekfc_daily = np.array([
        ekfc_indian_cr_L_h(scr_mg_dL[d], patient.age_yr, patient.is_female, patient.bsa_m2)
        for d in range(6)
    ])
    gfr_ekfc = np.interp(T_GRID_1H, t_days, ekfc_daily)

    # Tier 3a: Kinetic eGFR (Chen 2013)
    kegfr_vals = [ckd_cr_daily[0]]
    for d in range(1, 6):
        kegfr_vals.append(
            kinetic_egfr_chen_L_h(
                scr_prev_mg_dL=scr_mg_dL[d - 1],
                scr_curr_mg_dL=scr_mg_dL[d],
                dt_h=24.0,
                ss_scr_mg_dL=scr_mg_dL[0],
                ss_egfr_L_h=ckd_cr_daily[0],
                weight_kg=patient.weight_kg,
                is_female=patient.is_female,
            )
        )
    # Apply interval KeGFR across each 24-h block
    gfr_kegfr = np.zeros(121, dtype=np.float64)
    gfr_kegfr[0] = kegfr_vals[0]
    for d in range(5):
        gfr_kegfr[d * 24 + 1 : (d + 1) * 24 + 1] = kegfr_vals[d + 1]

    # Tier 3b: Raw timed 6-h urinary CrCl (Baptista 2014), Day 1 [6,12] and Day 3 [54,60]
    # Midpoint SCr interpolated linearly from daily observations
    scr_1h_obs = np.interp(T_GRID_1H, t_days, patient.obs_scr_mg_L)
    mcrcl_d1 = float(patient.obs_ucr_mg[0]) / (max(float(scr_1h_obs[9]), 1.0) * 6.0)
    mcrcl_d3 = float(patient.obs_ucr_mg[1]) / (max(float(scr_1h_obs[57]), 1.0) * 6.0)
    # Convert CrCl -> GFR using normal baseline secretion factor 1.18 for fair apples-to-apples PK
    gfr_ucr = np.zeros(121, dtype=np.float64)
    gfr_ucr[:54] = np.clip(mcrcl_d1 / (1.0 + PRIORS.f_sec_0), 0.25, 16.0)
    gfr_ucr[54:] = np.clip(mcrcl_d3 / (1.0 + PRIORS.f_sec_0), 0.25, 16.0)

    out = {
        "Tier1a_CockcroftGault": _eval_gfr_trajectory_benchmark(patient, "Tier1a_CockcroftGault", gfr_cg),
        "Tier1b_CKDEPI_Cr": _eval_gfr_trajectory_benchmark(patient, "Tier1b_CKDEPI_Cr", gfr_ckd_cr),
        "Tier2a_CKDEPI_CrCysC": _eval_gfr_trajectory_benchmark(patient, "Tier2a_CKDEPI_CrCysC", gfr_ckd_crcys),
        "Tier2b_EKFC_India": _eval_gfr_trajectory_benchmark(patient, "Tier2b_EKFC_India", gfr_ekfc),
        "Tier3a_Kinetic_eGFR": _eval_gfr_trajectory_benchmark(patient, "Tier3a_Kinetic_eGFR", gfr_kegfr),
        "Tier3b_Raw_TimedCrCl": _eval_gfr_trajectory_benchmark(patient, "Tier3b_Raw_TimedCrCl", gfr_ucr),
    }
    # Tier 3c: Ullah et al. (2021) style Cr-only dynamic ODE
    out["Tier3c_Ullah_CrODE"] = fit_module1_patient(
        patient, PANEL_ULLAH_CR_ONLY, compute_laplace=False
    )
    return out


# ---------------------------------------------------------------------------
# Tier 4 Clinical TDM Benchmarks (Standard MAP-Bayesian 2-Comp PopPK on Day 1 TDM)
# ---------------------------------------------------------------------------
def run_tier4_tdm_benchmarks(
    patient: VirtualPatient, forecast_cutoff_h: float = 48.0
) -> Dict[str, PredictionResult]:
    """Fit standard 2-compartment MAP-Bayesian PopPK to Day 1 vancomycin TDM (t=2.0, 11.5 h).

    - Tier4a_MAP_Static: time-invariant CL after Day 1 TDM (clinical default)
    - Tier4b_MAP_SCrUpdated: Day 1 MAP CL scaled over Days 2-5 by CKD-EPI Cr ratio
    - Tier4b_..._Forecast48h: as 4b but using only SCr measured up to forecast_cutoff_h
    """
    scr_mg_dL = patient.obs_scr_mg_L / 10.0
    t_days = patient.obs_scr_t
    ckd_cr_daily = np.array([
        ckd_epi_2021_cr_L_h(scr_mg_dL[d], patient.age_yr, patient.is_female, patient.bsa_m2)
        for d in range(6)
    ])
    gfr_ckd_1h = np.interp(T_GRID_1H, t_days, ckd_cr_daily)
    fu_ref = np.full(121, float(fu_vancomycin(30.0)), dtype=np.float64)

    cl_prior_d0 = float(vancomycin_cl(ckd_cr_daily[0], fu_ref[0], patient.weight_kg))

    day1_mask = patient.obs_vanc_t <= DAY1_TDM_CUTOFF_H
    tdm_d1_t = patient.obs_vanc_t[day1_mask]
    tdm_d1_obs = patient.obs_vanc_mg_L[day1_mask]
    tdm_d1_max_h = int(math.ceil(float(np.max(tdm_d1_t))))

    def obj_tdm(eta: np.ndarray) -> float:
        eta_cl, eta_v1, eta_v2 = float(eta[0]), float(eta[1]), float(eta[2])
        cl_1h = np.full(121, cl_prior_d0 * math.exp(eta_cl), dtype=np.float64)
        c_tot_d1, _, _, _ = _propagate_vanc_pk(
            patient, cl_1h, fu_ref, eta_v1=eta_v1, eta_v2=eta_v2, max_h=tdm_d1_max_h
        )
        c_pred = _sample_vanc_at_tdm(c_tot_d1, tdm_d1_t)
        ll = 0.5 * float(np.sum(((tdm_d1_obs - c_pred) / EST.vanc_sd(c_pred)) ** 2))
        # Standard ICU vancomycin PopPK IIV priors (CL CV ~35%, V1/V2 CV ~25%)
        lp = 0.5 * (
            (eta_cl / EST.tier4_sd_eta_cl) ** 2 + (eta_v1 / EST.tier4_sd_eta_v) ** 2 + (eta_v2 / EST.tier4_sd_eta_v) ** 2
        )
        return ll + lp

    opt = minimize(
        obj_tdm,
        np.zeros(3),
        method="L-BFGS-B",
        bounds=[(-1.5, 1.5), (-1.0, 1.0), (-1.0, 1.0)],
    )
    eta_cl, eta_v1, eta_v2 = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])

    # Tier 4a: Static MAP CL carried forward Days 1-5
    cl_static_1h = np.full(121, cl_prior_d0 * math.exp(eta_cl), dtype=np.float64)
    c_tot_s, _, auc_tot_s, auc_free_s = _propagate_vanc_pk(
        patient, cl_static_1h, fu_ref, eta_v1=eta_v1, eta_v2=eta_v2, max_h=120
    )
    res_4a = PredictionResult(
        method="Tier4a_MAP_StaticTDM",
        pid=patient.pid,
        gfr_hat_L_h=np.full(121, ckd_cr_daily[0] * math.exp(eta_cl)),
        cl_vanc_hat_L_h=cl_static_1h,
        c_vanc_tdm_hat_mg_L=_sample_vanc_at_tdm(c_tot_s, patient.obs_vanc_t),
        auc24_total_hat=auc_tot_s,
        auc24_free_hat=auc_free_s,
        cl_daily_hat=np.array([float(np.mean(cl_static_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)]),
    )

    # Tier 4b: MAP CL scaled dynamically by CKD-EPI Cr trajectory
    cl_ratio_1h = vancomycin_cl(gfr_ckd_1h, fu_ref, patient.weight_kg) / max(cl_prior_d0, 0.2)
    cl_dyn_1h = cl_prior_d0 * math.exp(eta_cl) * cl_ratio_1h
    c_tot_d, _, auc_tot_d, auc_free_d = _propagate_vanc_pk(
        patient, cl_dyn_1h, fu_ref, eta_v1=eta_v1, eta_v2=eta_v2, max_h=120
    )
    res_4b = PredictionResult(
        method="Tier4b_MAP_SCrUpdatedTDM",
        pid=patient.pid,
        gfr_hat_L_h=gfr_ckd_1h * math.exp(eta_cl),
        cl_vanc_hat_L_h=cl_dyn_1h,
        c_vanc_tdm_hat_mg_L=_sample_vanc_at_tdm(c_tot_d, patient.obs_vanc_t),
        auc24_total_hat=auc_tot_d,
        auc24_free_hat=auc_free_d,
        cl_daily_hat=np.array([float(np.mean(cl_dyn_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)]),
    )

    # Tier 4b forecast: same, but SCr measured after the cutoff is not available
    # (last eGFR carried forward) - the like-for-like comparator for the Module 1b forecast.
    gfr_ckd_fc = gfr_ckd_1h.copy()
    k_cut = int(forecast_cutoff_h)
    gfr_ckd_fc[k_cut + 1 :] = gfr_ckd_fc[k_cut]
    cl_fc_1h = cl_prior_d0 * math.exp(eta_cl) * (
        vancomycin_cl(gfr_ckd_fc, fu_ref, patient.weight_kg) / max(cl_prior_d0, 0.2)
    )
    c_tot_f, _, auc_tot_f, auc_free_f = _propagate_vanc_pk(
        patient, cl_fc_1h, fu_ref, eta_v1=eta_v1, eta_v2=eta_v2, max_h=120
    )
    res_4b_fc = PredictionResult(
        method="Tier4b_MAP_SCrUpdatedTDM_Forecast48h",
        pid=patient.pid,
        gfr_hat_L_h=gfr_ckd_fc * math.exp(eta_cl),
        cl_vanc_hat_L_h=cl_fc_1h,
        c_vanc_tdm_hat_mg_L=_sample_vanc_at_tdm(c_tot_f, patient.obs_vanc_t),
        auc24_total_hat=auc_tot_f,
        auc24_free_hat=auc_free_f,
        cl_daily_hat=np.array([float(np.mean(cl_fc_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)]),
    )

    # Tier 4b real-time: at each hour the eGFR comes from the most recent creatinine already
    # measured (a step function), not from interpolation toward a later value.
    gfr_ckd_rt = ckd_cr_daily[np.clip(np.floor(T_GRID_1H / 24.0).astype(int), 0, len(ckd_cr_daily) - 1)]
    cl_rt_1h = cl_prior_d0 * math.exp(eta_cl) * (
        vancomycin_cl(gfr_ckd_rt, fu_ref, patient.weight_kg) / max(cl_prior_d0, 0.2)
    )
    c_tot_r, _, auc_tot_r, auc_free_r = _propagate_vanc_pk(
        patient, cl_rt_1h, fu_ref, eta_v1=eta_v1, eta_v2=eta_v2, max_h=120
    )
    res_4b_rt = PredictionResult(
        method="Tier4b_MAP_SCrUpdatedTDM_RealTime",
        pid=patient.pid,
        gfr_hat_L_h=gfr_ckd_rt * math.exp(eta_cl),
        cl_vanc_hat_L_h=cl_rt_1h,
        c_vanc_tdm_hat_mg_L=_sample_vanc_at_tdm(c_tot_r, patient.obs_vanc_t),
        auc24_total_hat=auc_tot_r,
        auc24_free_hat=auc_free_r,
        cl_daily_hat=np.array([float(np.mean(cl_rt_1h[d * 24 : (d + 1) * 24 + 1])) for d in range(5)]),
    )

    return {
        "Tier4a_MAP_StaticTDM": res_4a,
        "Tier4b_MAP_SCrUpdatedTDM": res_4b,
        "Tier4b_MAP_SCrUpdatedTDM_Forecast48h": res_4b_fc,
        "Tier4b_MAP_SCrUpdatedTDM_RealTime": res_4b_rt,
    }
