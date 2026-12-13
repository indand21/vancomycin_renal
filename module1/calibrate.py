"""Regularized N~35 population calibration, 5-fold patient-grouped CV, and VPC diagnostics.

Implements the Section 4 degrees-of-freedom budget in Module1_Data_Protocol_Alignment.md:
six global parameters (kappa_tub, V1_70, V2_70, Q_70, omega_gfr, g_cr_cohort_scale), each
penalised toward its literature prior.

Two estimators are provided:
- method="laplace" (default): Laplace-approximated marginal likelihood, the objective a
  FOCE/Laplace mixed-effects fit optimises. Each patient's biomarkers and full vancomycin
  profile are fitted jointly with individual random effects, which are then integrated out.
  On the mock cohort it recovers all five parameters that have a true value.
- method="two_stage": the original penalised conditional-mode fit (each patient's latent states
  set to their biomarker-only MAP values, population parameters then optimised given them). It
  is fast but biased: on the mock, V2 moves the wrong way and Q drifts. Kept as a cross-check.
  Its omega_gfr update uses a Laplace-EM step; the plain conditional-mode update collapses.

Still to do before patient data: confirm the Laplace estimates against an independent
implementation (SAEM in nlmixr2/NONMEM or full Bayes in Stan). The between-patient variances
of the random effects are fixed at literature values here, not estimated.

Scope of "no leakage": at prediction time a patient's pre-TDM GFR trajectory is inferred from
that patient's renal biomarkers only, never from their vancomycin concentrations. The
POPULATION parameters are, by design, fitted to the training patients' vancomycin
concentrations, and held-out patients never contribute to them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.data_io import (
    DataIngestionError,
    PatientRecord,
    load_clinical_dataset_with_issues,
    summarize_issues,
    summarize_qc_audit,
)
from module1.equations import (
    DAY1_TDM_CUTOFF_H,
    EST,
    PRIORS,
    ckd_epi_2012_cysc_L_h,
    ckd_epi_2021_cr_cysc_L_h,
    ckd_epi_2021_cr_L_h,
    cockcroft_gault_L_h,
    cr_secretion_fraction,
    ekfc_indian_cr_L_h,
    fu_vancomycin,
    integrate_1comp_exact,
    integrate_2comp_vanc_exact,
    kinetic_egfr_chen_L_h,
    steroid_cysc_multiplier,
    vancomycin_cl,
)
from module1.stats import GateResult, gate_from_patient_lists, gate_rows


@dataclass
class PopCalibrationParams:
    """6-parameter regularized population calibration vector (Section 4 of Alignment Guide)."""
    kappa_tub: float = PRIORS.kappa_tub_vanc      # prior 1.15 (log-SD 0.15)
    v1_70: float = PRIORS.v1_L_70                 # prior 35.0 L (log-SD 0.30)
    v2_70: float = PRIORS.v2_L_70                 # prior 45.0 L (log-SD 0.30)
    q_70: float = PRIORS.q_L_h_70                 # prior 3.22 L/h (log-SD 0.25)
    omega_gfr: float = 0.24                       # prior 0.24 per 12h (log-SD 0.35)
    g_cr_cohort_scale: float = 1.00               # prior 1.00 vs Kumar 2018 (log-SD 0.18)


PRIOR_POP = PopCalibrationParams()
HYPERPRIOR_LOG_SD = {
    "kappa_tub": 0.15,
    "v1_70": 0.30,
    "v2_70": 0.30,
    "q_70": 0.25,
    "omega_gfr": 0.35,
    "g_cr_cohort_scale": 0.18,
}


@dataclass
class ClinicalFitResult:
    patient_id: str
    method: str
    gfr_1h_L_h: np.ndarray
    cl_1h_L_h: np.ndarray
    vanc_pred_mg_L: np.ndarray        # aligned to record.vanc_t
    vanc_obs_mg_L: np.ndarray
    vanc_t: np.ndarray
    biomarker_nll: float = 0.0
    ar_innov_sq_sum: float = 0.0           # at the MAP states (shrunken; biased low)
    ar_innov_sq_expected: float = 0.0      # Laplace posterior expectation (use this for omega)
    n_ar_innov: int = 0
    z_map: Optional[np.ndarray] = None     # MAP latent vector (warm start for the next population iterate)
    # Fitted biomarker values at the measurement times, for the goodness-of-fit check
    scr_obs_mg_L: Optional[np.ndarray] = None
    scr_fit_mg_L: Optional[np.ndarray] = None
    cysc_obs_mg_L: Optional[np.ndarray] = None
    cysc_fit_mg_L: Optional[np.ndarray] = None
    # -log of the Laplace-approximated marginal likelihood of ALL of this patient's data fitted
    # (biomarkers and whichever vancomycin samples were included), latent states integrated out
    laplace_marginal_nll: float = float("nan")
    gfr_log_sd_knots: Optional[np.ndarray] = None
    gfr_log_cov_knots: Optional[np.ndarray] = None       # Laplace covariance of the log-GFR knots
    z_cov: Optional[np.ndarray] = None                   # Laplace covariance of the whole latent vector
    # Individual estimates and trajectories that the bedside twin reports
    converged: bool = True
    g_cr_0_mg_h: float = float("nan")                      # individual creatinine generation at time zero
    eta_pk: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # log-scale individual effects on kappa, V1, V2
    scr_1h_mg_L: Optional[np.ndarray] = None               # fitted trajectories on the 1-h grid
    cysc_1h_mg_L: Optional[np.ndarray] = None


@dataclass(frozen=True)
class FitExtras:
    """What the bedside twin layers on Module 1 (Modules 2 and 5).

    Every default means "nothing added": fit_patient_record(rec, ..., extras=None) is the
    estimator that the simulation studies and the calibration pipeline evaluate, and passing
    a default FitExtras() gives the same numbers.
    """
    # Module 5: extracorporeal clearance (L/h). Biomarkers on the record's 1-h grid; vancomycin
    # at the midpoints of the PK steps.
    cl_extra_cr_1h: Optional[np.ndarray] = None
    cl_extra_cysc_1h: Optional[np.ndarray] = None
    cl_extra_vanc_mid: Optional[np.ndarray] = None
    # Module 5: stratum priors
    g_cr_prior_mult: float = 1.0
    f_sec_mult: float = 1.0
    s_cysc: Optional[float] = None                 # cystatin C sieving; None = PRIORS.s_cysc
    log_gfr_prior_mean: Optional[float] = None     # centre of the latent log-GFR process; None = population reference
    omega_mult: float = 1.0                        # multiplier on the AR(1) innovation SD
    # Module 2: V1(t) and V2 relative to their weight-scaled reference
    v1_mult_1h: Optional[np.ndarray] = None
    v2_mult: float = 1.0
    # Finer PK grid than the record's 0.5 h (the twin honours quarter-hour clock times)
    pk_dt_h: float = 0.5
    r_inf_mg_h: Optional[np.ndarray] = None        # infusion rate on that grid; None = the record's 0.5-h schedule


def _propagate_vanc_record(
    rec: PatientRecord,
    cl_1h: np.ndarray,
    pop: PopCalibrationParams,
    eta_v1: float = 0.0,
    eta_v2: float = 0.0,
    max_h: Optional[int] = None,
    extras: Optional[FitExtras] = None,
) -> np.ndarray:
    """Propagate 2-comp vancomycin and return C_total(t) at the nodes of the PK grid.

    The grid is 0.5 h unless extras names a finer one. cl_1h is the endogenous clearance;
    extras can add an extracorporeal clearance and a time-varying V1.
    """
    h_end = rec.horizon_h if max_h is None else min(rec.horizon_h, max_h)
    v1_val = pop.v1_70 * (rec.weight_kg / 70.0) * math.exp(eta_v1)
    v2_val = pop.v2_70 * (rec.weight_kg / 70.0) * math.exp(eta_v2)
    q_val = pop.q_70 * ((rec.weight_kg / 70.0) ** 0.75)

    if extras is None:
        n_steps = h_end * 2
        t_mid = np.arange(n_steps, dtype=np.float64) * 0.5 + 0.25
        cl_mid = np.interp(t_mid, rec.t_grid_1h, cl_1h)
        a1, _ = integrate_2comp_vanc_exact(
            r_inf_mg_h=rec.r_inf_05h_mg_h[:n_steps],
            cl_L_h=cl_mid,
            v1_L=np.full(n_steps, v1_val, dtype=np.float64),
            v2_L=v2_val,
            q_L_h=q_val,
            dt_h=0.5,
        )
        return a1 / v1_val

    dt = extras.pk_dt_h
    n_steps = int(round(h_end / dt))
    t_mid = np.arange(n_steps, dtype=np.float64) * dt + 0.5 * dt
    t_node = np.arange(n_steps + 1, dtype=np.float64) * dt
    cl_mid = np.interp(t_mid, rec.t_grid_1h, cl_1h)
    if extras.cl_extra_vanc_mid is not None:
        cl_mid = cl_mid + extras.cl_extra_vanc_mid[:n_steps]
    if extras.v1_mult_1h is not None:
        v1_mid = v1_val * np.interp(t_mid, rec.t_grid_1h, extras.v1_mult_1h)
        v1_node = v1_val * np.interp(t_node, rec.t_grid_1h, extras.v1_mult_1h)
    else:
        v1_mid = np.full(n_steps, v1_val, dtype=np.float64)
        v1_node = v1_val
    r_inf = rec.r_inf_05h_mg_h if extras.r_inf_mg_h is None else extras.r_inf_mg_h
    a1, _ = integrate_2comp_vanc_exact(
        r_inf_mg_h=r_inf[:n_steps],
        cl_L_h=cl_mid,
        v1_L=v1_mid,
        v2_L=v2_val * extras.v2_mult,
        q_L_h=q_val,
        dt_h=dt,
    )
    return a1 / v1_node


def _interp_vanc_at_times(c_grid: np.ndarray, times: np.ndarray, dt_h: float = 0.5) -> np.ndarray:
    if len(times) == 0:
        return np.array([], dtype=np.float64)
    t_grid = np.arange(len(c_grid), dtype=np.float64) * dt_h
    return np.interp(times, t_grid, c_grid)


FORECAST_CUTOFF_H = 48.0

# Pre-specified sensitivity analyses (analysis plan, section 7): label and the estimator setting changed
DELTA_SEP_NONE = 0.02      # "no sepsis effect": creatinine generation expected to fall by 2%, not 20%
SENSITIVITY_SETTINGS = (
    ("Between-patient SDs x 0.67", {"iiv_scale": 0.67}),
    ("Between-patient SDs x 1.5", {"iiv_scale": 1.5}),
    ("GFR process reverts to the patient's own level", {"gfr_revert_to": "patient"}),
    ("No sepsis-related fall in creatinine generation assumed", {"delta_sep_prior": DELTA_SEP_NONE}),
)
IIV_SD_SENSITIVITY_SCALES = (0.67, 1.5)


@contextmanager
def estimator_setting(iiv_scale: float = 1.0, gfr_revert_to: str = "population", delta_sep_prior: Optional[float] = None):
    """Temporarily change the estimator's fixed assumptions for a sensitivity analysis.

    iiv_scale multiplies the between-patient SDs of vancomycin clearance, V1 and V2, for Module 1
    (sd_eta_kappa, sd_eta_v1, sd_eta_v2) and for the Tier 4 MAP-Bayesian comparators
    (tier4_sd_eta_cl, tier4_sd_eta_v) alike: both are fixed assumptions about the same
    population. gfr_revert_to sets what the latent GFR process reverts to (see
    EstimatorSettings.gfr_revert_to). delta_sep_prior moves the prior centre of the sepsis-related
    fall in creatinine generation (default 0.20). Only this module's EST is rebound; with
    process-based parallelism it must be entered inside the worker.
    """
    global EST
    if gfr_revert_to not in ("population", "patient"):
        raise ValueError("gfr_revert_to must be 'population' or 'patient'")
    if delta_sep_prior is not None and not (0.0 < delta_sep_prior < 0.45):
        raise ValueError("delta_sep_prior must lie between 0 and 0.45")
    saved = EST
    if iiv_scale != 1.0 or gfr_revert_to != saved.gfr_revert_to or delta_sep_prior is not None:
        EST = replace(
            saved,
            sd_eta_kappa=saved.sd_eta_kappa * iiv_scale,
            sd_eta_v1=saved.sd_eta_v1 * iiv_scale,
            sd_eta_v2=saved.sd_eta_v2 * iiv_scale,
            tier4_sd_eta_cl=saved.tier4_sd_eta_cl * iiv_scale,
            tier4_sd_eta_v=saved.tier4_sd_eta_v * iiv_scale,
            gfr_revert_to=gfr_revert_to,
            z_delta_sep_prior=(
                saved.z_delta_sep_prior if delta_sep_prior is None
                else math.log(delta_sep_prior / (0.45 - delta_sep_prior))
            ),
        )
    try:
        yield
    finally:
        EST = saved


def iiv_sd_scale(scale: float):
    """Context manager: the between-patient SD multiplier alone (see estimator_setting)."""
    return estimator_setting(iiv_scale=scale)


def truncate_record_at(rec: PatientRecord, cutoff_h: float) -> PatientRecord:
    """The record as it was known at cutoff_h: later biomarkers removed, covariates carried forward.

    Vancomycin samples and the dosing schedule are left in place (doses are the planned
    regimen; which vancomycin samples enter a fit is controlled separately by tdm_cutoff_h).
    """
    def _locf(arr: np.ndarray) -> np.ndarray:
        out = np.array(arr, dtype=float, copy=True)
        k = int(min(cutoff_h, len(out) - 1))
        out[k + 1 :] = out[k]
        return out

    m_scr = rec.scr_t <= cutoff_h + 1e-6
    m_cys = rec.cysc_t <= cutoff_h + 1e-6
    keep_u = [i for i, (_, t2) in enumerate(rec.ucr_windows) if t2 <= cutoff_h + 1e-6]
    return replace(
        rec,
        scr_t=rec.scr_t[m_scr], scr_mg_L=rec.scr_mg_L[m_scr],
        cysc_t=rec.cysc_t[m_cys], cysc_mg_L=rec.cysc_mg_L[m_cys],
        ucr_windows=[rec.ucr_windows[i] for i in keep_u],
        ucr_mg=rec.ucr_mg[keep_u], ucr_sigma=rec.ucr_sigma[keep_u],
        cfb_1h_L=_locf(rec.cfb_1h_L), alb_1h_g_L=_locf(rec.alb_1h_g_L),
        piptazo_1h=_locf(rec.piptazo_1h), steroid_1h_pred_eq=_locf(rec.steroid_1h_pred_eq),
    )


def fit_patient_record_realtime(
    rec: PatientRecord,
    pop: "PopCalibrationParams",
    min_t: float = FORECAST_CUTOFF_H,
) -> "ClinicalFitResult":
    """Real-time (filtered) prediction: each vancomycin sample at or after min_t is predicted
    from Day-1 TDM plus only those biomarkers and covariates recorded up to the hour of that
    sample. This is what could have been computed at the bedside before the level was drawn.
    Samples before min_t come from the fit that uses data up to min_t.
    """
    base = fit_patient_record(rec, pop, use_day1_tdm=True, info_cutoff_h=min_t)
    pred = base.vanc_pred_mg_L.copy()
    for j, t in enumerate(rec.vanc_t):
        if t >= min_t - 1e-6:
            cut = float(math.floor(t + 1e-9))
            fit_t = base if cut <= min_t else fit_patient_record(rec, pop, use_day1_tdm=True, info_cutoff_h=cut)
            pred[j] = fit_t.vanc_pred_mg_L[j]
    return replace(base, method="Module1b_TDM_RealTime", vanc_pred_mg_L=pred)


def strip_record_to_creatinine_only(rec: PatientRecord) -> PatientRecord:
    """Inputs of the Tier 3c comparator (a creatinine-only dynamic model in the style of Ullah 2021):
    serial creatinine and timed urinary creatinine, with no cystatin C, muscle proxy, fluid
    balance, albumin, secretion-blocker or steroid information."""
    return replace(
        rec,
        cysc_t=rec.cysc_t[:0], cysc_mg_L=rec.cysc_mg_L[:0], muscle_ratio_obs=None,
        cfb_1h_L=np.zeros_like(rec.cfb_1h_L), alb_1h_g_L=np.full_like(rec.alb_1h_g_L, 30.0),
        piptazo_1h=np.zeros_like(rec.piptazo_1h), steroid_1h_pred_eq=np.zeros_like(rec.steroid_1h_pred_eq),
    )


def fit_patient_record(
    rec: PatientRecord,
    pop: PopCalibrationParams = PRIOR_POP,
    use_day1_tdm: bool = False,
    tdm_cutoff_h: float = DAY1_TDM_CUTOFF_H,
    compute_laplace: bool = False,
    z_init: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    info_cutoff_h: Optional[float] = None,
    extras: Optional[FitExtras] = None,
) -> ClinicalFitResult:
    """Fit Module 1 latent renal states for an arbitrary real/clinical PatientRecord.

    extras carries what the bedside twin adds (extracorporeal clearance, stratum priors,
    time-varying V1, a finer PK grid); see FitExtras. Left as None, nothing is added.

    With use_day1_tdm=True and tdm_cutoff_h=inf the patient's whole vancomycin profile is
    fitted jointly with individual PK random effects; that is the per-patient step of the
    Laplace population estimator. z_init warm-starts the optimiser.

    info_cutoff_h makes the fit a true forecast: nothing measured after that time is used
    (biomarkers dropped, covariates carried forward) and the latent GFR beyond it follows the
    AR(1) prior alone. Predictions are still returned for every vancomycin sample time.
    """
    if info_cutoff_h is not None:
        rec = truncate_record_at(rec, info_cutoff_h)
    ex = extras if extras is not None else FitExtras()
    pk_dt = ex.pk_dt_h if extras is not None else 0.5
    s_cysc = PRIORS.s_cysc if ex.s_cysc is None else float(ex.s_cysc)

    def _mid(arr: Optional[np.ndarray]):
        """Extra clearance at the midpoints of the 1-h biomarker steps (0.0 when there is none)."""
        return 0.0 if arr is None else 0.5 * (np.asarray(arr, dtype=np.float64)[:-1] + np.asarray(arr, dtype=np.float64)[1:])

    cl_x_cr_mid = _mid(ex.cl_extra_cr_1h)
    cl_x_cys_mid = _mid(ex.cl_extra_cysc_1h)
    cl_x_cys_0 = 0.0 if ex.cl_extra_cysc_1h is None else float(ex.cl_extra_cysc_1h[0])
    h_end = rec.horizon_h
    knot_times = np.arange(0.0, h_end + 0.1, 12.0)
    if knot_times[-1] < h_end:
        knot_times = np.append(knot_times, float(h_end))
    n_knots = len(knot_times)
    t_1h = rec.t_grid_1h

    bsa_scale = rec.bsa_m2 / 1.73
    phi_tbw = PRIORS.phi_tbw_female if rec.is_female else PRIORS.phi_tbw_male
    g_cr_per_kg = PRIORS.g_cr_female_mg_kg_h if rec.is_female else PRIORS.g_cr_male_mg_kg_h

    v_cr = phi_tbw * rec.weight_kg + PRIORS.gamma_fb_cr * rec.cfb_1h_L
    v_cys = PRIORS.phi_ecw * rec.weight_kg + PRIORS.gamma_fb_cysc * rec.cfb_1h_L
    v_cr_mid = 0.5 * (v_cr[:-1] + v_cr[1:])
    v_cys_mid = 0.5 * (v_cys[:-1] + v_cys[1:])
    pip_mid = 0.5 * (rec.piptazo_1h[:-1] + rec.piptazo_1h[1:])
    fu_1h = fu_vancomycin(rec.alb_1h_g_L)

    if rec.muscle_ratio_obs is not None:
        g_cr_prior_base = (
            pop.g_cr_cohort_scale * g_cr_per_kg * rec.weight_kg * (rec.muscle_ratio_obs ** 0.85)
        )
        sd_eta_g = EST.sd_eta_g_cr_with_muscle
    else:
        g_cr_prior_base = pop.g_cr_cohort_scale * g_cr_per_kg * rec.weight_kg
        sd_eta_g = EST.sd_eta_g_cr_no_muscle
    g_cr_prior_base = g_cr_prior_base * ex.g_cr_prior_mult

    g_cys_base = PRIORS.g_cysc_ref_mg_h_173 * bsa_scale
    ster_mult_1h = np.asarray(steroid_cysc_multiplier(rec.steroid_1h_pred_eq), dtype=np.float64)
    ster_mult_mid = 0.5 * (ster_mult_1h[:-1] + ster_mult_1h[1:])
    cl_nr_cys_base = PRIORS.cl_nr_cysc_ref_L_h_173 * bsa_scale

    t_mid_1h = np.arange(h_end, dtype=np.float64) + 0.5
    sep_shape_mid = 1.0 - np.exp(-PRIORS.k_sep_h * t_mid_1h)

    has_scr = len(rec.scr_t) > 0
    has_cys = len(rec.cysc_t) > 0
    has_ucr = len(rec.ucr_windows) > 0
    scr0_ref = float(rec.scr_mg_L[0]) if has_scr else 7.0
    cys0_ref = float(rec.cysc_mg_L[0]) if (has_cys and rec.cysc_t[0] <= 6.0) else None

    d1_mask = rec.vanc_t <= tdm_cutoff_h + 1e-6
    tdm_d1_t = rec.vanc_t[d1_mask]
    tdm_d1_obs = rec.vanc_mg_L[d1_mask]
    active_tdm = use_day1_tdm and (len(tdm_d1_t) > 0)
    tdm_max_h = int(math.ceil(float(np.max(tdm_d1_t)))) if active_tdm else 24

    n_base = n_knots + 7
    n_dim = n_base + (3 if active_tdm else 0)
    # Sensitivity analysis: the AR(1) process reverts to a latent level of the patient's own,
    # carried as one extra element at the end of z
    own_level = EST.gfr_revert_to == "patient"
    idx_level = n_dim if own_level else -1
    n_dim += 1 if own_level else 0

    log_gfr_prior_mean = (
        math.log(PRIORS.gfr_ref_L_h_173 * bsa_scale) if ex.log_gfr_prior_mean is None else float(ex.log_gfr_prior_mean)
    )
    rho_ar = EST.rho_gfr
    omega_ar = pop.omega_gfr * ex.omega_mult
    sd_stationary = omega_ar / math.sqrt(1.0 - rho_ar ** 2)
    sigma_cr = EST.sigma_log_scr
    sigma_cys = EST.sigma_log_cysc
    sd_eps0_cys = EST.sd_eps0_cys_observed if cys0_ref is not None else EST.sd_eps0_cys_unobserved

    def forward_bio(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lg = np.clip(z[:n_knots], math.log(0.20), math.log(18.0))
        gfr_1h = np.exp(np.interp(t_1h, knot_times, lg))
        gfr_mid = 0.5 * (gfr_1h[:-1] + gfr_1h[1:])

        eta_g = float(z[n_knots])
        delta_sep = 0.45 / (1.0 + math.exp(-max(min(float(z[n_knots + 1]), 10.0), -10.0)))
        eta_sec = float(z[n_knots + 2])
        eta_cys = float(z[n_knots + 3])
        eta_nr_cys = float(z[n_knots + 4])
        eps0_cr = float(z[n_knots + 5])
        eps0_cys = float(z[n_knots + 6])

        g_cr_0 = g_cr_prior_base * math.exp(eta_g)
        g_cr_mid = g_cr_0 * (1.0 - delta_sep * sep_shape_mid)
        f_sec_mid = cr_secretion_fraction(gfr_mid, rec.bsa_m2) * math.exp(eta_sec) * ex.f_sec_mult
        cl_sec_mid = gfr_mid * f_sec_mid * (1.0 - PRIORS.theta_block_piptazo * pip_mid)
        cl_cr_ren_mid = gfr_mid + cl_sec_mid
        k_cr_mid = (cl_cr_ren_mid + PRIORS.cl_nr_cr_L_h + cl_x_cr_mid) / v_cr_mid

        a_cr_0 = scr0_ref * math.exp(eps0_cr) * v_cr[0]
        a_cr = integrate_1comp_exact(a_cr_0, g_cr_mid, k_cr_mid, dt_h=1.0)
        c_cr = a_cr / v_cr

        c_cr_mid = 0.5 * (c_cr[:-1] + c_cr[1:])
        ucr_flux = cl_cr_ren_mid * c_cr_mid
        ucr_pred = np.array([
            float(np.sum(ucr_flux[int(math.floor(t1)) : int(math.ceil(t2))]))
            for t1, t2 in rec.ucr_windows
        ], dtype=np.float64) if has_ucr else np.array([], dtype=np.float64)

        g_cys_mid = g_cys_base * math.exp(eta_cys) * ster_mult_mid
        cl_nr_cys = cl_nr_cys_base * math.exp(eta_nr_cys)
        k_cys_mid = (s_cysc * gfr_mid + cl_nr_cys + cl_x_cys_mid) / v_cys_mid
        if cys0_ref is not None:
            a_cys_0 = cys0_ref * math.exp(eps0_cys) * v_cys[0]
        else:
            a_cys_0 = (g_cys_base * math.exp(eta_cys) / (s_cysc * gfr_1h[0] + cl_nr_cys + cl_x_cys_0)) * v_cys[0] * math.exp(eps0_cys)
        a_cys = integrate_1comp_exact(a_cys_0, g_cys_mid, k_cys_mid, dt_h=1.0)
        c_cys = a_cys / v_cys

        return gfr_1h, c_cr, c_cys, ucr_pred

    def residual_vec(z: np.ndarray) -> np.ndarray:
        gfr_1h, c_cr, c_cys, ucr_pred = forward_bio(z)
        res = []
        if has_scr:
            c_cr_pred = np.interp(rec.scr_t, t_1h, c_cr)
            res.append((np.log(rec.scr_mg_L) - np.log(np.maximum(c_cr_pred, 1e-6))) / sigma_cr)
        if has_cys:
            c_cys_pred = np.interp(rec.cysc_t, t_1h, c_cys)
            res.append((np.log(rec.cysc_mg_L) - np.log(np.maximum(c_cys_pred, 1e-6))) / sigma_cys)
        if has_ucr:
            res.append((np.log(rec.ucr_mg) - np.log(np.maximum(ucr_pred, 1e-6))) / rec.ucr_sigma)

        if active_tdm:
            eta_kappa = float(z[n_base])
            eta_v1 = float(z[n_base + 1])
            eta_v2 = float(z[n_base + 2])
            cl_1h = vancomycin_cl(gfr_1h, fu_1h, rec.weight_kg, pop.kappa_tub * math.exp(eta_kappa))
            c_05 = _propagate_vanc_record(rec, cl_1h, pop, eta_v1, eta_v2, max_h=tdm_max_h, extras=extras)
            c_pred = _interp_vanc_at_times(c_05, tdm_d1_t, pk_dt)
            res.append((tdm_d1_obs - c_pred) / EST.vanc_sd(c_pred))

        lg = z[:n_knots]
        if own_level:
            # First knot from the stationary distribution around the patient's level; the level
            # from the population prior
            level = z[idx_level]
            r_g0 = (lg[0] - level) / sd_stationary
        else:
            level = log_gfr_prior_mean
            r_g0 = (lg[0] - log_gfr_prior_mean) / EST.sd_log_gfr0
        r_ar = ((lg[1:] - level) - rho_ar * (lg[:-1] - level)) / omega_ar
        z_sep_prior = EST.z_delta_sep_prior
        r_p = np.array([
            r_g0,
            z[n_knots] / sd_eta_g,
            (z[n_knots + 1] - z_sep_prior) / EST.sd_logit_delta_sep,
            z[n_knots + 2] / EST.sd_eta_sec,
            z[n_knots + 3] / EST.sd_eta_cysc,
            z[n_knots + 4] / EST.sd_eta_nr_cysc,
            z[n_knots + 5] / EST.sd_eps0_cr,
            z[n_knots + 6] / sd_eps0_cys,
        ])
        res.append(r_ar)
        res.append(r_p)
        if active_tdm:
            res.append(np.array([
                z[n_base] / EST.sd_eta_kappa, z[n_base + 1] / EST.sd_eta_v1, z[n_base + 2] / EST.sd_eta_v2
            ]))
        if own_level:
            res.append(np.array([(z[idx_level] - log_gfr_prior_mean) / EST.sd_log_gfr0]))
        return np.concatenate(res)

    if cys0_ref is not None:
        gfr_init = max(0.4, (g_cys_base / max(cys0_ref, 0.3)) - cl_nr_cys_base)
    else:
        gfr_init = max(0.4, (g_cr_prior_base / max(scr0_ref, 2.0)) / (1.0 + PRIORS.f_sec_0))
    if extras is not None and (ex.cl_extra_cysc_1h is not None or ex.log_gfr_prior_mean is not None):
        # With extracorporeal clearance or a stratum-specific centre, start from that centre: the
        # biomarker-implied clearance above would count the dialyser as kidney function.
        gfr_init = math.exp(log_gfr_prior_mean)

    z0 = np.zeros(n_dim, dtype=np.float64)
    z0[:n_knots] = math.log(np.clip(gfr_init, 0.4, 14.0))
    z0[n_knots + 1] = EST.z_delta_sep_prior
    if own_level:
        z0[idx_level] = z0[0]
    if z_init is not None and len(z_init) == n_dim:
        z0 = np.asarray(z_init, dtype=np.float64).copy()

    lb = np.array(
        [-1.5] * n_knots + [-1.2, -4.0, -1.2, -0.8, -1.0, -0.35, -0.6]
        + ([-0.8, -0.9, -0.9] if active_tdm else []) + ([-1.5] if own_level else [])
    )
    ub = np.array(
        [2.85] * n_knots + [1.2, 4.0, 1.2, 0.8, 1.0, 0.35, 0.6]
        + ([0.8, 0.9, 0.9] if active_tdm else []) + ([2.85] if own_level else [])
    )

    z0 = np.clip(z0, lb + 1e-9, ub - 1e-9)
    opt = least_squares(
        residual_vec, z0, bounds=(lb, ub), method="trf", ftol=tol, xtol=tol, gtol=tol,
        max_nfev=60 if tol >= 1e-6 else 200,
    )
    z_map = opt.x
    gfr_1h, c_cr, c_cys, ucr_pred = forward_bio(z_map)

    # Pure biomarker observation + prior negative log-likelihood (used to identify g_cr_cohort_scale & omega_gfr)
    bio_r = []
    if has_scr:
        c_cr_p = np.interp(rec.scr_t, t_1h, c_cr)
        bio_r.append((np.log(rec.scr_mg_L) - np.log(np.maximum(c_cr_p, 1e-6))) / sigma_cr)
    if has_cys:
        c_cys_p = np.interp(rec.cysc_t, t_1h, c_cys)
        bio_r.append((np.log(rec.cysc_mg_L) - np.log(np.maximum(c_cys_p, 1e-6))) / sigma_cys)
    if has_ucr:
        bio_r.append((np.log(rec.ucr_mg) - np.log(np.maximum(ucr_pred, 1e-6))) / rec.ucr_sigma)
    # Include random-effect regularization terms (with log-det scaling for omega_gfr)
    lg = z_map[:n_knots]
    level_map = float(z_map[idx_level]) if own_level else log_gfr_prior_mean
    ar_innov = (lg[1:] - level_map) - rho_ar * (lg[:-1] - level_map)
    bio_nll = 0.5 * float(np.sum(np.concatenate(bio_r) ** 2)) if bio_r else 0.0
    bio_nll += 0.5 * float(np.sum((ar_innov / omega_ar) ** 2)) + (n_knots - 1) * math.log(omega_ar)
    bio_nll += 0.5 * float(
        (z_map[n_knots] / sd_eta_g) ** 2 + (z_map[n_knots + 2] / EST.sd_eta_sec) ** 2
        + (z_map[n_knots + 3] / EST.sd_eta_cysc) ** 2
    )

    eta_kappa = float(z_map[n_base]) if active_tdm else 0.0
    eta_v1 = float(z_map[n_base + 1]) if active_tdm else 0.0
    eta_v2 = float(z_map[n_base + 2]) if active_tdm else 0.0
    cl_1h = vancomycin_cl(gfr_1h, fu_1h, rec.weight_kg, pop.kappa_tub * math.exp(eta_kappa))
    c_05 = _propagate_vanc_record(rec, cl_1h, pop, eta_v1, eta_v2, max_h=h_end, extras=extras)
    vanc_pred = _interp_vanc_at_times(c_05, rec.vanc_t, pk_dt)

    # Laplace (Gauss-Newton) posterior covariance of the latent states
    H = opt.jac.T @ opt.jac + 1e-6 * np.eye(n_dim)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    gfr_log_sd = np.sqrt(np.maximum(np.diag(cov)[:n_knots], 1e-8)) if compute_laplace else None

    # E-step for omega_gfr: E[sum innov^2] = sum innov_MAP^2 + trace(A C A'), where A maps the
    # knots to AR(1) innovations and C is their posterior covariance. Using innov_MAP^2 alone
    # under-states the variance because the MAP states are themselves shrunk by omega.
    A = np.zeros((n_knots - 1, n_knots))
    A[np.arange(n_knots - 1), np.arange(1, n_knots)] = 1.0
    A[np.arange(n_knots - 1), np.arange(n_knots - 1)] = -rho_ar
    ar_innov_sq_expected = float(np.sum(ar_innov ** 2) + np.trace(A @ cov[:n_knots, :n_knots] @ A.T))

    # Laplace marginal likelihood: integral of exp(-0.5 |r(z)|^2) dz ~ exp(-0.5 |r_hat|^2) / sqrt(det J'J),
    # plus the normalising terms that depend on population parameters or on the prediction
    # (AR(1) scale omega; the concentration-dependent vancomycin SD).
    _, logdet_h = np.linalg.slogdet(opt.jac.T @ opt.jac + 1e-9 * np.eye(n_dim))
    # With the patient's own level, the first knot's prior scale also depends on omega
    n_omega_terms = n_knots if own_level else n_knots - 1
    marg_nll = float(opt.cost) + n_omega_terms * math.log(omega_ar) + 0.5 * float(logdet_h)
    if active_tdm:
        c_fit = _interp_vanc_at_times(
            _propagate_vanc_record(rec, cl_1h, pop, eta_v1, eta_v2, max_h=tdm_max_h, extras=extras), tdm_d1_t, pk_dt
        )
        marg_nll += float(np.sum(np.log(EST.vanc_sd(c_fit))))

    return ClinicalFitResult(
        patient_id=rec.patient_id,
        method="Module1b_TDM" if active_tdm else "Module1a_PreTDM",
        gfr_1h_L_h=gfr_1h,
        cl_1h_L_h=cl_1h,
        vanc_pred_mg_L=vanc_pred,
        vanc_obs_mg_L=rec.vanc_mg_L.copy(),
        vanc_t=rec.vanc_t.copy(),
        biomarker_nll=bio_nll,
        ar_innov_sq_sum=float(np.sum(ar_innov ** 2)),
        ar_innov_sq_expected=ar_innov_sq_expected,
        z_map=z_map.copy(),
        laplace_marginal_nll=marg_nll,
        scr_obs_mg_L=rec.scr_mg_L.copy(),
        scr_fit_mg_L=np.interp(rec.scr_t, t_1h, c_cr) if has_scr else np.zeros(0),
        cysc_obs_mg_L=rec.cysc_mg_L.copy(),
        cysc_fit_mg_L=np.interp(rec.cysc_t, t_1h, c_cys) if has_cys else np.zeros(0),
        n_ar_innov=int(len(ar_innov)),
        gfr_log_sd_knots=gfr_log_sd,
        gfr_log_cov_knots=cov[:n_knots, :n_knots].copy() if compute_laplace else None,
        z_cov=cov.copy() if compute_laplace else None,
        converged=bool(opt.success),
        g_cr_0_mg_h=float(g_cr_prior_base * math.exp(float(z_map[n_knots]))),
        eta_pk=(eta_kappa, eta_v1, eta_v2),
        scr_1h_mg_L=c_cr,
        cysc_1h_mg_L=c_cys,
    )


def is_nonstationary(rec: PatientRecord, pop: PopCalibrationParams, threshold: float = 0.25) -> bool:
    """Operational definition of "non-stationary renal function" for a real patient (spec 7.2):
    the individually estimated vancomycin clearance (posthoc fit using ALL of the patient's data)
    changes by at least 25% between Day 1 and Days 4-5. Used only to define the subgroup in which
    Hypothesis 1b is evaluated, never to make a prediction."""
    fit = fit_patient_record(rec, pop, use_day1_tdm=True, tdm_cutoff_h=float("inf"))
    cl = fit.cl_1h_L_h
    if len(cl) < 97:
        return False
    cl_d1 = float(np.mean(cl[:25]))
    cl_late = float(np.mean(cl[72 : min(len(cl), 121)]))
    return abs(cl_late - cl_d1) / max(cl_d1, 0.2) >= threshold


def _hyperprior_penalty(pop: PopCalibrationParams) -> float:
    """Gaussian log-space hyperprior penalty keeping N~35 calibration anchored to literature."""
    pen = 0.0
    for k, sd in HYPERPRIOR_LOG_SD.items():
        val = getattr(pop, k)
        ref = getattr(PRIOR_POP, k)
        pen += 0.5 * ((math.log(val) - math.log(ref)) / sd) ** 2
    return pen


def _vanc_nll_from_preds(preds: List[Tuple[np.ndarray, np.ndarray]]) -> float:
    """Normal-with-proportional-error NLL across training vancomycin observations.

    The residual SD here (12% + 0.5 mg/L) is deliberately wider than the assay-only SD used
    inside a patient's own fit (7% + 0.3 mg/L): population-stage predictions carry no
    individual PK random effects, so their residual also contains between-patient PK
    variability that renal state does not explain. The value is hand-set, not estimated.
    """
    nll = 0.0
    for y_obs, y_pred in preds:
        if len(y_obs) == 0:
            continue
        sd = np.sqrt((0.12 * np.maximum(y_pred, 1.0)) ** 2 + 0.50 ** 2)
        nll += float(np.sum(0.5 * ((y_obs - y_pred) / sd) ** 2 + np.log(sd)))
    return nll


POP_PARAM_NAMES = ("kappa_tub", "v1_70", "v2_70", "q_70", "omega_gfr", "g_cr_cohort_scale")
POP_PARAM_BOUNDS = {
    "kappa_tub": (0.65, 1.85),
    "v1_70": (15.0, 80.0),
    "v2_70": (18.0, 110.0),
    "q_70": (1.0, 10.0),
    "omega_gfr": (0.10, 0.60),
    "g_cr_cohort_scale": (0.65, 1.45),
}


def population_laplace_objective(
    records: List[PatientRecord],
    pop: PopCalibrationParams,
    warm: Optional[List[Optional[np.ndarray]]] = None,
    tol: float = 1e-8,
) -> Tuple[float, List[np.ndarray]]:
    """-log marginal likelihood of the cohort (Laplace) + hyperprior penalty, and the MAP states.

    Each patient's biomarkers AND full vancomycin profile are fitted jointly with individual
    random effects (latent GFR knots, creatinine generation, secretion, cystatin C kinetics,
    kappa, V1, V2); those are then integrated out by Laplace's method. This is the objective a
    FOCE/Laplace mixed-effects fit optimises, unlike the two-stage fit, which plugs MAP states in.
    """
    total = _hyperprior_penalty(pop)
    states: List[np.ndarray] = []
    for i, rec in enumerate(records):
        fit = fit_patient_record(
            rec, pop, use_day1_tdm=True, tdm_cutoff_h=float("inf"),
            z_init=None if warm is None else warm[i], tol=tol,
        )
        total += fit.laplace_marginal_nll
        states.append(fit.z_map)
    return float(total), states


def calibrate_population_params_laplace(
    train_records: List[PatientRecord],
    max_iter: int = 40,
    verbose: bool = False,
    start: Optional[PopCalibrationParams] = None,
) -> PopCalibrationParams:
    """Laplace marginal-likelihood (FOCE-type) estimate of the 6 population parameters.

    Quasi-Newton on the log parameters with forward finite differences; every objective
    evaluation re-fits each patient from the previous MAP states (warm start) to a tight
    tolerance so that the outer objective is smooth enough to difference. The objective is
    scaled so that the first quasi-Newton step is a few percent, not a jump to the bounds,
    and the search stops once an iteration improves the objective by less than 0.01 log-
    likelihood units (far below anything the data can resolve).
    """
    lo = np.log([POP_PARAM_BOUNDS[k][0] for k in POP_PARAM_NAMES])
    hi = np.log([POP_PARAM_BOUNDS[k][1] for k in POP_PARAM_NAMES])
    x0 = np.clip(np.log([getattr(start or PRIOR_POP, k) for k in POP_PARAM_NAMES]), lo, hi)
    warm: List[Optional[np.ndarray]] = [None] * len(train_records)
    n_eval = 0

    def _pop(x: np.ndarray) -> PopCalibrationParams:
        return PopCalibrationParams(**{k: float(math.exp(v)) for k, v in zip(POP_PARAM_NAMES, x)})

    def _f(x: np.ndarray, update_warm: bool = False) -> float:
        nonlocal warm, n_eval
        val, states = population_laplace_objective(train_records, _pop(np.clip(x, lo, hi)), warm)
        n_eval += 1
        if update_warm:
            warm = states
        return val

    scale = 1.0 / (10.0 * max(len(train_records), 1))
    history: List[float] = []

    def _f_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        f0 = _f(x, update_warm=True)
        g = np.zeros_like(x)
        h = 0.01  # 1% steps: large against inner-solver noise, small against curvature
        for j in range(len(x)):
            xp = x.copy()
            step = h if x[j] + h <= hi[j] else -h
            xp[j] = x[j] + step
            g[j] = (_f(xp) - f0) / step
        if verbose:
            print(f"    Laplace objective {f0:.3f} after {n_eval} evaluations: "
                  + ", ".join(f"{k}={math.exp(v):.3f}" for k, v in zip(POP_PARAM_NAMES, x)), flush=True)
        return f0 * scale, g * scale

    class _Converged(Exception):
        pass

    best = {"x": x0.copy()}

    def _callback(xk: np.ndarray) -> None:
        best["x"] = xk.copy()
        history.append(_f(xk))
        if len(history) >= 2 and history[-2] - history[-1] < 0.01:
            raise _Converged

    try:
        res = minimize(
            _f_and_grad, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), callback=_callback,
            options={"maxiter": max_iter, "ftol": 1e-9, "gtol": 1e-6, "maxls": 12},
        )
        best["x"] = res.x
    except _Converged:
        pass
    return _pop(np.clip(best["x"], lo, hi))


def laplace_parameter_rse(
    records: List[PatientRecord], pop: PopCalibrationParams, h: float = 0.03
) -> Dict[str, float]:
    """Approximate relative standard error (%) of each population parameter.

    Inverse of the finite-difference Hessian of the Laplace objective (which includes the
    hyperprior) in log-parameter space, so each value is a posterior SD on the log scale,
    i.e. approximately a coefficient of variation. NaN if the Hessian is not positive definite.
    """
    x0 = np.log([getattr(pop, k) for k in POP_PARAM_NAMES])
    n = len(x0)
    _, warm = population_laplace_objective(records, pop)

    def f(x: np.ndarray) -> float:
        cand = PopCalibrationParams(**{k: float(math.exp(v)) for k, v in zip(POP_PARAM_NAMES, x)})
        return population_laplace_objective(records, cand, warm)[0]

    f0 = f(x0)
    fp = np.zeros(n)
    fm = np.zeros(n)
    for i in range(n):
        e = np.zeros(n); e[i] = h
        fp[i], fm[i] = f(x0 + e), f(x0 - e)
    hess = np.zeros((n, n))
    for i in range(n):
        hess[i, i] = (fp[i] - 2.0 * f0 + fm[i]) / (h * h)
        for j in range(i + 1, n):
            e = np.zeros(n); e[i] = h; e[j] = h
            fpp = f(x0 + e)
            hess[i, j] = hess[j, i] = (fpp - fp[i] - fp[j] + f0) / (h * h)
    try:
        cov = np.linalg.inv(hess)
        if np.any(np.diag(cov) <= 0.0) or np.any(np.linalg.eigvalsh(hess) <= 0.0):
            raise np.linalg.LinAlgError
        return {k: float(math.sqrt(cov[i, i]) * 100.0) for i, k in enumerate(POP_PARAM_NAMES)}
    except np.linalg.LinAlgError:
        return {k: float("nan") for k in POP_PARAM_NAMES}


def _calibration_job(
    records: List[PatientRecord],
    method: str,
    with_rse: bool,
    setting: Optional[Dict[str, object]] = None,
    start: Optional[PopCalibrationParams] = None,
) -> Tuple[PopCalibrationParams, Dict[str, float]]:
    with estimator_setting(**(setting or {})):
        if method == "laplace" and start is not None:
            pop = calibrate_population_params_laplace(records, start=start)
        else:
            pop = calibrate_population_params(records, method=method)
        rse = laplace_parameter_rse(records, pop) if (with_rse and method == "laplace") else {}
    return pop, rse


def calibrate_population_params(
    train_records: List[PatientRecord],
    n_alternating_cycles: int = 2,
    method: str = "laplace",
) -> PopCalibrationParams:
    """Calibrate the 6 global parameters.

    method="laplace": marginal-likelihood fit (see calibrate_population_params_laplace); the
    estimator to use. method="two_stage": the original penalised conditional-mode fit below,
    kept as a fast cross-check; it is biased for V2, Q and the variance parameter.

    Two-stage procedure:

      - Stage A optimizes 4 PK backbone parameters (kappa_tub, V1_70, V2_70, Q_70) given each
        training patient's biomarker-only GFR(t).
      - Stage B1 updates omega_gfr by a Laplace-EM M-step.
      - Stage B2 optimizes g_cr_cohort_scale on biomarker NLL + pre-TDM vancomycin NLL.
    See the module docstring for what this estimator can and cannot recover.
    """
    if method == "laplace":
        return calibrate_population_params_laplace(train_records)
    if method != "two_stage":
        raise ValueError(f"Unknown calibration method {method!r}; use 'laplace' or 'two_stage'.")
    pop = PopCalibrationParams()
    fu_cache = [fu_vancomycin(r.alb_1h_g_L) for r in train_records]

    def fit_stage_a(gfr_list: List[np.ndarray], cur_pop: PopCalibrationParams) -> PopCalibrationParams:
        x0 = np.log([cur_pop.kappa_tub, cur_pop.v1_70, cur_pop.v2_70, cur_pop.q_70])
        bounds = [
            (math.log(0.65), math.log(1.85)),
            (math.log(15.0), math.log(80.0)),
            (math.log(18.0), math.log(110.0)),
            (math.log(1.0), math.log(10.0)),
        ]

        def obj_pk(x: np.ndarray) -> float:
            cand = PopCalibrationParams(
                kappa_tub=math.exp(float(x[0])),
                v1_70=math.exp(float(x[1])),
                v2_70=math.exp(float(x[2])),
                q_70=math.exp(float(x[3])),
                omega_gfr=cur_pop.omega_gfr,
                g_cr_cohort_scale=cur_pop.g_cr_cohort_scale,
            )
            pairs = []
            for rec, gfr_1h, fu_1h in zip(train_records, gfr_list, fu_cache):
                if len(rec.vanc_t) == 0:
                    continue
                cl_1h = vancomycin_cl(gfr_1h, fu_1h, rec.weight_kg, cand.kappa_tub)
                c_05 = _propagate_vanc_record(rec, cl_1h, cand)
                c_pred = _interp_vanc_at_times(c_05, rec.vanc_t)
                pairs.append((rec.vanc_mg_L, c_pred))
            return _vanc_nll_from_preds(pairs) + _hyperprior_penalty(cand)

        res = minimize(obj_pk, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 45})
        return PopCalibrationParams(
            kappa_tub=math.exp(float(res.x[0])),
            v1_70=math.exp(float(res.x[1])),
            v2_70=math.exp(float(res.x[2])),
            q_70=math.exp(float(res.x[3])),
            omega_gfr=cur_pop.omega_gfr,
            g_cr_cohort_scale=cur_pop.g_cr_cohort_scale,
        )

    for _ in range(n_alternating_cycles):
        # Stage A: calibrate 4 PK parameters at current renal priors (~0.2s)
        fits = [fit_patient_record(r, pop, use_day1_tdm=False) for r in train_records]
        pop = fit_stage_a([f.gfr_1h_L_h for f in fits], pop)

        # Stage B1: Laplace-EM M-step for omega_gfr from the EXPECTED squared AR(1) innovations
        ss_ar = sum(f.ar_innov_sq_expected for f in fits)
        n_ar = max(sum(f.n_ar_innov for f in fits), 1)
        # Minimize 0.5*ss_ar/w^2 + n_ar*log(w) + 0.5*((log(w)-log(w0))/sd_w)^2 in 1D
        def _obj_omega(lw: float) -> float:
            w = math.exp(lw)
            return (
                0.5 * ss_ar / (w * w)
                + n_ar * lw
                + 0.5 * ((lw - math.log(PRIOR_POP.omega_gfr)) / HYPERPRIOR_LOG_SD["omega_gfr"]) ** 2
            )
        opt_w = minimize_scalar(_obj_omega, bounds=(math.log(0.12), math.log(0.55)), method="bounded")
        om_new = math.exp(float(opt_w.x))

        # Stage B2: Exact 1D bounded Brent search for g_cr_cohort_scale (~7 evals -> ~3s)
        def _obj_gcr(lg_scale: float) -> float:
            cand = PopCalibrationParams(
                kappa_tub=pop.kappa_tub,
                v1_70=pop.v1_70,
                v2_70=pop.v2_70,
                q_70=pop.q_70,
                omega_gfr=om_new,
                g_cr_cohort_scale=math.exp(lg_scale),
            )
            bio_sum = 0.0
            pairs = []
            for rec in train_records:
                f = fit_patient_record(rec, cand, use_day1_tdm=False)
                bio_sum += f.biomarker_nll
                pairs.append((rec.vanc_mg_L, f.vanc_pred_mg_L))
            return bio_sum + _vanc_nll_from_preds(pairs) + _hyperprior_penalty(cand)

        opt_g = minimize_scalar(
            _obj_gcr,
            bounds=(math.log(0.65), math.log(1.45)),
            method="bounded",
            options={"maxiter": 8, "xatol": 1e-2},
        )
        pop = PopCalibrationParams(
            kappa_tub=pop.kappa_tub,
            v1_70=pop.v1_70,
            v2_70=pop.v2_70,
            q_70=pop.q_70,
            omega_gfr=om_new,
            g_cr_cohort_scale=math.exp(float(opt_g.x)),
        )

    # Final Stage A polish at converged renal priors
    fits_final = [fit_patient_record(r, pop, use_day1_tdm=False) for r in train_records]
    pop = fit_stage_a([f.gfr_1h_L_h for f in fits_final], pop)
    return pop


# ---------------------------------------------------------------------------
# Fair Clinical Comparators on PatientRecord (Tiers 1, 2, 4)
# ---------------------------------------------------------------------------
def run_record_comparators(
    rec: PatientRecord,
    pop_for_tdm: PopCalibrationParams,
) -> Dict[str, ClinicalFitResult]:
    t_1h = rec.t_grid_1h
    fu_ref = np.full(len(t_1h), float(fu_vancomycin(30.0)), dtype=np.float64)

    scr_mg_dL_1h = np.interp(t_1h, rec.scr_t, rec.scr_mg_L / 10.0) if len(rec.scr_t) else np.full(len(t_1h), 0.8)
    gfr_cg = np.array([
        cockcroft_gault_L_h(s, rec.age_yr, rec.weight_kg, rec.is_female) / (1.0 + PRIORS.f_sec_0)
        for s in scr_mg_dL_1h
    ])
    gfr_ckd_cr = np.array([
        ckd_epi_2021_cr_L_h(s, rec.age_yr, rec.is_female, rec.bsa_m2) for s in scr_mg_dL_1h
    ])
    gfr_ekfc = np.array([
        ekfc_indian_cr_L_h(s, rec.age_yr, rec.is_female, rec.bsa_m2) for s in scr_mg_dL_1h
    ])
    if len(rec.cysc_t) > 0:
        cys_1h = np.interp(t_1h, rec.cysc_t, rec.cysc_mg_L)
        gfr_crcys = np.array([
            ckd_epi_2021_cr_cysc_L_h(s, c, rec.age_yr, rec.is_female, rec.bsa_m2)
            for s, c in zip(scr_mg_dL_1h, cys_1h)
        ])
    else:
        gfr_crcys = gfr_ckd_cr.copy()

    def _eval_gfr(name: str, gfr_1h: np.ndarray, pop_use: PopCalibrationParams) -> ClinicalFitResult:
        cl_1h = vancomycin_cl(gfr_1h, fu_ref, rec.weight_kg, pop_use.kappa_tub)
        c_05 = _propagate_vanc_record(rec, cl_1h, pop_use)
        return ClinicalFitResult(
            patient_id=rec.patient_id,
            method=name,
            gfr_1h_L_h=gfr_1h,
            cl_1h_L_h=cl_1h,
            vanc_pred_mg_L=_interp_vanc_at_times(c_05, rec.vanc_t),
            vanc_obs_mg_L=rec.vanc_mg_L.copy(),
            vanc_t=rec.vanc_t.copy(),
        )

    # Tier 3a: kinetic eGFR (Chen 2013) between consecutive creatinine measurements
    gfr_keg = gfr_ckd_cr.copy()
    if len(rec.scr_t) >= 2:
        scr_dl = rec.scr_mg_L / 10.0
        base_egfr = float(ckd_epi_2021_cr_L_h(scr_dl[0], rec.age_yr, rec.is_female, rec.bsa_m2))
        gfr_keg = np.full(len(t_1h), base_egfr)
        for j in range(1, len(rec.scr_t)):
            keg = kinetic_egfr_chen_L_h(
                scr_prev_mg_dL=float(scr_dl[j - 1]), scr_curr_mg_dL=float(scr_dl[j]),
                dt_h=float(rec.scr_t[j] - rec.scr_t[j - 1]), ss_scr_mg_dL=float(scr_dl[0]), ss_egfr_L_h=base_egfr,
                weight_kg=rec.weight_kg, is_female=rec.is_female,
            )
            gfr_keg[t_1h > rec.scr_t[j - 1]] = keg

    out = {
        "Tier1a_CockcroftGault": _eval_gfr("Tier1a_CockcroftGault", gfr_cg, PRIOR_POP),
        "Tier1b_CKDEPI_Cr": _eval_gfr("Tier1b_CKDEPI_Cr", gfr_ckd_cr, PRIOR_POP),
        "Tier2a_CKDEPI_CrCysC": _eval_gfr("Tier2a_CKDEPI_CrCysC", gfr_crcys, PRIOR_POP),
        "Tier2b_EKFC_India": _eval_gfr("Tier2b_EKFC_India", gfr_ekfc, PRIOR_POP),
        "Tier2a_CKDEPI_CrCysC_CalPK": _eval_gfr("Tier2a_CKDEPI_CrCysC_CalPK", gfr_crcys, pop_for_tdm),
        "Tier3a_Kinetic_eGFR_CalPK": _eval_gfr("Tier3a_Kinetic_eGFR_CalPK", gfr_keg, pop_for_tdm),
    }
    # Tier 3c: creatinine-only dynamic model, given the same calibrated population parameters
    cr_only = fit_patient_record(strip_record_to_creatinine_only(rec), pop_for_tdm, use_day1_tdm=False)
    out["Tier3c_CrOnlyODE_CalPK"] = replace(cr_only, method="Tier3c_CrOnlyODE_CalPK")

    # Tier 4a/4b MAP-Bayesian Day-1 TDM (using calibrated PK backbone for maximum fairness!)
    d1_mask = rec.vanc_t <= DAY1_TDM_CUTOFF_H + 1e-6
    tdm_d1_t = rec.vanc_t[d1_mask]
    tdm_d1_obs = rec.vanc_mg_L[d1_mask]
    cl_d0 = float(vancomycin_cl(gfr_ckd_cr[0], fu_ref[0], rec.weight_kg, pop_for_tdm.kappa_tub))

    if len(tdm_d1_t) > 0:
        max_d1_h = int(math.ceil(float(np.max(tdm_d1_t))))

        def obj_t4(eta: np.ndarray) -> float:
            ecl, ev1, ev2 = float(eta[0]), float(eta[1]), float(eta[2])
            cl_1h = np.full(len(t_1h), cl_d0 * math.exp(ecl), dtype=np.float64)
            c_05 = _propagate_vanc_record(rec, cl_1h, pop_for_tdm, ev1, ev2, max_h=max_d1_h)
            cp = _interp_vanc_at_times(c_05, tdm_d1_t)
            ll = 0.5 * float(np.sum(((tdm_d1_obs - cp) / EST.vanc_sd(cp)) ** 2))
            lp = 0.5 * (
                (ecl / EST.tier4_sd_eta_cl) ** 2 + (ev1 / EST.tier4_sd_eta_v) ** 2 + (ev2 / EST.tier4_sd_eta_v) ** 2
            )
            return ll + lp

        opt4 = minimize(obj_t4, np.zeros(3), method="L-BFGS-B", bounds=[(-1.5, 1.5), (-1.0, 1.0), (-1.0, 1.0)])
        ecl, ev1, ev2 = float(opt4.x[0]), float(opt4.x[1]), float(opt4.x[2])
    else:
        ecl, ev1, ev2 = 0.0, 0.0, 0.0

    cl_static = np.full(len(t_1h), cl_d0 * math.exp(ecl), dtype=np.float64)
    c_05_s = _propagate_vanc_record(rec, cl_static, pop_for_tdm, ev1, ev2)
    out["Tier4a_MAP_StaticTDM"] = ClinicalFitResult(
        patient_id=rec.patient_id,
        method="Tier4a_MAP_StaticTDM",
        gfr_1h_L_h=np.full(len(t_1h), gfr_ckd_cr[0] * math.exp(ecl)),
        cl_1h_L_h=cl_static,
        vanc_pred_mg_L=_interp_vanc_at_times(c_05_s, rec.vanc_t),
        vanc_obs_mg_L=rec.vanc_mg_L.copy(),
        vanc_t=rec.vanc_t.copy(),
    )

    # Tier 4b real-time: at every hour, eGFR from the most recent creatinine already measured
    # (no interpolation toward a later, not-yet-available value)
    if len(rec.scr_t):
        last_idx = np.clip(np.searchsorted(rec.scr_t, t_1h, side="right") - 1, 0, len(rec.scr_t) - 1)
        gfr_ckd_rt = np.array([
            ckd_epi_2021_cr_L_h(rec.scr_mg_L[k] / 10.0, rec.age_yr, rec.is_female, rec.bsa_m2) for k in last_idx
        ])
    else:
        gfr_ckd_rt = gfr_ckd_cr.copy()
    cl_rt = cl_d0 * math.exp(ecl) * (
        vancomycin_cl(gfr_ckd_rt, fu_ref, rec.weight_kg, pop_for_tdm.kappa_tub) / max(cl_d0, 0.2)
    )
    c_05_rt = _propagate_vanc_record(rec, cl_rt, pop_for_tdm, ev1, ev2)
    out["Tier4b_MAP_SCrUpdatedTDM_RealTime"] = ClinicalFitResult(
        patient_id=rec.patient_id,
        method="Tier4b_MAP_SCrUpdatedTDM_RealTime",
        gfr_1h_L_h=gfr_ckd_rt * math.exp(ecl),
        cl_1h_L_h=cl_rt,
        vanc_pred_mg_L=_interp_vanc_at_times(c_05_rt, rec.vanc_t),
        vanc_obs_mg_L=rec.vanc_mg_L.copy(),
        vanc_t=rec.vanc_t.copy(),
    )

    # Tier 4b forecast: SCr measured after the cutoff is not available (last eGFR carried forward)
    gfr_ckd_fc = gfr_ckd_cr.copy()
    k_cut = int(min(FORECAST_CUTOFF_H, len(gfr_ckd_fc) - 1))
    if len(rec.scr_t) and np.any(rec.scr_t <= FORECAST_CUTOFF_H + 1e-6):
        scr_known = rec.scr_t <= FORECAST_CUTOFF_H + 1e-6
        scr_fc_1h = np.interp(t_1h, rec.scr_t[scr_known], rec.scr_mg_L[scr_known] / 10.0)
        gfr_ckd_fc = np.array([
            ckd_epi_2021_cr_L_h(sv, rec.age_yr, rec.is_female, rec.bsa_m2) for sv in scr_fc_1h
        ])
    gfr_ckd_fc[k_cut + 1 :] = gfr_ckd_fc[k_cut]
    cl_fc = cl_d0 * math.exp(ecl) * (
        vancomycin_cl(gfr_ckd_fc, fu_ref, rec.weight_kg, pop_for_tdm.kappa_tub) / max(cl_d0, 0.2)
    )
    c_05_f = _propagate_vanc_record(rec, cl_fc, pop_for_tdm, ev1, ev2)
    out["Tier4b_MAP_SCrUpdatedTDM_Forecast48h"] = ClinicalFitResult(
        patient_id=rec.patient_id,
        method="Tier4b_MAP_SCrUpdatedTDM_Forecast48h",
        gfr_1h_L_h=gfr_ckd_fc * math.exp(ecl),
        cl_1h_L_h=cl_fc,
        vanc_pred_mg_L=_interp_vanc_at_times(c_05_f, rec.vanc_t),
        vanc_obs_mg_L=rec.vanc_mg_L.copy(),
        vanc_t=rec.vanc_t.copy(),
    )

    cl_ratio = vancomycin_cl(gfr_ckd_cr, fu_ref, rec.weight_kg, pop_for_tdm.kappa_tub) / max(cl_d0, 0.2)
    cl_dyn = cl_d0 * math.exp(ecl) * cl_ratio
    c_05_d = _propagate_vanc_record(rec, cl_dyn, pop_for_tdm, ev1, ev2)
    out["Tier4b_MAP_SCrUpdatedTDM"] = ClinicalFitResult(
        patient_id=rec.patient_id,
        method="Tier4b_MAP_SCrUpdatedTDM",
        gfr_1h_L_h=gfr_ckd_cr * math.exp(ecl),
        cl_1h_L_h=cl_dyn,
        vanc_pred_mg_L=_interp_vanc_at_times(c_05_d, rec.vanc_t),
        vanc_obs_mg_L=rec.vanc_mg_L.copy(),
        vanc_t=rec.vanc_t.copy(),
    )
    return out


def _conc_metrics(results: List[ClinicalFitResult], min_t: float = 0.0) -> Dict[str, float]:
    yp, yo = [], []
    for r in results:
        mask = r.vanc_t >= min_t - 1e-6
        if np.any(mask):
            yp.append(r.vanc_pred_mg_L[mask])
            yo.append(r.vanc_obs_mg_L[mask])
    if not yp:
        return {"N_samples": 0, "MdPE_pct": np.nan, "MdAPE_pct": np.nan, "RMSE_mg_L": np.nan, "P20_pct": np.nan, "P30_pct": np.nan, "GMFE": np.nan}
    pred = np.concatenate(yp)
    obs = np.concatenate(yo)
    pe = (pred - obs) / np.maximum(obs, 1e-6) * 100.0
    ape = np.abs(pe)
    gmfe = float(np.exp(np.mean(np.abs(np.log(np.maximum(pred, 1e-6) / np.maximum(obs, 1e-6))))))
    return {
        "N_samples": int(len(obs)),
        "MdPE_pct": float(np.median(pe)),
        "MdAPE_pct": float(np.median(ape)),
        "RMSE_mg_L": float(np.sqrt(np.mean((pred - obs) ** 2))),
        "P20_pct": float(np.mean(ape <= 20.0) * 100.0),
        "P30_pct": float(np.mean(ape <= 30.0) * 100.0),
        "GMFE": gmfe,
    }


def _per_patient_ape(results: List[ClinicalFitResult], min_t: float = 0.0) -> List[np.ndarray]:
    out = []
    for r in results:
        mask = r.vanc_t >= min_t - 1e-6
        out.append(np.abs(r.vanc_pred_mg_L[mask] - r.vanc_obs_mg_L[mask]) / np.maximum(r.vanc_obs_mg_L[mask], 1e-6) * 100.0)
    return out


def _bootstrap_mdape(
    results: List[ClinicalFitResult],
    min_t: float = 0.0,
    reference: Optional[List[ClinicalFitResult]] = None,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> Tuple[float, float]:
    """95% CI of pooled MdAPE by resampling PATIENTS (samples within a patient are correlated).

    With `reference` (same patients, same order) returns the CI of MdAPE(reference) - MdAPE(results),
    i.e. positive = `results` is more accurate.
    """
    ape = _per_patient_ape(results, min_t)
    ape_ref = _per_patient_ape(reference, min_t) if reference is not None else None
    n = len(ape)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pooled = np.concatenate([ape[i] for i in idx])
        if len(pooled) == 0:
            continue
        if ape_ref is None:
            vals.append(np.median(pooled))
        else:
            vals.append(np.median(np.concatenate([ape_ref[i] for i in idx])) - np.median(pooled))
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


CV_METHODS = (
    "Tier1a_CockcroftGault",
    "Tier1b_CKDEPI_Cr",
    "Tier2a_CKDEPI_CrCysC",
    "Tier2b_EKFC_India",
    "Tier2a_CKDEPI_CrCysC_CalPK",
    "Tier3a_Kinetic_eGFR_CalPK",
    "Tier3c_CrOnlyODE_CalPK",
    "Module1a_Uncalibrated",
    "Module1a_Calibrated_CV",
    "Tier4a_MAP_StaticTDM",
    "Tier4b_MAP_SCrUpdatedTDM",
    "Module1b_Calibrated_CV_TDM",
    "Tier4b_MAP_SCrUpdatedTDM_Forecast48h",
    "Module1b_Calibrated_CV_TDM_Forecast48h",
    "Tier4b_MAP_SCrUpdatedTDM_RealTime",
    "Module1b_Calibrated_CV_TDM_RealTime",
)


# ---------- Secondary analyses of the analysis plan (section 7): descriptive, no decision ----------

DAY0_WINDOW_H = 24.0
MIN_PATIENTS_FOR_INTERVAL = 8      # below this a subgroup gets point estimates only


def _drop_late_cystatin_c(rec: PatientRecord) -> PatientRecord:
    keep = rec.cysc_t < DAY0_WINDOW_H
    return replace(rec, cysc_t=rec.cysc_t[keep], cysc_mg_L=rec.cysc_mg_L[keep])


def _drop_timed_urine(rec: PatientRecord) -> PatientRecord:
    return replace(rec, ucr_windows=[], ucr_mg=rec.ucr_mg[:0], ucr_sigma=rec.ucr_sigma[:0])


def _drop_muscle_proxy(rec: PatientRecord) -> PatientRecord:
    return replace(rec, muscle_ratio_obs=None)


def _drop_all_optional(rec: PatientRecord) -> PatientRecord:
    return _drop_muscle_proxy(_drop_timed_urine(_drop_late_cystatin_c(rec)))


MEASUREMENT_REMOVALS = {
    "Cystatin C after Day 0": _drop_late_cystatin_c,
    "Timed urine": _drop_timed_urine,
    "Muscle proxy": _drop_muscle_proxy,
    "All three": _drop_all_optional,
}


def _record_lost_data(full: PatientRecord, reduced: PatientRecord) -> bool:
    """Did the removal take anything away from this patient (i.e. had it been measured)?"""
    return (
        len(reduced.cysc_t) < len(full.cysc_t)
        or len(reduced.ucr_windows) < len(full.ucr_windows)
        or (full.muscle_ratio_obs is not None and reduced.muscle_ratio_obs is None)
    )


SUBGROUP_DISCORDANT = "Creatinine-cystatin C discordance (eGFRcr/eGFRcys >= 1.3 at baseline)"
SUBGROUP_ARC = "Augmented clearance (measured CrCl > 130 mL/min/1.73 m2, first timed urine)"
SUBGROUP_BLOCKER = "Secretion blocker co-therapy (piperacillin-tazobactam, TMP-SMX or cimetidine)"
SUBGROUP_STEROID = "Prednisolone or dexamethasone above 0.17 mg/kg/day prednisolone-equivalent"
SUBGROUP_LOW_ALB = "Albumin < 25 g/L at baseline"
SUBGROUPS = (SUBGROUP_DISCORDANT, SUBGROUP_ARC, SUBGROUP_BLOCKER, SUBGROUP_STEROID, SUBGROUP_LOW_ALB)


def measured_crcl_mL_min_173(rec: PatientRecord) -> Optional[float]:
    """Creatinine clearance from the first timed urine collection, normalised to 1.73 m2."""
    if not len(rec.ucr_windows) or not len(rec.scr_t):
        return None
    t1, t2 = rec.ucr_windows[0]
    scr_mid = float(np.interp(0.5 * (t1 + t2), rec.scr_t, rec.scr_mg_L))
    crcl_L_h = float(rec.ucr_mg[0]) / (max(t2 - t1, 1e-6) * max(scr_mid, 1e-6))
    return crcl_L_h * (1000.0 / 60.0) * (1.73 / rec.bsa_m2)


def classify_subgroups(rec: PatientRecord) -> Dict[str, Optional[bool]]:
    """Membership of the five pre-specified subgroups (spec section 7.3). None = cannot be classified.

    Uses only measurements and the drug chart, never a model output or a vancomycin level.
    The specification gives no dose for "high-dose corticosteroid"; the cut-off used is the
    dose above which the model itself adjusts cystatin C production (0.17 mg/kg/day), and only
    prednisolone and dexamethasone count, because those are the only corticosteroids for which
    the model applies that adjustment (module1/data_io.py).
    """
    out: Dict[str, Optional[bool]] = {}
    scr0 = rec.scr_mg_L[rec.scr_t < DAY0_WINDOW_H]
    cys0 = rec.cysc_mg_L[rec.cysc_t < DAY0_WINDOW_H]
    if len(scr0) and len(cys0):
        e_cr = ckd_epi_2021_cr_L_h(float(scr0[0]) / 10.0, rec.age_yr, rec.is_female, rec.bsa_m2)
        e_cys = ckd_epi_2012_cysc_L_h(float(cys0[0]), rec.age_yr, rec.is_female, rec.bsa_m2)
        out[SUBGROUP_DISCORDANT] = bool(e_cr / max(e_cys, 1e-6) >= 1.3)
    else:
        out[SUBGROUP_DISCORDANT] = None
    crcl = measured_crcl_mL_min_173(rec)
    out[SUBGROUP_ARC] = None if crcl is None else bool(crcl > 130.0)
    out[SUBGROUP_BLOCKER] = bool(np.any(rec.piptazo_1h > 0.0))
    out[SUBGROUP_STEROID] = bool(np.max(rec.steroid_1h_pred_eq) > PRIORS.d_pred_thr_mg_kg_d)
    out[SUBGROUP_LOW_ALB] = bool(rec.alb_1h_g_L[0] < 25.0) if rec.has_alb else None
    return out


_SUBGROUP_COMPARISONS = (
    ("Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)",
     "Module1a_Calibrated_CV", "Tier2a_CKDEPI_CrCysC_CalPK", 0.0),
    ("Days 3-5 in real time: Module 1b vs creatinine-updated TDM",
     "Module1b_Calibrated_CV_TDM_RealTime", "Tier4b_MAP_SCrUpdatedTDM_RealTime", FORECAST_CUTOFF_H),
)


def subgroup_accuracy_table(
    records_in_order: List[PatientRecord], cv_preds: Dict[str, List[ClinicalFitResult]]
) -> pd.DataFrame:
    """Out-of-sample accuracy inside each pre-specified subgroup (descriptive; no decision rests on it).

    records_in_order must be in the same order as the prediction lists. Intervals are given
    only for subgroups of at least MIN_PATIENTS_FOR_INTERVAL patients.
    """
    classes = [classify_subgroups(r) for r in records_in_order]
    groups: List[Tuple[str, List[int], int]] = [("All patients", list(range(len(classes))), 0)]
    for label in SUBGROUPS:
        groups.append((
            label,
            [i for i, c in enumerate(classes) if c[label] is True],
            sum(1 for c in classes if c[label] is None),
        ))
    rows = []
    for label, idx, n_unclassified in groups:
        for what, model, comp, min_t in _SUBGROUP_COMPARISONS:
            m_sub = [cv_preds[model][i] for i in idx]
            c_sub = [cv_preds[comp][i] for i in idx]
            mm, mc = _conc_metrics(m_sub, min_t), _conc_metrics(c_sub, min_t)
            lo = hi = float("nan")
            if len(idx) >= MIN_PATIENTS_FOR_INTERVAL and mm["N_samples"] > 0:
                lo, hi = _bootstrap_mdape(m_sub, min_t=min_t, reference=c_sub)
            rows.append({
                "Subgroup": label, "Comparison": what,
                "N_patients": len(idx), "N_unclassified": n_unclassified, "N_samples": mm["N_samples"],
                "Module1_MdAPE": mm["MdAPE_pct"], "Comparator_MdAPE": mc["MdAPE_pct"],
                "MdAPE_gain_pp": mc["MdAPE_pct"] - mm["MdAPE_pct"], "gain_lo": lo, "gain_hi": hi,
                "Module1_P20": mm["P20_pct"], "Comparator_P20": mc["P20_pct"],
            })
    return pd.DataFrame(rows)


def measurement_removal_table(
    cv_preds: Dict[str, List[ClinicalFitResult]],
    removal_preds: Dict[str, Dict[str, list]],
) -> pd.DataFrame:
    """Out-of-sample accuracy of Module 1 when an optional measurement is withheld from the
    patient being predicted (population parameters unchanged). Loss > 0 means the measurement
    helped. Patients who never had the measurement contribute a loss of exactly zero.
    """
    settings = (
        ("Before any level, all samples (Module 1a)", "Module1a_Calibrated_CV", "Module1a", 0.0),
        ("Days 3-5 in real time (Module 1b)", "Module1b_Calibrated_CV_TDM_RealTime", "Module1b_RealTime", FORECAST_CUTOFF_H),
    )
    rows = []
    for removed, block in removal_preds.items():
        for what, full_key, red_key, min_t in settings:
            full, red = cv_preds[full_key], block[red_key]
            mf, mr = _conc_metrics(full, min_t), _conc_metrics(red, min_t)
            lo, hi = _bootstrap_mdape(full, min_t=min_t, reference=red)
            rows.append({
                "Measurement_withheld": removed, "Setting": what,
                "N_patients_who_had_it": int(sum(block["had_it"])), "N_patients": len(full),
                "MdAPE_full_panel": mf["MdAPE_pct"], "MdAPE_without": mr["MdAPE_pct"],
                "MdAPE_loss_pp": mr["MdAPE_pct"] - mf["MdAPE_pct"], "loss_lo": lo, "loss_hi": hi,
                "P20_full_panel": mf["P20_pct"], "P20_without": mr["P20_pct"],
            })
    return pd.DataFrame(rows)


def evaluate_cv_gates(
    cv_preds: Dict[str, List[ClinicalFitResult]], nonstationary: List[bool]
) -> Tuple[List[GateResult], List[int]]:
    """Pre-specified gates (spec section 7) on concentrations, because a real cohort has no true AUC.

    Hypothesis 1b is evaluated only if at least MIN_PATIENTS_FOR_INTERVAL patients are non-stationary.
    """
    gates: List[GateResult] = [gate_from_patient_lists(
        "H1a (pre-TDM, all samples)", "Module1a_Calibrated_CV",
        _per_patient_ape(cv_preds["Module1a_Calibrated_CV"]),
        {c: _per_patient_ape(cv_preds[c]) for c in
         ("Tier2a_CKDEPI_CrCysC_CalPK", "Tier3a_Kinetic_eGFR_CalPK", "Tier3c_CrOnlyODE_CalPK")},
        rule="h1a",
    )]
    ns_idx = [i for i, flag in enumerate(nonstationary) if flag]
    if len(ns_idx) >= MIN_PATIENTS_FOR_INTERVAL:
        def _ns(m: str) -> List[np.ndarray]:
            ape = _per_patient_ape(cv_preds[m], FORECAST_CUTOFF_H)
            return [ape[i] for i in ns_idx]
        gates.append(gate_from_patient_lists(
            "H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)",
            "Module1b_Calibrated_CV_TDM_RealTime", _ns("Module1b_Calibrated_CV_TDM_RealTime"),
            {c: _ns(c) for c in ("Tier4a_MAP_StaticTDM", "Tier4b_MAP_SCrUpdatedTDM_RealTime")}, rule="h1b",
        ))
        gates.append(gate_from_patient_lists(
            "H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)", "Module1b_Calibrated_CV_TDM_Forecast48h",
            _ns("Module1b_Calibrated_CV_TDM_Forecast48h"),
            {c: _ns(c) for c in ("Tier4a_MAP_StaticTDM", "Tier4b_MAP_SCrUpdatedTDM_Forecast48h")}, rule="h1b",
        ))
    return gates, ns_idx


def _predict_fold_job(
    test_recs: List[PatientRecord],
    pop_fold: PopCalibrationParams,
    setting: Optional[Dict[str, object]] = None,
    with_removals: bool = False,
) -> Tuple[Dict[str, List[ClinicalFitResult]], List[bool], Dict[str, Dict[str, list]]]:
    """Every method's out-of-sample predictions for the patients of one test fold."""
    preds: Dict[str, List[ClinicalFitResult]] = {k: [] for k in CV_METHODS}
    nonstat: List[bool] = []
    removal: Dict[str, Dict[str, list]] = (
        {name: {"Module1a": [], "Module1b_RealTime": [], "had_it": []} for name in MEASUREMENT_REMOVALS}
        if with_removals else {}
    )
    with estimator_setting(**(setting or {})):
        for rec in test_recs:
            for k, v in run_record_comparators(rec, pop_for_tdm=pop_fold).items():
                preds[k].append(v)
            preds["Module1a_Uncalibrated"].append(fit_patient_record(rec, PRIOR_POP, use_day1_tdm=False))
            preds["Module1a_Calibrated_CV"].append(fit_patient_record(rec, pop_fold, use_day1_tdm=False))
            preds["Module1b_Calibrated_CV_TDM"].append(fit_patient_record(rec, pop_fold, use_day1_tdm=True))
            preds["Module1b_Calibrated_CV_TDM_Forecast48h"].append(
                fit_patient_record(rec, pop_fold, use_day1_tdm=True, info_cutoff_h=FORECAST_CUTOFF_H)
            )
            preds["Module1b_Calibrated_CV_TDM_RealTime"].append(fit_patient_record_realtime(rec, pop_fold))
            nonstat.append(is_nonstationary(rec, pop_fold))
            for name, strip in (MEASUREMENT_REMOVALS.items() if with_removals else ()):
                reduced = strip(rec)
                removal[name]["Module1a"].append(fit_patient_record(reduced, pop_fold, use_day1_tdm=False))
                removal[name]["Module1b_RealTime"].append(fit_patient_record_realtime(reduced, pop_fold))
                removal[name]["had_it"].append(_record_lost_data(rec, reduced))
    return preds, nonstat, removal


def _merge_fold_predictions(fold_out: list) -> Tuple[Dict[str, List[ClinicalFitResult]], List[bool], Dict[str, Dict[str, list]]]:
    preds: Dict[str, List[ClinicalFitResult]] = {k: [] for k in CV_METHODS}
    nonstat: List[bool] = []
    removal: Dict[str, Dict[str, list]] = {}
    for p, ns, rem in fold_out:
        for k in CV_METHODS:
            preds[k].extend(p[k])
        nonstat.extend(ns)
        for name, block in rem.items():
            tgt = removal.setdefault(name, {key: [] for key in block})
            for key, vals in block.items():
                tgt[key].extend(vals)
    return preds, nonstat, removal


def biomarker_fit_check(fits: List[ClinicalFitResult]) -> pd.DataFrame:
    """Does the model reproduce the creatinine and cystatin C it was fitted to?

    For each marker: the share of fitted values within two residual SDs of the measurement
    (expected near 95% if the structural model and error model are adequate) and the median
    signed residual (expected near 0). A low share or a clear bias means the model cannot
    follow the observed trajectories, which counts against it whatever the accuracy figures show.
    """
    rows = []
    for name, obs_attr, fit_attr, sigma in (
        ("Serum creatinine", "scr_obs_mg_L", "scr_fit_mg_L", EST.sigma_log_scr),
        ("Cystatin C", "cysc_obs_mg_L", "cysc_fit_mg_L", EST.sigma_log_cysc),
    ):
        obs = np.concatenate([getattr(f, obs_attr) for f in fits if getattr(f, obs_attr) is not None])
        fit = np.concatenate([getattr(f, fit_attr) for f in fits if getattr(f, fit_attr) is not None])
        if len(obs) == 0:
            continue
        res = np.log(np.maximum(fit, 1e-9)) - np.log(obs)
        rows.append({
            "Marker": name, "N_obs": int(len(obs)),
            "Median_residual_pct": float(np.median(res) * 100.0),
            "Within_2SD_pct": float(np.mean(np.abs(res) <= 2.0 * sigma) * 100.0),
            "Expected_within_2SD_pct": 95.4,
            "Largest_abs_residual_pct": float(np.max(np.abs(res)) * 100.0),
        })
    return pd.DataFrame(rows)


def parameter_recovery_table(df_params: pd.DataFrame) -> pd.DataFrame:
    """For a mock cohort with known truth: did calibration move each parameter toward it?"""
    rows = []
    for _, r in df_params.iterrows():
        truth = r.get("Mock_Ground_Truth", np.nan)
        if truth is None or (isinstance(truth, float) and math.isnan(truth)):
            continue
        prior, est = float(r["Literature_Prior"]), float(r["Calibrated_Full"])
        err_prior = abs(math.log(prior / truth))
        err_est = abs(math.log(est / truth))
        if err_prior < 0.02:
            verdict = "prior already at truth: " + ("stayed" if err_est < 0.05 else "drifted away")
        elif err_est < 0.5 * err_prior:
            verdict = "recovered"
        elif err_est < err_prior:
            verdict = "partly recovered"
        else:
            verdict = "NOT recovered (further from truth than the prior)"
        row = {
            "Parameter": r["Parameter"], "Prior": prior, "Truth": float(truth), "Estimate": est,
            "Error_of_prior_pct": (prior / truth - 1.0) * 100.0,
            "Error_of_estimate_pct": (est / truth - 1.0) * 100.0,
            "Verdict": verdict,
        }
        two_stage = r.get("Two_Stage_Full", np.nan)
        if two_stage is not None and not (isinstance(two_stage, float) and math.isnan(two_stage)):
            row["Two_stage_error_pct"] = (float(two_stage) / truth - 1.0) * 100.0
        rows.append(row)
    return pd.DataFrame(rows)


def make_calibration_vpc_figure(
    out_path: Path,
    full_pop: PopCalibrationParams,
    fold_pops: List[PopCalibrationParams],
    cv_preds: Dict[str, List[ClinicalFitResult]],
    df_post: pd.DataFrame,
    true_shift_ref: Optional[Dict[str, float]] = None,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))

    # Panel A: Calibrated parameters (% shift from literature prior) + 5-fold stability range
    ax = axes[0, 0]
    pnames = ["kappa_tub", "v1_70", "v2_70", "q_70", "omega_gfr", "g_cr_cohort_scale"]
    plabels = ["kappa_tub", "V1 (70 kg)", "V2 (70 kg)", "Q (70 kg)", "omega_GFR", "G_Cr scale"]
    full_pct = [(getattr(full_pop, p) / getattr(PRIOR_POP, p) - 1.0) * 100.0 for p in pnames]
    fold_mat = np.array([[(getattr(fp, p) / getattr(PRIOR_POP, p) - 1.0) * 100.0 for p in pnames] for fp in fold_pops])
    y = np.arange(len(pnames))
    ax.axvline(0.0, color="gray", ls="--", lw=1.0, label="Literature prior (0%)")
    ax.barh(y, full_pct, color="#1b6ca8", alpha=0.82, height=0.55, label="Full-cohort calibrated")
    # Fold spread error bars
    lo_err = np.maximum(0.0, np.array(full_pct) - np.min(fold_mat, axis=0))
    hi_err = np.maximum(0.0, np.max(fold_mat, axis=0) - np.array(full_pct))
    ax.errorbar(full_pct, y, xerr=[lo_err, hi_err], fmt="none", ecolor="black", elinewidth=1.3, capsize=3, label="5-fold CV range")
    if true_shift_ref is not None:
        known = [(i, p) for i, p in enumerate(pnames) if true_shift_ref.get(p) is not None]
        true_pct = [(true_shift_ref[p] / getattr(PRIOR_POP, p) - 1.0) * 100.0 for _, p in known]
        ax.scatter(true_pct, [y[i] for i, _ in known], color="#e63946", marker="D", s=46, zorder=5, label="True shift (mock check)")
    ax.set_yticks(y)
    ax.set_yticklabels(plabels)
    ax.invert_yaxis()
    ax.set_xlabel("% Shift Relative to Literature Prior")
    ax.set_title("A. Regularized N~35 Parameter Calibration & Fold Stability")
    ax.legend(fontsize=8, loc="best", frameon=True)

    # Panel B: Observed vs Predicted Vancomycin (5-fold CV Pre-TDM)
    ax = axes[0, 1]
    for method, color, lbl, marker in [
        ("Tier1b_CKDEPI_Cr", "#e76f51", "CKD-EPI Cr (Uncal)", "^"),
        ("Module1a_Uncalibrated", "#8ecae6", "Module 1a (Prior)", "s"),
        ("Module1a_Calibrated_CV", "#0d3b66", "Module 1a (Calibrated CV)", "o"),
    ]:
        obs = np.concatenate([r.vanc_obs_mg_L for r in cv_preds[method]])
        pred = np.concatenate([r.vanc_pred_mg_L for r in cv_preds[method]])
        ax.scatter(obs, pred, s=22, alpha=0.62, color=color, marker=marker, label=lbl)
    lim = max(55.0, float(np.percentile(obs, 99)) * 1.15)
    grid = np.linspace(0, lim, 100)
    ax.plot(grid, grid, "k-", lw=1.2)
    ax.plot(grid, 1.2 * grid, "k--", lw=0.9, alpha=0.5, label="±20% band")
    ax.plot(grid, 0.8 * grid, "k--", lw=0.9, alpha=0.5)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Observed Vancomycin Concentration (mg/L)")
    ax.set_ylabel("Out-of-Sample Predicted Concentration (mg/L)")
    ax.set_title("B. 5-Fold CV Pre-TDM Concentration Predictions")
    ax.legend(fontsize=8, loc="upper left", frameon=True)

    # Panel C: Relative Prediction Error vs Time (VPC check for drift bias)
    ax = axes[1, 0]
    t_all = np.concatenate([r.vanc_t for r in cv_preds["Module1a_Calibrated_CV"]])
    obs_all = np.concatenate([r.vanc_obs_mg_L for r in cv_preds["Module1a_Calibrated_CV"]])
    pred_cal = np.concatenate([r.vanc_pred_mg_L for r in cv_preds["Module1a_Calibrated_CV"]])
    pred_unc = np.concatenate([r.vanc_pred_mg_L for r in cv_preds["Module1a_Uncalibrated"]])
    pe_cal = (pred_cal - obs_all) / np.maximum(obs_all, 1.0) * 100.0
    pe_unc = (pred_unc - obs_all) / np.maximum(obs_all, 1.0) * 100.0
    ax.axhline(0.0, color="k", lw=1.1)
    ax.axhspan(-20.0, 20.0, color="#2a9d8f", alpha=0.10, label="±20% zone")
    ax.scatter(t_all, pe_unc, s=16, alpha=0.35, color="#8ecae6", label="Uncalibrated Module 1a")
    ax.scatter(t_all, pe_cal, s=20, alpha=0.70, color="#0d3b66", label="Calibrated Module 1a (CV)")
    # Daily median lines
    bins = [(0, 24), (24, 48), (48, 72), (72, 96), (96, 125)]
    m_t, m_pe = [], []
    for b0, b1 in bins:
        m = (t_all >= b0) & (t_all < b1)
        if np.sum(m) >= 3:
            m_t.append(0.5 * (b0 + b1))
            m_pe.append(float(np.median(pe_cal[m])))
    ax.plot(m_t, m_pe, "r-o", lw=2.0, ms=5, label="Calibrated daily median PE")
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Time Since Vancomycin Start (h)")
    ax.set_ylabel("Relative Prediction Error (%)")
    ax.set_title("C. Visual Predictive Check: Prediction Error Across Days 1-5")
    ax.legend(fontsize=8, loc="upper right", frameon=True)

    # Panel D: Held-out Days 3-5 Post-Day-1-TDM bar chart
    ax = axes[1, 1]
    order_d = ["Tier4a_MAP_StaticTDM", "Tier4b_MAP_SCrUpdatedTDM_RealTime", "Module1b_Calibrated_CV_TDM_RealTime"]
    lbl_d = ["Tier 4a: Static\nMAP-TDM (Cal PK)", "Tier 4b: SCr-Updated\nMAP-TDM, real time", "Module 1b:\nreal time"]
    sub = df_post.set_index("Method").loc[order_d]
    y4 = np.arange(len(order_d))
    bars = ax.barh(y4, sub["MdAPE_pct"], color=["#c97b63", "#d4a373", "#0d3b66"], height=0.50)
    ax.set_yticks(y4)
    ax.set_yticklabels(lbl_d)
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Days 3-5 Concentration MdAPE (%)")
    ax.set_title("D. 5-Fold CV, Days 3-5 predicted in real time")
    for b, (_, row) in zip(bars, sub.iterrows()):
        ax.text(
            b.get_width() + 0.4,
            b.get_y() + b.get_height() / 2,
            f"{row['MdAPE_pct']:.1f}%  (P20: {row['P20_pct']:.0f}%, GMFE: {row['GMFE']:.2f})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(sub["MdAPE_pct"]) * 1.55)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_calibration_pipeline(
    data_dir: Path | str,
    out_dir: Path | str,
    n_folds: int = 5,
    seed: int = 2026,
    method: str = "laplace",
    n_jobs: Optional[int] = None,
    secondary: bool = True,
) -> Dict[str, object]:
    """Calibrate, cross-validate and report.

    secondary=True also runs the descriptive analyses of the analysis plan, section 7:
    accuracy in the pre-specified subgroups, accuracy with each optional measurement withheld,
    and (Laplace estimator only) every gate repeated under each of SENSITIVITY_SETTINGS: the fixed
    between-patient SDs of clearance, V1 and V2 scaled down and up, the latent GFR process
    reverting to the patient's own level instead of the population reference, and no
    sepsis-related fall in creatinine generation.
    """
    t0 = time.perf_counter()
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Every problem found in the files, and every patient left out, is written to qc_issues.csv
    # before anything is fitted. The analysis-plan exclusions the files can show are applied here.
    records, df_audit, df_issues = load_clinical_dataset_with_issues(data_dir, apply_plan_exclusions=True)
    df_issues.to_csv(out_dir / "qc_issues.csv", index=False)
    issues_md = summarize_issues(df_issues)
    print(issues_md)
    if len(records) < max(2 * n_folds, 10):
        raise DataIngestionError(
            f"Only {len(records)} patient(s) could be loaded from {data_dir}; at least {max(2 * n_folds, 10)} are needed "
            f"for {n_folds}-fold cross-validation. See {out_dir / 'qc_issues.csv'} for what was wrong with the rest."
        )
    audit_md = summarize_qc_audit(df_audit)
    df_audit.to_csv(out_dir / "qc_audit_per_patient.csv", index=False)
    print(audit_md)

    # Check if mock ground-truth metadata exists (for parameter-recovery verification only; never used in fitting!)
    truth_meta_path = data_dir / "_mock_ground_truth_params.json"
    true_shift_ref = json.loads(truth_meta_path.read_text(encoding="utf-8")) if truth_meta_path.exists() else None

    # Patient-grouped folds
    rng = np.random.default_rng(seed)
    idx_perm = rng.permutation(len(records))
    folds = np.array_split(idx_perm, min(n_folds, len(records)))
    fold_train = [
        [r for i, r in enumerate(records) if i not in set(int(j) for j in test_idx)] for test_idx in folds
    ]

    # 1. Population calibration on the full cohort and inside every fold (independent fits, in parallel)
    from joblib import Parallel, delayed

    workers = n_jobs or max(1, min(len(folds) + 2, (os.cpu_count() or 2) // 2))
    print(f"\n[Step 4] Calibrating with method='{method}' on the full cohort (N={len(records)}) and "
          f"{len(folds)} training folds using {workers} processes...", flush=True)
    jobs = [delayed(_calibration_job)(records, method, True)]
    jobs += [delayed(_calibration_job)(tr, method, False) for tr in fold_train]
    if method != "two_stage":
        jobs.append(delayed(_calibration_job)(records, "two_stage", False))   # cross-check estimator
    job_out = Parallel(n_jobs=workers)(jobs)
    full_pop, full_rse = job_out[0]
    fold_pops_precomputed = [o[0] for o in job_out[1 : 1 + len(folds)]]
    two_stage_pop = job_out[-1][0] if method != "two_stage" else None

    fold_pops: List[PopCalibrationParams] = list(fold_pops_precomputed)
    fold_test = [[records[int(i)] for i in test_idx] for test_idx in folds]
    records_in_order = [r for test in fold_test for r in test]   # order of every prediction list below
    for fi, pop_fold in enumerate(fold_pops):
        print(
            f"  Fold {fi + 1}/{len(folds)}: kappa={pop_fold.kappa_tub:.3f}, V1={pop_fold.v1_70:.1f} L, "
            f"V2={pop_fold.v2_70:.1f} L, Q={pop_fold.q_70:.2f} L/h, "
            f"omega={pop_fold.omega_gfr:.3f}, G_Cr_scale={pop_fold.g_cr_cohort_scale:.3f}",
            flush=True,
        )

    # 2. Out-of-sample predictions, one process per fold. Each sensitivity analysis recalibrates
    #    every fold under its own setting (warm-started from the primary estimate).
    sens_settings = SENSITIVITY_SETTINGS if (secondary and method == "laplace") else ()
    print(f"[Step 4] Running {len(folds)}-fold patient-grouped cross-validation"
          + (f" and {len(sens_settings)} sensitivity analyses" if sens_settings else "") + "...", flush=True)
    sens_jobs = [
        delayed(_calibration_job)(fold_train[fi], method, False, setting, fold_pops[fi])
        for (_, setting) in sens_settings for fi in range(len(folds))
    ]
    pred_jobs = [delayed(_predict_fold_job)(fold_test[fi], fold_pops[fi], None, secondary) for fi in range(len(folds))]
    both = Parallel(n_jobs=workers)(pred_jobs + sens_jobs)
    cv_preds, nonstationary, removal_preds = _merge_fold_predictions(both[: len(folds)])
    sens_pops = {
        label: [o[0] for o in both[len(folds) + si * len(folds) : len(folds) + (si + 1) * len(folds)]]
        for si, (label, _) in enumerate(sens_settings)
    }
    sens_gates: Dict[str, Tuple[List[GateResult], List[int]]] = {}
    sens_mdape: Dict[str, Dict[str, float]] = {}
    if sens_settings:
        sens_out = Parallel(n_jobs=workers)(
            delayed(_predict_fold_job)(fold_test[fi], sens_pops[label][fi], setting, False)
            for (label, setting) in sens_settings for fi in range(len(folds))
        )
        for si, (label, _) in enumerate(sens_settings):
            p_sc, ns_sc, _ = _merge_fold_predictions(sens_out[si * len(folds) : (si + 1) * len(folds)])
            sens_gates[label] = evaluate_cv_gates(p_sc, ns_sc)
            sens_mdape[label] = {
                "Module1a_all_samples": _conc_metrics(p_sc["Module1a_Calibrated_CV"], 0.0)["MdAPE_pct"],
                "Module1b_real_time_d3_5": _conc_metrics(p_sc["Module1b_Calibrated_CV_TDM_RealTime"], FORECAST_CUTOFF_H)["MdAPE_pct"],
                "Module1b_forecast_d3_5": _conc_metrics(p_sc["Module1b_Calibrated_CV_TDM_Forecast48h"], FORECAST_CUTOFF_H)["MdAPE_pct"],
            }

    # Summarize Pre-TDM (all samples) & Post-Day-1-TDM (held-out Days 3-5, t >= 48 h)
    pre_methods = [
        "Tier1a_CockcroftGault",
        "Tier1b_CKDEPI_Cr",
        "Tier2b_EKFC_India",
        "Tier2a_CKDEPI_CrCysC",
        "Tier2a_CKDEPI_CrCysC_CalPK",
        "Tier3a_Kinetic_eGFR_CalPK",
        "Tier3c_CrOnlyODE_CalPK",
        "Module1a_Uncalibrated",
        "Module1a_Calibrated_CV",
    ]
    def _metrics_with_ci(m: str, min_t: float) -> Dict[str, object]:
        lo, hi = _bootstrap_mdape(cv_preds[m], min_t=min_t)
        return {"Method": m, **_conc_metrics(cv_preds[m], min_t=min_t), "MdAPE_lo": lo, "MdAPE_hi": hi}

    df_pre = pd.DataFrame([_metrics_with_ci(m, 0.0) for m in pre_methods])
    df_pre.to_csv(out_dir / "cv_pre_tdm_performance.csv", index=False)

    post_methods = [
        "Tier4a_MAP_StaticTDM",
        "Tier4b_MAP_SCrUpdatedTDM_RealTime", "Module1b_Calibrated_CV_TDM_RealTime",
        "Tier4b_MAP_SCrUpdatedTDM_Forecast48h", "Module1b_Calibrated_CV_TDM_Forecast48h",
        "Tier4b_MAP_SCrUpdatedTDM", "Module1b_Calibrated_CV_TDM",
    ]
    def _mode(m: str) -> str:
        if "RealTime" in m:
            return "real_time (primary)"
        if "Forecast" in m:
            return "forecast_48h"
        return "Day-1 TDM only" if "Static" in m else "retrospective"
    df_post = pd.DataFrame([_metrics_with_ci(m, 48.0) for m in post_methods])
    df_post.insert(1, "Mode", [_mode(m) for m in post_methods])
    df_post.to_csv(out_dir / "cv_post_tdm_days3_5_performance.csv", index=False)

    # Paired, information-matched contrasts (positive = Module 1 more accurate)
    contrast_defs = [
        ("Pre-TDM: Module 1a (calibrated) vs CKD-EPI Cr-CysC on the same calibrated PK backbone",
         "Module1a_Calibrated_CV", "Tier2a_CKDEPI_CrCysC_CalPK", 0.0),
        ("Pre-TDM: Module 1a calibrated vs Module 1a at literature priors",
         "Module1a_Calibrated_CV", "Module1a_Uncalibrated", 0.0),
        ("Days 3-5 REAL TIME (data up to each sample): Module 1b vs SCr-updated MAP TDM",
         "Module1b_Calibrated_CV_TDM_RealTime", "Tier4b_MAP_SCrUpdatedTDM_RealTime", 48.0),
        ("Days 3-5 REAL TIME (data up to each sample): Module 1b vs static MAP TDM",
         "Module1b_Calibrated_CV_TDM_RealTime", "Tier4a_MAP_StaticTDM", 48.0),
        ("Days 3-5 retrospective (biomarkers through Day 5): Module 1b vs SCr-updated MAP TDM",
         "Module1b_Calibrated_CV_TDM", "Tier4b_MAP_SCrUpdatedTDM", 48.0),
        ("Days 3-5 TRUE FORECAST (nothing after 48 h): Module 1b vs SCr-updated MAP TDM",
         "Module1b_Calibrated_CV_TDM_Forecast48h", "Tier4b_MAP_SCrUpdatedTDM_Forecast48h", 48.0),
        ("Days 3-5 TRUE FORECAST (nothing after 48 h): Module 1b vs static MAP TDM",
         "Module1b_Calibrated_CV_TDM_Forecast48h", "Tier4a_MAP_StaticTDM", 48.0),
    ]
    contrast_rows = []
    for what, a, b, min_t in contrast_defs:
        lo, hi = _bootstrap_mdape(cv_preds[a], min_t=min_t, reference=cv_preds[b])
        point = _conc_metrics(cv_preds[b], min_t)["MdAPE_pct"] - _conc_metrics(cv_preds[a], min_t)["MdAPE_pct"]
        contrast_rows.append({
            "Contrast": what, "MdAPE_gain_pp": point, "gain_lo": lo, "gain_hi": hi,
            "CI_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        })
    df_contrast = pd.DataFrame(contrast_rows)
    df_contrast.to_csv(out_dir / "cv_paired_contrasts.csv", index=False)

    gates, ns_idx = evaluate_cv_gates(cv_preds, nonstationary)
    df_gates = pd.DataFrame([r for g in gates for r in gate_rows(g)])
    df_gates.to_csv(out_dir / "cv_gates.csv", index=False)
    df_gof = biomarker_fit_check(cv_preds["Module1a_Calibrated_CV"])
    df_gof.to_csv(out_dir / "cv_biomarker_fit_check.csv", index=False)

    # Secondary analyses (analysis plan section 7): descriptive only
    df_subgroups = df_removal = df_sens = pd.DataFrame()
    if secondary:
        df_subgroups = subgroup_accuracy_table(records_in_order, cv_preds)
        df_subgroups.to_csv(out_dir / "cv_subgroup_accuracy.csv", index=False)
        df_removal = measurement_removal_table(cv_preds, removal_preds)
        df_removal.to_csv(out_dir / "cv_measurement_removal.csv", index=False)
    if sens_gates:
        primary_mdape = {
            "Module1a_all_samples": _conc_metrics(cv_preds["Module1a_Calibrated_CV"], 0.0)["MdAPE_pct"],
            "Module1b_real_time_d3_5": _conc_metrics(cv_preds["Module1b_Calibrated_CV_TDM_RealTime"], FORECAST_CUTOFF_H)["MdAPE_pct"],
            "Module1b_forecast_d3_5": _conc_metrics(cv_preds["Module1b_Calibrated_CV_TDM_Forecast48h"], FORECAST_CUTOFF_H)["MdAPE_pct"],
        }
        sens_rows = []
        for label, (gate_list, ns_sc_idx) in [("Primary analysis", (gates, ns_idx))] + list(sens_gates.items()):
            pops_sc = fold_pops if label == "Primary analysis" else sens_pops[label]
            md = primary_mdape if label == "Primary analysis" else sens_mdape[label]
            for g in gate_list:
                worst = min(g.comparisons, key=lambda c: c.d_mdape_pp)
                model_md = md["Module1a_all_samples"] if g.hypothesis.startswith("H1a") else (
                    md["Module1b_real_time_d3_5"] if "PRIMARY" in g.hypothesis else md["Module1b_forecast_d3_5"])
                sens_rows.append({
                    "Setting": label, "Hypothesis": g.hypothesis, "Verdict": g.verdict,
                    "N_nonstationary": len(ns_sc_idx),
                    "Bootstrap_support_pct": g.support * 100.0,
                    "Module1_MdAPE_all_patients_pct": model_md,
                    "Smallest_MdAPE_gain_pp": worst.d_mdape_pp, "gain_lo": worst.d_mdape_ci[0], "gain_hi": worst.d_mdape_ci[1],
                    "Against": worst.comparator,
                    "Fold_mean_kappa": float(np.mean([fp.kappa_tub for fp in pops_sc])),
                    "Fold_mean_V1_70": float(np.mean([fp.v1_70 for fp in pops_sc])),
                    "Fold_mean_omega": float(np.mean([fp.omega_gfr for fp in pops_sc])),
                })
        df_sens = pd.DataFrame(sens_rows)
        df_sens.to_csv(out_dir / "cv_sensitivity_analyses.csv", index=False)
    gate_lines = []
    for g in gates:
        gate_lines.append(f"- **{g.hypothesis}: {g.verdict}** (met against every comparator in {g.support * 100:.0f}% of bootstrap resamples)")
        for c in g.comparisons:
            gate_lines.append(
                f"  - vs {c.comparator}: MdAPE gain {c.d_mdape_pp:+.1f} pp ({c.d_mdape_ci[0]:+.1f} to {c.d_mdape_ci[1]:+.1f}); "
                f"P20 gain {c.d_p20_pp:+.1f} pp ({c.d_p20_ci[0]:+.1f} to {c.d_p20_ci[1]:+.1f}); bootstrap support {c.support * 100:.0f}%"
            )

    # Save calibrated parameters & fold stability table
    param_rows = []
    for k in HYPERPRIOR_LOG_SD:
        vals_f = [getattr(fp, k) for fp in fold_pops]
        row = {
            "Parameter": k,
            "Literature_Prior": getattr(PRIOR_POP, k),
            "Calibrated_Full": getattr(full_pop, k),
            "CV_Fold_Mean": float(np.mean(vals_f)),
            "CV_Fold_SD": float(np.std(vals_f)),
            "Shift_vs_Prior_pct": (getattr(full_pop, k) / getattr(PRIOR_POP, k) - 1.0) * 100.0,
        }
        if full_rse:
            row["Approx_RSE_pct"] = full_rse.get(k, float("nan"))
        if two_stage_pop is not None:
            row["Two_Stage_Full"] = getattr(two_stage_pop, k)
        if true_shift_ref is not None and true_shift_ref.get(k) is not None:
            row["Mock_Ground_Truth"] = true_shift_ref[k]
        param_rows.append(row)
    df_params = pd.DataFrame(param_rows)
    df_recovery = parameter_recovery_table(df_params) if true_shift_ref is not None else pd.DataFrame()
    if len(df_recovery):
        df_recovery.to_csv(out_dir / "parameter_recovery.csv", index=False)
    df_params.to_csv(out_dir / "calibrated_parameters.csv", index=False)
    (out_dir / "calibrated_parameters.json").write_text(json.dumps(asdict(full_pop), indent=2), encoding="utf-8")

    make_calibration_vpc_figure(
        out_dir / "Fig_Step4_Calibration_VPC.png",
        full_pop=full_pop,
        fold_pops=fold_pops,
        cv_preds=cv_preds,
        df_post=df_post,
        true_shift_ref=true_shift_ref,
    )

    elapsed = time.perf_counter() - t0
    report = "\n".join([
        f"# Module 1 Step 4 Calibration & 5-Fold CV Report ({data_dir.name})",
        f"- Runtime: {elapsed:.1f}s | Cohort size: N = {len(records)}",
        "",
        issues_md,
        "",
        audit_md,
        "",
        "## How to read this report",
        ("- Estimator: Laplace marginal likelihood (FOCE-type): each patient's biomarkers and vancomycin profile are "
         "fitted jointly with individual random effects, which are integrated out. `Approx_RSE_pct` is the posterior SD on "
         "the log scale from the curvature of that objective. `Two_Stage_Full` is the older conditional-mode estimator, "
         "shown as a cross-check; it is biased for V2 and Q."
         if method == "laplace" else
         "- Estimator: penalised two-stage (conditional-mode) fit, not a marginal-likelihood NLME fit."),
        "- Fold-to-fold SD measures stability, not accuracy: a biased estimate can be very stable.",
        "- Module 1b is reported three ways. REAL-TIME rows (primary) predict each Day 3-5 concentration from Day-1 "
        "vancomycin plus only the biomarkers and covariates recorded up to the hour of that sample; the Tier 4b comparator "
        "is restricted in the same way. FORECAST rows use nothing measured after 48 h. RETROSPECTIVE rows use every "
        "biomarker through Day 5, including ones measured after the sample being predicted; they describe how well the "
        "model can reconstruct a course afterwards and are not a test of bedside prediction.",
        "- With N of about 35, intervals are wide; only contrasts whose 95% CI excludes zero should be read as differences.",
        "",
        "## Calibrated Population Parameters (Regularized 6-Parameter Budget)",
        df_params.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        *([
            "",
            "## Parameter recovery against the mock cohort's known truth",
            "This cohort is simulated from the model being fitted, so recovery here is the best case: it shows the "
            "estimator works when the model is right, not that the model is right. "
            "Parameters marked NOT recovered should not be estimated from a cohort of this size with this estimator.",
            df_recovery.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
            "omega_gfr has no true value in the mock (its GFR trajectories are smooth curves, not an AR(1) process), "
            "so its recovery cannot be assessed.",
        ] if len(df_recovery) else []),
        "",
        "## 5-Fold Patient-Grouped CV: Pre-TDM Vancomycin Concentrations (All Days 1-5)",
        df_pre.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        "",
        "## 5-Fold Patient-Grouped CV: Days 3-5 after Day-1 TDM (t >= 48 h)",
        df_post.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        "",
        "## Paired contrasts (patient-level bootstrap; positive = Module 1 more accurate)",
        df_contrast.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        "",
        "## Pre-specified gates (spec section 7; rules as in Module1_Statistical_Analysis_Plan.md)",
        "H1a: against each of Tier 2a, 3a and 3c (all on the calibrated PK backbone), cut concentration MdAPE by >= 3 pp or raise "
        "P20 by >= 5 pp. H1b: lower Day 3-5 concentration MdAPE than each Tier 4 comparator, in patients whose individually "
        f"estimated clearance changes by >= 25% between Day 1 and Days 4-5 ({len(ns_idx)} of {len(nonstationary)} patients here). "
        "A gate is MET only if it holds in at least 95% of patient-level bootstrap resamples.",
        *gate_lines,
        "",
        "## Does the model reproduce the biomarkers it is fitted to? (held-out patients, pre-TDM fits)",
        "Share of fitted values within two residual SDs of the measurement should be near 95%, and the median residual near 0. A share well above 95% means the latent GFR trajectory is flexible enough to absorb measurement noise, so this check can reveal gross misfit or bias but cannot confirm that the model is right.",
        df_gof.to_string(index=False, float_format=lambda v: f"{v:.1f}"),
        *([
            "",
            "## Secondary analyses (analysis plan section 7): descriptive, no decision rests on them",
            "",
            "### Accuracy inside the pre-specified subgroups",
            f"Gain is comparator MdAPE minus Module 1 MdAPE (positive = Module 1 more accurate). Intervals are given only for "
            f"subgroups of at least {MIN_PATIENTS_FOR_INTERVAL} patients; smaller subgroups are point estimates and should not be interpreted. "
            "A patient is unclassified when the defining measurement was not taken.",
            df_subgroups.to_string(index=False, float_format=lambda v: f"{v:.1f}"),
            "",
            "### Accuracy with an optional measurement withheld from the patient being predicted",
            "Population parameters are unchanged; only the predicted patient loses the measurement. Loss is MdAPE without minus "
            "MdAPE with the full panel (positive = the measurement helped). Patients who never had the measurement contribute zero.",
            df_removal.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        ] if secondary else []),
        *([
            "",
            "### Sensitivity analyses: every gate under changed fixed assumptions",
            "The whole analysis (calibration in each fold, then prediction) repeated under each setting. Between-patient SDs: "
            "those of vancomycin clearance, V1 and V2, multiplied by the factor shown, for Module 1 and for the TDM comparators "
            "alike. GFR process: the latent GFR reverts to a level of the patient's own instead of the population reference. "
            "Sepsis: the prior no longer expects creatinine generation to fall by 20% over the first days. "
            "The smallest gain across the comparators of each gate is shown, with Module 1's error in all patients. The "
            "non-stationary subgroup of hypothesis 1b is re-derived under each setting (N_nonstationary). A verdict that changes "
            "with a setting depends on an assumption the cohort cannot check.",
            df_sens.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        ] if len(df_sens) else []),
    ])
    (out_dir / "calibration_report.md").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    return {
        "full_pop": full_pop, "df_params": df_params, "df_pre": df_pre, "df_post": df_post,
        "df_recovery": df_recovery, "df_contrast": df_contrast, "df_gates": df_gates,
        "df_subgroups": df_subgroups, "df_removal": df_removal, "df_sensitivity": df_sens,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Module 1 Step 4 calibration and 5-fold CV.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "module1_step4_dryrun"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--method", choices=("laplace", "two_stage"), default="laplace")
    parser.add_argument("--jobs", type=int, default=None, help="parallel processes (default: half the CPUs)")
    parser.add_argument("--skip-secondary", action="store_true",
                        help="skip the subgroup, measurement-removal and variance-sensitivity analyses (about 3x faster)")
    args = parser.parse_args()
    run_calibration_pipeline(args.data_dir, args.out_dir, n_folds=args.folds, method=args.method, n_jobs=args.jobs,
                             secondary=not args.skip_secondary)
