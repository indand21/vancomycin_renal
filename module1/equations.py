"""Core physiological equations, clinical eGFR benchmarks, and fast/exact ODE solvers for Module 1.

Unit convention throughout (matching Module1_Latent_Renal_State_Spec.md):
- Mass: mg
- Volume: L
- Time: h
- Clearance / GFR: L/h   (1 L/h = 16.6667 mL/min; 100 mL/min = 6.0 L/h)
- Internal concentrations: mg/L
  * Creatinine clinical conversion: mg/dL = mg/L / 10.0
  * Cystatin C clinical units: mg/L
  * Vancomycin clinical units: mg/L (= ug/mL)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Literature-verified population prior constants (Section 6.1 of Spec)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Module1Priors:
    # Indian healthy reference GFR (Barai 2008; Kumar 2018; Yadav 2024): 80 mL/min/1.73 m2
    gfr_ref_L_h_173: float = 4.80
    # Indian creatinine generation (Kumar 2018): 14.7 M / 12.4 F mg/kg/day -> mg/kg/h
    g_cr_male_mg_kg_h: float = 14.7 / 24.0
    g_cr_female_mg_kg_h: float = 12.4 / 24.0
    # Creatinine TBW scaling (Macedo 2010; Chen 2013)
    phi_tbw_male: float = 0.60
    phi_tbw_female: float = 0.55
    gamma_fb_cr: float = 1.0
    cl_nr_cr_L_h: float = 0.04  # ~0.67 mL/min extrarenal gut clearance
    # Creatinine tubular secretion (Shemesh 1985; Miano 2022)
    f_sec_0: float = 0.18
    gamma_sec: float = 0.40
    f_sec_max: float = 0.65
    theta_block_piptazo: float = 0.50  # ~8% Day-2 SCr rise at normal GFR
    # Sepsis Cr generation suppression (Doi 2009)
    delta_sep_prior: float = 0.20
    k_sep_h: float = 1.0 / 48.0
    # Cystatin C kinetics (Sjostrom 2005; Tenstad 1996; Tsushita 2020)
    g_cysc_ref_mg_h_173: float = 0.124 * 60.0  # 7.44 mg/h/1.73 m2 (for S=1.0)
    cl_nr_cysc_ref_L_h_173: float = 22.3 * 60.0 / 1000.0  # 1.338 L/h/1.73 m2
    s_cysc: float = 1.0
    phi_ecw: float = 0.22
    gamma_fb_cysc: float = 0.80
    d_pred_thr_mg_kg_d: float = 0.17  # Tsushita 2020 cutoff
    theta_steroid_slope: float = 0.35  # +17% at 0.65 mg/kg/d pred eq (6 mg dex)
    theta_steroid_cap: float = 0.35
    # Vancomycin protein binding & PK backbone (Oyaert 2015; Matzke 1984; Colin 2019)
    k_alb_L_g: float = 0.016
    k_other_bind: float = 0.10
    kappa_tub_vanc: float = 1.15
    cl_nr_vanc_L_h_70: float = 0.25  # ~4.2 mL/min
    v1_L_70: float = 35.0  # ICU central volume (~0.50 L/kg)
    v2_L_70: float = 45.0  # ICU peripheral volume (~0.64 L/kg)
    q_L_h_70: float = 3.22  # Colin 2019 intercompartmental clearance


PRIORS = Module1Priors()

@dataclass(frozen=True)
class EstimatorSettings:
    """Priors and error model of the Module 1 state estimator.

    There is one estimator, module1.calibrate.fit_patient_record. The virtual-cohort studies
    (module1/estimator.py) and the digital twin both call it, so these values apply everywhere.
    """
    # Latent log-GFR process on 12-h knots
    sd_log_gfr0: float = 0.65          # prior SD of the first knot around the population reference
    rho_gfr: float = 0.90              # AR(1) coefficient per 12 h
    omega_gfr: float = 0.24            # AR(1) innovation SD per 12 h (population-calibrated in calibrate.py)
    # What the AR(1) process reverts to. "population" (primary analysis): the population reference
    # GFR. "patient" (pre-specified sensitivity analysis, real-cohort estimator only): a latent
    # level of the patient's own, itself drawn around the reference with SD sd_log_gfr0.
    gfr_revert_to: str = "population"
    # Individual random effects (log scale unless stated)
    sd_eta_g_cr_with_muscle: float = 0.18
    sd_eta_g_cr_no_muscle: float = 0.30
    sd_logit_delta_sep: float = 0.80
    # Prior centre of the sepsis-related fall in creatinine generation, on the model's logit scale:
    # delta_sep = 0.45 / (1 + exp(-z)); this value is delta_sep = 0.20, i.e. generation is expected to
    # fall by 20% over the first days. In a patient who is not septic that expectation is wrong.
    z_delta_sep_prior: float = math.log(0.20 / 0.25)
    sd_eta_sec: float = 0.25
    sd_eta_cysc: float = 0.16
    sd_eta_nr_cysc: float = 0.24
    sd_eps0_cr: float = 0.05
    sd_eps0_cys_observed: float = 0.06
    sd_eps0_cys_unobserved: float = 0.25
    sd_eta_kappa: float = 0.19
    sd_eta_v1: float = 0.22
    sd_eta_v2: float = 0.22
    # Residual error
    sigma_log_scr: float = 0.05
    sigma_log_cysc: float = 0.06
    sigma_log_ucr: float = 0.22
    vanc_prop_sd: float = 0.07
    vanc_add_sd_mg_L: float = 0.30
    # Standard MAP-Bayesian TDM comparator (Tier 4) between-patient SDs
    tier4_sd_eta_cl: float = 0.35
    tier4_sd_eta_v: float = 0.25

    def vanc_sd(self, c_pred):
        """Residual SD of a vancomycin concentration (combined proportional + additive)."""
        return np.sqrt((self.vanc_prop_sd * np.maximum(c_pred, 1.0)) ** 2 + self.vanc_add_sd_mg_L ** 2)


EST = EstimatorSettings()

# Vancomycin samples drawn up to this time count as "Day-1 TDM" everywhere in the project
# (virtual-cohort estimator, real-cohort calibration, digital twin).
DAY1_TDM_CUTOFF_H = 24.0


# ---------------------------------------------------------------------------
# Mechanistic physiological helper functions
# ---------------------------------------------------------------------------
def bsa_mosteller(weight_kg: float, height_cm: float) -> float:
    return math.sqrt(max(weight_kg, 20.0) * max(height_cm, 100.0) / 3600.0)


def fu_vancomycin(
    alb_g_L: np.ndarray | float,
    k_alb: float = PRIORS.k_alb_L_g,
    k_other: float = PRIORS.k_other_bind,
    eta_fu: float = 0.0,
) -> np.ndarray | float:
    """Unbound vancomycin fraction from serum albumin (Oyaert et al. 2015)."""
    bind_ratio = (k_alb * np.maximum(alb_g_L, 5.0) + k_other) * math.exp(eta_fu)
    return 1.0 / (1.0 + bind_ratio)


def cr_secretion_fraction(
    gfr_L_h: np.ndarray | float,
    bsa_m2: float,
    f_sec_0: float = PRIORS.f_sec_0,
    gamma_sec: float = PRIORS.gamma_sec,
    f_sec_max: float = PRIORS.f_sec_max,
) -> np.ndarray | float:
    """Baseline tubular creatinine secretion ratio CL_sec / GFR (Shemesh et al. 1985)."""
    gfr_ref = PRIORS.gfr_ref_L_h_173 * (bsa_m2 / 1.73)
    ratio = np.maximum(gfr_L_h, 0.15) / gfr_ref
    return np.minimum(f_sec_max, f_sec_0 * np.power(ratio, -gamma_sec))


def steroid_cysc_multiplier(
    d_pred_mg_kg_d: np.ndarray | float,
    theta_steroid: float = PRIORS.theta_steroid_slope,
    d_thr: float = PRIORS.d_pred_thr_mg_kg_d,
    cap: float = PRIORS.theta_steroid_cap,
) -> np.ndarray | float:
    """Rise in cystatin C production with prednisolone or dexamethasone.

    The dose is prednisolone-equivalent mg/kg/day of those two drugs only (module1/data_io.py).
    Threshold from Tsushita 2020 (prednisolone); dexamethasone from Pianta 2017 and Zhu 2019.
    Hydrocortisone and methylprednisolone are given no effect (no relation in Tsushita 2020).
    The size of the rise is an assumption.
    """
    excess = np.maximum(0.0, np.asarray(d_pred_mg_kg_d) - d_thr)
    inc = np.minimum(cap, theta_steroid * excess)
    return 1.0 + inc


def vancomycin_cl(
    gfr_L_h: np.ndarray | float,
    fu: np.ndarray | float,
    weight_kg: float,
    kappa_tub: float = PRIORS.kappa_tub_vanc,
    cl_nr_70: float = PRIORS.cl_nr_vanc_L_h_70,
) -> np.ndarray | float:
    """Total vancomycin clearance (L/h) coupled to latent GFR and unbound fraction."""
    cl_nr = cl_nr_70 * ((weight_kg / 70.0) ** 0.75)
    return kappa_tub * fu * np.maximum(gfr_L_h, 0.0) + cl_nr


# ---------------------------------------------------------------------------
# Clinical eGFR & renal function benchmark formulas (Tiers 1-3)
# All return un-indexed GFR/CrCl in L/h for direct PK comparison.
# ---------------------------------------------------------------------------
def cockcroft_gault_L_h(
    scr_mg_dL: float, age_yr: float, weight_kg: float, is_female: bool
) -> float:
    scr = max(float(scr_mg_dL), 0.25)
    crcl_mL_min = ((140.0 - age_yr) * weight_kg) / (72.0 * scr)
    if is_female:
        crcl_mL_min *= 0.85
    return crcl_mL_min * 60.0 / 1000.0


def ckd_epi_2021_cr_L_h(
    scr_mg_dL: float, age_yr: float, is_female: bool, bsa_m2: float
) -> float:
    """Race-free CKD-EPI 2021 creatinine equation (Inker et al., NEJM 2021)."""
    scr = max(float(scr_mg_dL), 0.20)
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_mult = 1.012 if is_female else 1.0
    egfr_173 = (
        142.0
        * (min(scr / kappa, 1.0) ** alpha)
        * (max(scr / kappa, 1.0) ** -1.200)
        * (0.9938 ** age_yr)
        * sex_mult
    )
    return egfr_173 * (bsa_m2 / 1.73) * 60.0 / 1000.0


def ckd_epi_2021_cr_cysc_L_h(
    scr_mg_dL: float,
    cysc_mg_L: float,
    age_yr: float,
    is_female: bool,
    bsa_m2: float,
) -> float:
    """Race-free CKD-EPI 2021 creatinine-cystatin C equation (Inker et al., NEJM 2021)."""
    scr = max(float(scr_mg_dL), 0.20)
    cys = max(float(cysc_mg_L), 0.25)
    kappa = 0.7 if is_female else 0.9
    alpha = -0.219 if is_female else -0.144
    sex_mult = 0.963 if is_female else 1.0
    egfr_173 = (
        135.0
        * (min(scr / kappa, 1.0) ** alpha)
        * (max(scr / kappa, 1.0) ** -0.544)
        * (min(cys / 0.8, 1.0) ** -0.323)
        * (max(cys / 0.8, 1.0) ** -0.778)
        * (0.9961 ** age_yr)
        * sex_mult
    )
    return egfr_173 * (bsa_m2 / 1.73) * 60.0 / 1000.0


def ckd_epi_2012_cysc_L_h(cysc_mg_L: float, age_yr: float, is_female: bool, bsa_m2: float) -> float:
    """CKD-EPI 2012 cystatin C-only equation (Inker et al., NEJM 2012, Table 2; PMID 22762315)."""
    cys = max(float(cysc_mg_L), 0.25)
    egfr_173 = (
        133.0
        * (min(cys / 0.8, 1.0) ** -0.499)
        * (max(cys / 0.8, 1.0) ** -1.328)
        * (0.996 ** age_yr)
        * (0.932 if is_female else 1.0)
    )
    return egfr_173 * (bsa_m2 / 1.73) * 60.0 / 1000.0


def ekfc_indian_cr_L_h(
    scr_mg_dL: float, age_yr: float, is_female: bool, bsa_m2: float
) -> float:
    """Indian-recalibrated EKFC creatinine equation (Yadav et al., Kidney Int Rep 2026).

    Uses Indian-specific normal GFR constant K_IS ~ 82 mL/min/1.73 m2 and Indian
    healthy median SCr Q_IS (~0.70 M / 0.56 F mg/dL matching Kumar 2018 / Yadav 2026).
    """
    scr = max(float(scr_mg_dL), 0.20)
    q_is = 0.56 if is_female else 0.70
    k_is = 82.0
    ratio = scr / q_is
    age_factor = 1.0 if age_yr <= 40.0 else (0.990 ** (age_yr - 40.0))
    if ratio < 1.0:
        egfr_173 = k_is * (ratio ** -0.322) * age_factor
    else:
        egfr_173 = k_is * (ratio ** -1.132) * age_factor
    return egfr_173 * (bsa_m2 / 1.73) * 60.0 / 1000.0


def kinetic_egfr_chen_L_h(
    scr_prev_mg_dL: float,
    scr_curr_mg_dL: float,
    dt_h: float,
    ss_scr_mg_dL: float,
    ss_egfr_L_h: float,
    weight_kg: float,
    is_female: bool,
) -> float:
    """Chen (JASN 2013) kinetic eGFR between consecutive serum creatinine measurements."""
    mean_scr = max(0.5 * (scr_prev_mg_dL + scr_curr_mg_dL), 0.20)
    # Daily creatinine production implied by baseline steady-state (mg/dL * L/h * 24h)
    # Max delta Cr/day if anuric = daily Cr generation / V_cr (in mg/dL/day)
    v_cr = (PRIORS.phi_tbw_female if is_female else PRIORS.phi_tbw_male) * weight_kg
    max_dcr_day = max((ss_scr_mg_dL * ss_egfr_L_h * 24.0) / max(v_cr, 15.0), 0.5)
    delta_scr = scr_curr_mg_dL - scr_prev_mg_dL
    term = 1.0 - (24.0 * delta_scr) / (max(dt_h, 1.0) * max_dcr_day)
    kegfr = (ss_scr_mg_dL * ss_egfr_L_h / mean_scr) * term
    return float(np.clip(kegfr, 0.15, 15.0))


# ---------------------------------------------------------------------------
# Exact piecewise-constant exponential integrators on 1-hour grid (fast & exact)
# ---------------------------------------------------------------------------
def integrate_1comp_exact(
    a0: float,
    gen_mg_h: np.ndarray,
    k_elim_h: np.ndarray,
    dt_h: float = 1.0,
) -> np.ndarray:
    """Exact exponential step integration for dA/dt = G(t) - k(t)*A(t) over N steps.

    Returns array A of length N+1 at times t = 0, dt, ..., N*dt.
    Uses midpoint rate averaging on each step for 2nd-order accuracy with smooth rates.
    """
    n = len(gen_mg_h)
    a = np.empty(n + 1, dtype=np.float64)
    a[0] = a0
    curr = float(a0)
    for step in range(n):
        k = float(k_elim_h[step])
        g = float(gen_mg_h[step])
        if k > 1e-9:
            e = math.exp(-k * dt_h)
            curr = curr * e + (g / k) * (1.0 - e)
        else:
            curr = curr + g * dt_h
        a[step + 1] = curr
    return a


def integrate_2comp_vanc_exact(
    r_inf_mg_h: np.ndarray,
    cl_L_h: np.ndarray,
    v1_L: np.ndarray,
    v2_L: float,
    q_L_h: float,
    dt_h: float = 1.0,
    a1_0: float = 0.0,
    a2_0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closed-form 2x2 matrix exponential integrator for 2-compartment vancomycin PK.

    On each interval [t_n, t_{n+1}] of duration dt_h, infusion rate R_inf, CL, and V1
    are treated as step-constant (exact for 1-h infusions on a 1-h grid; 2nd-order
    accurate for smooth CL(t) when midpoint-evaluated).
    """
    n = len(r_inf_mg_h)
    a1 = np.empty(n + 1, dtype=np.float64)
    a2 = np.empty(n + 1, dtype=np.float64)
    a1[0] = a1_0
    a2[0] = a2_0
    c1 = float(a1_0)
    c2 = float(a2_0)
    k21 = q_L_h / v2_L

    for step in range(n):
        v1 = float(v1_L[step])
        k10 = float(cl_L_h[step]) / v1
        k12 = q_L_h / v1
        r = float(r_inf_mg_h[step])

        # System: dx/dt = M x + [r, 0]^T
        # M = [[-(k10+k12), k21], [k12, -k21]]
        tr = k10 + k12 + k21
        det = k10 * k21
        disc = math.sqrt(max(tr * tr - 4.0 * det, 1e-16))
        lam1 = 0.5 * (tr + disc)  # alpha > 0
        lam2 = 0.5 * (tr - disc)  # beta > 0
        diff = lam1 - lam2

        e1 = math.exp(-lam1 * dt_h)
        e2 = math.exp(-lam2 * dt_h)

        # Transition matrix Phi = exp(M * dt)
        # Using Sylvester's formula: Phi = ((lam1*I + M)*e2 - (lam2*I + M)*e1) / (lam1 - lam2)
        m11 = -(k10 + k12)
        m12 = k21
        m21 = k12
        m22 = -k21

        p11 = ((lam1 + m11) * e2 - (lam2 + m11) * e1) / diff
        p12 = (m12 * (e2 - e1)) / diff
        p21 = (m21 * (e2 - e1)) / diff
        p22 = ((lam1 + m22) * e2 - (lam2 + m22) * e1) / diff

        # Steady-state particular solution for constant infusion r: x_ss = -M^{-1} [r, 0]^T
        if r > 0.0 and det > 1e-12:
            a1_ss = r / k10
            a2_ss = (k12 / k21) * a1_ss
            d1 = c1 - a1_ss
            d2 = c2 - a2_ss
            c1 = a1_ss + p11 * d1 + p12 * d2
            c2 = a2_ss + p21 * d1 + p22 * d2
        else:
            nc1 = p11 * c1 + p12 * c2
            nc2 = p21 * c1 + p22 * c2
            c1, c2 = nc1, nc2

        a1[step + 1] = c1
        a2[step + 1] = c2

    return a1, a2


def build_vanc_infusion_schedule(
    weight_kg: float, n_hours: int = 120, dt_h: float = 1.0
) -> np.ndarray:
    """Standard ICU vancomycin schedule: 25 mg/kg loading dose at t=0 (1 h), then 1000 mg q12h (1 h)."""
    n_steps = int(round(n_hours / dt_h))
    r_inf = np.zeros(n_steps, dtype=np.float64)
    # Round loading dose to nearest 250 mg (clinical practice, range 1000-2000 mg)
    load_mg = float(np.clip(round((25.0 * weight_kg) / 250.0) * 250.0, 1000.0, 2000.0))
    steps_per_h = int(round(1.0 / dt_h))
    # t = 0..1 h loading dose
    r_inf[0:steps_per_h] = load_mg  # mg/h over 1 h
    # Maintenance 1000 mg over 1 h at t = 12, 24, ..., 108 h
    for dose_h in range(12, n_hours, 12):
        idx = int(round(dose_h / dt_h))
        if idx + steps_per_h <= n_steps:
            r_inf[idx : idx + steps_per_h] = 1000.0
    return r_inf
