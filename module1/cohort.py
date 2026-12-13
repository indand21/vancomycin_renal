"""Virtual Indian tertiary ICU cohort generator (ground-truth continuous ODE simulator).

Uses scipy.integrate.solve_ivp (RK45, rtol=1e-7, atol=1e-9) with a 24-hour pre-ICU
burn-in [-24, 0] h so patients start vancomycin therapy at realistic non-steady-state
creatinine and cystatin C levels.

Inverse-crime caveat. In the nominal cohort the generator shares the estimator's structural
equations AND its population prior centres (creatinine generation, secretion law, cystatin C
kinetics, steroid effect, kappa_tub). Only individual random effects, the fluid effect on V1,
and a few time constants differ. Nominal-cohort accuracy is therefore an upper bound: it shows
the estimator works when the model is right, not that the model is right. `TruthPerturbation`
moves the generator's truth away from the estimator's priors so that the benchmark ladder can
be re-run under structural/prior misspecification (see module1/run_robustness_study.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from .equations import (
    PRIORS,
    bsa_mosteller,
    build_vanc_infusion_schedule,
    cr_secretion_fraction,
    fu_vancomycin,
    steroid_cysc_multiplier,
    vancomycin_cl,
)


PHENOTYPES = (
    "ARC_to_AKI",      # 30%: early sepsis hyperfiltration -> Day 3-5 AKI decline
    "Progressive_AKI", # 25%: progressive/abrupt septic AKI
    "Sustained_ARC",   # 20%: persistent hyperdynamic augmented renal clearance
    "Stable_Low_CKD",  # 15%: frail sarcopenic / CKD / DKD low GFR
    "Recovering_AKI",  # 10%: admission AKI recovering Days 2-5
    "Stable_Normal",   #  0% nominally: unremarkable stable renal function (case-mix scenarios only)
)
# The nominal cohort is a deliberate STRESS-TEST mix: every patient has ARC, AKI, CKD or
# recovering AKI, and ~48% have low muscle mass. It is not a representative ICU case mix
# (median baseline SCr ~0.45 mg/dL, ~1 in 5 below 0.3 mg/dL). Accuracy gaps between methods
# measured on it are therefore larger than would be expected in an unselected ICU population.
PHENOTYPE_PROBS = (0.30, 0.25, 0.20, 0.15, 0.10, 0.0)


@dataclass(frozen=True)
class TruthPerturbation:
    """Shifts applied to the data-generating truth but NOT to the estimator's priors.

    All defaults are neutral, in which case the generated cohort is bit-identical to the
    nominal one. Perturbation-specific random draws use a separate per-patient stream, so
    every scenario contains the same patients (common random numbers) and differs only in
    the perturbed physiology/measurement process.
    """

    name: str = "Nominal"
    # Population creatinine generation relative to the Kumar 2018 prior centre
    g_cr_scale: float = 1.0
    # Tubular creatinine secretion law actually operating in the patient
    f_sec_0: float = PRIORS.f_sec_0
    gamma_sec: float = PRIORS.gamma_sec
    # Non-GFR determinants of cystatin C (inflammation, thyroid, adiposity): production
    # and non-renal clearance relative to the Sjostrom 2005 prior centres
    g_cysc_scale: float = 1.0
    cl_nr_cysc_scale: float = 1.0
    # Vancomycin renal clearance proportionality relative to the kappa_tub prior
    kappa_scale: float = 1.0
    # Fraction of tubular creatinine secretion blocked by piperacillin-tazobactam: population
    # mean and between-patient SD. The estimator assumes 0.50 in every patient.
    theta_block_mean: float = 0.50
    theta_block_sd: float = 0.10
    # Assay / collection noise relative to what the estimator's likelihood assumes
    assay_noise_scale: float = 1.0
    # Charted cumulative fluid balance = true * bias * exp(N(0, sd)); charts typically
    # overstate true retention because insensible losses are not recorded
    cfb_chart_bias: float = 1.0
    cfb_chart_log_sd: float = 0.0
    # Case mix (not a model misspecification): phenotype probabilities in PHENOTYPES order
    # and prevalence of low muscle mass
    phenotype_probs: tuple = PHENOTYPE_PROBS
    p_low_muscle: float = 0.48

    @property
    def is_nominal(self) -> bool:
        return self == TruthPerturbation(name=self.name)


NOMINAL = TruthPerturbation()


@dataclass
class VirtualPatient:
    pid: int
    phenotype: str
    age_yr: float
    is_female: bool
    weight_kg: float
    height_cm: float
    bsa_m2: float
    # Muscle mass proxy M / M_ref (true and noisy measured L3/MUAC proxy)
    muscle_ratio_true: float
    muscle_ratio_obs: float
    is_low_muscle: bool
    # Confounder flags & exposures
    on_piptazo: bool
    piptazo_start_h: float
    on_steroid: bool
    steroid_pred_eq_mg_kg_d: float
    # Hourly grid t = 0..120 h (length 121)
    t_grid: np.ndarray
    gfr_true_L_h: np.ndarray
    g_cr_true_mg_h: np.ndarray
    cl_sec_true_L_h: np.ndarray
    f_sec_true: np.ndarray
    cfb_L: np.ndarray
    alb_g_L: np.ndarray
    piptazo_active: np.ndarray
    steroid_dose: np.ndarray
    fu_true: np.ndarray
    cl_vanc_true_L_h: np.ndarray
    c_cr_true_mg_L: np.ndarray
    c_cysc_true_mg_L: np.ndarray
    c_vanc_total_true_mg_L: np.ndarray
    c_vanc_free_true_mg_L: np.ndarray
    r_inf_mg_h: np.ndarray
    # Daily true AUC24 (Days 1..5 -> length 5) and daily mean CL
    auc24_total_true: np.ndarray
    auc24_free_true: np.ndarray
    cl_daily_true: np.ndarray
    # Observed noisy clinical data
    obs_scr_t: np.ndarray
    obs_scr_mg_L: np.ndarray
    obs_cysc_t: np.ndarray
    obs_cysc_mg_L: np.ndarray
    # Timed 6-h urinary Cr excretion on Day 1 [6, 12] h and Day 3 [54, 60] h
    obs_ucr_windows: List[tuple[float, float]]
    obs_ucr_mg: np.ndarray
    obs_ucr_true_mg: np.ndarray
    # Observed vancomycin TDM samples
    obs_vanc_t: np.ndarray
    obs_vanc_mg_L: np.ndarray
    # True individual parameters for identifiability diagnostics
    true_params: Dict[str, float] = field(default_factory=dict)
    # True cumulative fluid balance (cfb_L is what was charted and is all the estimator sees)
    cfb_true_L: Optional[np.ndarray] = None


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))


def _make_gfr_trajectory_fn(phenotype: str, bsa_m2: float, rng: np.random.Generator):
    """Build smooth continuous true GFR(t) in L/h over t in [-24, 120] h."""
    scale = bsa_m2 / 1.73
    base_indian = PRIORS.gfr_ref_L_h_173 * scale  # ~4.80 L/h * BSA/1.73

    if phenotype == "ARC_to_AKI":
        g_pre = base_indian * rng.uniform(0.95, 1.25)
        g_arc = rng.uniform(7.8, 10.6) * scale       # 130-177 mL/min/1.73m2
        g_aki = rng.uniform(1.6, 3.6) * scale        # 27-60 mL/min/1.73m2
        t_drop = rng.uniform(36.0, 68.0)
        slope = rng.uniform(0.08, 0.16)

        def gfr_fn(t: float) -> float:
            # Surge from t=-12 into early ARC around t=6..36, then decline around t_drop
            surge = _sigmoid(0.18 * (t + 8.0))
            decline = _sigmoid(slope * (t - t_drop))
            g = g_pre + (g_arc - g_pre) * surge * (1.0 - decline) + (g_aki - g_pre) * decline
            return max(g, 0.40)

    elif phenotype == "Progressive_AKI":
        g_start = base_indian * rng.uniform(0.75, 1.15)
        g_end = rng.uniform(0.9, 2.7) * scale        # 15-45 mL/min/1.73m2
        t_mid = rng.uniform(12.0, 56.0)
        slope = rng.uniform(0.07, 0.15)

        def gfr_fn(t: float) -> float:
            w = _sigmoid(slope * (t - t_mid))
            return max(g_start + (g_end - g_start) * w, 0.35)

    elif phenotype == "Sustained_ARC":
        g_pre = base_indian * rng.uniform(1.05, 1.35)
        g_arc = rng.uniform(7.8, 10.8) * scale
        drift = rng.uniform(-0.12, 0.08)

        def gfr_fn(t: float) -> float:
            surge = _sigmoid(0.15 * (t + 10.0))
            g = g_pre + (g_arc - g_pre) * surge
            g *= math.exp(drift * max(t, 0.0) / 120.0)
            return max(g, 1.0)

    elif phenotype == "Stable_Low_CKD":
        g_base = rng.uniform(1.6, 3.6) * scale       # 27-60 mL/min/1.73m2
        drift = rng.uniform(-0.18, 0.15)

        def gfr_fn(t: float) -> float:
            return max(g_base * math.exp(drift * max(t, 0.0) / 120.0), 0.45)

    elif phenotype == "Recovering_AKI":
        g_low = rng.uniform(1.2, 2.4) * scale        # 20-40 mL/min/1.73m2
        g_rec = rng.uniform(3.9, 5.8) * scale        # 65-97 mL/min/1.73m2
        t_rec = rng.uniform(36.0, 72.0)
        slope = rng.uniform(0.07, 0.14)

        def gfr_fn(t: float) -> float:
            w = _sigmoid(slope * (t - t_rec))
            return max(g_low + (g_rec - g_low) * w, 0.45)

    elif phenotype == "Stable_Normal":
        g_base = base_indian * rng.uniform(0.80, 1.25)  # 64-100 mL/min/1.73m2
        drift = rng.uniform(-0.10, 0.10)

        def gfr_fn(t: float) -> float:
            return max(g_base * math.exp(drift * max(t, 0.0) / 120.0), 0.45)
    else:
        raise ValueError(f"Unknown phenotype: {phenotype}")

    return gfr_fn


def simulate_virtual_patient(
    pid: int, rng: np.random.Generator, truth: TruthPerturbation = NOMINAL
) -> VirtualPatient:
    # Separate stream for perturbation-only draws keeps the main stream (and therefore the
    # patients) identical across scenarios.
    rng_pert = np.random.default_rng([20261210, pid])
    cfb_chart_ratio = truth.cfb_chart_bias * math.exp(rng_pert.normal(0.0, truth.cfb_chart_log_sd))

    def f_sec_true_fn(gfr):
        return cr_secretion_fraction(gfr, bsa_m2, f_sec_0=truth.f_sec_0, gamma_sec=truth.gamma_sec)

    phenotype = str(rng.choice(PHENOTYPES, p=truth.phenotype_probs))
    is_female = bool(rng.random() < 0.44)
    # Age skewed slightly younger for ARC, older for CKD
    if phenotype == "Sustained_ARC":
        age_yr = float(np.clip(rng.normal(38.0, 11.0), 18.0, 65.0))
    elif phenotype == "Stable_Low_CKD":
        age_yr = float(np.clip(rng.normal(63.0, 10.0), 35.0, 82.0))
    else:
        age_yr = float(np.clip(rng.normal(52.0, 14.0), 20.0, 80.0))

    # Indian tertiary ICU anthropometrics (leaner than Western ICU cohorts)
    height_cm = float(
        np.clip(rng.normal(155.0 if is_female else 167.0, 6.5), 140.0, 185.0)
    )
    weight_kg = float(
        np.clip(rng.normal(53.0 if is_female else 61.0, 9.5), 36.0, 88.0)
    )
    bsa_m2 = bsa_mosteller(weight_kg, height_cm)

    # Muscle mass proxy M / M_ref: ~45% low-muscle-mass / sarcopenic phenotype
    is_low_muscle = bool(rng.random() < truth.p_low_muscle)
    if is_low_muscle:
        muscle_ratio_true = float(np.clip(rng.normal(0.70, 0.10), 0.48, 0.85))
    else:
        muscle_ratio_true = float(np.clip(rng.normal(1.02, 0.11), 0.85, 1.30))
    muscle_ratio_obs = float(
        np.clip(muscle_ratio_true * math.exp(rng.normal(0.0, 0.08)), 0.40, 1.50)
    )

    # Creatinine baseline generation & sepsis suppression (Kumar 2018; Doi 2009)
    g_cr_per_kg = PRIORS.g_cr_female_mg_kg_h if is_female else PRIORS.g_cr_male_mg_kg_h
    eta_g_cr = float(rng.normal(0.0, 0.16))  # diet/vegetarian + unmeasured muscle IIV
    g_cr_0 = truth.g_cr_scale * g_cr_per_kg * weight_kg * (muscle_ratio_true ** 0.85) * math.exp(eta_g_cr)
    delta_sep = float(rng.uniform(0.05, 0.35))
    k_sep = 1.0 / float(rng.uniform(36.0, 72.0))

    # Tubular secretion & piperacillin-tazobactam (Shemesh 1985; Miano 2022)
    eta_sec = float(rng.normal(0.0, 0.22))
    on_piptazo = bool(rng.random() < 0.42)
    piptazo_start_h = float(rng.choice([0.0, 0.0, 12.0, 24.0])) if on_piptazo else 999.0
    if on_piptazo:
        # One standard-normal draw, so every scenario blocks the same patients to the same relative degree
        z_block = (float(rng.normal(0.50, 0.10)) - 0.50) / 0.10
        nominal_block = truth.theta_block_mean == 0.50 and truth.theta_block_sd == 0.10
        lo_b, hi_b = (0.25, 0.78) if nominal_block else (0.05, 0.95)
        theta_block_i = float(np.clip(truth.theta_block_mean + truth.theta_block_sd * z_block, lo_b, hi_b))
    else:
        theta_block_i = 0.0

    # Fluid balance trajectory (Macedo 2010: median +2.7 L Day 2 to +6.5 L Day 7)
    cfb_max = float(rng.uniform(1.5, 7.5))
    cfb_tau = float(rng.uniform(28.0, 64.0))

    def cfb_fn(t: float) -> float:
        if t <= 0.0:
            return 0.0
        return cfb_max * (1.0 - math.exp(-t / cfb_tau))

    # Albumin trajectory (hypoalbuminaemia common in Indian septic ICU)
    alb_0 = float(np.clip(rng.normal(27.5, 5.5), 15.0, 42.0))
    alb_drop = float(rng.uniform(1.0, 5.5))

    def alb_fn(t: float) -> float:
        if t <= 0.0:
            return alb_0
        return max(13.0, alb_0 - alb_drop * (1.0 - math.exp(-t / 48.0)))

    # Corticosteroid exposure (Tsushita 2020; Larsson 2022)
    on_steroid = bool(rng.random() < 0.35)
    # ICU dexamethasone 6 mg/d (~40 mg pred eq -> ~0.65 mg/kg/d) or hydrocortisone/pred
    steroid_pred_eq = float(rng.uniform(0.45, 0.90)) if on_steroid else 0.0
    theta_steroid_i = float(np.clip(rng.normal(0.35, 0.08), 0.15, 0.55))

    # Cystatin C individual kinetics (Sjostrom 2005)
    eta_cysc = float(rng.normal(0.0, 0.15))
    eta_nr_cysc = float(rng.normal(0.0, 0.22))
    g_cysc_0 = truth.g_cysc_scale * PRIORS.g_cysc_ref_mg_h_173 * (bsa_m2 / 1.73) * math.exp(eta_cysc)
    cl_nr_cysc = truth.cl_nr_cysc_scale * PRIORS.cl_nr_cysc_ref_L_h_173 * (bsa_m2 / 1.73) * math.exp(eta_nr_cysc)

    # Vancomycin individual PK parameters (with realistic IIV + slight unmodelled V1 fluid expansion)
    eta_fu = float(rng.normal(0.0, 0.15))
    eta_kappa = float(rng.normal(0.0, 0.12))
    eta_cl_nr_vanc = float(rng.normal(0.0, 0.25))
    eta_v1 = float(rng.normal(0.0, 0.20))
    eta_v2 = float(rng.normal(0.0, 0.20))
    eta_q = float(rng.normal(0.0, 0.15))

    kappa_i = truth.kappa_scale * PRIORS.kappa_tub_vanc * math.exp(eta_kappa)
    cl_nr_vanc_70_i = PRIORS.cl_nr_vanc_L_h_70 * math.exp(eta_cl_nr_vanc)
    v1_0 = PRIORS.v1_L_70 * (weight_kg / 70.0) * math.exp(eta_v1)
    v2_i = PRIORS.v2_L_70 * (weight_kg / 70.0) * math.exp(eta_v2)
    q_i = PRIORS.q_L_h_70 * ((weight_kg / 70.0) ** 0.75) * math.exp(eta_q)
    # Slight unmodelled capillary-leak / fluid effect on V1 (breaks inverse crime!)
    gamma_v1_unmodelled = float(rng.uniform(0.25, 0.65))

    # Volume constants
    phi_tbw = PRIORS.phi_tbw_female if is_female else PRIORS.phi_tbw_male
    v_cr_0 = phi_tbw * weight_kg
    v_cysc_0 = PRIORS.phi_ecw * weight_kg

    gfr_fn = _make_gfr_trajectory_fn(phenotype, bsa_m2, rng)
    r_inf_hourly = build_vanc_infusion_schedule(weight_kg, n_hours=120, dt_h=1.0)

    def piptazo_active_fn(t: float) -> float:
        if not on_piptazo or t < piptazo_start_h:
            return 0.0
        return 1.0 - math.exp(-(t - piptazo_start_h) / 4.0)

    def steroid_mult_fn(t: float) -> float:
        if not on_steroid or t < 0.0:
            return 1.0
        ramp = 1.0 - math.exp(-t / 12.0)  # transcriptional induction lag
        full_mult = float(steroid_cysc_multiplier(steroid_pred_eq, theta_steroid_i))
        return 1.0 + (full_mult - 1.0) * ramp

    def vanc_infusion_fn(t: float) -> float:
        if t < 0.0 or t >= 120.0:
            return 0.0
        idx = int(math.floor(t))
        return float(r_inf_hourly[idx])

    # State vector y = [A_cr, A_cysc, A1_vanc, A2_vanc, Cum_Ucr_excr, Cum_AUC_tot, Cum_AUC_free]
    def ode_rhs(t: float, y: np.ndarray) -> np.ndarray:
        a_cr, a_cys, a1, a2, _, _, _ = y
        gfr = gfr_fn(t)
        cfb = cfb_fn(t)
        alb = alb_fn(t)

        v_cr = v_cr_0 + PRIORS.gamma_fb_cr * cfb
        v_cys = v_cysc_0 + PRIORS.gamma_fb_cysc * cfb
        v1 = v1_0 + gamma_v1_unmodelled * cfb

        g_cr = g_cr_0 * (1.0 - delta_sep * (1.0 - math.exp(-k_sep * max(t, 0.0))))
        f_sec = float(f_sec_true_fn(gfr)) * math.exp(eta_sec)
        cl_sec = gfr * f_sec * (1.0 - theta_block_i * piptazo_active_fn(t))
        cl_cr_ren = gfr + cl_sec

        c_cr = a_cr / v_cr
        da_cr = g_cr - (cl_cr_ren + PRIORS.cl_nr_cr_L_h) * c_cr

        g_cys = g_cysc_0 * steroid_mult_fn(t)
        c_cys = a_cys / v_cys
        da_cys = g_cys - (PRIORS.s_cysc * gfr + cl_nr_cysc) * c_cys

        fu = float(fu_vancomycin(alb, eta_fu=eta_fu))
        cl_vanc = float(vancomycin_cl(gfr, fu, weight_kg, kappa_i, cl_nr_vanc_70_i))
        r_inf = vanc_infusion_fn(t)
        c1 = a1 / v1
        da1 = r_inf - (cl_vanc + q_i) * c1 + (q_i / v2_i) * a2
        da2 = q_i * c1 - (q_i / v2_i) * a2

        d_ucr = cl_cr_ren * c_cr if t >= 0.0 else 0.0
        d_auc_tot = c1 if t >= 0.0 else 0.0
        d_auc_free = fu * c1 if t >= 0.0 else 0.0
        return np.array([da_cr, da_cys, da1, da2, d_ucr, d_auc_tot, d_auc_free])

    # Pre-ICU equilibrium at t = -24 h, then integrate through [-24, 0] to get realistic non-SS t=0
    gfr_m24 = gfr_fn(-24.0)
    f_sec_m24 = float(f_sec_true_fn(gfr_m24)) * math.exp(eta_sec)
    a_cr_m24 = (g_cr_0 / (gfr_m24 * (1.0 + f_sec_m24) + PRIORS.cl_nr_cr_L_h)) * v_cr_0
    a_cys_m24 = (g_cysc_0 / (PRIORS.s_cysc * gfr_m24 + cl_nr_cysc)) * v_cysc_0
    y_m24 = np.array([a_cr_m24, a_cys_m24, 0.0, 0.0, 0.0, 0.0, 0.0])

    sol_pre = solve_ivp(ode_rhs, (-24.0, 0.0), y_m24, method="RK45", rtol=1e-7, atol=1e-9)
    y0 = sol_pre.y[:, -1].copy()
    y0[4:] = 0.0  # reset cumulative urine & AUC integrators at t=0

    # Integrate [0, 120] piece-by-piece across exact infusion discontinuity boundaries
    # Boundaries: 0, 1, 12, 13, 24, 25, ..., 108, 109, 120
    # Also evaluate at exact integer hours 0..120 and TDM half-hours (11.5, 35.5, 59.5, 83.5, 107.5)
    tdm_times = np.array([2.0, 11.5, 35.5, 50.0, 59.5, 83.5, 98.0, 107.5])
    t_grid = np.arange(0.0, 121.0, 1.0)
    all_eval = np.unique(np.concatenate([t_grid, tdm_times]))

    breaks = [0.0]
    for dose_h in range(0, 120, 12):
        breaks.extend([float(dose_h), float(dose_h + 1)])
    breaks.append(120.0)
    breaks = sorted(set(breaks))

    y_at_eval = {}
    y_curr = y0
    y_at_eval[0.0] = y_curr.copy()
    for b0, b1 in zip(breaks[:-1], breaks[1:]):
        seg_eval = all_eval[(all_eval > b0) & (all_eval <= b1)]
        if len(seg_eval) == 0:
            seg_eval = np.array([b1])
        sol = solve_ivp(
            ode_rhs, (b0, b1), y_curr, t_eval=seg_eval, method="RK45", rtol=1e-7, atol=1e-9
        )
        for ti, yi in zip(sol.t, sol.y.T):
            y_at_eval[float(ti)] = yi.copy()
        y_curr = sol.y[:, -1].copy()

    # Extract hourly trajectories
    y_grid = np.vstack([y_at_eval[float(t)] for t in t_grid])
    gfr_arr = np.array([gfr_fn(t) for t in t_grid])
    cfb_arr = np.array([cfb_fn(t) for t in t_grid])
    alb_arr = np.array([alb_fn(t) for t in t_grid])
    pip_arr = np.array([piptazo_active_fn(t) for t in t_grid])
    ster_arr = np.full_like(t_grid, steroid_pred_eq)

    v_cr_arr = v_cr_0 + PRIORS.gamma_fb_cr * cfb_arr
    v_cys_arr = v_cysc_0 + PRIORS.gamma_fb_cysc * cfb_arr
    v1_arr = v1_0 + gamma_v1_unmodelled * cfb_arr

    g_cr_arr = g_cr_0 * (1.0 - delta_sep * (1.0 - np.exp(-k_sep * t_grid)))
    f_sec_arr = f_sec_true_fn(gfr_arr) * math.exp(eta_sec)
    cl_sec_arr = gfr_arr * f_sec_arr * (1.0 - theta_block_i * pip_arr)
    fu_arr = fu_vancomycin(alb_arr, eta_fu=eta_fu)
    cl_vanc_arr = vancomycin_cl(gfr_arr, fu_arr, weight_kg, kappa_i, cl_nr_vanc_70_i)

    c_cr_arr = y_grid[:, 0] / v_cr_arr
    c_cys_arr = y_grid[:, 1] / v_cys_arr
    c_vanc_tot_arr = y_grid[:, 2] / v1_arr
    c_vanc_free_arr = fu_arr * c_vanc_tot_arr

    # Daily exact AUCs (Days 1..5: [0,24], [24,48], [48,72], [72,96], [96,120])
    cum_auc_tot = y_grid[:, 5]
    cum_auc_free = y_grid[:, 6]
    auc24_tot = np.diff(cum_auc_tot[[0, 24, 48, 72, 96, 120]])
    auc24_free = np.diff(cum_auc_free[[0, 24, 48, 72, 96, 120]])
    cl_daily = np.array([np.mean(cl_vanc_arr[d * 24 : (d + 1) * 24 + 1]) for d in range(5)])

    # Noisy observations
    obs_scr_t = np.array([0.0, 24.0, 48.0, 72.0, 96.0, 120.0])
    obs_scr_mg_L = c_cr_arr[obs_scr_t.astype(int)] * np.exp(truth.assay_noise_scale * rng.normal(0.0, 0.05, size=len(obs_scr_t)))

    obs_cysc_t = np.array([0.0, 24.0, 48.0, 72.0, 96.0, 120.0])
    obs_cysc_mg_L = c_cys_arr[obs_cysc_t.astype(int)] * np.exp(truth.assay_noise_scale * rng.normal(0.0, 0.06, size=len(obs_cysc_t)))

    # Timed 6-h urine Cr collections on Day 1 [6, 12] h and Day 3 [54, 60] h (CV 22% collection error)
    obs_ucr_windows = [(6.0, 12.0), (54.0, 60.0)]
    cum_ucr = y_grid[:, 4]
    obs_ucr_true_mg = np.array([cum_ucr[int(t2)] - cum_ucr[int(t1)] for t1, t2 in obs_ucr_windows])
    obs_ucr_mg = obs_ucr_true_mg * np.exp(truth.assay_noise_scale * rng.normal(0.0, 0.22, size=len(obs_ucr_windows)))

    # Observed vancomycin TDM samples (proportional 7% + additive 0.3 mg/L)
    vanc_true_tdm = np.array([
        y_at_eval[float(t)][2] / (v1_0 + gamma_v1_unmodelled * cfb_fn(float(t)))
        for t in tdm_times
    ])
    vanc_sd = np.sqrt((0.07 * vanc_true_tdm) ** 2 + 0.30 ** 2)
    obs_vanc_mg_L = np.maximum(0.5, vanc_true_tdm + truth.assay_noise_scale * rng.normal(0.0, vanc_sd))

    return VirtualPatient(
        pid=pid,
        phenotype=phenotype,
        age_yr=age_yr,
        is_female=is_female,
        weight_kg=weight_kg,
        height_cm=height_cm,
        bsa_m2=bsa_m2,
        muscle_ratio_true=muscle_ratio_true,
        muscle_ratio_obs=muscle_ratio_obs,
        is_low_muscle=is_low_muscle,
        on_piptazo=on_piptazo,
        piptazo_start_h=piptazo_start_h,
        on_steroid=on_steroid,
        steroid_pred_eq_mg_kg_d=steroid_pred_eq,
        t_grid=t_grid,
        gfr_true_L_h=gfr_arr,
        g_cr_true_mg_h=g_cr_arr,
        cl_sec_true_L_h=cl_sec_arr,
        f_sec_true=f_sec_arr,
        cfb_L=cfb_arr * cfb_chart_ratio,
        cfb_true_L=cfb_arr,
        alb_g_L=alb_arr,
        piptazo_active=pip_arr,
        steroid_dose=ster_arr,
        fu_true=fu_arr,
        cl_vanc_true_L_h=cl_vanc_arr,
        c_cr_true_mg_L=c_cr_arr,
        c_cysc_true_mg_L=c_cys_arr,
        c_vanc_total_true_mg_L=c_vanc_tot_arr,
        c_vanc_free_true_mg_L=c_vanc_free_arr,
        r_inf_mg_h=r_inf_hourly,
        auc24_total_true=auc24_tot,
        auc24_free_true=auc24_free,
        cl_daily_true=cl_daily,
        obs_scr_t=obs_scr_t,
        obs_scr_mg_L=obs_scr_mg_L,
        obs_cysc_t=obs_cysc_t,
        obs_cysc_mg_L=obs_cysc_mg_L,
        obs_ucr_windows=obs_ucr_windows,
        obs_ucr_mg=obs_ucr_mg,
        obs_ucr_true_mg=obs_ucr_true_mg,
        obs_vanc_t=tdm_times,
        obs_vanc_mg_L=obs_vanc_mg_L,
        true_params={
            "g_cr_0": g_cr_0,
            "delta_sep": delta_sep,
            "eta_g_cr": eta_g_cr,
            "eta_sec": eta_sec,
            "eta_cysc": eta_cysc,
            "eta_nr_cysc": eta_nr_cysc,
            "theta_block_i": theta_block_i,
            "theta_steroid_i": theta_steroid_i,
            "eta_fu": eta_fu,
            "kappa_i": kappa_i,
            "v1_0": v1_0,
            "v2_i": v2_i,
            "q_i": q_i,
            "cfb_chart_ratio": cfb_chart_ratio,
        },
    )


def generate_virtual_cohort(
    n_patients: int = 150, seed: int = 20261209, truth: TruthPerturbation = NOMINAL
) -> List[VirtualPatient]:
    rng = np.random.default_rng(seed)
    return [simulate_virtual_patient(pid=i, rng=rng, truth=truth) for i in range(n_patients)]
