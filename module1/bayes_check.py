"""Independent full-Bayes check of the Module 1 population calibration (NumPyro / JAX, NUTS).

Why this exists. module1/calibrate.py estimates the six population parameters by maximising a
Laplace-approximated marginal likelihood with a NumPy forward model and finite differences.
This module re-implements the SAME statistical model from the specification in JAX and samples
the full joint posterior (every patient's latent states and the population parameters) with
the No-U-Turn sampler. Nothing is shared with calibrate.py except the physiological constants
and the data loader, so agreement between the two checks three things at once:
  1. the NumPy forward model (an independent code path gives the same predictions),
  2. the Laplace approximation (MCMC integrates the latent states exactly),
  3. the finite-difference optimiser and its curvature-based standard errors.

It is not a check of the model itself: both implementations encode the same assumptions, and
the mock cohort is simulated from them.

Run:  python module1/bayes_check.py --data-dir data/example_icu35
Needs the optional dependencies numpyro and jax (pip install -e .[bayes]).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from module1.calibrate import (
    HYPERPRIOR_LOG_SD,
    POP_PARAM_NAMES,
    PRIOR_POP,
    PopCalibrationParams,
    calibrate_population_params_laplace,
    fit_patient_record,
    laplace_parameter_rse,
)
from module1.data_io import PatientRecord, load_clinical_dataset
from module1.equations import EST, PRIORS

numpyro.enable_x64()
numpyro.set_host_device_count(4)   # lets up to four chains run in parallel on CPU

HORIZON_H = 120
N_KNOTS = 11
KNOT_T = np.arange(0.0, HORIZON_H + 0.1, 12.0)
T_1H = np.arange(0.0, HORIZON_H + 1.0, 1.0)
T_05 = np.arange(0.0, HORIZON_H + 0.25, 0.5)
T_MID_05 = T_05[:-1] + 0.25
T_MID_1H = np.arange(HORIZON_H, dtype=float) + 0.5


def build_arrays(records: List[PatientRecord]) -> Dict[str, np.ndarray]:
    """Stack per-patient data into padded arrays (masks mark real observations)."""
    n = len(records)
    max_scr = max(len(r.scr_t) for r in records)
    max_cys = max(1, max(len(r.cysc_t) for r in records))
    max_ucr = max(1, max(len(r.ucr_windows) for r in records))
    max_vanc = max(len(r.vanc_t) for r in records)

    d: Dict[str, np.ndarray] = {k: np.zeros((n, m)) for k, m in (
        ("v_cr", 121), ("v_cys", 121), ("pip", 121), ("ster_mult", 121), ("fu", 121), ("r_inf", 240),
        ("scr_t", max_scr), ("scr_obs", max_scr), ("scr_m", max_scr),
        ("cys_t", max_cys), ("cys_obs", max_cys), ("cys_m", max_cys),
        ("ucr_obs", max_ucr), ("ucr_sd", max_ucr), ("ucr_m", max_ucr),
        ("vanc_t", max_vanc), ("vanc_obs", max_vanc), ("vanc_m", max_vanc),
    )}
    d["ucr_w"] = np.zeros((n, max_ucr, HORIZON_H))
    for k in ("wt", "bsa", "g_cr_base", "sd_eta_g", "g_cys_base", "cl_nr_cys_base", "scr0", "cys0", "has_cys0", "mu_lg"):
        d[k] = np.zeros(n)

    for i, r in enumerate(records):
        if r.horizon_h != HORIZON_H:
            raise ValueError("bayes_check handles full 120-h records only; drop RRT-censored patients first.")
        phi = PRIORS.phi_tbw_female if r.is_female else PRIORS.phi_tbw_male
        g_per_kg = PRIORS.g_cr_female_mg_kg_h if r.is_female else PRIORS.g_cr_male_mg_kg_h
        bsa_scale = r.bsa_m2 / 1.73
        d["wt"][i], d["bsa"][i] = r.weight_kg, r.bsa_m2
        d["v_cr"][i] = phi * r.weight_kg + PRIORS.gamma_fb_cr * r.cfb_1h_L
        d["v_cys"][i] = PRIORS.phi_ecw * r.weight_kg + PRIORS.gamma_fb_cysc * r.cfb_1h_L
        d["pip"][i] = r.piptazo_1h
        excess = np.maximum(0.0, r.steroid_1h_pred_eq - PRIORS.d_pred_thr_mg_kg_d)
        d["ster_mult"][i] = 1.0 + np.minimum(PRIORS.theta_steroid_cap, PRIORS.theta_steroid_slope * excess)
        d["fu"][i] = 1.0 / (1.0 + PRIORS.k_alb_L_g * np.maximum(r.alb_1h_g_L, 5.0) + PRIORS.k_other_bind)
        d["r_inf"][i] = r.r_inf_05h_mg_h[:240]
        if r.muscle_ratio_obs is not None:
            d["g_cr_base"][i] = g_per_kg * r.weight_kg * (r.muscle_ratio_obs ** 0.85)
            d["sd_eta_g"][i] = EST.sd_eta_g_cr_with_muscle
        else:
            d["g_cr_base"][i] = g_per_kg * r.weight_kg
            d["sd_eta_g"][i] = EST.sd_eta_g_cr_no_muscle
        d["g_cys_base"][i] = PRIORS.g_cysc_ref_mg_h_173 * bsa_scale
        d["cl_nr_cys_base"][i] = PRIORS.cl_nr_cysc_ref_L_h_173 * bsa_scale
        d["mu_lg"][i] = math.log(PRIORS.gfr_ref_L_h_173 * bsa_scale)
        d["scr0"][i] = float(r.scr_mg_L[0]) if len(r.scr_t) else 7.0
        has_cys0 = len(r.cysc_t) > 0 and r.cysc_t[0] <= 6.0
        d["has_cys0"][i] = 1.0 if has_cys0 else 0.0
        d["cys0"][i] = float(r.cysc_mg_L[0]) if has_cys0 else 1.0

        def _fill(tk, ok, mk, t, y):
            m = len(t)
            d[tk][i, :m], d[ok][i, :m], d[mk][i, :m] = t, y, 1.0
            d[ok][i, m:] = 1.0  # harmless placeholder under log()

        _fill("scr_t", "scr_obs", "scr_m", r.scr_t, r.scr_mg_L)
        _fill("cys_t", "cys_obs", "cys_m", r.cysc_t, r.cysc_mg_L)
        _fill("vanc_t", "vanc_obs", "vanc_m", r.vanc_t, r.vanc_mg_L)
        d["ucr_obs"][i, :] = 1.0
        d["ucr_sd"][i, :] = 1.0
        for j, (t1, t2) in enumerate(r.ucr_windows):
            d["ucr_w"][i, j, int(math.floor(t1)) : int(math.ceil(t2))] = 1.0
            d["ucr_obs"][i, j], d["ucr_sd"][i, j], d["ucr_m"][i, j] = r.ucr_mg[j], r.ucr_sigma[j], 1.0
    return d


def _one_compartment(a0, gen, k):
    """Exact step solution of dA/dt = gen - k A on a 1-h grid; returns A at 0..n."""
    def step(a, gk):
        g, kk = gk
        e = jnp.exp(-kk)
        a_new = a * e + (g / kk) * (1.0 - e)
        return a_new, a_new
    _, traj = jax.lax.scan(step, a0, (gen, k))
    return jnp.concatenate([a0[None], traj])


def _two_compartment(r_inf, cl_mid, v1, v2, q, dt=0.5):
    """Exact step solution of the 2-compartment infusion model; returns A1 at 0..n (central amount)."""
    k12, k21 = q / v1, q / v2

    def step(state, rc):
        a1, a2 = state
        r, cl = rc
        k10 = cl / v1
        tr = k10 + k12 + k21
        disc = jnp.sqrt(jnp.maximum(tr * tr - 4.0 * k10 * k21, 1e-16))
        lam1, lam2 = 0.5 * (tr + disc), 0.5 * (tr - disc)
        e1, e2 = jnp.exp(-lam1 * dt), jnp.exp(-lam2 * dt)
        m11, m22 = -(k10 + k12), -k21
        p11 = ((lam1 + m11) * e2 - (lam2 + m11) * e1) / (lam1 - lam2)
        p12 = k21 * (e2 - e1) / (lam1 - lam2)
        p21 = k12 * (e2 - e1) / (lam1 - lam2)
        p22 = ((lam1 + m22) * e2 - (lam2 + m22) * e1) / (lam1 - lam2)
        a1_ss = r / k10
        a2_ss = (k12 / k21) * a1_ss
        d1, d2 = a1 - a1_ss, a2 - a2_ss
        n1 = a1_ss + p11 * d1 + p12 * d2
        n2 = a2_ss + p21 * d1 + p22 * d2
        return (n1, n2), n1

    _, traj = jax.lax.scan(step, (jnp.zeros(()), jnp.zeros(())), (r_inf, cl_mid))
    return jnp.concatenate([jnp.zeros((1,)), traj])


def _patient_predictions(pop, lat, dat):
    """Forward model for one patient: predicted SCr, CysC, urinary Cr amounts and vancomycin at the observation times."""
    kappa, v1_70, v2_70, q_70, g_scale = pop
    lg = jnp.clip(lat["lg"], math.log(0.20), math.log(18.0))
    gfr_1h = jnp.exp(jnp.interp(jnp.asarray(T_1H), jnp.asarray(KNOT_T), lg))
    gfr_mid = 0.5 * (gfr_1h[:-1] + gfr_1h[1:])
    v_cr_mid = 0.5 * (dat["v_cr"][:-1] + dat["v_cr"][1:])
    v_cys_mid = 0.5 * (dat["v_cys"][:-1] + dat["v_cys"][1:])
    pip_mid = 0.5 * (dat["pip"][:-1] + dat["pip"][1:])
    ster_mid = 0.5 * (dat["ster_mult"][:-1] + dat["ster_mult"][1:])

    # Creatinine
    delta_sep = 0.45 * jax.nn.sigmoid(lat["z_sep"])
    g_cr_0 = g_scale * dat["g_cr_base"] * jnp.exp(lat["eta_g"])
    g_cr_mid = g_cr_0 * (1.0 - delta_sep * (1.0 - jnp.exp(-PRIORS.k_sep_h * jnp.asarray(T_MID_1H))))
    gfr_ref = PRIORS.gfr_ref_L_h_173 * dat["bsa"] / 1.73
    f_sec = jnp.minimum(
        PRIORS.f_sec_max, PRIORS.f_sec_0 * (jnp.maximum(gfr_mid, 0.15) / gfr_ref) ** (-PRIORS.gamma_sec)
    ) * jnp.exp(lat["eta_sec"])
    cl_cr_ren = gfr_mid * (1.0 + f_sec * (1.0 - PRIORS.theta_block_piptazo * pip_mid))
    a_cr = _one_compartment(
        dat["scr0"] * jnp.exp(lat["eps0_cr"]) * dat["v_cr"][0], g_cr_mid, (cl_cr_ren + PRIORS.cl_nr_cr_L_h) / v_cr_mid
    )
    c_cr = a_cr / dat["v_cr"]
    ucr_pred = dat["ucr_w"] @ (cl_cr_ren * 0.5 * (c_cr[:-1] + c_cr[1:]))

    # Cystatin C
    g_cys = dat["g_cys_base"] * jnp.exp(lat["eta_cys"])
    cl_nr_cys = dat["cl_nr_cys_base"] * jnp.exp(lat["eta_nr_cys"])
    a_cys0_obs = dat["cys0"] * dat["v_cys"][0]
    a_cys0_ss = g_cys / (PRIORS.s_cysc * gfr_1h[0] + cl_nr_cys) * dat["v_cys"][0]
    a_cys0 = jnp.where(dat["has_cys0"] > 0.5, a_cys0_obs, a_cys0_ss) * jnp.exp(lat["eps0_cys"])
    a_cys = _one_compartment(a_cys0, g_cys * ster_mid, (PRIORS.s_cysc * gfr_mid + cl_nr_cys) / v_cys_mid)
    c_cys = a_cys / dat["v_cys"]

    # Vancomycin
    cl_1h = kappa * jnp.exp(lat["eta_kappa"]) * dat["fu"] * gfr_1h + PRIORS.cl_nr_vanc_L_h_70 * (dat["wt"] / 70.0) ** 0.75
    cl_mid = jnp.interp(jnp.asarray(T_MID_05), jnp.asarray(T_1H), cl_1h)
    v1 = v1_70 * dat["wt"] / 70.0 * jnp.exp(lat["eta_v1"])
    v2 = v2_70 * dat["wt"] / 70.0 * jnp.exp(lat["eta_v2"])
    q = q_70 * (dat["wt"] / 70.0) ** 0.75
    c_vanc = _two_compartment(dat["r_inf"], cl_mid, v1, v2, q) / v1

    t1h, t05 = jnp.asarray(T_1H), jnp.asarray(T_05)
    return (
        jnp.interp(dat["scr_t"], t1h, c_cr),
        jnp.interp(dat["cys_t"], t1h, c_cys),
        ucr_pred,
        jnp.interp(dat["vanc_t"], t05, c_vanc),
    )


LATENT_SCALARS = ("eta_g", "z_sep", "eta_sec", "eta_cys", "eta_nr_cys", "eps0_cr", "eps0_cys", "eta_kappa", "eta_v1", "eta_v2")


def model(data: Dict[str, jnp.ndarray]) -> None:
    n = data["wt"].shape[0]
    # Population parameters: log-normal hyperpriors centred on the literature values
    logs = {
        k: numpyro.sample(f"log_{k}", dist.Normal(math.log(getattr(PRIOR_POP, k)), HYPERPRIOR_LOG_SD[k]))
        for k in POP_PARAM_NAMES
    }
    pop = {k: numpyro.deterministic(k, jnp.exp(v)) for k, v in logs.items()}
    omega = pop["omega_gfr"]

    sd_eps0_cys = jnp.where(data["has_cys0"] > 0.5, EST.sd_eps0_cys_observed, EST.sd_eps0_cys_unobserved)
    with numpyro.plate("patients", n):
        lat = {
            "eta_g": numpyro.sample("eta_g", dist.Normal(0.0, data["sd_eta_g"])),
            "z_sep": numpyro.sample("z_sep", dist.Normal(math.log(0.20 / 0.25), EST.sd_logit_delta_sep)),
            "eta_sec": numpyro.sample("eta_sec", dist.Normal(0.0, EST.sd_eta_sec)),
            "eta_cys": numpyro.sample("eta_cys", dist.Normal(0.0, EST.sd_eta_cysc)),
            "eta_nr_cys": numpyro.sample("eta_nr_cys", dist.Normal(0.0, EST.sd_eta_nr_cysc)),
            "eps0_cr": numpyro.sample("eps0_cr", dist.Normal(0.0, EST.sd_eps0_cr)),
            "eps0_cys": numpyro.sample("eps0_cys", dist.Normal(0.0, sd_eps0_cys)),
            "eta_kappa": numpyro.sample("eta_kappa", dist.Normal(0.0, EST.sd_eta_kappa)),
            "eta_v1": numpyro.sample("eta_v1", dist.Normal(0.0, EST.sd_eta_v1)),
            "eta_v2": numpyro.sample("eta_v2", dist.Normal(0.0, EST.sd_eta_v2)),
        }
    # Latent log-GFR knots with an AR(1) prior around each patient's reference
    lg = numpyro.sample("lg", dist.ImproperUniform(dist.constraints.real, (), event_shape=(n, N_KNOTS)))
    lat["lg"] = lg
    dev = lg - data["mu_lg"][:, None]
    innov = dev[:, 1:] - EST.rho_gfr * dev[:, :-1]
    numpyro.factor(
        "gfr_ar1_prior",
        dist.Normal(0.0, EST.sd_log_gfr0).log_prob(dev[:, 0]).sum() + dist.Normal(0.0, omega).log_prob(innov).sum(),
    )

    pop_vec = (pop["kappa_tub"], pop["v1_70"], pop["v2_70"], pop["q_70"], pop["g_cr_cohort_scale"])
    per_patient = {k: v for k, v in data.items()}
    scr_p, cys_p, ucr_p, vanc_p = jax.vmap(lambda la, da: _patient_predictions(pop_vec, la, da))(lat, per_patient)

    tiny = 1e-6
    ll = (data["scr_m"] * dist.Normal(jnp.log(jnp.maximum(scr_p, tiny)), EST.sigma_log_scr).log_prob(jnp.log(data["scr_obs"]))).sum()
    ll += (data["cys_m"] * dist.Normal(jnp.log(jnp.maximum(cys_p, tiny)), EST.sigma_log_cysc).log_prob(jnp.log(data["cys_obs"]))).sum()
    ll += (data["ucr_m"] * dist.Normal(jnp.log(jnp.maximum(ucr_p, tiny)), data["ucr_sd"]).log_prob(jnp.log(data["ucr_obs"]))).sum()
    sd_v = jnp.sqrt((EST.vanc_prop_sd * jnp.maximum(vanc_p, 1.0)) ** 2 + EST.vanc_add_sd_mg_L ** 2)
    ll += (data["vanc_m"] * dist.Normal(vanc_p, sd_v).log_prob(data["vanc_obs"])).sum()
    numpyro.factor("likelihood", ll)


def forward_agreement(records: List[PatientRecord], data: Dict[str, np.ndarray], pop: PopCalibrationParams) -> float:
    """Largest relative difference between the JAX and NumPy forward models' vancomycin predictions
    when both are given the same latent states (the NumPy MAP states)."""
    worst = 0.0
    jd = {k: jnp.asarray(v) for k, v in data.items()}
    pop_vec = (pop.kappa_tub, pop.v1_70, pop.v2_70, pop.q_70, pop.g_cr_cohort_scale)
    for i, rec in enumerate(records):
        fit = fit_patient_record(rec, pop, use_day1_tdm=True, tdm_cutoff_h=float("inf"), tol=1e-8)
        z = fit.z_map
        lat = {"lg": jnp.asarray(z[:N_KNOTS])}
        for j, name in enumerate(LATENT_SCALARS[:7]):
            lat[name] = jnp.asarray(z[N_KNOTS + j])
        for j, name in enumerate(LATENT_SCALARS[7:]):
            lat[name] = jnp.asarray(z[N_KNOTS + 7 + j]) if len(z) > N_KNOTS + 7 else jnp.asarray(0.0)
        _, _, _, vanc_p = _patient_predictions(pop_vec, lat, {k: v[i] for k, v in jd.items()})
        m = len(rec.vanc_t)
        if m:
            worst = max(worst, float(np.max(np.abs(np.asarray(vanc_p)[:m] / fit.vanc_pred_mg_L - 1.0))))
    return worst


def initial_values(records: List[PatientRecord]) -> Dict[str, np.ndarray]:
    """Start the sampler at each patient's MAP states under the literature priors (speeds warm-up only)."""
    zs = [fit_patient_record(r, PRIOR_POP, use_day1_tdm=True, tdm_cutoff_h=float("inf")).z_map for r in records]
    init = {"lg": np.stack([z[:N_KNOTS] for z in zs])}
    for j, name in enumerate(LATENT_SCALARS):
        init[name] = np.array([z[N_KNOTS + j] if len(z) > N_KNOTS + j else 0.0 for z in zs])
    for k in POP_PARAM_NAMES:
        init[f"log_{k}"] = np.array(math.log(getattr(PRIOR_POP, k)))
    return init


def run_check(
    data_dir: Path | str,
    out_dir: Path | str,
    num_warmup: int = 500,
    num_samples: int = 500,
    num_chains: int = 4,
    seed: int = 20261210,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_all, _ = load_clinical_dataset(Path(data_dir))
    records = [r for r in records_all if r.horizon_h == HORIZON_H and len(r.vanc_t) > 0]
    print(f"[bayes-check] {len(records)} of {len(records_all)} patients have a full {HORIZON_H}-h record and are used by BOTH estimators.")
    data = build_arrays(records)

    print("[bayes-check] Laplace estimate on the same patients...", flush=True)
    lap = calibrate_population_params_laplace(records)
    rse = laplace_parameter_rse(records, lap)
    disagreement = forward_agreement(records, data, lap)
    print(f"[bayes-check] Largest NumPy-vs-JAX difference in predicted vancomycin at identical states: {disagreement:.2e}", flush=True)

    print(f"[bayes-check] NUTS: {num_chains} chains x ({num_warmup} warm-up + {num_samples} samples)...", flush=True)
    kernel = NUTS(model, target_accept_prob=0.85, max_tree_depth=9, init_strategy=init_to_value(values=initial_values(records)))
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains,
                chain_method="parallel" if num_chains > 1 else "sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), {k: jnp.asarray(v) for k, v in data.items()}, extra_fields=("diverging",))
    samples = mcmc.get_samples(group_by_chain=True)
    n_div = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))

    truth_path = Path(data_dir) / "_mock_ground_truth_params.json"
    truth = pd.read_json(truth_path, typ="series").to_dict() if truth_path.exists() else {}
    rows = []
    for k in POP_PARAM_NAMES:
        s = np.asarray(samples[k])
        flat = s.reshape(-1)
        log_sd = float(np.std(np.log(flat)))
        est = getattr(lap, k)
        lo, hi = np.percentile(flat, [2.5, 97.5])
        rows.append({
            "Parameter": k,
            "Laplace_estimate": est,
            "Laplace_RSE_pct": rse.get(k, float("nan")),
            "MCMC_median": float(np.median(flat)),
            "MCMC_log_SD_pct": log_sd * 100.0,
            "MCMC_95CrI_lo": float(lo),
            "MCMC_95CrI_hi": float(hi),
            "Difference_in_posterior_SDs": float(math.log(est / np.median(flat)) / log_sd),
            "Laplace_inside_95CrI": bool(lo <= est <= hi),
            "R_hat": float(numpyro.diagnostics.gelman_rubin(np.log(s))) if s.shape[0] > 1 else float("nan"),
            "ESS": float(numpyro.diagnostics.effective_sample_size(np.log(s))),
            "Mock_truth": truth.get(k) if truth.get(k) is not None else float("nan"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "bayes_check_laplace_vs_mcmc.csv", index=False)

    agree = bool(df["Laplace_inside_95CrI"].all())
    report = "\n".join([
        "# Independent full-Bayes check of the Module 1 calibration",
        f"- Data: `{Path(data_dir).name}`, {len(records)} patients with a full {HORIZON_H}-h record (the {len(records_all) - len(records)} "
        "RRT-censored patients are left out of both fits so the two models are identical).",
        f"- Sampler: NUTS, {num_chains} chains x {num_samples} samples after {num_warmup} warm-up; divergent transitions: {n_div}; "
        f"runtime {time.perf_counter() - t0:.0f}s.",
        f"- Forward-model agreement: with identical latent states the JAX and NumPy implementations predict vancomycin "
        f"concentrations that differ by at most {disagreement:.1e} (relative).",
        "",
        "## What agreement means",
        "The Laplace estimator (NumPy forward model, latent states integrated out by Laplace's method, finite-difference "
        "optimiser) and this sampler (separate JAX implementation, latent states integrated exactly by MCMC, automatic "
        "differentiation) target the same posterior. Agreement supports the forward-model code, the Laplace approximation "
        "and the optimiser. It says nothing about whether the model is right: both encode the same assumptions.",
        "",
        "The Laplace estimate is a posterior mode and the MCMC column a posterior median; for a parameter with a skewed "
        "posterior the two can differ by a fraction of a posterior SD without either being wrong.",
        "",
        df.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        f"**Verdict:** every Laplace estimate lies inside the MCMC 95% credible interval: {'yes' if agree else 'NO'}. "
        f"Largest standardised difference: {df['Difference_in_posterior_SDs'].abs().max():.2f} posterior SDs. "
        f"Largest R-hat: {df['R_hat'].max():.3f}; smallest effective sample size: {df['ESS'].min():.0f}.",
    ])
    (out_dir / "bayes_check_report.md").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Independent NumPyro/NUTS check of the Laplace calibration.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "module1_step4_dryrun"))
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--chains", type=int, default=4)
    a = ap.parse_args()
    run_check(a.data_dir, a.out_dir, num_warmup=a.warmup, num_samples=a.samples, num_chains=a.chains)
