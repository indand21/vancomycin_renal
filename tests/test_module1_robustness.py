"""Tests for the Module 1 gate statistics, true-forecast mode and misspecification scenarios."""

from __future__ import annotations

import dataclasses

import numpy as np

from module1.cohort import NOMINAL, TruthPerturbation, generate_virtual_cohort
from module1.estimator import (
    PANEL_M1B_ALT_CYSC_TDM,
    PANEL_M1B_ALT_CYSC_TDM_FORECAST,
    fit_module1_patient,
    run_tier4_tdm_benchmarks,
)
from module1.stats import (
    bootstrap_patient_indices,
    h1a_gate,
    h1b_gate,
    pooled_mdape,
    pooled_p20,
)


def test_nominal_perturbation_leaves_cohort_unchanged():
    a = generate_virtual_cohort(4, seed=7)
    b = generate_virtual_cohort(4, seed=7, truth=NOMINAL)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa.obs_scr_mg_L, pb.obs_scr_mg_L)
        assert np.array_equal(pa.obs_vanc_mg_L, pb.obs_vanc_mg_L)
        assert np.array_equal(pa.cfb_L, pa.cfb_true_L)  # charted == true when unperturbed


def test_perturbation_changes_physiology_but_not_the_patients():
    """Common random numbers: a scenario re-simulates the same patients with shifted truth."""
    nom = generate_virtual_cohort(4, seed=7)
    low = generate_virtual_cohort(4, seed=7, truth=TruthPerturbation(name="x", g_cr_scale=0.8))
    for pn, pl in zip(nom, low):
        assert pn.phenotype == pl.phenotype and pn.weight_kg == pl.weight_kg
        assert np.array_equal(pn.gfr_true_L_h, pl.gfr_true_L_h)
        # Creatinine mass balance is linear in generation, so true SCr scales by exactly 0.8
        assert np.allclose(pl.c_cr_true_mg_L / pn.c_cr_true_mg_L, 0.8, rtol=1e-4)
        # ...while cystatin C and vancomycin are untouched
        assert np.allclose(pl.c_cysc_true_mg_L, pn.c_cysc_true_mg_L, rtol=1e-6)
        assert np.allclose(pl.auc24_total_true, pn.auc24_total_true, rtol=1e-6)


def test_charted_fluid_balance_error_is_hidden_from_the_estimator_inputs_only():
    truth = TruthPerturbation(name="x", cfb_chart_bias=1.3, cfb_chart_log_sd=0.3)
    nom = generate_virtual_cohort(3, seed=7)
    pert = generate_virtual_cohort(3, seed=7, truth=truth)
    for pn, pp in zip(nom, pert):
        assert np.array_equal(pn.cfb_true_L, pp.cfb_true_L)          # physiology identical
        assert np.array_equal(pn.c_cr_true_mg_L, pp.c_cr_true_mg_L)
        ratio = pp.true_params["cfb_chart_ratio"]
        assert ratio != 1.0 and np.allclose(pp.cfb_L, pp.cfb_true_L * ratio)


def test_forecast_fit_cannot_see_anything_after_the_cutoff():
    """Corrupting every post-48 h observation and covariate must not change the forecast."""
    pt = generate_virtual_cohort(6, seed=11)[3]
    cut = int(PANEL_M1B_ALT_CYSC_TDM_FORECAST.info_cutoff_h)

    def corrupt_after(arr: np.ndarray, times: np.ndarray, factor: float) -> np.ndarray:
        out = arr.copy()
        out[times > cut] *= factor
        return out

    hours = pt.t_grid
    garbled = dataclasses.replace(
        pt,
        obs_scr_mg_L=corrupt_after(pt.obs_scr_mg_L, pt.obs_scr_t, 5.0),
        obs_cysc_mg_L=corrupt_after(pt.obs_cysc_mg_L, pt.obs_cysc_t, 5.0),
        cfb_L=corrupt_after(pt.cfb_L, hours, 3.0),
        alb_g_L=corrupt_after(pt.alb_g_L, hours, 0.5),
        piptazo_active=corrupt_after(pt.piptazo_active + 1.0, hours, 0.0),
        steroid_dose=corrupt_after(pt.steroid_dose + 1.0, hours, 0.0),
        obs_vanc_mg_L=corrupt_after(pt.obs_vanc_mg_L, pt.obs_vanc_t, 9.0),
    )
    # Pre-cutoff covariates were shifted by +1 for pip-tazo/steroid in the garbled copy, so
    # build the reference with the same pre-cutoff values and clean post-cutoff values.
    reference = dataclasses.replace(
        pt, piptazo_active=pt.piptazo_active + 1.0, steroid_dose=pt.steroid_dose + 1.0
    )
    fc_ref = fit_module1_patient(reference, PANEL_M1B_ALT_CYSC_TDM_FORECAST, compute_laplace=False)
    fc_garbled = fit_module1_patient(garbled, PANEL_M1B_ALT_CYSC_TDM_FORECAST, compute_laplace=False)
    assert np.allclose(fc_ref.gfr_hat_L_h, fc_garbled.gfr_hat_L_h, rtol=1e-9)
    assert np.allclose(fc_ref.auc24_total_hat, fc_garbled.auc24_total_hat, rtol=1e-9)

    # The nowcast panel, by contrast, must react to the same corruption
    now_ref = fit_module1_patient(reference, PANEL_M1B_ALT_CYSC_TDM, compute_laplace=False)
    now_garbled = fit_module1_patient(garbled, PANEL_M1B_ALT_CYSC_TDM, compute_laplace=False)
    assert not np.allclose(now_ref.gfr_hat_L_h[cut + 12 :], now_garbled.gfr_hat_L_h[cut + 12 :], rtol=1e-3)


def test_tier4_forecast_comparator_freezes_egfr_at_cutoff():
    pt = generate_virtual_cohort(3, seed=11)[1]
    res = run_tier4_tdm_benchmarks(pt, forecast_cutoff_h=48.0)
    fc = res["Tier4b_MAP_SCrUpdatedTDM_Forecast48h"]
    now = res["Tier4b_MAP_SCrUpdatedTDM"]
    assert np.allclose(fc.cl_vanc_hat_L_h[:49], now.cl_vanc_hat_L_h[:49])
    assert np.allclose(fc.cl_vanc_hat_L_h[48:], fc.cl_vanc_hat_L_h[48])


def test_bootstrap_resamples_patients_not_patient_days():
    idx = bootstrap_patient_indices(10, n_boot=50, seed=1)
    assert idx.shape == (50, 10) and idx.min() >= 0 and idx.max() <= 9
    ape = np.arange(50, dtype=float).reshape(10, 5)
    identity = np.arange(10)[None, :]
    assert pooled_mdape(ape, identity)[0] == pooled_mdape(ape)
    assert pooled_p20(ape, identity)[0] == pooled_p20(ape)


def test_h1a_gate_implements_the_spec_rule():
    rng = np.random.default_rng(0)
    n = 120
    idx = bootstrap_patient_indices(n, n_boot=400, seed=2)
    ref = np.abs(rng.normal(0.0, 22.0, size=(n, 5)))

    # Clearly better on both criteria
    good = h1a_gate("m", ref * 0.5, {"ref": ref}, idx)
    assert good.met_point and good.verdict == "MET"

    # Identical to the comparator: no gain on either criterion
    same = h1a_gate("m", ref.copy(), {"ref": ref}, idx)
    assert not same.met_point and same.verdict == "NOT MET"

    # "OR" rule: MdAPE gain below 3 pp but P20 gain above 5 pp still meets the rule
    ref2 = np.full((n, 5), 21.0)
    model2 = np.full((n, 5), 19.5)   # MdAPE gain 1.5 pp; P20 0% -> 100%
    assert h1a_gate("m", model2, {"ref": ref2}, idx).met_point

    # Must hold against EVERY comparator
    mixed = h1a_gate("m", ref * 0.5, {"weak": ref, "strong": ref * 0.5}, idx)
    assert not mixed.met_point


def test_h1b_gate_requires_lower_error_than_each_comparator():
    rng = np.random.default_rng(1)
    n = 80
    idx = bootstrap_patient_indices(n, n_boot=400, seed=3)
    ref = np.abs(rng.normal(0.0, 25.0, size=(n, 5)))
    assert h1b_gate("m", ref * 0.4, {"a": ref, "b": ref * 0.9}, idx).verdict == "MET"
    assert not h1b_gate("m", ref * 1.5, {"a": ref}, idx).met_point


def test_realtime_prediction_uses_only_data_available_before_each_sample():
    """Corrupting biomarkers measured AFTER a sample must not change that sample's real-time prediction."""
    from module1.estimator import fit_module1_realtime

    pt = generate_virtual_cohort(6, seed=11)[3]
    rt = fit_module1_realtime(pt, PANEL_M1B_ALT_CYSC_TDM)
    # Sample at 83.5 h: creatinine at 96 and 120 h and cystatin C at 96 h come later
    j = int(np.where(pt.obs_vanc_t == 83.5)[0][0])
    later_scr = pt.obs_scr_mg_L.copy(); later_scr[pt.obs_scr_t > 83.5] *= 5.0
    later_cys = pt.obs_cysc_mg_L.copy(); later_cys[pt.obs_cysc_t > 83.5] *= 5.0
    garbled = dataclasses.replace(pt, obs_scr_mg_L=later_scr, obs_cysc_mg_L=later_cys)
    rt_g = fit_module1_realtime(garbled, PANEL_M1B_ALT_CYSC_TDM)
    assert np.isclose(rt.c_vanc_tdm_hat_mg_L[j], rt_g.c_vanc_tdm_hat_mg_L[j], rtol=1e-9)
    # ...whereas the retrospective fit of the same sample does change
    retro = fit_module1_patient(pt, PANEL_M1B_ALT_CYSC_TDM, compute_laplace=False)
    retro_g = fit_module1_patient(garbled, PANEL_M1B_ALT_CYSC_TDM, compute_laplace=False)
    assert not np.isclose(retro.c_vanc_tdm_hat_mg_L[j], retro_g.c_vanc_tdm_hat_mg_L[j], rtol=1e-3)
    # Samples before any new information arrives coincide with the 48-h forecast
    fc = fit_module1_patient(pt, PANEL_M1B_ALT_CYSC_TDM_FORECAST, compute_laplace=False)
    j50 = int(np.where(pt.obs_vanc_t == 50.0)[0][0])
    assert abs(rt.c_vanc_tdm_hat_mg_L[j50] / fc.c_vanc_tdm_hat_mg_L[j50] - 1.0) < 0.05


def test_tier4b_realtime_comparator_never_interpolates_toward_a_future_creatinine():
    pt = generate_virtual_cohort(3, seed=11)[1]
    res = run_tier4_tdm_benchmarks(pt)["Tier4b_MAP_SCrUpdatedTDM_RealTime"]
    # clearance is constant between daily creatinine measurements
    for d in range(5):
        seg = res.cl_vanc_hat_L_h[d * 24 : (d + 1) * 24]
        assert np.allclose(seg, seg[0])


def test_secretion_block_scenario_touches_only_creatinine_in_piptazo_patients():
    """A stronger piperacillin-tazobactam block raises creatinine in the patients who receive
    the drug and changes nothing else: same patients, same GFR, same cystatin C and vancomycin."""
    nom = generate_virtual_cohort(12, seed=7)
    strong = generate_virtual_cohort(12, seed=7, truth=TruthPerturbation(name="x", theta_block_mean=0.80, theta_block_sd=0.15))
    assert any(p.on_piptazo for p in nom) and any(not p.on_piptazo for p in nom)
    for pn, ps in zip(nom, strong):
        assert pn.on_piptazo == ps.on_piptazo and pn.piptazo_start_h == ps.piptazo_start_h
        assert np.array_equal(pn.gfr_true_L_h, ps.gfr_true_L_h)
        assert np.allclose(ps.c_cysc_true_mg_L, pn.c_cysc_true_mg_L, rtol=1e-9)
        assert np.allclose(ps.auc24_total_true, pn.auc24_total_true, rtol=1e-9)
        if pn.on_piptazo:
            assert 0.25 <= pn.true_params["theta_block_i"] <= 0.78       # nominal draw and clip unchanged
            assert ps.true_params["theta_block_i"] > pn.true_params["theta_block_i"]
            assert float(ps.c_cr_true_mg_L[-1]) > float(pn.c_cr_true_mg_L[-1])
        else:
            assert np.array_equal(ps.c_cr_true_mg_L, pn.c_cr_true_mg_L)
