"""Unit and integration tests for Step 4 data ingestion, QC audit, and N~35 calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from module1.calibrate import PRIOR_POP, calibrate_population_params, fit_patient_record
from module1.data_io import load_clinical_dataset, summarize_qc_audit
from module1.make_example_cohort import MOCK_TRUE_SHIFT, generate_example_icu35


def test_unit_standardization_rrt_censoring_and_nonfoley(tmp_path: Path):
    """Verify unit conversions, RRT right-censoring, non-Foley downweighting, and missing CysC handling."""
    pd.DataFrame([
        {
            "patient_id": "P1", "cohort_type": "rich_icu", "age_yr": 50, "sex": "M",
            "dry_weight_kg": 60.0, "height_cm": 168.0, "muscle_proxy_type": "MUAC_cm",
            "muscle_proxy_value": 22.0, "rrt_start_h": 50.0,
        },
        {
            "patient_id": "P2", "cohort_type": "retro_tdm", "age_yr": 45, "sex": "F",
            "dry_weight_kg": 52.0, "height_cm": 156.0, "muscle_proxy_type": "none",
            "muscle_proxy_value": "", "rrt_start_h": "",
        },
    ]).to_csv(tmp_path / "patients.csv", index=False)

    pd.DataFrame([
        {"patient_id": "P1", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1500.0},
        {"patient_id": "P1", "start_h": 12.0, "duration_h": 1.0, "dose_mg": 1000.0},
        {"patient_id": "P1", "start_h": 60.0, "duration_h": 1.0, "dose_mg": 1000.0},  # after RRT
        {"patient_id": "P2", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1250.0},
    ]).to_csv(tmp_path / "dosing.csv", index=False)

    pd.DataFrame([
        # P1 uses umol/L for SCr (88.42 umol/L = 1.0 mg/dL = 10.0 mg/L), g/dL for Alb, mL for CFB
        {"patient_id": "P1", "time_h": 0.0, "analyte": "scr_umol_L", "value": 88.42, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 24.0, "analyte": "scr_mg_dL", "value": 1.2, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 72.0, "analyte": "scr_mg_dL", "value": 3.5, "blq_flag": 0},  # censored by RRT
        {"patient_id": "P1", "time_h": 0.0, "analyte": "cysc_mg_L", "value": 1.2, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 0.0, "analyte": "alb_g_dL", "value": 2.5, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 24.0, "analyte": "cfb_mL", "value": 3000.0, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 11.5, "analyte": "vanc_mg_L", "value": 14.0, "blq_flag": 0},
        {"patient_id": "P1", "time_h": 71.5, "analyte": "vanc_mg_L", "value": 25.0, "blq_flag": 0},  # censored by RRT
        # P2 has SCr only (Regime 1), plus a BLQ vancomycin flag
        {"patient_id": "P2", "time_h": 0.0, "analyte": "scr_mg_dL", "value": 0.7, "blq_flag": 0},
        {"patient_id": "P2", "time_h": 24.0, "analyte": "scr_mg_dL", "value": 0.8, "blq_flag": 0},
        {"patient_id": "P2", "time_h": 11.5, "analyte": "vanc_mg_L", "value": 0.2, "blq_flag": 1},  # BLQ ignored
        {"patient_id": "P2", "time_h": 23.5, "analyte": "vanc_mg_L", "value": 11.0, "blq_flag": 0},
    ]).to_csv(tmp_path / "labs_biomarkers.csv", index=False)

    pd.DataFrame([
        {"patient_id": "P1", "start_h": 6.0, "end_h": 12.0, "urine_vol_mL": 500.0, "ucr_mg_dL": 45.0, "foley_present": 0},
        {"patient_id": "P1", "start_h": 54.0, "end_h": 60.0, "urine_vol_mL": 200.0, "ucr_mg_dL": 30.0, "foley_present": 1},  # censored
    ]).to_csv(tmp_path / "urine_collections.csv", index=False)

    records, audit = load_clinical_dataset(tmp_path)
    assert len(records) == 2
    p1, p2 = records[0], records[1]

    # P1 checks: RRT censored at 50 h, umol/L -> 10.0 mg/L, alb g/dL -> 25.0 g/L, cfb mL -> 3.0 L
    assert p1.horizon_h == 50
    assert p1.rrt_censored is True
    assert len(p1.scr_t) == 2 and math.isclose(p1.scr_mg_L[0], 10.0, rel_tol=1e-3)
    assert math.isclose(p1.alb_1h_g_L[0], 25.0, rel_tol=1e-3)
    assert math.isclose(p1.cfb_1h_L[24], 3.0, rel_tol=1e-3)
    assert len(p1.vanc_t) == 1  # 71.5 h sample censored
    assert len(p1.ucr_windows) == 1 and math.isclose(p1.ucr_sigma[0], 0.35)  # non-Foley downweighted
    assert p1.identifiability_regime == "Regime_4_Fully_Identifiable"

    # P2 checks: Regime 1 (SCr only), BLQ filtered out, fits cleanly without crashing
    assert p2.identifiability_regime == "Regime_1_SCr_Only"
    assert len(p2.vanc_t) == 1
    fit_p1 = fit_patient_record(p1, PRIOR_POP, use_day1_tdm=False, compute_laplace=True)
    fit_p2 = fit_patient_record(p2, PRIOR_POP, use_day1_tdm=False, compute_laplace=True)
    assert np.all(np.isfinite(fit_p1.gfr_1h_L_h)) and np.all(np.isfinite(fit_p2.gfr_1h_L_h))
    assert "Cohort Readiness & QC Audit" in summarize_qc_audit(audit)


def test_shifted_icu_calibration_recovers_direction(tmp_path: Path):
    """Smoke test of the fast two-stage cross-check estimator: V1 & G_Cr move in the true direction."""
    generate_example_icu35(tmp_path, n_patients=12, seed=999)
    recs, _ = load_clinical_dataset(tmp_path)
    pop_cal = calibrate_population_params(recs, n_alternating_cycles=1, method="two_stage")
    # True V1_70=46.0 (> prior 35.0) and G_Cr_scale=0.85 (< prior 1.00)
    assert pop_cal.v1_70 > PRIOR_POP.v1_70 * 1.08
    assert pop_cal.g_cr_cohort_scale < PRIOR_POP.g_cr_cohort_scale
    assert abs(pop_cal.v1_70 - MOCK_TRUE_SHIFT["v1_70"]) < abs(PRIOR_POP.v1_70 - MOCK_TRUE_SHIFT["v1_70"])


def test_very_low_creatinine_is_kept_and_flagged_while_unit_errors_are_dropped(tmp_path: Path):
    """0.12 mg/dL is real in sarcopenic ICU patients; 0.9 'umol/L' and 88 'mg/dL' are unit mistakes."""
    pd.DataFrame([
        {"patient_id": "P1", "cohort_type": "rich_icu", "age_yr": 50, "sex": "F",
         "dry_weight_kg": 42.0, "height_cm": 150.0, "muscle_proxy_type": "none",
         "muscle_proxy_value": "", "rrt_start_h": ""},
    ]).to_csv(tmp_path / "patients.csv", index=False)
    pd.DataFrame([
        {"patient_id": "P1", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0},
    ]).to_csv(tmp_path / "dosing.csv", index=False)
    pd.DataFrame([
        {"patient_id": "P1", "time_h": 0.0, "analyte": "scr_mg_dl", "value": 0.12},     # keep + flag
        {"patient_id": "P1", "time_h": 24.0, "analyte": "scr_mg_dl", "value": 0.45},    # keep
        {"patient_id": "P1", "time_h": 48.0, "analyte": "scr_umol_l", "value": 0.9},    # mg/dL typed as umol/L
        {"patient_id": "P1", "time_h": 72.0, "analyte": "scr_mg_dl", "value": 88.0},    # umol/L typed as mg/dL
    ]).to_csv(tmp_path / "labs_biomarkers.csv", index=False)

    records, audit = load_clinical_dataset(tmp_path)
    p1 = records[0]
    assert len(p1.scr_t) == 2 and math.isclose(p1.scr_mg_L[0], 1.2, rel_tol=1e-6)
    flags = audit.loc[audit["patient_id"] == "P1", "qc_flags"].iloc[0]
    assert "Very_low_SCr_review_0.12" in flags
    assert "Implausible_SCr_umol_0.9" in flags and "Implausible_SCr_88.00" in flags


def test_omega_m_step_uses_expected_not_map_innovations(tmp_path: Path):
    """The Laplace-EM sum of squares adds posterior variance, so it must exceed the MAP sum."""
    generate_example_icu35(tmp_path, n_patients=4, seed=5)
    recs, _ = load_clinical_dataset(tmp_path)
    for rec in recs:
        fit = fit_patient_record(rec, PRIOR_POP, use_day1_tdm=False)
        assert fit.ar_innov_sq_expected > fit.ar_innov_sq_sum > 0.0


def test_parameter_recovery_table_calls_wrong_direction_estimates_what_they_are():
    from module1.calibrate import parameter_recovery_table

    df = pd.DataFrame([
        {"Parameter": "v1_70", "Literature_Prior": 35.0, "Calibrated_Full": 44.6, "Mock_Ground_Truth": 46.0},
        {"Parameter": "v2_70", "Literature_Prior": 45.0, "Calibrated_Full": 35.3, "Mock_Ground_Truth": 50.0},
        {"Parameter": "q_70", "Literature_Prior": 3.22, "Calibrated_Full": 3.14, "Mock_Ground_Truth": 3.22},
        {"Parameter": "omega_gfr", "Literature_Prior": 0.24, "Calibrated_Full": 0.20, "Mock_Ground_Truth": float("nan")},
    ])
    rec = parameter_recovery_table(df).set_index("Parameter")
    assert rec.loc["v1_70", "Verdict"] == "recovered"
    assert rec.loc["v2_70", "Verdict"].startswith("NOT recovered")
    assert rec.loc["q_70", "Verdict"].startswith("prior already at truth")
    assert "omega_gfr" not in rec.index   # no truth defined -> not assessed


def test_laplace_marginal_likelihood_prefers_the_truth_over_prior_and_two_stage_bias(tmp_path: Path):
    """The marginal objective must rank the true population values above the prior and above the
    wrong-direction V2 that the two-stage estimator converges to (35 L vs the true 50 L)."""
    from dataclasses import replace
    from module1.calibrate import PopCalibrationParams, population_laplace_objective

    generate_example_icu35(tmp_path, n_patients=14, seed=999)
    recs, _ = load_clinical_dataset(tmp_path)
    truth = PopCalibrationParams(
        kappa_tub=MOCK_TRUE_SHIFT["kappa_tub"], v1_70=MOCK_TRUE_SHIFT["v1_70"], v2_70=MOCK_TRUE_SHIFT["v2_70"],
        q_70=MOCK_TRUE_SHIFT["q_70"], omega_gfr=PRIOR_POP.omega_gfr, g_cr_cohort_scale=MOCK_TRUE_SHIFT["g_cr_cohort_scale"],
    )
    f_truth, warm = population_laplace_objective(recs, truth)
    f_prior, _ = population_laplace_objective(recs, PRIOR_POP, warm)
    f_bad_v2, _ = population_laplace_objective(recs, replace(truth, v2_70=35.0), warm)
    assert f_truth < f_prior - 5.0
    assert f_truth < f_bad_v2 - 1.0


def test_real_cohort_forecast_ignores_everything_measured_after_the_cutoff(tmp_path: Path):
    """Corrupting post-48 h biomarkers and covariates must not change the forecast fit."""
    from dataclasses import replace
    from module1.calibrate import FORECAST_CUTOFF_H, truncate_record_at

    generate_example_icu35(tmp_path, n_patients=5, seed=21)
    recs, _ = load_clinical_dataset(tmp_path)
    rec = next(r for r in recs if len(r.scr_t) >= 4 and not r.rrt_censored)
    late_s = rec.scr_t > FORECAST_CUTOFF_H
    late_c = rec.cysc_t > FORECAST_CUTOFF_H
    late_h = rec.t_grid_1h > FORECAST_CUTOFF_H
    garbled = replace(
        rec,
        scr_mg_L=np.where(late_s, rec.scr_mg_L * 4.0, rec.scr_mg_L),
        cysc_mg_L=np.where(late_c, rec.cysc_mg_L * 4.0, rec.cysc_mg_L),
        cfb_1h_L=np.where(late_h, rec.cfb_1h_L + 9.0, rec.cfb_1h_L),
        alb_1h_g_L=np.where(late_h, 12.0, rec.alb_1h_g_L),
    )
    assert late_s.any()
    kw = dict(use_day1_tdm=True, info_cutoff_h=FORECAST_CUTOFF_H)
    a = fit_patient_record(rec, PRIOR_POP, **kw)
    b = fit_patient_record(garbled, PRIOR_POP, **kw)
    assert np.allclose(a.vanc_pred_mg_L, b.vanc_pred_mg_L, rtol=1e-9)
    # the nowcast does react
    c = fit_patient_record(rec, PRIOR_POP, use_day1_tdm=True)
    d = fit_patient_record(garbled, PRIOR_POP, use_day1_tdm=True)
    assert not np.allclose(c.vanc_pred_mg_L, d.vanc_pred_mg_L, rtol=1e-3)
    # and the truncated record keeps its vancomycin samples for scoring
    assert len(truncate_record_at(rec, FORECAST_CUTOFF_H).vanc_t) == len(rec.vanc_t)


def test_real_cohort_gate_statistics_handle_unequal_samples_per_patient():
    from module1.stats import gate_from_patient_lists

    rng = np.random.default_rng(4)
    sizes = rng.integers(2, 9, size=30)
    ref = [np.abs(rng.normal(0.0, 25.0, size=k)) for k in sizes]
    good = [a * 0.4 for a in ref]
    g = gate_from_patient_lists("H1a", "m", good, {"ref": ref}, rule="h1a", n_boot=300)
    assert g.verdict == "MET" and g.comparisons[0].d_mdape_pp > 3.0
    same = gate_from_patient_lists("H1a", "m", ref, {"ref": ref}, rule="h1a", n_boot=300)
    assert same.verdict == "NOT MET"
    worse = gate_from_patient_lists("H1b", "m", [a * 1.5 for a in ref], {"ref": ref}, rule="h1b", n_boot=300)
    assert not worse.met_point


def test_tier3_comparators_exist_for_real_records_and_use_no_cystatin_c(tmp_path: Path):
    from dataclasses import replace
    from module1.calibrate import run_record_comparators, strip_record_to_creatinine_only

    generate_example_icu35(tmp_path, n_patients=6, seed=31)
    recs, _ = load_clinical_dataset(tmp_path)
    rec = next(r for r in recs if len(r.cysc_t) > 0 and not r.rrt_censored)
    out = run_record_comparators(rec, pop_for_tdm=PRIOR_POP)
    assert {"Tier3a_Kinetic_eGFR_CalPK", "Tier3c_CrOnlyODE_CalPK"} <= set(out)
    stripped = strip_record_to_creatinine_only(rec)
    assert len(stripped.cysc_t) == 0 and stripped.muscle_ratio_obs is None and float(np.max(stripped.cfb_1h_L)) == 0.0
    # Tier 3c must not change when the patient's cystatin C values change
    altered = replace(rec, cysc_mg_L=rec.cysc_mg_L * 3.0)
    out2 = run_record_comparators(altered, pop_for_tdm=PRIOR_POP)
    assert np.allclose(out["Tier3c_CrOnlyODE_CalPK"].vanc_pred_mg_L, out2["Tier3c_CrOnlyODE_CalPK"].vanc_pred_mg_L)
    assert not np.allclose(out["Tier2a_CKDEPI_CrCysC_CalPK"].vanc_pred_mg_L, out2["Tier2a_CKDEPI_CrCysC_CalPK"].vanc_pred_mg_L)


def test_cystatin_c_only_egfr_matches_the_published_equation():
    from module1.equations import ckd_epi_2012_cysc_L_h

    # Inker 2012, Table 2: 133 x min(Scys/0.8,1)^-0.499 x max(Scys/0.8,1)^-1.328 x 0.996^age [x 0.932 if female]
    to_ml_min = 1000.0 / 60.0
    assert math.isclose(ckd_epi_2012_cysc_L_h(0.8, 50.0, False, 1.73) * to_ml_min, 133.0 * 0.996 ** 50, rel_tol=1e-9)
    assert math.isclose(
        ckd_epi_2012_cysc_L_h(1.6, 50.0, True, 1.73) * to_ml_min, 133.0 * 2.0 ** -1.328 * 0.996 ** 50 * 0.932, rel_tol=1e-9
    )
    assert math.isclose(
        ckd_epi_2012_cysc_L_h(0.6, 30.0, False, 1.73) * to_ml_min, 133.0 * 0.75 ** -0.499 * 0.996 ** 30, rel_tol=1e-9
    )


def test_variance_scaling_is_temporary_and_reaches_model_and_comparators(tmp_path: Path):
    import module1.calibrate as cal

    base = cal.EST
    with cal.iiv_sd_scale(1.5):
        assert math.isclose(cal.EST.sd_eta_kappa, base.sd_eta_kappa * 1.5)
        assert math.isclose(cal.EST.sd_eta_v1, base.sd_eta_v1 * 1.5)
        assert math.isclose(cal.EST.tier4_sd_eta_cl, base.tier4_sd_eta_cl * 1.5)
        assert cal.EST.sd_eta_cysc == base.sd_eta_cysc          # renal random effects untouched
    assert cal.EST is base

    generate_example_icu35(tmp_path, n_patients=2, seed=11)
    rec = load_clinical_dataset(tmp_path)[0][0]
    fit_1 = fit_patient_record(rec, PRIOR_POP, use_day1_tdm=True)
    with cal.iiv_sd_scale(0.67):
        fit_tight = fit_patient_record(rec, PRIOR_POP, use_day1_tdm=True)
    assert not np.allclose(fit_1.vanc_pred_mg_L, fit_tight.vanc_pred_mg_L)
    assert np.allclose(fit_1.vanc_pred_mg_L, fit_patient_record(rec, PRIOR_POP, use_day1_tdm=True).vanc_pred_mg_L)


def test_subgroups_are_defined_from_measurements_and_unclassified_when_those_are_missing(tmp_path: Path):
    from dataclasses import replace

    import module1.calibrate as cal

    generate_example_icu35(tmp_path, n_patients=6, seed=5)
    recs = load_clinical_dataset(tmp_path)[0]
    rec = next(r for r in recs if len(r.cysc_t) and len(r.ucr_windows) and r.has_alb)

    low_alb = replace(rec, alb_1h_g_L=np.full_like(rec.alb_1h_g_L, 20.0))
    assert cal.classify_subgroups(low_alb)[cal.SUBGROUP_LOW_ALB] is True
    assert cal.classify_subgroups(replace(low_alb, has_alb=False))[cal.SUBGROUP_LOW_ALB] is None

    no_urine = cal.MEASUREMENT_REMOVALS["Timed urine"](rec)
    assert cal.classify_subgroups(no_urine)[cal.SUBGROUP_ARC] is None
    no_cys = replace(rec, cysc_t=rec.cysc_t[:0], cysc_mg_L=rec.cysc_mg_L[:0])
    assert cal.classify_subgroups(no_cys)[cal.SUBGROUP_DISCORDANT] is None

    # Tripling the urinary creatinine triples the measured clearance
    crcl = cal.measured_crcl_mL_min_173(rec)
    assert math.isclose(cal.measured_crcl_mL_min_173(replace(rec, ucr_mg=rec.ucr_mg * 3.0)), 3.0 * crcl, rel_tol=1e-9)
    # Halving creatinine at fixed cystatin C pushes eGFRcr/eGFRcys up: a low-muscle patient becomes discordant
    wasted = replace(rec, scr_mg_L=rec.scr_mg_L * 0.4)
    assert cal.classify_subgroups(wasted)[cal.SUBGROUP_DISCORDANT] is True

    clean = replace(rec, piptazo_1h=np.zeros_like(rec.piptazo_1h), steroid_1h_pred_eq=np.zeros_like(rec.steroid_1h_pred_eq))
    assert cal.classify_subgroups(clean)[cal.SUBGROUP_BLOCKER] is False
    assert cal.classify_subgroups(clean)[cal.SUBGROUP_STEROID] is False
    on_steroid = replace(clean, steroid_1h_pred_eq=np.full_like(rec.steroid_1h_pred_eq, 0.5))
    assert cal.classify_subgroups(on_steroid)[cal.SUBGROUP_STEROID] is True


def test_measurement_removal_withholds_only_the_named_measurement_and_tables_are_built(tmp_path: Path):
    import module1.calibrate as cal

    generate_example_icu35(tmp_path, n_patients=6, seed=5)
    recs = load_clinical_dataset(tmp_path)[0]
    rec = next(r for r in recs if len(r.cysc_t) > 1 and len(r.ucr_windows) and r.muscle_ratio_obs is not None)

    late = cal.MEASUREMENT_REMOVALS["Cystatin C after Day 0"](rec)
    assert len(late.cysc_t) >= 1 and np.all(late.cysc_t < 24.0)
    assert len(late.ucr_windows) == len(rec.ucr_windows) and late.muscle_ratio_obs == rec.muscle_ratio_obs
    assert np.array_equal(late.scr_mg_L, rec.scr_mg_L) and np.array_equal(late.vanc_mg_L, rec.vanc_mg_L)
    everything = cal.MEASUREMENT_REMOVALS["All three"](rec)
    assert len(everything.ucr_windows) == 0 and everything.muscle_ratio_obs is None and np.all(everything.cysc_t < 24.0)

    two = [rec, next(r for r in recs if r is not rec)]
    preds, nonstat, removal = cal._predict_fold_job(two, PRIOR_POP, None, True)
    merged, ns, rem = cal._merge_fold_predictions([(preds, nonstat, removal)])
    assert all(len(merged[m]) == 2 for m in cal.CV_METHODS) and len(ns) == 2
    assert rem["All three"]["had_it"][0] is True

    df_rem = cal.measurement_removal_table(merged, rem)
    assert set(df_rem["Measurement_withheld"]) == set(cal.MEASUREMENT_REMOVALS)
    assert np.all(np.isfinite(df_rem["MdAPE_loss_pp"]))
    df_sub = cal.subgroup_accuracy_table(two, merged)
    assert set(df_sub["Subgroup"]) == {"All patients", *cal.SUBGROUPS}
    # two patients: point estimates only, never an interval
    assert df_sub["gain_lo"].isna().all()


def test_sensitivity_settings_change_the_fit_only_inside_their_context():
    """The pre-specified sensitivity settings are off by default, alter the fit when entered and are
    restored on exit. In a stable patient the apparent fall in GFR comes from the assumed sepsis-related
    fall in creatinine generation: removing that assumption removes the fall."""
    import module1.calibrate as cal
    from module1.run_stable_patient_check import FIT_KWARGS, gfr_fall_pct as fall_pct, stable_ckd_record

    base = cal.EST
    assert base.gfr_revert_to == "population" and math.isclose(base.z_delta_sep_prior, math.log(0.20 / 0.25))
    rec = stable_ckd_record()                    # flat creatinine and cystatin C for 72 h
    kw = dict(FIT_KWARGS)

    primary = cal.fit_patient_record(rec, PRIOR_POP, **kw)
    assert fall_pct(primary) > 5.0                       # flat creatinine and cystatin C, yet GFR "falls"

    with cal.estimator_setting(delta_sep_prior=cal.DELTA_SEP_NONE):
        no_sepsis = cal.fit_patient_record(rec, PRIOR_POP, **kw)
    assert abs(fall_pct(no_sepsis)) < 0.5 * fall_pct(primary)

    with cal.estimator_setting(gfr_revert_to="patient"):
        assert cal.EST.gfr_revert_to == "patient"
        own_level = cal.fit_patient_record(rec, PRIOR_POP, **kw)
    assert len(own_level.z_map) == len(primary.z_map) + 1               # one extra latent: the patient's level
    assert np.all(np.isfinite(own_level.gfr_1h_L_h)) and math.isfinite(own_level.laplace_marginal_nll)
    assert not np.allclose(own_level.gfr_1h_L_h, primary.gfr_1h_L_h)
    assert fall_pct(own_level) > 5.0                     # the GFR prior is NOT what causes the apparent fall here

    assert cal.EST is base
    again = cal.fit_patient_record(rec, PRIOR_POP, **kw)
    assert np.array_equal(again.gfr_1h_L_h, primary.gfr_1h_L_h)

    labels = [label for label, _ in cal.SENSITIVITY_SETTINGS]
    assert len(labels) == 4 and len(set(labels)) == 4
    for bad in (dict(gfr_revert_to="nonsense"), dict(delta_sep_prior=0.6)):
        try:
            with cal.estimator_setting(**bad):
                raise AssertionError("an invalid setting was accepted")
        except ValueError:
            pass
