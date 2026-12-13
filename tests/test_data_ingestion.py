"""The loader must never lose or change data without saying so, and never fail unhelpfully."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from module1.data_io import (
    DataIngestionError,
    _to_number,
    load_clinical_dataset,
    load_clinical_dataset_with_issues,
    summarize_issues,
)
from module1.make_example_cohort import generate_example_icu35
from module1.rehearse_messy_data import rehearse


def _write_minimal(folder: Path, patients=None, dosing=None, labs=None, urine=None, conmeds=None) -> None:
    """One ordinary patient, overridable piece by piece."""
    pd.DataFrame(patients if patients is not None else [
        {"patient_id": "A", "age_yr": 50, "sex": "M", "dry_weight_kg": 60.0, "height_cm": 168.0,
         "muscle_proxy_type": "MUAC_cm", "muscle_proxy_value": 22.0, "rrt_start_h": ""},
    ]).to_csv(folder / "patients.csv", index=False)
    pd.DataFrame(dosing if dosing is not None else [
        {"patient_id": "A", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0},
        {"patient_id": "A", "start_h": 12.0, "duration_h": 1.0, "dose_mg": 1000.0},
    ]).to_csv(folder / "dosing.csv", index=False)
    pd.DataFrame(labs if labs is not None else [
        {"patient_id": "A", "time_h": 0.0, "analyte": "scr_mg_dL", "value": 0.9},
        {"patient_id": "A", "time_h": 24.0, "analyte": "scr_mg_dL", "value": 1.0},
        {"patient_id": "A", "time_h": 2.0, "analyte": "vanc_mg_L", "value": 28.0},
        {"patient_id": "A", "time_h": 11.5, "analyte": "vanc_mg_L", "value": 12.0},
    ]).to_csv(folder / "labs_biomarkers.csv", index=False)
    if urine is not None:
        pd.DataFrame(urine).to_csv(folder / "urine_collections.csv", index=False)
    if conmeds is not None:
        pd.DataFrame(conmeds).to_csv(folder / "conmeds.csv", index=False)


def test_rehearsal_has_no_silent_or_crashing_fault():
    """Fifty realistic data-entry faults: every one is rejected, reported or harmless."""
    df = rehearse()
    assert len(df) >= 50
    bad = df[df["Outcome"].isin(["SILENT", "CRASH"])]
    assert bad.empty, bad[["Fault", "Outcome", "Loader_says"]].to_string()
    assert (df["Outcome"] == "REPORTED").sum() >= 45
    # Faults that make a patient's demographics or dosing untrustworthy remove the patient, not just a value
    for fault in ("height_in_metres", "weight_in_pounds", "dose_in_grams", "dose_duration_minutes", "no_doses"):
        assert df.loc[df["Fault"] == fault, "Consequence"].iloc[0] == "patient not loaded", fault


def test_clean_cohort_loads_without_a_single_issue(tmp_path: Path):
    generate_example_icu35(tmp_path, n_patients=8, seed=3)
    records, audit, issues = load_clinical_dataset_with_issues(tmp_path)
    assert len(records) == 8 and len(audit) == 8 and issues.empty
    assert "None" in summarize_issues(issues)


def test_cells_are_parsed_without_guessing():
    assert _to_number("18,4") == (18.4, "decimal_comma")
    assert math.isnan(_to_number("<0.2")[0]) and _to_number("<0.2")[1] == "below_limit"
    assert _to_number(">150")[1] == "above_limit"
    assert _to_number("haemolysed")[1] == "text" and _to_number("14:30")[1] == "text"
    assert _to_number("")[1] == "blank" and _to_number(None)[1] == "blank" and _to_number(float("nan"))[1] == "blank"
    assert _to_number(" 1.5 ") == (1.5, "") and _to_number(3) == (3.0, "")
    assert _to_number("1,234.5")[1] == "text"            # a thousands separator is not guessed at


def test_untrustworthy_demographics_or_dosing_exclude_the_patient(tmp_path: Path):
    _write_minimal(
        tmp_path,
        patients=[
            {"patient_id": "A", "age_yr": 50, "sex": "M", "dry_weight_kg": 60.0, "height_cm": 1.68},     # metres
            {"patient_id": "B", "age_yr": 50, "sex": "F", "dry_weight_kg": 60.0, "height_cm": 168.0},
            {"patient_id": "C", "age_yr": 50, "sex": "M", "dry_weight_kg": 60.0, "height_cm": 168.0},
        ],
        dosing=[
            {"patient_id": "A", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0},
            {"patient_id": "B", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1.0},                       # grams
            {"patient_id": "C", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0},
            {"patient_id": "C", "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0},                    # entered twice
            {"patient_id": "C", "start_h": 12.0, "duration_h": 1.0, "dose_mg": 0.0},                      # held
        ],
        labs=[
            {"patient_id": pid, "time_h": t, "analyte": an, "value": v}
            for pid in ("A", "B", "C")
            for t, an, v in ((0.0, "scr_mg_dL", 0.9), (2.0, "vanc_mg_L", 28.0), (11.5, "vanc_mg_L", 12.0))
        ],
    )
    records, _, issues = load_clinical_dataset_with_issues(tmp_path)
    assert [r.patient_id for r in records] == ["C"]
    excluded = issues[issues["severity"] == "EXCLUDED"].set_index("patient_id")["problem"]
    assert "height_cm = 1.68" in excluded["A"] and "metres" in excluded["A"]
    assert "dose of 1 mg" in excluded["B"] and "grams" in excluded["B"]
    # The duplicated dose is counted once and the held dose ignored: 1000 mg in total, and both are logged
    assert math.isclose(float(np.sum(records[0].r_inf_05h_mg_h) * 0.5), 1000.0)
    c_problems = " | ".join(issues.loc[issues["patient_id"] == "C", "problem"])
    assert "appears more than once" in c_problems and "held dose" in c_problems
    assert "EXCLUDED A" in summarize_issues(issues)


def test_lab_rows_are_dropped_or_merged_only_with_a_record_of_it(tmp_path: Path):
    _write_minimal(tmp_path, labs=[
        {"patient_id": "A", "time_h": -6.0, "analyte": "scr_mg_dL", "value": 0.8},        # pre-dose baseline
        {"patient_id": "A", "time_h": -90.0, "analyte": "scr_mg_dL", "value": 0.5},       # too early
        {"patient_id": "A", "time_h": 24.0, "analyte": "scr_mg_dL", "value": 1.0},
        {"patient_id": "A", "time_h": 24.0, "analyte": "scr_mg_dL", "value": 1.4},        # conflicting
        {"patient_id": "A", "time_h": 48.0, "analyte": "scr_mg_dL", "value": "<0.2"},     # below limit
        {"patient_id": "A", "time_h": 48.0, "analyte": "Creatinine", "value": 1.1},       # unknown name
        {"patient_id": "A", "time_h": 2.0, "analyte": "vanc_mg_L", "value": "28,0"},      # decimal comma
        {"patient_id": "A", "time_h": 2.0, "analyte": "vanc_mg_L", "value": 28.0},        # the same row again
        {"patient_id": "A", "time_h": 11.5, "analyte": "vanc_mg_L", "value": 12.0},
        {"patient_id": "A", "time_h": "14:30", "analyte": "vanc_mg_L", "value": 15.0},    # clock time
        {"patient_id": "A", "time_h": 0.0, "analyte": "alb_g_L", "value": 2.6},           # g/dL under the g/L label
        {"patient_id": "Z", "time_h": 0.0, "analyte": "scr_mg_dL", "value": 0.9},         # nobody
    ])
    records, audit, issues = load_clinical_dataset_with_issues(tmp_path)
    rec = records[0]
    assert np.allclose(rec.scr_t, [0.0, 24.0]) and np.allclose(rec.scr_mg_L, [8.0, 12.0])     # baseline moved; mean of 10 and 14
    assert np.allclose(rec.vanc_t, [2.0, 11.5]) and np.allclose(rec.vanc_mg_L, [28.0, 12.0])
    assert not rec.has_alb
    text = " | ".join(issues["problem"])
    for expected in ("before the first dose", "more than 24 h before", "2 different creatinine values", "below a limit",
                     "'Creatinine' is not in the data contract", "decimal comma", "appears more than once",
                     "not a number of hours", "g/L and g/dL confused", "not in patients.csv"):
        assert expected in text, expected
    assert int(audit["n_issues"].iloc[0]) >= 8 and int(audit["n_blq"].iloc[0]) == 1


def test_analysis_plan_exclusions_are_applied_by_the_pipeline_loader_and_only_warned_by_the_plain_one(tmp_path: Path):
    _write_minimal(
        tmp_path,
        patients=[
            {"patient_id": "ok", "age_yr": 50, "sex": "M", "dry_weight_kg": 60.0, "height_cm": 168.0},
            {"patient_id": "child", "age_yr": 12, "sex": "F", "dry_weight_kg": 40.0, "height_cm": 150.0},
            {"patient_id": "one_level", "age_yr": 60, "sex": "F", "dry_weight_kg": 55.0, "height_cm": 160.0},
            {"patient_id": "rrt_at_start", "age_yr": 60, "sex": "M", "dry_weight_kg": 70.0, "height_cm": 170.0, "rrt_start_h": 0},
        ],
        dosing=[{"patient_id": pid, "start_h": 0.0, "duration_h": 1.0, "dose_mg": 1000.0}
                for pid in ("ok", "child", "one_level", "rrt_at_start")],
        labs=[
            {"patient_id": pid, "time_h": t, "analyte": an, "value": v}
            for pid in ("ok", "child", "rrt_at_start")
            for t, an, v in ((0.0, "scr_mg_dL", 0.9), (2.0, "vanc_mg_L", 28.0), (11.5, "vanc_mg_L", 12.0))
        ] + [
            {"patient_id": "one_level", "time_h": 0.0, "analyte": "scr_mg_dL", "value": 0.9},
            {"patient_id": "one_level", "time_h": 11.5, "analyte": "vanc_mg_L", "value": 12.0},
        ],
    )
    strict, _, strict_issues = load_clinical_dataset_with_issues(tmp_path)
    assert [r.patient_id for r in strict] == ["ok"]
    why = strict_issues[strict_issues["severity"] == "EXCLUDED"].set_index("patient_id")["problem"]
    assert "under 18" in why["child"] and "fewer than two" in why["one_level"] and "already running" in why["rrt_at_start"]

    lenient, _ = load_clinical_dataset(tmp_path)
    assert {r.patient_id for r in lenient} == {"ok", "child", "one_level", "rrt_at_start"}


def test_unusable_files_are_rejected_with_a_message_that_names_the_problem(tmp_path: Path):
    _write_minimal(tmp_path, dosing=[{"patient_id": "A", "start_h": 0.0, "duration_h": 1.0, "dose": 1000.0}])
    with pytest.raises(DataIngestionError, match=r"dosing\.csv is missing required column\(s\) \['dose_mg'\]"):
        load_clinical_dataset_with_issues(tmp_path)

    _write_minimal(tmp_path, patients=[
        {"patient_id": "A", "age_yr": 50, "sex": "M", "dry_weight_kg": 60.0, "height_cm": 168.0},
        {"patient_id": "A", "age_yr": 51, "sex": "M", "dry_weight_kg": 61.0, "height_cm": 168.0},
    ])
    with pytest.raises(DataIngestionError, match="exactly one row per patient"):
        load_clinical_dataset_with_issues(tmp_path)

    (tmp_path / "labs_biomarkers.csv").unlink()
    with pytest.raises(DataIngestionError, match="labs_biomarkers.csv is missing"):
        load_clinical_dataset_with_issues(tmp_path)



def test_only_prednisolone_and_dexamethasone_change_cystatin_c_production(tmp_path: Path):
    """Hydrocortisone and methylprednisolone are accepted in the drug chart, listed in the issues and
    given no effect; prednisolone and dexamethasone enter as prednisolone-equivalent dose per kg."""
    def steroid_trace(rows):
        folder = tmp_path / f"case{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        _write_minimal(folder, conmeds=rows)
        records, audit, issues = load_clinical_dataset_with_issues(folder)
        return records[0], audit, issues

    def row(drug, mg):
        return {"patient_id": "A", "drug_class": drug, "start_h": 0.0, "end_h": 120.0, "daily_dose_mg": mg}

    dex, _, issues_dex = steroid_trace([row("steroid_dex", 6.0)])
    assert math.isclose(float(dex.steroid_1h_pred_eq.max()), 6.0 * 6.67 / 60.0, rel_tol=0.02)   # ramped in over 12 h
    assert len(issues_dex) == 0

    pred, _, _ = steroid_trace([row("steroid_pred", 40.0)])
    assert math.isclose(float(pred.steroid_1h_pred_eq.max()), 40.0 / 60.0, rel_tol=0.02)

    for drug, name in (("steroid_hc", "hydrocortisone"), ("steroid_mpred", "methylprednisolone")):
        rec, audit, issues = steroid_trace([row(drug, 200.0)])
        assert not np.any(rec.steroid_1h_pred_eq), drug
        assert list(issues["severity"]) == ["INFO"] and name in issues["problem"].iloc[0]
        assert "Corticosteroid_without_cystatinC_effect" in str(audit["qc_flags"].iloc[0])

    # given together, only the dexamethasone counts
    both, _, _ = steroid_trace([row("steroid_dex", 6.0), row("steroid_hc", 200.0)])
    assert np.allclose(both.steroid_1h_pred_eq, dex.steroid_1h_pred_eq)
