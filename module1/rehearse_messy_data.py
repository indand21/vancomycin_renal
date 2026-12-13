"""Rehearsal of data ingestion with deliberately messy files.

Takes a small clean mock cohort, injects one realistic data-entry fault at a time (wrong
units, missing or malformed cells, duplicated rows, mismatched identifiers, times that are
not hours from the first dose) and records what the loader does with each:

  REJECTED   the loader stops with a message that names the file and the problem
  REPORTED   the cohort loads and the problem appears in the QC issues or the patient's flags
  SILENT     the cohort loads, the affected patient's data are changed or lost, and nothing says so
  CRASH      the loader fails with an unhelpful error
  HARMLESS   the cohort loads and nothing changes

SILENT and CRASH are the outcomes that would hurt on the first real export. The report is
written to results/module1_messy_data/.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.data_io import DataIngestionError, PatientRecord, load_clinical_dataset_with_issues
from module1.make_example_cohort import generate_example_icu35

OUT_DIR = ROOT / "results" / "module1_messy_data"
FILES = ("patients", "dosing", "labs_biomarkers", "urine_collections", "conmeds")
Frames = Dict[str, pd.DataFrame]


def _lab_idx(f: Frames, pid: str, analyte: str, k: int = 0) -> int:
    lab = f["labs_biomarkers"]
    hits = lab.index[(lab["patient_id"] == pid) & (lab["analyte"] == analyte)]
    return int(hits[k])


def _set(df: pd.DataFrame, idx: int, col: str, value) -> None:
    df[col] = df[col].astype(object)
    df.at[idx, col] = value


# Each fault: (name, what a data manager would call it, function that edits the frames for patient pid)
def _faults() -> List[Tuple[str, str, Callable[[Frames, str], None]]]:
    def pt(f: Frames, pid: str) -> int:
        return int(f["patients"].index[f["patients"]["patient_id"] == pid][0])

    def dose0(f: Frames, pid: str) -> int:
        return int(f["dosing"].index[f["dosing"]["patient_id"] == pid][0])

    def urine0(f: Frames, pid: str) -> int:
        return int(f["urine_collections"].index[f["urine_collections"]["patient_id"] == pid][0])

    def add_lab(f: Frames, **row) -> None:
        f["labs_biomarkers"] = pd.concat([f["labs_biomarkers"], pd.DataFrame([row])], ignore_index=True)

    return [
        # ---- demographics ----
        ("height_in_metres", "Height entered in metres (1.73) instead of cm",
         lambda f, p: _set(f["patients"], pt(f, p), "height_cm", 1.73)),
        ("weight_in_pounds", "Weight entered in pounds (330) instead of kg",
         lambda f, p: _set(f["patients"], pt(f, p), "dry_weight_kg", 330.0)),
        ("weight_missing", "Weight left blank",
         lambda f, p: _set(f["patients"], pt(f, p), "dry_weight_kg", np.nan)),
        ("age_missing", "Age left blank",
         lambda f, p: _set(f["patients"], pt(f, p), "age_yr", np.nan)),
        ("age_in_months", "Age entered as 600 (months?)",
         lambda f, p: _set(f["patients"], pt(f, p), "age_yr", 600.0)),
        ("sex_coded_numeric", "Sex coded 1/2 instead of M/F",
         lambda f, p: _set(f["patients"], pt(f, p), "sex", "2")),
        ("sex_blank", "Sex left blank",
         lambda f, p: _set(f["patients"], pt(f, p), "sex", np.nan)),
        ("duplicate_patient_row", "The same patient appears twice in patients.csv",
         lambda f, p: f.__setitem__("patients", pd.concat([f["patients"], f["patients"].iloc[[pt(f, p)]]], ignore_index=True))),
        ("muscle_proxy_unknown_type", "Muscle proxy type spelled differently ('MUAC')",
         lambda f, p: _set(f["patients"], pt(f, p), "muscle_proxy_type", "MUAC")),
        ("muscle_proxy_in_mm", "Mid-arm circumference entered in mm (240)",
         lambda f, p: _set(f["patients"], pt(f, p), "muscle_proxy_value", 240.0)),
        # ---- lab values ----
        ("lab_value_less_than_sign", "Creatinine reported as '<0.2'",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "scr_mg_dL", 1), "value", "<0.2")),
        ("lab_value_decimal_comma", "Vancomycin level typed with a decimal comma ('18,4')",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "vanc_mg_L", 1), "value", "18,4")),
        ("lab_value_text", "Cystatin C cell contains 'haemolysed'",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "cysc_mg_L", 0), "value", "haemolysed")),
        ("scr_umol_labelled_mg_dl", "Creatinine in umol/L entered under the mg/dL label (e.g. 88)",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "scr_mg_dL", 1), "value", 88.0)),
        ("all_scr_umol_labelled_mg_dl", "Every creatinine of a patient is in umol/L under the mg/dL label",
         lambda f, p: f["labs_biomarkers"].__setitem__(
             "value", f["labs_biomarkers"]["value"].where(
                 ~((f["labs_biomarkers"]["patient_id"] == p) & (f["labs_biomarkers"]["analyte"] == "scr_mg_dL")),
                 f["labs_biomarkers"]["value"] * 88.42))),
        ("albumin_g_dl_labelled_g_l", "Albumin in g/dL entered under the g/L label (2.6)",
         lambda f, p: (_set(f["labs_biomarkers"], _lab_idx(f, p, "alb_g_dL", 0), "analyte", "alb_g_L"))),
        ("vanc_level_thousandfold", "Vancomycin level entered in ng/mL-style units (18400)",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "vanc_mg_L", 1), "value", 18400.0)),
        ("analyte_name_variant", "Analyte written 'Creatinine' instead of the contract name",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "scr_mg_dL", 1), "analyte", "Creatinine")),
        ("all_vanc_analyte_variant", "All vancomycin levels of a patient labelled 'vancomycin'",
         lambda f, p: f["labs_biomarkers"].__setitem__(
             "analyte", f["labs_biomarkers"]["analyte"].where(
                 ~((f["labs_biomarkers"]["patient_id"] == p) & (f["labs_biomarkers"]["analyte"] == "vanc_mg_L")), "vancomycin"))),
        ("duplicate_lab_row", "A creatinine row entered twice",
         lambda f, p: f.__setitem__("labs_biomarkers", pd.concat(
             [f["labs_biomarkers"], f["labs_biomarkers"].loc[[_lab_idx(f, p, "scr_mg_dL", 1)]]], ignore_index=True))),
        ("conflicting_values_same_time", "Two different creatinine values at the same time",
         lambda f, p: add_lab(f, patient_id=p, time_h=float(f["labs_biomarkers"].loc[_lab_idx(f, p, "scr_mg_dL", 1), "time_h"]),
                              analyte="scr_mg_dL", value=3.9, assay_method="enzymatic", blq_flag=0)),
        ("duplicate_vanc_level", "A vancomycin level entered twice",
         lambda f, p: f.__setitem__("labs_biomarkers", pd.concat(
             [f["labs_biomarkers"], f["labs_biomarkers"].loc[[_lab_idx(f, p, "vanc_mg_L", 1)]]], ignore_index=True))),
        # ---- times ----
        ("lab_time_missing", "Sampling time left blank for a vancomycin level",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "vanc_mg_L", 1), "time_h", np.nan)),
        ("lab_time_clock_string", "Sampling time given as a clock time ('14:30')",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "vanc_mg_L", 1), "time_h", "14:30")),
        ("lab_time_negative", "Baseline creatinine drawn 6 h before the first dose (time -6)",
         lambda f, p: _set(f["labs_biomarkers"], _lab_idx(f, p, "scr_mg_dL", 0), "time_h", -6.0)),
        ("lab_time_far_before", "A creatinine from 5 days before the first dose (time -120)",
         lambda f, p: add_lab(f, patient_id=p, time_h=-120.0, analyte="scr_mg_dL", value=0.3, assay_method="enzymatic", blq_flag=0)),
        ("times_in_days", "All sampling times of a patient entered in days instead of hours",
         lambda f, p: f["labs_biomarkers"].__setitem__(
             "time_h", f["labs_biomarkers"]["time_h"].where(f["labs_biomarkers"]["patient_id"] != p, f["labs_biomarkers"]["time_h"] / 24.0))),
        ("vanc_level_before_first_dose", "A vancomycin level timed before any dose was given",
         lambda f, p: f["dosing"].__setitem__("start_h", f["dosing"]["start_h"].where(f["dosing"]["patient_id"] != p, f["dosing"]["start_h"] + 30.0))),
        ("first_dose_not_at_zero", "Time zero is ICU admission, so the first dose starts at 9 h and labs are on that clock too",
         lambda f, p: (f["dosing"].__setitem__("start_h", f["dosing"]["start_h"].where(f["dosing"]["patient_id"] != p, f["dosing"]["start_h"] + 9.0)),
                       f["labs_biomarkers"].__setitem__("time_h", f["labs_biomarkers"]["time_h"].where(f["labs_biomarkers"]["patient_id"] != p, f["labs_biomarkers"]["time_h"] + 9.0)))),
        # ---- dosing ----
        ("dose_in_grams", "Dose entered in grams (1.0) instead of mg",
         lambda f, p: f["dosing"].__setitem__("dose_mg", f["dosing"]["dose_mg"].where(f["dosing"]["patient_id"] != p, f["dosing"]["dose_mg"] / 1000.0))),
        ("dose_tenfold", "One dose entered as 10000 mg",
         lambda f, p: _set(f["dosing"], dose0(f, p), "dose_mg", 10000.0)),
        ("duplicate_dose_row", "A dose row entered twice",
         lambda f, p: f.__setitem__("dosing", pd.concat([f["dosing"], f["dosing"].loc[[dose0(f, p)]]], ignore_index=True))),
        ("dose_time_missing", "Start time of a dose left blank",
         lambda f, p: _set(f["dosing"], dose0(f, p), "start_h", np.nan)),
        ("dose_zero", "A dose recorded as 0 mg (held dose)",
         lambda f, p: _set(f["dosing"], dose0(f, p), "dose_mg", 0.0)),
        ("dose_negative_duration", "Infusion duration negative",
         lambda f, p: _set(f["dosing"], dose0(f, p), "duration_h", -1.0)),
        ("dose_duration_minutes", "Infusion duration entered in minutes (60)",
         lambda f, p: f["dosing"].__setitem__("duration_h", f["dosing"]["duration_h"].where(f["dosing"]["patient_id"] != p, 60.0))),
        ("no_doses", "A patient has no dosing rows at all",
         lambda f, p: f.__setitem__("dosing", f["dosing"][f["dosing"]["patient_id"] != p].reset_index(drop=True))),
        # ---- identifiers ----
        ("id_case_mismatch", "Patient ID in lower case in the lab file only",
         lambda f, p: f["labs_biomarkers"].__setitem__("patient_id", f["labs_biomarkers"]["patient_id"].replace({p: p.lower()}))),
        ("id_trailing_space", "Patient ID has a trailing space in the dosing file",
         lambda f, p: f["dosing"].__setitem__("patient_id", f["dosing"]["patient_id"].replace({p: p + " "}))),
        ("orphan_lab_rows", "Lab rows for a patient who is not in patients.csv",
         lambda f, p: add_lab(f, patient_id="ICU_999", time_h=0.0, analyte="scr_mg_dL", value=0.9, assay_method="enzymatic", blq_flag=0)),
        ("no_labs", "A patient has no lab rows at all",
         lambda f, p: f.__setitem__("labs_biomarkers", f["labs_biomarkers"][f["labs_biomarkers"]["patient_id"] != p].reset_index(drop=True))),
        # ---- urine and concomitant drugs ----
        ("urine_volume_in_litres", "Urine volume entered in litres (0.4) instead of mL",
         lambda f, p: _set(f["urine_collections"], urine0(f, p), "urine_vol_mL", 0.4)),
        ("urine_creatinine_mmol", "Urine creatinine in mmol/L under the mg/dL label (value 11.3 times too small)",
         lambda f, p: _set(f["urine_collections"], urine0(f, p), "ucr_mg_dL",
                           round(float(f["urine_collections"].loc[urine0(f, p), "ucr_mg_dL"]) / 11.31, 2))),
        ("urine_end_before_start", "Urine collection end time before its start",
         lambda f, p: _set(f["urine_collections"], urine0(f, p), "end_h", 2.0)),
        ("urine_24h_collection", "A 24-hour urine collection where 4-8 h was planned",
         lambda f, p: _set(f["urine_collections"], urine0(f, p), "end_h", 30.0)),
        ("conmed_unknown_class", "Concomitant drug class not in the contract ('meropenem')",
         lambda f, p: f.__setitem__("conmeds", pd.concat([f["conmeds"], pd.DataFrame([
             {"patient_id": p, "drug_class": "meropenem", "start_h": 0.0, "end_h": 120.0, "daily_dose_mg": 3000.0}])], ignore_index=True))),
        ("steroid_without_dose", "A corticosteroid row with no daily dose",
         lambda f, p: f.__setitem__("conmeds", pd.concat([f["conmeds"], pd.DataFrame([
             {"patient_id": p, "drug_class": "steroid_dex", "start_h": 0.0, "end_h": 120.0, "daily_dose_mg": np.nan}])], ignore_index=True))),
        ("conmed_end_missing", "A piperacillin-tazobactam row with no stop time",
         lambda f, p: f.__setitem__("conmeds", pd.concat([f["conmeds"], pd.DataFrame([
             {"patient_id": p, "drug_class": "piptazo", "start_h": 0.0, "end_h": np.nan, "daily_dose_mg": 13500.0}])], ignore_index=True))),
        # ---- file structure ----
        ("required_column_renamed", "Column 'dose_mg' renamed to 'dose'",
         lambda f, p: f.__setitem__("dosing", f["dosing"].rename(columns={"dose_mg": "dose"}))),
        ("blank_rows", "Blank rows at the end of the lab file",
         lambda f, p: f.__setitem__("labs_biomarkers", pd.concat(
             [f["labs_biomarkers"], pd.DataFrame([{c: np.nan for c in f["labs_biomarkers"].columns}] * 3)], ignore_index=True))),
    ]


def _write(frames: Frames, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        frames[name].to_csv(folder / f"{name}.csv", index=False)


def _record_signature(rec: PatientRecord) -> Dict[str, object]:
    return {
        "weight_kg": rec.weight_kg, "height_cm": rec.height_cm, "age_yr": rec.age_yr, "is_female": rec.is_female,
        "muscle": rec.muscle_ratio_obs, "horizon_h": rec.horizon_h,
        "scr": (tuple(np.round(rec.scr_t, 6)), tuple(np.round(rec.scr_mg_L, 6))),
        "cysc": (tuple(np.round(rec.cysc_t, 6)), tuple(np.round(rec.cysc_mg_L, 6))),
        "vanc": (tuple(np.round(rec.vanc_t, 6)), tuple(np.round(rec.vanc_mg_L, 6))),
        "dose_total_mg": round(float(np.sum(rec.r_inf_05h_mg_h) * 0.5), 3),
        "dose_shape": tuple(np.round(rec.r_inf_05h_mg_h, 6)),
        "urine": (tuple(rec.ucr_windows), tuple(np.round(rec.ucr_mg, 6))),
        "alb": tuple(np.round(rec.alb_1h_g_L, 6)), "cfb": tuple(np.round(rec.cfb_1h_L, 6)),
        "pip": tuple(np.round(rec.piptazo_1h, 6)), "steroid": tuple(np.round(rec.steroid_1h_pred_eq, 6)),
    }


def rehearse(n_patients: int = 6, seed: int = 5) -> pd.DataFrame:
    """Run every fault through the loader and classify the outcome."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean_dir = tmp / "clean"
        generate_example_icu35(clean_dir, n_patients=n_patients, seed=seed)
        clean_frames = {name: pd.read_csv(clean_dir / f"{name}.csv") for name in FILES}
        clean_recs, _, clean_issues = load_clinical_dataset_with_issues(clean_dir)
        # A patient with urine and concomitant drugs, so every fault has something to hit
        with_proxy = set(clean_frames["patients"].loc[clean_frames["patients"]["muscle_proxy_value"].notna(), "patient_id"])
        lab = clean_frames["labs_biomarkers"]
        with_cysc = set(lab.loc[lab["analyte"] == "cysc_mg_L", "patient_id"])
        candidates = (set(clean_frames["urine_collections"]["patient_id"]) & set(clean_frames["conmeds"]["patient_id"])
                      & with_proxy & with_cysc)
        if not candidates:
            raise RuntimeError("the mock cohort has no patient with urine, concomitant drugs, a muscle proxy and cystatin C")
        pid = sorted(candidates)[0]
        clean_sig = {r.patient_id: _record_signature(r) for r in clean_recs}
        clean_flags = {r.patient_id: set(r.qc_flags) for r in clean_recs}
        n_clean_issues = len(clean_issues)

        for name, description, inject in _faults():
            frames = {k: v.copy() for k, v in clean_frames.items()}
            inject(frames, pid)
            folder = tmp / name
            _write(frames, folder)
            try:
                recs, _, issues = load_clinical_dataset_with_issues(folder)
            except DataIngestionError as exc:
                rows.append({"Fault": name, "What_happened_in_the_file": description, "Outcome": "REJECTED",
                             "Consequence": "nothing loaded until fixed", "Loader_says": str(exc)[:260]})
                continue
            except Exception as exc:  # noqa: BLE001 - the point is to catch anything unhelpful
                rows.append({"Fault": name, "What_happened_in_the_file": description, "Outcome": "CRASH",
                             "Consequence": "nothing loaded", "Loader_says": f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            sig = {r.patient_id: _record_signature(r) for r in recs}
            changed = (set(sig) != set(clean_sig)) or any(sig[k] != clean_sig[k] for k in sig if k in clean_sig)
            new_flags = set().union(*[set(r.qc_flags) - clean_flags.get(r.patient_id, set()) for r in recs]) if recs else set()
            new_issues = issues.iloc[n_clean_issues:] if len(issues) > n_clean_issues else issues.iloc[0:0]
            rank = {"EXCLUDED": 0, "DROPPED": 1, "WARNING": 2, "INFO": 3}
            new_issues = new_issues.assign(_r=new_issues["severity"].map(rank)).sort_values("_r", kind="stable")
            said = "; ".join(list(new_issues["problem"].astype(str).unique())[:2] + sorted(new_flags)[:1])
            reported = bool(len(new_issues) or new_flags)
            outcome = "REPORTED" if reported else ("SILENT" if changed else "HARMLESS")
            consequence = ""
            if len(new_issues):
                top = str(new_issues["severity"].iloc[0])
                consequence = {"EXCLUDED": "patient not loaded", "DROPPED": "row or value not used",
                               "WARNING": "used, flagged for checking", "INFO": "handled, logged"}[top]
            elif new_flags:
                consequence = "value not used, flagged"
            rows.append({"Fault": name, "What_happened_in_the_file": description, "Outcome": outcome,
                         "Consequence": consequence, "Loader_says": said[:260] if said else ""})
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = rehearse()
    df.to_csv(OUT_DIR / "messy_data_rehearsal.csv", index=False)
    counts = df["Outcome"].value_counts().to_dict()
    order = ["REJECTED", "REPORTED", "HARMLESS", "SILENT", "CRASH"]
    lines = [
        "# Data-ingestion rehearsal with deliberately messy files",
        "",
        f"{len(df)} realistic data-entry faults, each injected alone into a clean six-patient mock cohort and passed "
        "through `module1.data_io.load_clinical_dataset_with_issues`.",
        "",
        "- REJECTED: the loader stops and names the file and the problem.",
        "- REPORTED: the cohort loads and the problem is listed in the QC issues or the patient's flags.",
        "- HARMLESS: the cohort loads and nothing changes.",
        "- SILENT: the cohort loads, data are changed or lost, and nothing says so.",
        "- CRASH: the loader fails with an unhelpful error.",
        "",
        "Outcome counts: " + ", ".join(f"{k} {counts.get(k, 0)}" for k in order) + ".",
        "Before the loader was rewritten on 11 December 2026 the same 50 faults gave: REJECTED 0, REPORTED 4, HARMLESS 9, "
        "SILENT 32, CRASH 5.",
        "",
        "What the loader does not do: it does not repair values by guessing the unit. A height of 1.73 is reported and "
        "the patient is left out until the file is corrected. A patient whose demographics or dosing history cannot be "
        "trusted is not loaded at all, because every estimate for that patient would rest on them.",
        "",
        "A rehearsal can only cover the faults someone thought of. Read the QC issues file of the first real export "
        "line by line, whatever this table says.",
        "",
        df.to_string(index=False),
    ]
    (OUT_DIR / "messy_data_rehearsal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    main()
