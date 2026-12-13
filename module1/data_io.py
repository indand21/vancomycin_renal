"""Clinical data ingestion, unit standardization, RRT censoring, and QC audit for Module 1.

Reads the 5-CSV tidy clinical data contract (patients.csv, dosing.csv, labs_biomarkers.csv,
optional urine_collections.csv, optional conmeds.csv) into structured PatientRecord objects
compatible with both real hospital exports and mock ICU datasets.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .equations import PRIORS, bsa_mosteller, ckd_epi_2021_cr_L_h


# Indian sex-specific reference medians for normalizing muscle-mass proxies -> M_i / M_ref
MUSCLE_REF_MEDIANS: Dict[str, Tuple[float, float]] = {
    # (male_ref, female_ref)
    "MUAC_cm": (27.5, 26.0),
    "calf_cm": (34.0, 32.5),
    "L3_SMI_cm2_m2": (45.0, 36.0),
    "L3_SMA_cm2": (128.0, 90.0),
    "ratio": (1.0, 1.0),
}

# Corticosteroids whose effect on cystatin C production the model applies, with their
# prednisolone-equivalent conversion factors (mg prednisolone per mg drug). Only two qualify:
# prednisolone (Tsushita 2020, PMID 32705707: the eGFRcys/eGFRcreat ratio falls with dose from
# 0.170 mg/kg/day) and dexamethasone (Pianta 2017, PMID 28315878, in patients; Zhu 2019,
# PMID 31352865, in rats).
STEROID_PRED_EQ: Dict[str, float] = {
    "steroid_dex": 6.67,
    "steroid_pred": 1.00,
}
# Corticosteroids that are accepted in the drug chart but given NO effect on cystatin C:
# Tsushita 2020 found no relation between dose and the eGFR ratio for either. Each such row is
# listed in the QC issues (INFO), so their presence in a cohort is visible.
STEROIDS_NOT_APPLIED: Dict[str, str] = {
    "steroid_mpred": "methylprednisolone",
    "steroid_hc": "hydrocortisone",
}

SECRETION_BLOCKERS = {"piptazo", "tmp_smx", "cimetidine"}

# Serum creatinine plausibility (internal unit mg/L; 10 mg/L = 1 mg/dL).
# Values outside [MIN, MAX] are dropped with a QC flag; values below REVIEW are kept and flagged.
# The floor sits at a typical enzymatic-assay reporting limit (0.05 mg/dL), not at a level that
# sarcopenic, fluid-loaded ICU patients genuinely reach (0.10-0.15 mg/dL).
SCR_MIN_MG_L = 0.5
SCR_REVIEW_BELOW_MG_L = 1.5
SCR_MAX_MG_L = 200.0


@dataclass
class PatientRecord:
    """Standardized clinical record for a single ICU/TDM patient on a 0.5-h/1-h horizon."""
    patient_id: str
    cohort_type: str
    age_yr: float
    is_female: bool
    weight_kg: float
    height_cm: float
    bsa_m2: float
    muscle_proxy_type: str
    muscle_ratio_obs: Optional[float]  # None if unavailable
    horizon_h: int                     # integer hours up to max(120, last_obs) censored at RRT
    rrt_censored: bool
    identifiability_regime: str        # Regime_1..4 per Section 5 of Spec
    # Infusion schedule on 0.5-h grid (length 2 * horizon_h, in mg/h)
    r_inf_05h_mg_h: np.ndarray
    # Covariate trajectories on 1-h grid (length horizon_h + 1)
    t_grid_1h: np.ndarray
    cfb_1h_L: np.ndarray
    alb_1h_g_L: np.ndarray
    piptazo_1h: np.ndarray
    steroid_1h_pred_eq: np.ndarray
    has_cfb: bool
    has_alb: bool
    # Observed biomarkers (in internal units: mg/L, mg, h)
    scr_t: np.ndarray
    scr_mg_L: np.ndarray
    cysc_t: np.ndarray
    cysc_mg_L: np.ndarray
    ucr_windows: List[Tuple[float, float]]
    ucr_mg: np.ndarray
    ucr_sigma: np.ndarray              # 0.22 if Foley present, 0.35 if non-Foley
    # Observed vancomycin concentrations (mg/L)
    vanc_t: np.ndarray
    vanc_mg_L: np.ndarray
    # QC warnings for this patient
    qc_flags: List[str] = field(default_factory=list)


def _normalize_muscle_proxy(
    proxy_type: str, value: float, is_female: bool
) -> Optional[float]:
    if not proxy_type or str(proxy_type).lower() in ("none", "nan", ""):
        return None
    if value is None or (isinstance(value, float) and math.isnan(value)) or value <= 0:
        return None
    key = str(proxy_type).strip()
    if key not in MUSCLE_REF_MEDIANS:
        return None
    ref_m, ref_f = MUSCLE_REF_MEDIANS[key]
    ref = ref_f if is_female else ref_m
    return float(np.clip(value / ref, 0.35, 1.65))


def _interp_covariate_1h(
    times: np.ndarray, values: np.ndarray, t_grid: np.ndarray, default_val: float
) -> Tuple[np.ndarray, bool]:
    if len(times) == 0:
        return np.full_like(t_grid, default_val, dtype=np.float64), False
    order = np.argsort(times)
    t_s = times[order]
    v_s = values[order]
    # Deduplicate identical timestamps by averaging
    u_t, inv = np.unique(t_s, return_inverse=True)
    u_v = np.array([np.mean(v_s[inv == k]) for k in range(len(u_t))], dtype=np.float64)
    arr = np.interp(t_grid, u_t, u_v, left=u_v[0], right=u_v[-1])
    return arr, True


ISSUE_COLUMNS = ["file", "patient_id", "severity", "problem", "action"]
# Severities: EXCLUDED = the patient is not loaded; DROPPED = a row or value is not used;
# WARNING = used, but someone must check it; INFO = handled as intended, recorded for the audit trail.

# Plausibility limits. Outside them the value is not used; the message suggests the likely unit slip.
AGE_YR_RANGE = (18.0, 110.0)
WEIGHT_KG_RANGE = (25.0, 250.0)
HEIGHT_CM_RANGE = (120.0, 220.0)
DOSE_MG_RANGE = (100.0, 4000.0)
INFUSION_H_RANGE = (0.25, 6.0)
VANC_MG_L_RANGE = (0.5, 150.0)
CYSC_MG_L_RANGE = (0.20, 15.0)
ALB_G_L_RANGE = (8.0, 60.0)
CFB_L_RANGE = (-15.0, 35.0)
MUSCLE_RATIO_RANGE = (0.35, 1.65)
URINE_CR_MG_DL_POSSIBLE = (2.0, 600.0)
# Measured creatinine clearance from a timed urine against eGFR from serum creatinine: low muscle mass,
# augmented clearance and non-steady state move the ratio by a factor of two or three, a unit slip by ten.
URINE_CRCL_TO_EGFR_RATIO_RANGE = (0.2, 5.0)
URINE_HOURS_PLANNED_MAX = 12.0
PRE_DOSE_BASELINE_WINDOW_H = 24.0
KNOWN_ANALYTES = (
    "scr_mg_dl", "scr_umol_l", "cysc_mg_l", "alb_g_l", "alb_g_dl", "cfb_l", "cfb_ml", "vanc_mg_l",
)
REQUIRED_COLUMNS = {
    "patients.csv": ("patient_id", "age_yr", "sex", "dry_weight_kg", "height_cm"),
    "dosing.csv": ("patient_id", "start_h", "duration_h", "dose_mg"),
    "labs_biomarkers.csv": ("patient_id", "time_h", "analyte", "value"),
    "urine_collections.csv": ("patient_id", "start_h", "end_h", "urine_vol_mL", "ucr_mg_dL"),
    "conmeds.csv": ("patient_id", "drug_class", "start_h", "end_h"),
}


class DataIngestionError(ValueError):
    """The dataset cannot be loaded; the message names the file and the problem."""


def _to_number(x) -> Tuple[float, str]:
    """Parse one cell. Returns (value, note); note is '' for a clean number, otherwise one of
    'blank', 'decimal_comma', 'below_limit', 'above_limit', 'text'."""
    if x is None:
        return float("nan"), "blank"
    if isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool):
        v = float(x)
        return (v, "") if math.isfinite(v) else (float("nan"), "blank")
    s = str(x).strip()
    if s == "" or s.lower() in ("nan", "na", "n/a", "null", "none"):
        return float("nan"), "blank"
    try:
        v = float(s)
        return (v, "") if math.isfinite(v) else (float("nan"), "blank")
    except ValueError:
        pass
    if s[0] in "<>":
        try:
            float(s[1:].strip().replace(",", "."))
            return float("nan"), "below_limit" if s[0] == "<" else "above_limit"
        except ValueError:
            return float("nan"), "text"
    if s.count(",") == 1 and s.count(".") == 0:
        try:
            return float(s.replace(",", ".")), "decimal_comma"
        except ValueError:
            return float("nan"), "text"
    return float("nan"), "text"


def _read_csv(path: Path, name: str, required: bool) -> Optional[pd.DataFrame]:
    if not path.exists():
        if required:
            raise DataIngestionError(f"{name} is missing from {path.parent}")
        return None
    try:
        df = pd.read_csv(path, dtype=object, keep_default_na=True)
    except Exception as exc:  # noqa: BLE001
        raise DataIngestionError(f"{name} could not be read as a CSV file: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise DataIngestionError(
            f"{name} is missing required column(s) {missing}; it has {list(df.columns)}. "
            "Column names must match the data contract exactly."
        )
    return df.dropna(how="all").reset_index(drop=True)


def load_clinical_dataset_with_issues(
    data_dir: Path | str, default_horizon_h: int = 120, apply_plan_exclusions: bool = True
) -> Tuple[List[PatientRecord], pd.DataFrame, pd.DataFrame]:
    """Load, standardise, censor at RRT and audit a clinical dataset, and say what was wrong with it.

    Returns (records, per-patient audit, issues). Every cell that could not be used, every row
    that was dropped and every patient that was left out appears in `issues` with the file, the
    patient, what was found and what was done. Nothing is repaired by guessing: a value outside
    its plausible range is not converted to the unit it was probably entered in.

    A patient whose demographics or dosing history cannot be trusted is EXCLUDED, because every
    estimate for that patient would rest on them. With apply_plan_exclusions=True the exclusions
    of the analysis plan that the files can show are applied as well (age under 18; renal
    replacement running at time zero; no baseline creatinine; fewer than two vancomycin
    concentrations); with False they are reported as warnings.

    Raises DataIngestionError when a required file or column is missing or patients.csv is ambiguous.
    """
    data_dir = Path(data_dir)
    issues: List[Dict[str, object]] = []

    def issue(file: str, pid: object, severity: str, problem: str, action: str) -> None:
        issues.append({"file": file, "patient_id": str(pid), "severity": severity, "problem": problem, "action": action})

    df_pt = _read_csv(data_dir / "patients.csv", "patients.csv", True)
    df_dose = _read_csv(data_dir / "dosing.csv", "dosing.csv", True)
    df_lab = _read_csv(data_dir / "labs_biomarkers.csv", "labs_biomarkers.csv", True)
    df_urine = _read_csv(data_dir / "urine_collections.csv", "urine_collections.csv", False)
    if df_urine is None:
        df_urine = pd.DataFrame(columns=list(REQUIRED_COLUMNS["urine_collections.csv"]) + ["foley_present"])
    df_conmed = _read_csv(data_dir / "conmeds.csv", "conmeds.csv", False)
    if df_conmed is None:
        df_conmed = pd.DataFrame(columns=list(REQUIRED_COLUMNS["conmeds.csv"]) + ["daily_dose_mg"])

    # ---- patient identifiers: strings, surrounding whitespace removed (and reported) ----
    frames = {"patients.csv": df_pt, "dosing.csv": df_dose, "labs_biomarkers.csv": df_lab,
              "urine_collections.csv": df_urine, "conmeds.csv": df_conmed}
    for name in list(frames):
        df = frames[name]
        if len(df) == 0:
            continue
        blank = df["patient_id"].isna() | df["patient_id"].astype(str).str.strip().isin(["", "nan", "None"])
        if blank.any():
            issue(name, "", "DROPPED", f"{int(blank.sum())} row(s) with no patient_id", "rows not used")
            df = df[~blank].reset_index(drop=True)
        raw = df["patient_id"].astype(str)
        stripped = raw.str.strip()
        for pid in sorted(set(stripped[raw != stripped])):
            issue(name, pid, "INFO", "patient_id had leading or trailing spaces", "spaces removed")
        df = df.copy()
        df["patient_id"] = stripped
        frames[name] = df
    df_pt, df_dose, df_lab = frames["patients.csv"], frames["dosing.csv"], frames["labs_biomarkers.csv"]
    df_urine, df_conmed = frames["urine_collections.csv"], frames["conmeds.csv"]

    # ---- patients.csv: one row per patient ----
    dup_ids = sorted(set(df_pt["patient_id"][df_pt["patient_id"].duplicated(keep=False)]))
    for pid in dup_ids:
        rows = df_pt[df_pt["patient_id"] == pid]
        if len(rows.astype(str).drop_duplicates()) > 1:
            raise DataIngestionError(
                f"patients.csv has {len(rows)} rows for patient_id {pid!r} with different contents; "
                "it must have exactly one row per patient."
            )
        issue("patients.csv", pid, "INFO", f"{len(rows)} identical rows for this patient", "one kept")
    df_pt = df_pt.drop_duplicates(subset="patient_id", keep="first").reset_index(drop=True)
    known_ids = set(df_pt["patient_id"])
    lower_to_id = {pid.lower(): pid for pid in known_ids}

    # ---- rows that belong to nobody ----
    for name, df in (("dosing.csv", df_dose), ("labs_biomarkers.csv", df_lab),
                     ("urine_collections.csv", df_urine), ("conmeds.csv", df_conmed)):
        if len(df) == 0:
            continue
        for pid, n in df.loc[~df["patient_id"].isin(known_ids), "patient_id"].value_counts().items():
            hint = ""
            if pid.lower() in lower_to_id:
                hint = f" (differs only in letter case from {lower_to_id[pid.lower()]!r}; identifiers must match exactly)"
            issue(name, pid, "DROPPED", f"{int(n)} row(s) for a patient_id that is not in patients.csv{hint}", "rows not used")

    records: List[PatientRecord] = []
    audit_rows: List[Dict[str, object]] = []

    for _, row in df_pt.iterrows():
        pid = str(row["patient_id"])
        qc_flags: List[str] = []
        n_before = len(issues)
        exclude: List[str] = []       # reasons this patient cannot be loaded
        plan_excl: List[str] = []     # analysis-plan exclusions the files can show

        # ---------------- demographics ----------------
        def demo(col: str, lo: float, hi: float, unit_hint: str) -> float:
            v, note = _to_number(row.get(col))
            if note in ("blank", "text", "below_limit", "above_limit"):
                exclude.append(f"{col} is missing or not a number ({row.get(col)!r})")
                return float("nan")
            if not (lo <= v <= hi):
                exclude.append(f"{col} = {v:g} is outside {lo:g}-{hi:g}{unit_hint}")
                return float("nan")
            return v

        age_v, age_note = _to_number(row.get("age_yr"))
        if age_note in ("blank", "text", "below_limit", "above_limit") or not math.isfinite(age_v):
            exclude.append(f"age_yr is missing or not a number ({row.get('age_yr')!r})")
            age_yr = float("nan")
        elif age_v > AGE_YR_RANGE[1] or age_v <= 0.0:
            exclude.append(f"age_yr = {age_v:g} is not a plausible age in years")
            age_yr = float("nan")
        else:
            age_yr = age_v
            if age_yr < AGE_YR_RANGE[0]:
                plan_excl.append(f"age {age_yr:g} years is under 18")
        weight_kg = demo("dry_weight_kg", WEIGHT_KG_RANGE[0], WEIGHT_KG_RANGE[1], " kg (entered in pounds, or a typing slip?)")
        height_cm = demo("height_cm", HEIGHT_CM_RANGE[0], HEIGHT_CM_RANGE[1], " cm (entered in metres or inches?)")
        sex_cell = row.get("sex")
        sex_raw = str(sex_cell).strip().lower() if pd.notna(sex_cell) else ""
        if sex_raw in ("f", "female", "w", "woman"):
            is_female = True
        elif sex_raw in ("m", "male", "man"):
            is_female = False
        else:
            exclude.append(f"sex code {sex_cell!r} is not recognised (use M or F)")
            is_female = False
        ct_cell = row.get("cohort_type", "rich_icu")
        cohort_type = str(ct_cell) if pd.notna(ct_cell) else "rich_icu"

        m_type_raw = row.get("muscle_proxy_type", "none")
        m_type = str(m_type_raw).strip() if pd.notna(m_type_raw) else "none"
        m_val, _ = _to_number(row.get("muscle_proxy_value"))
        muscle_ratio: Optional[float] = None
        if m_type.lower() not in ("none", "nan", ""):
            if m_type not in MUSCLE_REF_MEDIANS:
                issue("patients.csv", pid, "WARNING",
                      f"muscle_proxy_type {m_type!r} is not one of {sorted(MUSCLE_REF_MEDIANS)}", "muscle proxy not used")
            elif not math.isfinite(m_val) or m_val <= 0.0:
                issue("patients.csv", pid, "WARNING", "muscle_proxy_value is missing or not a positive number "
                      f"({row.get('muscle_proxy_value')!r})", "muscle proxy not used")
            else:
                ref_m, ref_f = MUSCLE_REF_MEDIANS[m_type]
                ratio = m_val / (ref_f if is_female else ref_m)
                if MUSCLE_RATIO_RANGE[0] <= ratio <= MUSCLE_RATIO_RANGE[1]:
                    muscle_ratio = float(ratio)
                else:
                    issue("patients.csv", pid, "WARNING",
                          f"muscle_proxy_value {m_val:g} ({m_type}) is {ratio:.2f} times the reference, outside "
                          f"{MUSCLE_RATIO_RANGE[0]}-{MUSCLE_RATIO_RANGE[1]} (wrong unit?)", "muscle proxy not used")

        rrt_v, rrt_note = _to_number(row.get("rrt_start_h"))
        if rrt_note in ("text", "below_limit", "above_limit"):
            issue("patients.csv", pid, "WARNING", f"rrt_start_h is not a number ({row.get('rrt_start_h')!r})",
                  "treated as no renal replacement therapy")
        rrt_start_h = rrt_v if math.isfinite(rrt_v) else float("inf")
        rrt_censored = math.isfinite(rrt_start_h)
        if rrt_censored and rrt_start_h <= 0.0:
            plan_excl.append("renal replacement therapy was already running at time zero")

        # ---------------- dosing ----------------
        doses: List[Tuple[float, float, float]] = []
        seen_dose = set()
        for _, dr in df_dose[df_dose["patient_id"] == pid].iterrows():
            s_h, n1 = _to_number(dr.get("start_h"))
            dur, n2 = _to_number(dr.get("duration_h"))
            mg, n3 = _to_number(dr.get("dose_mg"))
            for col, note in (("start_h", n1), ("duration_h", n2), ("dose_mg", n3)):
                if note == "decimal_comma":
                    issue("dosing.csv", pid, "INFO", f"{col} written with a decimal comma ({dr.get(col)!r})", "read as a decimal point")
            if not math.isfinite(mg) or not math.isfinite(s_h) or not math.isfinite(dur):
                exclude.append("a dose row has a missing or non-numeric start time, duration or dose "
                               f"(start {dr.get('start_h')!r}, duration {dr.get('duration_h')!r}, dose {dr.get('dose_mg')!r})")
                continue
            if mg == 0.0:
                issue("dosing.csv", pid, "INFO", f"dose of 0 mg at {s_h:g} h (held dose)", "row not used")
                continue
            if not (DOSE_MG_RANGE[0] <= mg <= DOSE_MG_RANGE[1]):
                exclude.append(f"dose of {mg:g} mg at {s_h:g} h is outside {DOSE_MG_RANGE[0]:g}-{DOSE_MG_RANGE[1]:g} mg "
                               "(entered in grams, or a typing slip?)")
                continue
            if not (INFUSION_H_RANGE[0] <= dur <= INFUSION_H_RANGE[1]):
                exclude.append(f"infusion duration of {dur:g} h for the dose at {s_h:g} h is outside {INFUSION_H_RANGE[0]:g}-"
                               f"{INFUSION_H_RANGE[1]:g} h (entered in minutes, or a continuous infusion?)")
                continue
            if s_h < 0.0:
                exclude.append(f"a dose starts at {s_h:g} h, before time zero; time zero must be the start of the first dose")
                continue
            key = (round(s_h, 4), round(dur, 4), round(mg, 3))
            if key in seen_dose:
                issue("dosing.csv", pid, "WARNING", f"the dose of {mg:g} mg at {s_h:g} h appears more than once", "counted once")
                continue
            seen_dose.add(key)
            doses.append((s_h, dur, mg))
        doses.sort()
        dosing_problem = any(("dose" in e) or ("infusion" in e) for e in exclude)
        if not doses and not dosing_problem:
            exclude.append("no dosing rows for this patient")
            dosing_problem = True
        first_dose_h = doses[0][0] if doses else float("nan")
        if doses and first_dose_h > 0.5 and not dosing_problem:
            issue("dosing.csv", pid, "WARNING",
                  f"the first dose starts at {first_dose_h:g} h; time zero must be the start of the first dose, so either an "
                  "earlier dose is missing or this patient's times are on another clock", "times used as given")

        # ---------------- labs ----------------
        p_lab = df_lab[df_lab["patient_id"] == pid]
        has_blq_col = "blq_flag" in p_lab.columns
        parsed: Dict[str, List[Tuple[float, float]]] = {a: [] for a in ("scr", "cysc", "alb", "cfb", "vanc")}
        unknown_analytes: Dict[str, int] = {}
        n_blq = 0
        seen_lab = set()
        lab_times: List[float] = []
        for _, lr in p_lab.iterrows():
            an_raw = str(lr.get("analyte")).strip()
            an = an_raw.lower()
            if an not in KNOWN_ANALYTES:
                unknown_analytes[an_raw] = unknown_analytes.get(an_raw, 0) + 1
                continue
            blq_v = _to_number(lr.get("blq_flag"))[0] if has_blq_col else 0.0
            t_h, _ = _to_number(lr.get("time_h"))
            val, v_note = _to_number(lr.get("value"))
            if (math.isfinite(blq_v) and int(blq_v) != 0) or v_note == "below_limit":
                n_blq += 1
                if v_note == "below_limit":
                    issue("labs_biomarkers.csv", pid, "DROPPED", f"{an_raw} reported as below a limit ({lr.get('value')!r})",
                          "value not used; record the number with blq_flag = 1")
                continue
            if v_note == "blank":
                continue
            if v_note in ("text", "above_limit"):
                issue("labs_biomarkers.csv", pid, "DROPPED", f"{an_raw} value is not a number ({lr.get('value')!r})", "value not used")
                continue
            if v_note == "decimal_comma":
                issue("labs_biomarkers.csv", pid, "INFO", f"{an_raw} value written with a decimal comma ({lr.get('value')!r})",
                      f"read as {val:g}")
            if not math.isfinite(t_h):
                issue("labs_biomarkers.csv", pid, "DROPPED",
                      f"{an_raw} = {val:g} has a time that is missing or not a number of hours ({lr.get('time_h')!r})", "value not used")
                continue
            key = (an, round(t_h, 4), round(val, 6))
            if key in seen_lab:
                issue("labs_biomarkers.csv", pid, "INFO", f"{an_raw} = {val:g} at {t_h:g} h appears more than once", "counted once")
                continue
            seen_lab.add(key)
            lab_times.append(t_h)

            if an in ("scr_mg_dl", "scr_umol_l"):
                val_mg_L = val * 10.0 if an == "scr_mg_dl" else (val / 88.42) * 10.0
                if not (SCR_MIN_MG_L <= val_mg_L <= SCR_MAX_MG_L):
                    qc_flags.append(f"Implausible_SCr_{val:.2f}" if an == "scr_mg_dl" else f"Implausible_SCr_umol_{val:.1f}")
                    issue("labs_biomarkers.csv", pid, "DROPPED",
                          f"creatinine {val:g} under {an_raw} is {val_mg_L / 10.0:.3g} mg/dL, outside "
                          f"{SCR_MIN_MG_L / 10.0:g}-{SCR_MAX_MG_L / 10.0:g} (mg/dL and umol/L confused?)", "value not used")
                    continue
                if val_mg_L < SCR_REVIEW_BELOW_MG_L:
                    # Kept, but flagged: genuine in sarcopenic / fluid-loaded patients, yet also
                    # what a value entered under the wrong unit can look like.
                    qc_flags.append(f"Very_low_SCr_review_{val:.2f}" if an == "scr_mg_dl" else f"Very_low_SCr_review_{val:.1f}")
                parsed["scr"].append((t_h, val_mg_L))
            elif an == "cysc_mg_l":
                if not (CYSC_MG_L_RANGE[0] <= val <= CYSC_MG_L_RANGE[1]):
                    qc_flags.append(f"Implausible_CysC_{val:.2f}")
                    issue("labs_biomarkers.csv", pid, "DROPPED", f"cystatin C {val:g} mg/L is outside "
                          f"{CYSC_MG_L_RANGE[0]:g}-{CYSC_MG_L_RANGE[1]:g}", "value not used")
                    continue
                parsed["cysc"].append((t_h, val))
            elif an in ("alb_g_l", "alb_g_dl"):
                val_g_L = val if an == "alb_g_l" else val * 10.0
                if not (ALB_G_L_RANGE[0] <= val_g_L <= ALB_G_L_RANGE[1]):
                    issue("labs_biomarkers.csv", pid, "DROPPED", f"albumin {val:g} under {an_raw} is {val_g_L:g} g/L, outside "
                          f"{ALB_G_L_RANGE[0]:g}-{ALB_G_L_RANGE[1]:g} (g/L and g/dL confused?)", "value not used")
                    continue
                parsed["alb"].append((t_h, val_g_L))
            elif an in ("cfb_l", "cfb_ml"):
                val_L = val if an == "cfb_l" else val / 1000.0
                if not (CFB_L_RANGE[0] <= val_L <= CFB_L_RANGE[1]):
                    issue("labs_biomarkers.csv", pid, "DROPPED", f"cumulative fluid balance {val:g} under {an_raw} is {val_L:g} L, "
                          f"outside {CFB_L_RANGE[0]:g} to {CFB_L_RANGE[1]:g} (L and mL confused?)", "value not used")
                    continue
                parsed["cfb"].append((t_h, val_L))
            else:  # vanc_mg_l
                if not (VANC_MG_L_RANGE[0] <= val <= VANC_MG_L_RANGE[1]):
                    issue("labs_biomarkers.csv", pid, "DROPPED", f"vancomycin {val:g} mg/L is outside "
                          f"{VANC_MG_L_RANGE[0]:g}-{VANC_MG_L_RANGE[1]:g} (wrong unit, or below the limit?)", "value not used")
                    continue
                parsed["vanc"].append((t_h, val))
        for an_raw, n in unknown_analytes.items():
            issue("labs_biomarkers.csv", pid, "DROPPED",
                  f"analyte name {an_raw!r} is not in the data contract ({n} row(s)); expected one of {list(KNOWN_ANALYTES)}",
                  "rows not used")

        # Times in days, not hours? All samples bunched at the start although dosing runs for days.
        if doses and len(lab_times) >= 4 and doses[-1][0] >= 36.0 and max(lab_times) < 0.25 * doses[-1][0]:
            issue("labs_biomarkers.csv", pid, "WARNING",
                  f"every sampling time is at or before {max(lab_times):g} h although dosing runs to {doses[-1][0]:g} h "
                  "(times entered in days?)", "times used as given")

        # Samples before the first dose: within 24 h they are the baseline; earlier ones are not used.
        def baseline_and_later(pairs: List[Tuple[float, float]], label: str) -> List[Tuple[float, float]]:
            pre = sorted(p for p in pairs if p[0] < 0.0)
            later = [p for p in pairs if p[0] >= 0.0]
            for t_h, _ in [p for p in pre if p[0] < -PRE_DOSE_BASELINE_WINDOW_H]:
                issue("labs_biomarkers.csv", pid, "DROPPED", f"{label} at {t_h:g} h is more than "
                      f"{PRE_DOSE_BASELINE_WINDOW_H:g} h before the first dose", "value not used")
            usable = [p for p in pre if p[0] >= -PRE_DOSE_BASELINE_WINDOW_H]
            if usable:
                if any(abs(p[0]) < 1e-9 for p in later):
                    issue("labs_biomarkers.csv", pid, "INFO", f"{len(usable)} {label} value(s) before the first dose and one at time zero",
                          "the time-zero value is the baseline; earlier ones not used")
                else:
                    t_h, v = usable[-1]
                    later.append((0.0, v))
                    issue("labs_biomarkers.csv", pid, "INFO", f"{label} drawn at {t_h:g} h (before the first dose)",
                          "used as the baseline at time zero")
                    if len(usable) > 1:
                        issue("labs_biomarkers.csv", pid, "INFO", f"{len(usable) - 1} earlier pre-dose {label} value(s)", "not used")
            return later

        def unique_times(pairs: List[Tuple[float, float]], label: str, unit: str) -> Tuple[np.ndarray, np.ndarray]:
            """Sort; where one time has several different values, use their mean and say so."""
            if not pairs:
                return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
            by_t: Dict[float, List[float]] = {}
            for t_h, v in pairs:
                by_t.setdefault(round(t_h, 4), []).append(v)
            ts, vs = [], []
            for t_h in sorted(by_t):
                vals = by_t[t_h]
                if len(vals) > 1:
                    issue("labs_biomarkers.csv", pid, "WARNING",
                          f"{len(vals)} different {label} values at {t_h:g} h ({', '.join(f'{v:g}' for v in vals)} {unit})",
                          "their mean is used")
                    vs.append(float(np.mean(vals)))
                else:
                    vs.append(float(vals[0]))
                ts.append(t_h)
            return np.asarray(ts, dtype=np.float64), np.asarray(vs, dtype=np.float64)

        scr_pairs = baseline_and_later(parsed["scr"], "creatinine")
        cys_pairs = baseline_and_later(parsed["cysc"], "cystatin C")
        alb_pairs = baseline_and_later(parsed["alb"], "albumin")
        cfb_pairs = baseline_and_later(parsed["cfb"], "fluid balance")
        vanc_pairs: List[Tuple[float, float]] = []
        for t_h, v in parsed["vanc"]:
            if t_h <= 0.0:
                issue("labs_biomarkers.csv", pid, "DROPPED", f"vancomycin {v:g} mg/L timed at {t_h:g} h, at or before time zero",
                      "value not used")
            elif doses and t_h <= first_dose_h and not dosing_problem:
                issue("labs_biomarkers.csv", pid, "DROPPED",
                      f"vancomycin {v:g} mg/L at {t_h:g} h is before the first recorded dose ({first_dose_h:g} h): a dose is "
                      "missing or the times are on different clocks", "value not used")
            else:
                vanc_pairs.append((t_h, v))

        if exclude:
            issue("dosing.csv" if dosing_problem and len(exclude) == 1 else "patients.csv / dosing.csv",
                  pid, "EXCLUDED", "; ".join(exclude), "patient not loaded")
            continue

        bsa_m2 = bsa_mosteller(weight_kg, height_cm)

        # Determine horizon (default 120 h, at most 168 h, right-censored at RRT if earlier)
        all_t = [t for t, _ in scr_pairs + cys_pairs + alb_pairs + cfb_pairs + vanc_pairs]
        max_lab_t = max(all_t) if all_t else float(default_horizon_h)
        raw_horizon = min(max(default_horizon_h, int(math.ceil(max_lab_t))), 168)
        if rrt_censored:
            horizon_h = max(24, int(math.floor(min(raw_horizon, max(rrt_start_h, 0.0)))))
            qc_flags.append(f"RRT_censored_at_{horizon_h}h")
        else:
            horizon_h = raw_horizon
        n_late = sum(1 for t in all_t if t > horizon_h + 1e-6)
        if n_late and not rrt_censored:
            issue("labs_biomarkers.csv", pid, "INFO", f"{n_late} value(s) after {horizon_h} h, beyond the analysis window", "not used")

        def within(pairs: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
            return [p for p in pairs if p[0] <= horizon_h + 1e-6]

        scr_t, scr_mg_L = unique_times(within(scr_pairs), "creatinine", "mg/L")
        cys_t, cys_mg_L = unique_times(within(cys_pairs), "cystatin C", "mg/L")
        vanc_t, vanc_mg_L = unique_times(within(vanc_pairs), "vancomycin", "mg/L")
        alb_t, alb_v = unique_times(within(alb_pairs), "albumin", "g/L")
        cfb_t, cfb_v = unique_times(within(cfb_pairs), "fluid balance", "L")

        if len(scr_t) == 0:
            qc_flags.append("Missing_all_SCr")
        if len(scr_t) == 0 or scr_t[0] > 6.0:
            plan_excl.append("no baseline creatinine (none at or before 6 h)")
        if len(vanc_t) < 2:
            plan_excl.append(f"fewer than two usable vancomycin concentrations ({len(vanc_t)})")
        if plan_excl:
            if apply_plan_exclusions:
                issue("analysis plan", pid, "EXCLUDED", "; ".join(plan_excl), "patient not loaded (analysis-plan exclusion)")
                continue
            issue("analysis plan", pid, "WARNING", "; ".join(plan_excl), "loaded, but would be excluded under the analysis plan")

        t_grid_1h = np.arange(0.0, horizon_h + 1.0, 1.0)
        alb_1h, has_alb = _interp_covariate_1h(alb_t, alb_v, t_grid_1h, default_val=30.0)
        cfb_1h, has_cfb = _interp_covariate_1h(cfb_t, cfb_v, t_grid_1h, default_val=0.0)
        if not has_alb:
            qc_flags.append("Missing_Albumin_defaulted_30gL")
        if not has_cfb:
            qc_flags.append("Missing_CFB_defaulted_0L")

        # Build 0.5-h infusion schedule (exact dose conservation across 0.5-h bins)
        n_steps_05 = horizon_h * 2
        r_inf_05 = np.zeros(n_steps_05, dtype=np.float64)
        for s_h, dur, mg in doses:
            if s_h >= horizon_h:
                continue
            e_h = min(float(horizon_h), s_h + dur)
            if e_h <= s_h:
                continue
            rate = mg / dur  # mg/h
            for step in range(n_steps_05):
                b0, b1 = step * 0.5, (step + 1) * 0.5
                overlap = max(0.0, min(b1, e_h) - max(b0, s_h))
                if overlap > 0.0:
                    r_inf_05[step] += rate * (overlap / 0.5)

        # Build urine collection observations
        ucr_windows: List[Tuple[float, float]] = []
        ucr_mg_list: List[float] = []
        ucr_sig_list: List[float] = []
        for _, ur in df_urine[df_urine["patient_id"] == pid].iterrows():
            t1, _ = _to_number(ur.get("start_h"))
            t2, _ = _to_number(ur.get("end_h"))
            vol_mL, _ = _to_number(ur.get("urine_vol_mL"))
            ucr_mg_dL, _ = _to_number(ur.get("ucr_mg_dL"))
            foley_v, _ = _to_number(ur.get("foley_present", 1))
            foley = int(foley_v) if math.isfinite(foley_v) else 1
            if not all(math.isfinite(x) for x in (t1, t2, vol_mL, ucr_mg_dL)):
                issue("urine_collections.csv", pid, "DROPPED", "a urine collection has a missing or non-numeric time, volume or "
                      f"creatinine (start {ur.get('start_h')!r}, end {ur.get('end_h')!r}, volume {ur.get('urine_vol_mL')!r}, "
                      f"creatinine {ur.get('ucr_mg_dL')!r})", "collection not used")
                continue
            if t2 <= t1 or vol_mL <= 0 or ucr_mg_dL <= 0:
                issue("urine_collections.csv", pid, "DROPPED",
                      f"urine collection from {t1:g} to {t2:g} h with volume {vol_mL:g} mL and creatinine {ucr_mg_dL:g} mg/dL "
                      "is impossible (end not after start, or a zero or negative amount)", "collection not used")
                continue
            if t1 < 0.0 or t2 > horizon_h + 1e-6:
                if not rrt_censored:
                    issue("urine_collections.csv", pid, "INFO", f"urine collection from {t1:g} to {t2:g} h lies outside the "
                          f"analysis window (0 to {horizon_h} h)", "collection not used")
                continue
            hours = t2 - t1
            rate_mL_kg_h = vol_mL / hours / weight_kg
            if rate_mL_kg_h < 0.02:
                issue("urine_collections.csv", pid, "DROPPED",
                      f"urine volume {vol_mL:g} mL over {hours:g} h is {rate_mL_kg_h:.3f} mL/kg/h (volume entered in litres?)",
                      "collection not used")
                continue
            total_mg = ucr_mg_dL * vol_mL / 100.0    # mg = (mg / 100 mL) * mL
            if not (URINE_CR_MG_DL_POSSIBLE[0] <= ucr_mg_dL <= URINE_CR_MG_DL_POSSIBLE[1]):
                issue("urine_collections.csv", pid, "WARNING",
                      f"urine creatinine {ucr_mg_dL:g} mg/dL is outside {URINE_CR_MG_DL_POSSIBLE[0]:g}-"
                      f"{URINE_CR_MG_DL_POSSIBLE[1]:g} (wrong unit?)", "used as given")
            elif len(scr_t):
                scr_mid = float(np.interp(0.5 * (t1 + t2), scr_t, scr_mg_L))
                crcl_L_h = total_mg / (hours * scr_mid)
                egfr_L_h = ckd_epi_2021_cr_L_h(scr_mid / 10.0, age_yr, is_female, bsa_m2)
                ratio = crcl_L_h / max(egfr_L_h, 1e-6)
                if not (URINE_CRCL_TO_EGFR_RATIO_RANGE[0] <= ratio <= URINE_CRCL_TO_EGFR_RATIO_RANGE[1]):
                    issue("urine_collections.csv", pid, "WARNING",
                          f"creatinine clearance from this collection is {crcl_L_h * 1000.0 / 60.0:.0f} mL/min, "
                          f"{ratio:.2g} times the eGFR from serum creatinine ({egfr_L_h * 1000.0 / 60.0:.0f} mL/min): check the "
                          "units of urine creatinine (mmol/L?) and volume, and the collection times", "used as given")
            if hours > URINE_HOURS_PLANNED_MAX:
                issue("urine_collections.csv", pid, "WARNING",
                      f"urine collection lasts {hours:g} h; the protocol plans a timed collection of about 6 h", "used as given")
            ucr_windows.append((t1, t2))
            ucr_mg_list.append(total_mg)
            ucr_sig_list.append(0.22 if foley == 1 else 0.35)
            if foley == 0:
                qc_flags.append("NonFoley_urine_downweighted")

        # Build concomitant drug forcing trajectories on 1-h grid
        pip_1h = np.zeros_like(t_grid_1h)
        ster_1h = np.zeros_like(t_grid_1h)
        for _, cr in df_conmed[df_conmed["patient_id"] == pid].iterrows():
            dclass = str(cr.get("drug_class")).strip().lower()
            s_h, _ = _to_number(cr.get("start_h"))
            e_h, _ = _to_number(cr.get("end_h"))
            if dclass in STEROIDS_NOT_APPLIED:
                issue("conmeds.csv", pid, "INFO",
                      f"{STEROIDS_NOT_APPLIED[dclass]} ({dclass}) is charted; the model applies a cystatin C effect "
                      "for prednisolone and dexamethasone only", "recorded, no effect on cystatin C applied")
                if "Corticosteroid_without_cystatinC_effect" not in qc_flags:
                    qc_flags.append("Corticosteroid_without_cystatinC_effect")
                continue
            if dclass not in SECRETION_BLOCKERS and dclass not in STEROID_PRED_EQ:
                issue("conmeds.csv", pid, "INFO", f"drug_class {cr.get('drug_class')!r} is not one the model uses "
                      f"({sorted(SECRETION_BLOCKERS) + sorted(STEROID_PRED_EQ) + sorted(STEROIDS_NOT_APPLIED)})", "row not used")
                continue
            if not math.isfinite(s_h):
                issue("conmeds.csv", pid, "DROPPED", f"{dclass} has no start time ({cr.get('start_h')!r})", "row not used")
                continue
            if not math.isfinite(e_h):
                issue("conmeds.csv", pid, "WARNING", f"{dclass} has no stop time",
                      f"assumed to continue to the end of the window ({horizon_h} h)")
                e_h = float(horizon_h)
            if e_h < s_h:
                issue("conmeds.csv", pid, "DROPPED", f"{dclass} stops ({e_h:g} h) before it starts ({s_h:g} h)", "row not used")
                continue
            if dclass in SECRETION_BLOCKERS:
                for idx, th in enumerate(t_grid_1h):
                    if th >= s_h and th <= e_h:
                        val = 1.0 - math.exp(-(th - s_h) / 4.0)
                        pip_1h[idx] = max(pip_1h[idx], val)
                    elif th > e_h:
                        val = (1.0 - math.exp(-(e_h - s_h) / 4.0)) * math.exp(-(th - e_h) / 6.0)
                        pip_1h[idx] = max(pip_1h[idx], val)
            else:
                daily_mg, _ = _to_number(cr.get("daily_dose_mg", 0.0))
                if not math.isfinite(daily_mg) or daily_mg <= 0.0:
                    issue("conmeds.csv", pid, "WARNING", f"{dclass} has no daily dose", "its effect on cystatin C is not applied")
                    continue
                pred_eq_mg_kg_d = (daily_mg * STEROID_PRED_EQ[dclass]) / max(weight_kg, 25.0)
                for idx, th in enumerate(t_grid_1h):
                    if th >= s_h and th <= e_h:
                        ramp = 1.0 - math.exp(-max(th - s_h, 0.0) / 12.0)
                        ster_1h[idx] += pred_eq_mg_kg_d * ramp

        # Classify Section 5 Identifiability Regime
        has_cysc = len(cys_t) > 0
        has_urine = len(ucr_windows) > 0
        has_muscle = muscle_ratio is not None
        if has_cysc and has_urine:
            regime = "Regime_4_Fully_Identifiable"
        elif has_cysc:
            regime = "Regime_3_Minimal_Core_CysC"
        elif has_muscle and has_cfb:
            regime = "Regime_2_SCr_Muscle_CFB"
        else:
            regime = "Regime_1_SCr_Only"

        rec = PatientRecord(
            patient_id=pid,
            cohort_type=cohort_type,
            age_yr=age_yr,
            is_female=is_female,
            weight_kg=weight_kg,
            height_cm=height_cm,
            bsa_m2=bsa_m2,
            muscle_proxy_type=m_type,
            muscle_ratio_obs=muscle_ratio,
            horizon_h=horizon_h,
            rrt_censored=rrt_censored,
            identifiability_regime=regime,
            r_inf_05h_mg_h=r_inf_05,
            t_grid_1h=t_grid_1h,
            cfb_1h_L=cfb_1h,
            alb_1h_g_L=alb_1h,
            piptazo_1h=pip_1h,
            steroid_1h_pred_eq=ster_1h,
            has_cfb=has_cfb,
            has_alb=has_alb,
            scr_t=scr_t,
            scr_mg_L=scr_mg_L,
            cysc_t=cys_t,
            cysc_mg_L=cys_mg_L,
            ucr_windows=ucr_windows,
            ucr_mg=np.asarray(ucr_mg_list, dtype=np.float64),
            ucr_sigma=np.asarray(ucr_sig_list, dtype=np.float64),
            vanc_t=vanc_t,
            vanc_mg_L=vanc_mg_L,
            qc_flags=qc_flags,
        )
        records.append(rec)

        audit_rows.append({
            "patient_id": pid,
            "cohort_type": cohort_type,
            "horizon_h": horizon_h,
            "rrt_censored": rrt_censored,
            "n_scr": len(scr_t),
            "n_cysc": len(cys_t),
            "n_urine": len(ucr_windows),
            "n_vanc_total": len(vanc_t),
            "n_vanc_d1": int(np.sum(vanc_t <= 24.0)),
            "n_vanc_d35": int(np.sum(vanc_t >= 48.0)),
            "has_muscle_proxy": has_muscle,
            "has_cfb": has_cfb,
            "has_alb": has_alb,
            "on_piptazo": bool(np.max(pip_1h) > 0.1),
            "on_steroid": bool(np.max(ster_1h) > PRIORS.d_pred_thr_mg_kg_d),
            "identifiability_regime": regime,
            "mean_scr_mg_dL": float(np.mean(scr_mg_L) / 10.0) if len(scr_mg_L) else float("nan"),
            "n_blq": n_blq,
            "n_issues": len(issues) - n_before,
            "qc_flags": ";".join(qc_flags) if qc_flags else "OK",
        })

    df_audit = pd.DataFrame(audit_rows)
    df_issues = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    return records, df_audit, df_issues


def load_clinical_dataset(
    data_dir: Path | str, default_horizon_h: int = 120
) -> Tuple[List[PatientRecord], pd.DataFrame]:
    """Load a clinical dataset without applying the analysis-plan exclusions (they are reported
    as warnings). See load_clinical_dataset_with_issues, which the analysis pipeline uses."""
    records, df_audit, _ = load_clinical_dataset_with_issues(data_dir, default_horizon_h, apply_plan_exclusions=False)
    return records, df_audit


def summarize_issues(df_issues: pd.DataFrame) -> str:
    """Human-readable summary of what the loader found wrong."""
    if len(df_issues) == 0:
        return "## Data issues found by the loader\n- None."
    counts = df_issues["severity"].value_counts().to_dict()
    lines = [
        "## Data issues found by the loader",
        "- " + ", ".join(f"{k}: {counts[k]}" for k in ("EXCLUDED", "DROPPED", "WARNING", "INFO") if k in counts)
        + ". Full list in qc_issues.csv. EXCLUDED = patient not loaded; DROPPED = a row or value not used; "
          "WARNING = used, but check it.",
    ]
    for _, r in df_issues[df_issues["severity"] == "EXCLUDED"].iterrows():
        lines.append(f"- EXCLUDED {r['patient_id']}: {r['problem']}")
    return "\n".join(lines)


def summarize_qc_audit(df_audit: pd.DataFrame) -> str:
    """Create a human-readable cohort readiness & informative-missingness audit summary."""
    n = len(df_audit)
    lines = [
        f"## Cohort Readiness & QC Audit (N = {n})",
        f"- Identifiability regimes: " + ", ".join(
            f"{k}={v} ({v/n*100:.0f}%)"
            for k, v in df_audit["identifiability_regime"].value_counts().items()
        ),
        f"- Biomarker completeness: SCr median {df_audit['n_scr'].median():.0f} draws | "
        f"CysC present in {(df_audit['n_cysc']>0).sum()}/{n} (median {df_audit['n_cysc'].median():.0f}) | "
        f"Timed urine present in {(df_audit['n_urine']>0).sum()}/{n} | "
        f"Muscle proxy in {df_audit['has_muscle_proxy'].sum()}/{n}",
        f"- Covariates & exposures: CFB in {df_audit['has_cfb'].sum()}/{n} | "
        f"Albumin in {df_audit['has_alb'].sum()}/{n} | "
        f"Pip-tazo in {df_audit['on_piptazo'].sum()}/{n} | "
        f"High-dose steroid in {df_audit['on_steroid'].sum()}/{n} | "
        f"RRT right-censored: {df_audit['rrt_censored'].sum()}/{n}",
        f"- Vancomycin PK sampling: median {df_audit['n_vanc_total'].median():.0f} samples/patient "
        f"(Day 1: median {df_audit['n_vanc_d1'].median():.0f}; Days 3-5: median {df_audit['n_vanc_d35'].median():.0f})",
    ]
    # Informative missingness check: compare mean SCr in patients WITH vs WITHOUT CysC / Urine
    for col, label in [("n_cysc", "CysC"), ("n_urine", "Timed Urine")]:
        has_m = df_audit[df_audit[col] > 0]["mean_scr_mg_dL"].dropna()
        no_m = df_audit[df_audit[col] == 0]["mean_scr_mg_dL"].dropna()
        if len(has_m) >= 3 and len(no_m) >= 3:
            diff = float(has_m.mean() - no_m.mean())
            flag = " [WARNING: possible confounding by indication]" if abs(diff) > 0.35 else " [balanced]"
            lines.append(
                f"- Missingness check ({label}): mean SCr {has_m.mean():.2f} (present, n={len(has_m)}) "
                f"vs {no_m.mean():.2f} mg/dL (absent, n={len(no_m)}){flag}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit a 5-CSV clinical dataset for Module 1.")
    parser.add_argument("--data-dir", type=str, required=True)
    args = parser.parse_args()
    _, audit = load_clinical_dataset(args.data_dir)
    print(summarize_qc_audit(audit))
