# Module 1 Step 4: Clinical Data Contract, QC Audit & Prospective ICU Protocol Alignment

**Version:** 0.1 · **Date:** 9 December 2026  
**Parent specification:** [Module1_Latent_Renal_State_Spec.md](./Module1_Latent_Renal_State_Spec.md)

---

## 1. Purpose
This document bridges Module 1 from *in-silico* validation (Step 3) to your **real ~35-patient rich-sampled Indian ICU cohort** and **retrospective TDM/EHR dataset**. It defines:
1. A minimal **5-CSV tidy data schema** compatible with REDCap / hospital EHR exports.
2. **Prospective ICU sampling recommendations** directly anchored to the Step 3 Value-of-Information (VoI) findings.
3. **Automated quality-control (QC), unit standardization, censoring, and identifiability-regime classification** implemented in [module1/data_io.py](./module1/data_io.py).
4. The **regularized 6-parameter population calibration & 5-fold patient-grouped cross-validation workflow** implemented in [module1/calibrate.py](./module1/calibrate.py).

---

## 2. Prospective Bedside Sampling Card (Derived from Step 3 VoI)

Step 3 showed that **Panel D** captures **~98% of the accuracy and dose-uncertainty reduction of the full daily panel** (`AUC24 MdAPE 8.9% vs. 8.8%`; `P20 86.3% vs. 86.4%`), and even **Panel C1 (zero timed urine collections)** beats every Tier 1–3 comparator (`AUC24 MdAPE 9.8%`, `P20 83.2%`).

| Variable | Recommended Prospective Timing (Panel D — Sweet Spot) | Fallback if Urine Collection Not Feasible (Panel C1) | Role in Module 1 |
| :--- | :--- | :--- | :--- |
| **Serum creatinine (SCr)** | Daily (Days 0–5; IDMS-traceable enzymatic preferred; record assay method) | Same | Core mass-balance state |
| **Serum cystatin C (CysC)** | **Alternate days: Days 0, 2, 4** (add extra draw only if acute oliguria/shock shift) | Same (3 draws/patient vs. 6 saves 50% assay cost with `<0.3%` loss) | Pins true $\text{GFR}(t)$ & separates pip–tazo secretion block |
| **Timed 6-h urinary Cr** | **Single collection on Day 1** (e.g., 6–12 h post-first dose, Foley-catheterized only) | Omitted (handled natively via Bayesian marginalization) | Directly identifies individual $G_{\text{Cr},0}$ & baseline $f_{\text{sec}}$ |
| **Muscle-mass proxy** | **Once on Day 0/1:** opportunistic L3 CT skeletal muscle area (if CT exists) $\rightarrow$ else **MUAC** or calf circumference | Same | Anchors Indian baseline $G_{\text{Cr},0}$ prior (avoids fluid-confounded weight) |
| **Serum albumin & CFB** | Daily serum albumin (or Days 0, 2, 4); daily 24-h net fluid balance (mL/L from ICU chart) | Same | Albumin $\rightarrow f_u(t)$; CFB $\rightarrow V_{\text{Cr}}(t), V_{\text{CysC}}(t)$ |
| **Concomitant drugs** | Start/stop times & daily doses for **piperacillin–tazobactam** (plus TMP-SMX/cimetidine) and **systemic corticosteroids** (drug name + mg/day) | Same | Removes pip–tazo (+5.5% bias) & steroid (+5.9% bias) confounders |
| **Vancomycin PK samples** | Rich ICU calibration cohort: Day 1 peak (1–2 h post-infusion) + pre-dose trough + 1–2 mid-interval draws; Days 3–5 pre-dose trough + 1 peak | Same (Days 3–5 held out for Hypothesis 1b drift validation) | Calibrates $\kappa_{\text{tub}}, V_1, V_2, Q$ and validates predictions |

---

## 3. Five-CSV Tidy Data Contract

Place your exported hospital tables inside any directory (e.g. `data/icu35_real/`) following the exact column schemas below. A working synthetic template is provided in `data/example_icu35/`.

### 3.1 `patients.csv` (1 row per patient)
| Column | Type / Units | Required | Notes |
| :--- | :--- | :---: | :--- |
| `patient_id` | string | Yes | Unique anonymized ID |
| `cohort_type` | `rich_icu` \| `retro_tdm` | Yes | Used to stratify calibration vs. retrospective EHR |
| `age_yr` | float (years) | Yes | Adult $\ge 18$ yr |
| `sex` | `M` \| `F` | Yes | Determines $\phi_{\text{TBW}}$ and Indian $G_{\text{Cr}}$ prior |
| `dry_weight_kg` | float (kg) | Yes | Pre-resuscitation / estimated dry weight (kg) |
| `height_cm` | float (cm) | Yes | Used for Mosteller BSA & ideal/lean body weight |
| `muscle_proxy_type` | `L3_SMA_cm2` \| `L3_SMI_cm2_m2` \| `MUAC_cm` \| `calf_cm` \| `none` | No | Default `none` if unavailable |
| `muscle_proxy_value` | float | No | Converted to normalized $M_i / M_{\text{ref}}$ via Indian sex-specific reference medians |
| `rrt_start_h` | float (h) or blank | No | All observations at $t \ge \text{rrt\_start\_h}$ are automatically right-censored for Module 1 (handed off to Module 5 SLED/CRRT regime) |

*Indian sex-specific reference medians used to convert anthropometric proxies to $M_i / M_{\text{ref}}$ (overridable in `data_io.py` once local hospital norms are tabulated):*
- `MUAC_cm`: $27.5\ \text{cm}$ (M) / $26.0\ \text{cm}$ (F)
- `calf_cm`: $34.0\ \text{cm}$ (M) / $32.5\ \text{cm}$ (F)
- `L3_SMI_cm2_m2`: $45.0\ \text{cm}^2/\text{m}^2$ (M) / $36.0\ \text{cm}^2/\text{m}^2$ (F)
- `L3_SMA_cm2`: $128.0\ \text{cm}^2$ (M) / $90.0\ \text{cm}^2$ (F)

### 3.2 `dosing.csv` (1 row per administered vancomycin infusion)
| Column | Type / Units | Required | Notes |
| :--- | :--- | :---: | :--- |
| `patient_id` | string | Yes | Foreign key to `patients.csv` |
| `start_h` | float (h) | Yes | Hours relative to first vancomycin dose ($t = 0$) |
| `duration_h` | float (h) | Yes | Infusion duration (typically 1.0–2.0 h) |
| `dose_mg` | float (mg) | Yes | Actual administered dose in mg |

### 3.3 `labs_biomarkers.csv` (long format; 1 row per lab or vancomycin measurement)
| Column | Type / Units | Required | Notes |
| :--- | :--- | :---: | :--- |
| `patient_id` | string | Yes | Foreign key |
| `time_h` | float (h) | Yes | Exact sampling time relative to $t = 0$ (may be negative for pre-dose baseline up to $-24\ \text{h}$) |
| `analyte` | string | Yes | Supported: `scr_mg_dL`, `scr_umol_L`, `cysc_mg_L`, `alb_g_L`, `alb_g_dL`, `cfb_L`, `cfb_mL`, `vanc_mg_L`, `bun_mg_dL`, `uop_mL_h`, `crp_mg_L` |
| `value` | float | Yes | Numeric measurement |
| `assay_method` | string | No | e.g., `enzymatic`, `jaffe`, `petia`, `lcms`, `cmia` |
| `blq_flag` | `0` \| `1` | No | Below limit of quantification flag (default `0`) |

### 3.4 `urine_collections.csv` (optional; 0+ rows per patient)
| Column | Type / Units | Required | Notes |
| :--- | :--- | :---: | :--- |
| `patient_id` | string | Yes | Foreign key |
| `start_h` | float (h) | Yes | Collection window start ($\ge 0$) |
| `end_h` | float (h) | Yes | Collection window end (recommended 4–8 h window) |
| `urine_vol_mL` | float (mL) | Yes | Total measured volume in collection window |
| `ucr_mg_dL` | float (mg/dL) | Yes | Urinary creatinine concentration (mg/dL); total mg $= U_{\text{Cr}} \cdot V_u / 100$ |
| `foley_present` | `0` \| `1` | No | Collections without a Foley catheter (`0`) are flagged and automatically down-weighted ($\sigma_{\text{UCr}} = 0.35$ vs. $0.22$) |

### 3.5 `conmeds.csv` (optional; 0+ rows per patient)
| Column | Type / Units | Required | Notes |
| :--- | :--- | :---: | :--- |
| `patient_id` | string | Yes | Foreign key |
| `drug_class` | string | Yes | `piptazo`, `tmp_smx`, `cimetidine` (tubular Cr blockers); `steroid_dex`, `steroid_pred` (converted to prednisolone-equivalent mg/kg/day and applied to cystatin C production); `steroid_mpred`, `steroid_hc` (recorded and listed in the QC issues, but given no effect on cystatin C: Tsushita 2020 found none) |
| `start_h` | float (h) | Yes | Exposure start (h) |
| `end_h` | float (h) | Yes | Exposure end (h) |
| `daily_dose_mg` | float (mg/day) | No | Required for corticosteroids to compute $D_{\text{pred},i}(t)$ |

---

### 3.6 What the loader does with imperfect files (added 11 December 2026)

`load_clinical_dataset_with_issues` returns the records, a per-patient audit and an **issues table**, which the pipeline writes to `qc_issues.csv`. Every cell that could not be used, every row that was dropped and every patient that was left out is listed there with the file, the patient, what was found and what was done.

| Severity | Meaning | Examples |
| :--- | :--- | :--- |
| EXCLUDED | The patient is not loaded | height 1.73 (metres), weight 330 (pounds), sex coded 2, a dose of 1 mg (grams) or 10000 mg, an infusion of 60 h (minutes), a dose with no start time, no dosing rows; and the analysis-plan exclusions the files can show |
| DROPPED | A row or value is not used | `<0.2`, text in a value cell, a clock time in the time column, an analyte name not in the contract, creatinine or albumin under the wrong unit label, a vancomycin level before the first recorded dose, rows for an unknown patient, an impossible urine collection |
| WARNING | Used, but someone must check it | two different values at one time (their mean is used), a dose entered twice (counted once), a first dose that does not start at time zero, sampling times that look like days, a urine collection whose creatinine clearance is more than five-fold off the eGFR, a corticosteroid with no dose |
| INFO | Handled as intended, logged | decimal commas, a baseline sample drawn within 24 h before the first dose (moved to time zero), exact duplicate rows, a held dose of 0 mg |

Rules the loader follows:

- **It does not repair by guessing.** A value outside its plausible range is never converted to the unit it was probably entered in.
- **Untrustworthy demographics or dosing remove the patient**, because every estimate for that patient would rest on them.
- **It does not fail on a bad cell.** Only a missing required file or column, or two different rows for one patient in `patients.csv`, stops the load, with a message that names the file and the problem.
- **Identifiers must match exactly** across files. Surrounding spaces are removed and logged; a difference in letter case is reported, not bridged.

`python module1/rehearse_messy_data.py` injects 50 realistic data-entry faults one at a time into a clean mock cohort and records what the loader does (`results/module1_messy_data/`). Before the loader was rewritten, 32 of the 50 passed silently and 5 crashed it; now 48 are reported, one is rejected with a clear message and one (blank rows) is harmless. The rehearsal covers only the faults someone thought of: read the issues file of the first real export line by line.

One residual weakness is known: a urine creatinine entered in mmol/L under the mg/dL label is caught only through its inconsistency with serum creatinine, and a value in a patient whose two clearances already disagree could pass.

---

## 4. Degrees-of-Freedom Budget & Regularized Calibration for $N \approx 35$

With only ~35 rich-sampled ICU patients, freely fitting all mechanistic constants risks overfitting. Therefore, [module1/calibrate.py](./module1/calibrate.py) enforces a strict **6-parameter regularized population vector** $\boldsymbol{\theta}_{\text{pop}}$ anchored by Gaussian hyperpriors derived from Section 6.1 of the specification:

| Calibrated Parameter | Meaning | Literature Prior Mean (SD in log-space) | Physiological Anchor |
| :--- | :--- | :---: | :--- |
| $\kappa_{\text{tub}}$ | Vancomycin renal CL proportionality to $f_u\cdot\text{GFR}$ | $1.15$ ($\pm 0.15$) | Matzke 1984; Emoto 2018 |
| $V_{1,70}$ | Typical central volume per 70 kg | $35.0\ \text{L}$ ($\pm 0.30$) | Colin 2019; Llopis-Salvia 2006; Mali 2019 |
| $V_{2,70}$ | Typical peripheral volume per 70 kg | $45.0\ \text{L}$ ($\pm 0.30$) | Colin 2019; Llopis-Salvia 2006 |
| $Q_{70}$ | Typical intercompartmental clearance per 70 kg | $3.22\ \text{L/h}$ ($\pm 0.25$) | Colin 2019 |
| $\omega_{\text{GFR}}$ | 12-h log-GFR AR(1) volatility in ICU sepsis | $0.24$ ($\pm 0.35$) | Ullah 2021; Step 3 |
| $s_{G,\text{cohort}}$ | Multiplicative shift on Indian basal $G_{\text{Cr}}$ (ICU vs. healthy donors) | $1.00$ ($\pm 0.18$) | Kumar 2018 healthy baseline |

### Leakage-Free Objective & Cross-Validation Design
- **What kind of estimator this is.** The default in `module1/calibrate.py` (`--method laplace`) maximises a Laplace-approximated marginal likelihood, the objective of a FOCE/Laplace mixed-effects fit: each training patient's biomarkers and full vancomycin profile are fitted jointly with individual random effects (latent GFR knots, creatinine generation, secretion, cystatin C kinetics, $\kappa$, $V_1$, $V_2$), which are then integrated out. In the mock dry-run it recovers $\kappa_{\text{tub}}, V_1, V_2, Q$ and the creatinine-generation scale to within about 2%, with approximate relative standard errors of 4–9% from the curvature of the objective (recovery table in `results/module1_step4_dryrun/calibration_report.md`). The original two-stage conditional-mode fit (`--method two_stage`) is kept as a fast cross-check and is shown beside it; it is biased, with $V_2$ off by 16% in the wrong direction. The mock has no true value for $\omega_{\text{GFR}}$. An independent full-Bayes implementation (`module1/bayes_check.py`: separate JAX code, NUTS sampling of every latent state) agrees with it: on the same patients every estimate lies within 0.3 posterior SDs of the MCMC median and the two sets of standard errors coincide, and the two forward models predict identical concentrations from identical states. Limits: the mock is simulated from the fitted model (best case) and between-patient variances are fixed at literature values. The pipeline also reports the Tier 3 comparators, the pre-specified gate verdicts with patient-level bootstrap, and a goodness-of-fit check of the fitted creatinine and cystatin C; the decision rules are written down in `Module1_Statistical_Analysis_Plan.md`.
- **Training objective:** Inside each CV fold, for a given candidate $\boldsymbol{\theta}_{\text{pop}}$, each training patient's latent renal trajectory $\hat{\mathbf{z}}_i$ is inferred from **renal biomarkers only** (a patient's own vancomycin concentrations never enter that patient's pre-TDM $\hat{\text{GFR}}(t)$; the population parameters, including the creatinine-generation scale that shifts every GFR, are by design fitted to the training patients' vancomycin concentrations), propagated forward through the 2-compartment vancomycin PK model, and scored on the **vancomycin concentration negative log-likelihood + biomarker fit + Gaussian literature hyperprior penalty**.
- **Out-of-sample evaluation:** 5-fold patient-grouped cross-validation evaluates both:
  1. **Hypothesis 1a (Pre-TDM):** Held-out fold patients predicted from renal biomarkers alone (comparing Uncalibrated Module 1a, Calibrated Module 1a, and Tiers 1–3).
  2. **Hypothesis 1b (after Day-1 TDM):** Held-out fold patients conditioned on Day-1 vancomycin concentrations ($t \le 24\ \text{h}$), predicting Days 3–5 concentrations ($t \ge 48\ \text{h}$) in three ways. **Real time (primary):** each sample is predicted from the biomarkers and covariates recorded up to the hour it was drawn, against Tier 4a and against Tier 4b using the most recent creatinine already measured. **48-hour forecast (secondary):** nothing measured after 48 h is used, against a Tier 4b comparator restricted in the same way. **Retrospective (descriptive):** every biomarker through Day 5 is used, including ones measured after the sample.
  3. All metrics carry 95% intervals from a bootstrap that resamples patients, and method differences are reported as paired contrasts. With about 35 patients only contrasts whose interval excludes zero should be read as differences.
  4. **Creatinine plausibility:** values from 0.05 to 20 mg/dL are accepted; values below 0.15 mg/dL are kept and flagged for review (genuine in sarcopenic, fluid-loaded patients; also what a unit slip can look like).

---

## 5. How to Run on Real Hospital Data

```powershell
# 1. Inspect schema, missingness, and identifiability regimes (no fitting yet)
python -m module1.data_io --data-dir data\example_icu35

# 2. Run full regularized N~35 calibration, 5-fold patient-grouped CV, and VPC diagnostics
python -m module1.calibrate --data-dir data\example_icu35 --out-dir results\module1_step4_dryrun
```

To run on your real cohort, export the 5 CSVs into `data\icu35_real\` and point `--data-dir` to that folder.
