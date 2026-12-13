# Module 1: statistical analysis plan for the rich-sampled ICU cohort

**Status: DRAFT v0.2, 10 December 2026. The five design decisions in section 9 have been selected (at the investigator's request, on the evidence cited there). The plan is not in force until the investigator has checked sections 2 and 9 against the approved clinical protocol and dated it. It must be frozen before any vancomycin concentration from the cohort is analysed.**

Parent documents: hypotheses · [Module 1 specification](./Module1_Latent_Renal_State_Spec.md) (section 7 defines the falsification rules) · [data protocol](./Module1_Data_Protocol_Alignment.md).

Sections 2 to 7 are implemented and have been run end to end on a simulated cohort (`python module1/calibrate.py --data-dir <cohort folder>`). The plan exists so that the analysis of real patients is the one written here, not one chosen after seeing the results.

## 1. Questions

- **Hypothesis 1a (pre-TDM).** From renal biomarkers alone, the Module 1 state estimator predicts vancomycin concentrations on Days 1–5 more accurately than CKD-EPI creatinine–cystatin C, kinetic eGFR, and a creatinine-only dynamic model.
- **Hypothesis 1b (after Day-1 TDM).** Adding sequential renal-state updates to Day-1 TDM predicts Day 3–5 concentrations more accurately than MAP-Bayesian TDM with constant clearance or with creatinine-updated clearance, in patients whose clearance changes. It is evaluated in three ways:
  - **Real-time prediction (primary).** Each Day 3–5 concentration is predicted from Day-1 TDM plus only the biomarkers and covariates recorded up to the hour that sample was drawn. This is what could be computed at the bedside before the level is known.
  - **48-hour forecast (secondary).** Nothing measured after 48 h is used.
  - **Retrospective fit (descriptive only).** All biomarkers through Day 5 are used, including ones measured after the sample being predicted. It shows how well a course can be reconstructed afterwards and is not a test of prediction.

## 2. Cohort, sampling and exclusions

**Cohort.** Adults in the ICU receiving intermittent intravenous vancomycin; target 35 patients (with 20, the population parameters would be estimated about 1.3 times less precisely). Data are supplied in the five-file contract and read by `module1/data_io.py`, whose quality rules are part of this plan: unit standardisation; creatinine accepted from 0.05 to 20 mg/dL, with values below 0.15 mg/dL kept and flagged; concentrations below the assay limit excluded; observations after the start of renal replacement therapy censored; non-Foley urine collections down-weighted.

**Sampling schedule** (time zero is the start of the first vancomycin dose):

| Measurement | Schedule | Status |
| :--- | :--- | :--- |
| Serum creatinine | Daily, Days 0–5 | Required |
| Vancomycin | Day 1: 2 h (peak), 6 h, pre-dose trough; then pre-dose troughs daily, with a second sample about 2 h after a dose on Days 3 and 5 (nine samples) | Required. The Day-1 peak must not be dropped. Minimum acceptable set: the Day-1 peak plus daily troughs |
| Muscle-mass proxy (mid-upper-arm circumference, or L3 muscle area if a CT exists) | Once, Day 0 or 1 | Required in every patient |
| Cystatin C | Days 0, 2 and 4 | Day 0 required; Days 2 and 4 strongly preferred |
| Timed urinary creatinine | One 6-h collection on Day 1 in patients with a urinary catheter | Required where a catheter is in place |
| Albumin | Days 0, 2 and 4 | Required |
| Cumulative fluid balance and drug log (piperacillin–tazobactam and other secretion blockers, corticosteroids, polymyxins, aminoglycosides) | Daily from the chart | Required |

**Exclusions**, applied before any vancomycin concentration is examined:

1. Age under 18 years, or pregnancy.
2. Renal replacement therapy already running at time zero. Patients who start it later stay in and are censored from that time.
3. Vancomycin received in the 72 h before time zero, unless every earlier dose is documented so that it can be entered in the dosing file.
4. Continuous-infusion vancomycin (the schedule above assumes intermittent dosing).
5. Extracorporeal membrane oxygenation or therapeutic plasma exchange during Days 0–5.
6. Not evaluable: no baseline creatinine, or fewer than two vancomycin concentrations. Patients with no concentration at or after 48 h are evaluable for hypothesis 1a but not 1b.

**What the software applies by itself.** The loader (`module1/data_io.py`) applies exclusions 1, 2 and 6 from the files (age under 18; renal replacement at time zero; no creatinine at or before 6 h, or fewer than two usable vancomycin concentrations). Exclusions 3, 4 and 5 and pregnancy are not in the data contract and must be applied when the files are assembled.

**Data that cannot be trusted.** A patient whose age, sex, weight or height is missing or implausible, or whose dosing history has a missing time, a dose outside 100–4000 mg or an infusion outside 0.25–6 h, is not analysed until the source data are corrected. Nothing is repaired by guessing a unit. Every such patient, every dropped value and every warning is listed in `qc_issues.csv`, which must be read and resolved before any vancomycin concentration is examined. This is data cleaning against rules fixed here, not a discretionary exclusion.

No patient is excluded because of an outcome, an extreme laboratory value, or how well any method predicts them. Every exclusion is listed with its reason.

## 3. Model and estimation

- Structural model and fixed constants: Module 1 specification, sections 3–6. Priors and error model: `EstimatorSettings` in `module1/equations.py`.
- Six population parameters are estimated (kappa, V1, V2, Q, the GFR volatility, and the creatinine-generation scale), each with a log-normal prior centred on its literature value.
- **Between-patient variances are fixed** at the values in `EstimatorSettings` for the primary analysis.
- Estimator: Laplace-approximated marginal likelihood (`--method laplace`). The older two-stage estimator is reported beside it as a cross-check and is not used for any decision.
- Cross-check: the full-Bayes implementation in `module1/bayes_check.py` is run once on the final cohort. If any population estimate falls outside its 95% credible interval, the discrepancy is resolved before results are interpreted.

## 4. Out-of-sample evaluation

- Five-fold cross-validation with folds formed by patient (seed 2026). The population parameters are re-estimated within every fold from the training patients only.
- A held-out patient's predictions use that patient's own data as follows.
  - *1a:* renal biomarkers and covariates only; none of that patient's vancomycin concentrations.
  - *1b real time:* the patient's vancomycin concentrations up to 24 h, plus biomarkers and covariates recorded up to the hour of the sample being predicted.
  - *1b forecast:* the same, with biomarkers after 48 h removed and covariates carried forward from 48 h.
- Predictions are scored against every measured vancomycin concentration for 1a, and against those at 48 h or later for 1b. A real cohort has no true AUC, so concentrations are the endpoint.

## 5. Comparators

All comparators that enter a decision use the same calibrated PK backbone as Module 1, so that differences reflect the renal-function estimate and not the PK parameters. Each comparator is given the same information cut-off as the Module 1 prediction it is compared with.

| Hypothesis | Comparators |
| :--- | :--- |
| 1a | Tier 2a: CKD-EPI creatinine–cystatin C. Tier 3a: kinetic eGFR. Tier 3c: creatinine-only dynamic model (serial creatinine and timed urine; no cystatin C, muscle proxy, fluid balance, albumin or drug flags). |
| 1b real time | Tier 4a: MAP-Bayesian TDM, constant clearance. Tier 4b: the same with clearance scaled by CKD-EPI creatinine from the most recent creatinine already measured. |
| 1b forecast | Tier 4a; Tier 4b restricted to creatinine measured up to 48 h. |

Cockcroft–Gault, CKD-EPI creatinine and the Indian-recalibrated EKFC are reported descriptively.

## 6. Endpoints and decision rules

Accuracy is summarised by the median absolute percentage error (MdAPE) and by P20, the share of predictions within 20% of the measurement, pooled over a patient's samples.

- **1a is supported** if, against each of the three comparators, Module 1 lowers MdAPE by at least 3 percentage points or raises P20 by at least 5 percentage points.
- **1b is supported** if the real-time Module 1 prediction has a lower MdAPE than each comparator among patients with non-stationary clearance. A patient is non-stationary if the individually estimated clearance, from a fit to all of that patient's data, differs by at least 25% between Day 1 and Days 4–5. This classification defines the subgroup only; it is never used to make a prediction. The 48-hour forecast is judged by the same rule and reported as the secondary result.
- **Uncertainty.** Patients are resampled with replacement 2000 times, all methods being scored on the same resampled patients. A rule is called *met* only if it holds in at least 95% of resamples; *met at the point estimate only* if it holds in the observed data but in fewer than 95% of resamples; otherwise *not met*.
- **Interpretation.** *Met* supports the hypothesis in this cohort. *Not met* counts against it. *Met at the point estimate only* is inconclusive at this sample size and is reported as such.
- The model must also reproduce the observed creatinine and cystatin C trajectories. For each marker the report gives the share of fitted values within two residual standard deviations of the measurement (expected near 95%) and the median residual (expected near zero). A share well below 95% or a clear bias is reported as a failure of the model whatever the accuracy figures show. Because the latent GFR trajectory is flexible, this check detects gross misfit only; on the simulated cohort it gives 100%.

## 7. Secondary, sensitivity and descriptive analyses

Reported but not used for any decision.

All of the following are produced by `module1/calibrate.py` in one run.

- The calibrated parameter values with approximate standard errors; prediction error by day; the retrospective fit of hypothesis 1b.
- **Accuracy within the five pre-specified subgroups** (`cv_subgroup_accuracy.csv`). Membership is decided from measurements and the drug chart only, never from a model output or a vancomycin level:

  | Subgroup | Definition | Unclassified when |
  |---|---|---|
  | Creatinine–cystatin C discordance (low muscle mass) | eGFR from creatinine (CKD-EPI 2021) divided by eGFR from cystatin C (CKD-EPI 2012; Inker 2012, `PMID 22762315`) at least 1.3, both from the first sample within 24 h | no Day-0 cystatin C |
  | Augmented clearance | measured creatinine clearance above 130 mL/min/1.73 m² from the first timed urine | no timed urine |
  | Secretion-blocker co-therapy | piperacillin–tazobactam, co-trimoxazole or cimetidine charted at any time in Days 1–5 | never |
  | Prednisolone or dexamethasone | more than 0.17 mg/kg/day prednisolone-equivalent of these two drugs at any time in Days 1–5 | never |
  | Low albumin | below 25 g/L at time zero | no albumin measured |

  The specification says "high-dose corticosteroid" without a dose. The cut-off above is the dose from which the model itself adjusts cystatin C production, so the subgroup is the set of patients in whom that part of the model is active. From 14 December 2026 the model makes that adjustment for prednisolone and dexamethasone only, so hydrocortisone and methylprednisolone do not place a patient in this subgroup; they are still recorded and are listed in `qc_issues.csv`. In each subgroup the table gives the same two contrasts as the primary analysis (Module 1a against CKD-EPI Cr–CysC before any level; Module 1b against creatinine-updated TDM in real time on Days 3–5). Intervals are given only for subgroups of at least 8 patients.
- **Accuracy with each optional measurement withheld** (`cv_measurement_removal.csv`): cystatin C after Day 0, the timed urine, the muscle proxy, and all three together. The measurement is withheld from the patient being predicted; the population parameters stay as calibrated on the full training data. This answers "what does this patient lose if the measurement is not taken"; what the cohort loses in parameter precision is answered by the design study (section 9, decision 4).
- **Sensitivity analyses** (`cv_sensitivity_analyses.csv`): the whole analysis, calibration included, repeated under each of four changed assumptions. Every gate is re-evaluated, and the non-stationary subgroup re-derived, under each.
  1. *Between-patient variances smaller*: the standard deviations of clearance, V1 and V2 multiplied by 0.67, for Module 1 and for the TDM comparators alike, because both are fixed assumptions about the same patients.
  2. *Between-patient variances larger*: the same, multiplied by 1.5.
  3. *GFR process reverts to the patient's own level*: in the primary model the latent GFR drifts back toward the population reference value; here it drifts back toward a level of the patient's own, itself drawn around the reference. In simulation this helped forecasts and slightly hurt real-time prediction, and simulation cannot arbitrate because the simulated GFR is not such a process. The cohort can.
  4. *No sepsis-related fall in creatinine generation*: the primary model expects creatinine generation to fall by about 20% over the first days. In a patient who is not septic that makes a flat creatinine read as a falling GFR (about 10% over three days in a stable example; 2.5% under this setting). Here the expected fall is 2%.
  A verdict that changes under any of these depends on an assumption the cohort cannot check; it is reported as such and does not change the primary result.

## 8. What simulation leads us to expect

These are expectations from simulated cohorts, recorded so that the real result can be compared with them. They are not evidence.

- 1b in real time held in simulation with an error close to the retrospective fit (concentration MdAPE about 10%, against about 20% for creatinine-updated TDM in real time), and held in all eleven misspecification and case-mix scenarios of the robustness study.
- 1b as a 48-hour forecast held, with roughly twice the error.
- 1a held only when a timed urine collection was available, and was lost when the assumed creatinine generation was wrong by 20% or the GFR-to-clearance proportionality by 15%. Calibration on the cohort is expected to correct errors of that size (see `results/module1_design/design_summary.md`), which is why those two parameters are estimated.
- With about 35 patients, a difference of a few percentage points in MdAPE is within sampling error.
- On the simulated 35-patient cohort the secondary analyses of section 7 gave the following (see `results/module1_step4_dryrun/calibration_report.md`). They are what the model implies about itself, not evidence about patients.
  - *Sensitivity analyses.* Every gate kept its verdict under all four settings. The smallest gain for hypothesis 1a was 4.1 points in the primary analysis, 3.7 to 3.9 with the variances scaled, 4.4 without the sepsis assumption and 2.2 (interval 0.2 to 5.7) with the GFR process reverting to the patient's own level, where bootstrap support fell to 96%. Hypothesis 1a therefore sits close to its threshold, and closest under the alternative GFR prior. That prior lowered forecast error (19.2% against 21.2%) and left real-time error about the same (8.6% against 8.9%).
  - *Measurements withheld.* Withholding one optional measurement cost little: the muscle proxy 2.2 points of MdAPE before any level (0.8 to 4.1), later cystatin C 1.5 points in real time (−0.1 to 3.0), the timed urine nothing measurable. Withholding all three cost 8.0 points before any level (5.6 to 11.7) and 4.6 in real time (1.2 to 6.5). The measurements substitute for one another, so the panel should not be judged one item at a time.
  - *Subgroups.* Module 1 was ahead in every subgroup at the point estimate, by 2 to 8 points before any level and 11 to 21 points in real time. With 10 to 25 patients per subgroup the intervals before any level reach or cross zero in two of the five (secretion-blocker co-therapy and corticosteroid). In this simulated cohort 25 of the 32 classifiable patients met the discordance definition, so that subgroup is most of the cohort; a real cohort will differ.

## 9. Design decisions and their basis

Selected on 10 December 2026. Each is a judgement on the simulation evidence; the investigator should confirm or change them before freezing.

1. **Primary test of hypothesis 1b: real-time prediction.** The 48-hour forecast is secondary and the retrospective fit descriptive.
   - The version first coded used biomarkers measured after the sample being predicted, which cannot be done at the bedside and would not survive review.
   - Module 1 is a state-tracking model. Its specification defers forecasting of future inflection points to the coupled Modules 1–3, so a pure forecast tests the smoothness prior more than the model.
   - Real-time prediction is the quantity a clinician would act on, and its comparator can be restricted to exactly the same information.
2. **The 3-point MdAPE and 5-point P20 thresholds of hypothesis 1a stand, applied to concentrations.**
   - They were written before any result was seen; changing them now would be a post hoc change.
   - Concentration errors include assay noise that AUC errors do not, which makes the thresholds somewhat harder to meet, not easier, so keeping them cannot inflate the claim.
   - In simulation the calibrated model clears them against all three comparators (gains of 4 to 9 points), so they are attainable.
3. **Between-patient variances stay fixed in the primary analysis**, with the sensitivity analysis of section 7.
   - Thirty-five patients estimate six population means to 4–9%; variance components would be far less precise, and the estimator has been verified only with them fixed.
   - Estimating them would add parameters after the degrees-of-freedom budget was set.
   - The sensitivity analysis shows whether any conclusion depends on the fixed values.
4. **Sampling schedule: the planned panel, unchanged**, with the required and preferred elements marked in section 2.
   - The Day-1 peak is the most valuable single sample: without it V1 is estimated 3.5 times less precisely.
   - The muscle proxy is cheap and improves the precision of the creatinine-generation scale 1.4-fold.
   - The timed urine and repeat cystatin C add little to population precision, but the urine is what carries hypothesis 1a past its gate in simulation, and only a cohort that collected them can show on real patients whether they matter. The calibration cohort should therefore over-collect.
   - Daily cystatin C, a second urine and richer PK sampling added almost nothing and are not requested.
5. **Exclusions: the six in section 2.** They remove patients the model does not describe (children, pregnancy, extracorporeal circuits, renal replacement from the start, continuous infusion), patients whose starting drug amount is unknown, and patients without the minimum data. Nothing is excluded on outcome or on prediction error. These were drawn up from the model's scope without sight of the ethics-approved protocol and must be reconciled with it.

## 10. Deviations

Any departure from this plan after it is frozen is recorded here with the date, the reason, and whether it was decided before or after the relevant data were seen.

| Date | Deviation | Reason | Before or after unblinding |
| :--- | :--- | :--- | :--- |
| | | | |
