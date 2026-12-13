# Module 1 Step 4 Calibration & 5-Fold CV Report (example_icu35)
- Runtime: 1071.7s | Cohort size: N = 35

## Data issues found by the loader
- None.

## Cohort Readiness & QC Audit (N = 35)
- Identifiability regimes: Regime_4_Fully_Identifiable=22 (63%), Regime_3_Minimal_Core_CysC=10 (29%), Regime_2_SCr_Muscle_CFB=3 (9%)
- Biomarker completeness: SCr median 6 draws | CysC present in 32/35 (median 3) | Timed urine present in 25/35 | Muscle proxy in 34/35
- Covariates & exposures: CFB in 35/35 | Albumin in 35/35 | Pip-tazo in 13/35 | High-dose steroid in 12/35 | RRT right-censored: 2/35
- Vancomycin PK sampling: median 9 samples/patient (Day 1: median 3; Days 3-5: median 5)
- Missingness check (CysC): mean SCr 0.55 (present, n=32) vs 0.83 mg/dL (absent, n=3) [balanced]
- Missingness check (Timed Urine): mean SCr 0.55 (present, n=25) vs 0.63 mg/dL (absent, n=10) [balanced]

## How to read this report
- Estimator: Laplace marginal likelihood (FOCE-type): each patient's biomarkers and vancomycin profile are fitted jointly with individual random effects, which are integrated out. `Approx_RSE_pct` is the posterior SD on the log scale from the curvature of that objective. `Two_Stage_Full` is the older conditional-mode estimator, shown as a cross-check; it is biased for V2 and Q.
- Fold-to-fold SD measures stability, not accuracy: a biased estimate can be very stable.
- Module 1b is reported three ways. REAL-TIME rows (primary) predict each Day 3-5 concentration from Day-1 vancomycin plus only the biomarkers and covariates recorded up to the hour of that sample; the Tier 4b comparator is restricted in the same way. FORECAST rows use nothing measured after 48 h. RETROSPECTIVE rows use every biomarker through Day 5, including ones measured after the sample being predicted; they describe how well the model can reconstruct a course afterwards and are not a test of bedside prediction.
- With N of about 35, intervals are wide; only contrasts whose 95% CI excludes zero should be read as differences.

## Calibrated Population Parameters (Regularized 6-Parameter Budget)
        Parameter  Literature_Prior  Calibrated_Full  CV_Fold_Mean  CV_Fold_SD  Shift_vs_Prior_pct  Approx_RSE_pct  Two_Stage_Full  Mock_Ground_Truth
        kappa_tub             1.150            1.021         1.022       0.017             -11.215           4.603           0.950              1.020
            v1_70            35.000           45.258        45.252       0.680              29.308           3.966          43.786             46.000
            v2_70            45.000           50.004        49.844       1.235              11.120           9.411          41.777             50.000
             q_70             3.220            3.220         3.219       0.093               0.013           6.908           3.511              3.220
        omega_gfr             0.240            0.264         0.264       0.009              10.099           5.765           0.256                NaN
g_cr_cohort_scale             1.000            0.833         0.835       0.010             -16.710           4.157           0.962              0.850

## Parameter recovery against the mock cohort's known truth
This cohort is simulated from the model being fitted, so recovery here is the best case: it shows the estimator works when the model is right, not that the model is right. Parameters marked NOT recovered should not be estimated from a cohort of this size with this estimator.
        Parameter  Prior  Truth  Estimate  Error_of_prior_pct  Error_of_estimate_pct                        Verdict  Two_stage_error_pct
        kappa_tub  1.150  1.020     1.021              12.745                  0.101                      recovered               -6.868
            v1_70 35.000 46.000    45.258             -23.913                 -1.614                      recovered               -4.813
            v2_70 45.000 50.000    50.004             -10.000                  0.008                      recovered              -16.446
             q_70  3.220  3.220     3.220               0.000                  0.013 prior already at truth: stayed                9.051
g_cr_cohort_scale  1.000  0.850     0.833              17.647                 -2.012                      recovered               13.191
omega_gfr has no true value in the mock (its GFR trajectories are smooth curves, not an AR(1) process), so its recovery cannot be assessed.

## 5-Fold Patient-Grouped CV: Pre-TDM Vancomycin Concentrations (All Days 1-5)
                    Method  N_samples  MdPE_pct  MdAPE_pct  RMSE_mg_L  P20_pct  P30_pct  GMFE  MdAPE_lo  MdAPE_hi
     Tier1a_CockcroftGault        309    -40.80      41.61      11.33    25.89    37.86  1.88     34.08     47.73
          Tier1b_CKDEPI_Cr        309    -27.18      32.61      12.47    30.74    47.57  1.65     27.37     38.25
         Tier2b_EKFC_India        309      4.71      27.58       8.53    37.86    53.40  1.38     22.51     34.01
      Tier2a_CKDEPI_CrCysC        309     -9.18      20.91       7.20    46.60    71.84  1.29     18.55     23.55
Tier2a_CKDEPI_CrCysC_CalPK        309     -0.73      15.88       6.27    59.55    78.32  1.24     12.65     20.12
 Tier3a_Kinetic_eGFR_CalPK        309    -14.51      19.39       9.27    52.10    69.26  1.35     16.19     24.57
    Tier3c_CrOnlyODE_CalPK        309     -4.19      14.81       5.63    64.08    84.14  1.21     11.69     18.04
     Module1a_Uncalibrated        309    -16.71      21.23       5.79    44.98    69.90  1.29     19.24     24.11
    Module1a_Calibrated_CV        309     -1.18      10.70       4.20    78.96    93.53  1.15      8.75     13.11

## 5-Fold Patient-Grouped CV: Days 3-5 after Day-1 TDM (t >= 48 h)
                                Method                Mode  N_samples  MdPE_pct  MdAPE_pct  RMSE_mg_L  P20_pct  P30_pct  GMFE  MdAPE_lo  MdAPE_hi
                  Tier4a_MAP_StaticTDM      Day-1 TDM only        169    -25.34      32.12      13.83    33.73    46.15  1.59     24.90     37.46
     Tier4b_MAP_SCrUpdatedTDM_RealTime real_time (primary)        169    -20.83      25.99      10.61    41.42    59.76  1.43     16.83     30.13
   Module1b_Calibrated_CV_TDM_RealTime real_time (primary)        169     -4.10       8.92       3.87    84.02    94.08  1.13      7.45     10.63
  Tier4b_MAP_SCrUpdatedTDM_Forecast48h        forecast_48h        169    -22.62      28.55      12.31    37.87    53.85  1.52     21.49     35.29
Module1b_Calibrated_CV_TDM_Forecast48h        forecast_48h        169    -10.44      21.18       8.70    47.34    66.27  1.32     17.17     23.92
              Tier4b_MAP_SCrUpdatedTDM       retrospective        169    -19.41      21.93      10.02    46.15    63.91  1.40     16.00     28.37
            Module1b_Calibrated_CV_TDM       retrospective        169     -3.06       8.65       3.74    85.21    95.27  1.12      7.01     10.14

## Paired contrasts (patient-level bootstrap; positive = Module 1 more accurate)
                                                                             Contrast  MdAPE_gain_pp  gain_lo  gain_hi  CI_excludes_zero
Pre-TDM: Module 1a (calibrated) vs CKD-EPI Cr-CysC on the same calibrated PK backbone           5.17     1.94     9.00              True
                      Pre-TDM: Module 1a calibrated vs Module 1a at literature priors          10.53     8.39    13.11              True
        Days 3-5 REAL TIME (data up to each sample): Module 1b vs SCr-updated MAP TDM          17.07     8.48    21.76              True
             Days 3-5 REAL TIME (data up to each sample): Module 1b vs static MAP TDM          23.20    16.15    29.06              True
  Days 3-5 retrospective (biomarkers through Day 5): Module 1b vs SCr-updated MAP TDM          13.28     7.46    19.81              True
        Days 3-5 TRUE FORECAST (nothing after 48 h): Module 1b vs SCr-updated MAP TDM           7.36     1.92    12.71              True
             Days 3-5 TRUE FORECAST (nothing after 48 h): Module 1b vs static MAP TDM          10.93     4.61    17.57              True

## Pre-specified gates (spec section 7; rules as in Module1_Statistical_Analysis_Plan.md)
H1a: against each of Tier 2a, 3a and 3c (all on the calibrated PK backbone), cut concentration MdAPE by >= 3 pp or raise P20 by >= 5 pp. H1b: lower Day 3-5 concentration MdAPE than each Tier 4 comparator, in patients whose individually estimated clearance changes by >= 25% between Day 1 and Days 4-5 (24 of 35 patients here). A gate is MET only if it holds in at least 95% of patient-level bootstrap resamples.
- **H1a (pre-TDM, all samples): MET** (met against every comparator in 99% of bootstrap resamples)
  - vs Tier2a_CKDEPI_CrCysC_CalPK: MdAPE gain +5.2 pp (+1.9 to +9.0); P20 gain +19.4 pp (+9.3 to +28.7); bootstrap support 100%
  - vs Tier3a_Kinetic_eGFR_CalPK: MdAPE gain +8.7 pp (+5.4 to +13.4); P20 gain +26.9 pp (+14.9 to +38.2); bootstrap support 100%
  - vs Tier3c_CrOnlyODE_CalPK: MdAPE gain +4.1 pp (+1.3 to +6.7); P20 gain +14.9 pp (+7.4 to +22.4); bootstrap support 100%
- **H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time): MET** (met against every comparator in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +33.6 pp (+26.1 to +40.3); P20 gain +67.5 pp (+55.8 to +77.5); bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM_RealTime: MdAPE gain +22.4 pp (+17.2 to +28.6); P20 gain +59.2 pp (+45.8 to +70.8); bootstrap support 100%
- **H1b secondary: 48-h forecast (Days 3-5 from data to 48 h): MET** (met against every comparator in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +18.9 pp (+9.6 to +25.6); P20 gain +20.8 pp (+10.0 to +31.7); bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM_Forecast48h: MdAPE gain +13.6 pp (+7.5 to +18.7); P20 gain +18.3 pp (+8.3 to +28.3); bootstrap support 100%

## Does the model reproduce the biomarkers it is fitted to? (held-out patients, pre-TDM fits)
Share of fitted values within two residual SDs of the measurement should be near 95%, and the median residual near 0. A share well above 95% means the latent GFR trajectory is flexible enough to absorb measurement noise, so this check can reveal gross misfit or bias but cannot confirm that the model is right.
          Marker  N_obs  Median_residual_pct  Within_2SD_pct  Expected_within_2SD_pct  Largest_abs_residual_pct
Serum creatinine    205                 -0.0           100.0                     95.4                       5.5
      Cystatin C     94                  0.0           100.0                     95.4                       6.7

## Secondary analyses (analysis plan section 7): descriptive, no decision rests on them

### Accuracy inside the pre-specified subgroups
Gain is comparator MdAPE minus Module 1 MdAPE (positive = Module 1 more accurate). Intervals are given only for subgroups of at least 8 patients; smaller subgroups are point estimates and should not be interpreted. A patient is unclassified when the defining measurement was not taken.
                                                                     Subgroup                                                                       Comparison  N_patients  N_unclassified  N_samples  Module1_MdAPE  Comparator_MdAPE  MdAPE_gain_pp  gain_lo  gain_hi  Module1_P20  Comparator_P20
                                                                 All patients Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          35               0        309           10.7              15.9            5.2      1.9      9.0         79.0            59.5
                                                                 All patients                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          35               0        169            8.9              26.0           17.1      8.5     21.8         84.0            41.4
        Creatinine-cystatin C discordance (eGFRcr/eGFRcys >= 1.3 at baseline) Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          25               3        222           11.0              13.9            2.9      0.3      6.4         77.5            63.1
        Creatinine-cystatin C discordance (eGFRcr/eGFRcys >= 1.3 at baseline)                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          25               3        122           10.1              27.6           17.5      9.4     21.8         83.6            36.9
  Augmented clearance (measured CrCl > 130 mL/min/1.73 m2, first timed urine) Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          14              10        123            9.5              16.7            7.3      0.9     15.3         85.4            57.7
  Augmented clearance (measured CrCl > 130 mL/min/1.73 m2, first timed urine)                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          14              10         67            9.1              30.1           21.1      3.7     29.9         86.6            40.3
Secretion blocker co-therapy (piperacillin-tazobactam, TMP-SMX or cimetidine) Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          13               0        117           13.5              15.4            1.8     -1.8      8.1         70.9            60.7
Secretion blocker co-therapy (piperacillin-tazobactam, TMP-SMX or cimetidine)                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          13               0         65            9.3              19.9           10.6      3.0     20.6         78.5            50.8
   Prednisolone or dexamethasone above 0.17 mg/kg/day prednisolone-equivalent Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          12               0        108           12.6              17.4            4.8     -0.7     14.4         74.1            54.6
   Prednisolone or dexamethasone above 0.17 mg/kg/day prednisolone-equivalent                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          12               0         60            9.1              25.7           16.6      3.9     21.9         81.7            40.0
                                                 Albumin < 25 g/L at baseline Before any level, all samples: Module 1a vs CKD-EPI Cr-CysC (same calibrated PK)          10               0         90           10.2              18.0            7.9      0.9     15.9         77.8            53.3
                                                 Albumin < 25 g/L at baseline                       Days 3-5 in real time: Module 1b vs creatinine-updated TDM          10               0         50           10.7              29.1           18.4      6.1     30.1         86.0            34.0

### Accuracy with an optional measurement withheld from the patient being predicted
Population parameters are unchanged; only the predicted patient loses the measurement. Loss is MdAPE without minus MdAPE with the full panel (positive = the measurement helped). Patients who never had the measurement contribute zero.
  Measurement_withheld                                   Setting  N_patients_who_had_it  N_patients  MdAPE_full_panel  MdAPE_without  MdAPE_loss_pp  loss_lo  loss_hi  P20_full_panel  P20_without
Cystatin C after Day 0 Before any level, all samples (Module 1a)                     32          35             10.70          11.17           0.47    -1.11     2.21           78.96        76.38
Cystatin C after Day 0         Days 3-5 in real time (Module 1b)                     32          35              8.92          10.40           1.48    -0.10     2.96           84.02        81.07
           Timed urine Before any level, all samples (Module 1a)                     25          35             10.70          10.67          -0.03    -0.92     1.21           78.96        78.32
           Timed urine         Days 3-5 in real time (Module 1b)                     25          35              8.92           9.26           0.34    -0.46     1.57           84.02        83.43
          Muscle proxy Before any level, all samples (Module 1a)                     34          35             10.70          12.85           2.15     0.79     4.07           78.96        71.52
          Muscle proxy         Days 3-5 in real time (Module 1b)                     34          35              8.92           9.98           1.06     0.01     2.18           84.02        82.25
             All three Before any level, all samples (Module 1a)                     35          35             10.70          18.74           8.04     5.56    11.72           78.96        53.07
             All three         Days 3-5 in real time (Module 1b)                     35          35              8.92          13.49           4.57     1.18     6.54           84.02        73.37

### Sensitivity analyses: every gate under changed fixed assumptions
The whole analysis (calibration in each fold, then prediction) repeated under each setting. Between-patient SDs: those of vancomycin clearance, V1 and V2, multiplied by the factor shown, for Module 1 and for the TDM comparators alike. GFR process: the latent GFR reverts to a level of the patient's own instead of the population reference. Sepsis: the prior no longer expects creatinine generation to fall by 20% over the first days. The smallest gain across the comparators of each gate is shown, with Module 1's error in all patients. The non-stationary subgroup of hypothesis 1b is re-derived under each setting (N_nonstationary). A verdict that changes with a setting depends on an assumption the cohort cannot check.
                                                Setting                                                                               Hypothesis Verdict  N_nonstationary  Bootstrap_support_pct  Module1_MdAPE_all_patients_pct  Smallest_MdAPE_gain_pp  gain_lo  gain_hi                              Against  Fold_mean_kappa  Fold_mean_V1_70  Fold_mean_omega
                                       Primary analysis                                                               H1a (pre-TDM, all samples)     MET               24                  99.40                           10.70                    4.11     1.34     6.68               Tier3c_CrOnlyODE_CalPK             1.02            45.25             0.26
                                       Primary analysis H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)     MET               24                 100.00                            8.92                   22.45    17.24    28.65    Tier4b_MAP_SCrUpdatedTDM_RealTime             1.02            45.25             0.26
                                       Primary analysis                                H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)     MET               24                 100.00                           21.18                   13.59     7.47    18.72 Tier4b_MAP_SCrUpdatedTDM_Forecast48h             1.02            45.25             0.26
                             Between-patient SDs x 0.67                                                               H1a (pre-TDM, all samples)     MET               24                  99.65                           10.56                    3.93     1.45     6.86               Tier3c_CrOnlyODE_CalPK             1.02            45.39             0.26
                             Between-patient SDs x 0.67 H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)     MET               24                 100.00                            8.58                   23.10    16.05    28.74    Tier4b_MAP_SCrUpdatedTDM_RealTime             1.02            45.39             0.26
                             Between-patient SDs x 0.67                                H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)     MET               24                 100.00                           20.33                   13.87     7.50    19.59 Tier4b_MAP_SCrUpdatedTDM_Forecast48h             1.02            45.39             0.26
                              Between-patient SDs x 1.5                                                               H1a (pre-TDM, all samples)     MET               24                  98.85                           10.91                    3.71     0.98     6.40               Tier3c_CrOnlyODE_CalPK             1.03            45.04             0.26
                              Between-patient SDs x 1.5 H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)     MET               24                 100.00                            9.43                   21.97    16.82    28.13    Tier4b_MAP_SCrUpdatedTDM_RealTime             1.03            45.04             0.26
                              Between-patient SDs x 1.5                                H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)     MET               24                 100.00                           21.35                   13.25     8.32    18.38 Tier4b_MAP_SCrUpdatedTDM_Forecast48h             1.03            45.04             0.26
         GFR process reverts to the patient's own level                                                               H1a (pre-TDM, all samples)     MET               24                  96.05                           10.84                    2.24     0.20     5.68               Tier3c_CrOnlyODE_CalPK             1.04            45.28             0.26
         GFR process reverts to the patient's own level H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)     MET               24                 100.00                            8.59                   21.73    17.07    28.19    Tier4b_MAP_SCrUpdatedTDM_RealTime             1.04            45.28             0.26
         GFR process reverts to the patient's own level                                H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)     MET               24                 100.00                           19.23                   12.46     5.91    18.08 Tier4b_MAP_SCrUpdatedTDM_Forecast48h             1.04            45.28             0.26
No sepsis-related fall in creatinine generation assumed                                                               H1a (pre-TDM, all samples)     MET               24                  95.75                           10.51                    4.40     1.73     6.95               Tier3c_CrOnlyODE_CalPK             0.99            45.13             0.26
No sepsis-related fall in creatinine generation assumed H1b PRIMARY: real-time prediction (each Day 3-5 sample from data available at that time)     MET               24                 100.00                            9.70                   19.61    15.83    27.15    Tier4b_MAP_SCrUpdatedTDM_RealTime             0.99            45.13             0.26
No sepsis-related fall in creatinine generation assumed                                H1b secondary: 48-h forecast (Days 3-5 from data to 48 h)     MET               24                 100.00                           21.47                   11.91     6.92    17.01 Tier4b_MAP_SCrUpdatedTDM_Forecast48h             0.99            45.13             0.26
