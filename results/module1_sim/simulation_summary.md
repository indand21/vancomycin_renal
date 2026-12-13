# Module 1 In-Silico Simulation-Estimation & VoI Results
- Virtual stress-test cohort: **N = 150** (seed = 20261209; 2000 patient-level bootstrap resamples; runtime = 145s)
- Phenotypes: ARC_to_AKI=35, Progressive_AKI=44, Recovering_AKI=13, Stable_Low_CKD=19, Sustained_ARC=39
- Low muscle mass: 71/150 | Pip-tazo: 74/150 | High-dose steroid: 52/150 | Hypoalbuminaemia (<25 g/L): 73/150

## How to read these results
- The cohort is simulated from the same structural model, and the same population prior centres, that the Module 1 estimator assumes. Accuracy here is an upper bound on what the estimator can achieve when the model is right. It is not evidence that the model is right, and the benchmark equations lose partly by construction (the simulated creatinine generation is what makes CKD-EPI Cr overestimate).
- The cohort is a stress-test mix (every patient has ARC, AKI, CKD or recovering AKI), not a representative ICU case mix; see the face-validity block.
- A gate that is met in silico is necessary, not sufficient. Robustness to model misspecification is reported separately in `robustness_summary.md`.

## Cohort face validity (compare against the real cohort before trusting any gap below)
Median (5th-95th percentile) unless stated:
- Baseline SCr 0.45 (0.20-1.36) mg/dL; share below 0.3 mg/dL: 22%
- Baseline cystatin C 1.02 (0.58-2.53) mg/L
- Baseline true GFR 88.97 (26.45-152.85) mL/min; ever above 130 mL/min/1.73 m2: 47%
- Day-2 true AUC24 445.45 (234.41-867.03) mg.h/L on the fixed 1 g q12h regimen
- Weight 57.53 (40.47-73.81) kg

## Pre-specified in-silico gates (spec section 7, as worded; paired patient-clustered bootstrap)
H1a rule: against each of Tier 2a, Tier 3a and Tier 3c, cut AUC24 MdAPE by >= 3 pp or raise P20 by >= 5 pp. H1b rule: lower held-out Day 3-5 concentration MdAPE than each Tier 4 comparator, in patients whose true clearance changes by >= 25%.
- **H1a - Panel_E_Full: MET** (met against all comparators in 100% of bootstrap resamples)
  - vs Tier2a_CKDEPI_CrCysC: MdAPE gain +4.0 pp (95% CI +2.4 to +6.3); P20 gain +16.8 pp (+10.3 to +23.3); rule met, bootstrap support 100%
  - vs Tier3a_Kinetic_eGFR: MdAPE gain +12.7 pp (95% CI +9.6 to +16.5); P20 gain +38.9 pp (+30.8 to +46.8); rule met, bootstrap support 100%
  - vs Tier3c_Ullah_CrODE: MdAPE gain +2.5 pp (95% CI +0.9 to +4.2); P20 gain +12.1 pp (+6.8 to +17.9); rule met, bootstrap support 100%
- **H1a - Panel_D_AltCysC_Day1Urine: MET** (met against all comparators in 98% of bootstrap resamples)
  - vs Tier2a_CKDEPI_CrCysC: MdAPE gain +3.9 pp (95% CI +2.2 to +5.8); P20 gain +16.7 pp (+10.4 to +22.9); rule met, bootstrap support 100%
  - vs Tier3a_Kinetic_eGFR: MdAPE gain +12.6 pp (95% CI +9.1 to +16.5); P20 gain +38.8 pp (+30.4 to +47.1); rule met, bootstrap support 100%
  - vs Tier3c_Ullah_CrODE: MdAPE gain +2.4 pp (95% CI +0.4 to +4.3); P20 gain +12.0 pp (+5.7 to +18.7); rule met, bootstrap support 98%
- **H1a - Panel_C1_SCr_AltDayCysC: MET AT POINT ESTIMATE ONLY (not robust to resampling)** (met against all comparators in 87% of bootstrap resamples)
  - vs Tier2a_CKDEPI_CrCysC: MdAPE gain +2.9 pp (95% CI +1.1 to +4.7); P20 gain +13.6 pp (+7.6 to +19.6); rule met, bootstrap support 100%
  - vs Tier3a_Kinetic_eGFR: MdAPE gain +11.6 pp (95% CI +8.0 to +15.2); P20 gain +35.7 pp (+27.2 to +44.4); rule met, bootstrap support 100%
  - vs Tier3c_Ullah_CrODE: MdAPE gain +1.4 pp (95% CI -1.0 to +3.4); P20 gain +8.9 pp (+2.1 to +16.0); rule met, bootstrap support 87%
- **H1b PRIMARY (real time: data up to each sample) - Module1b_AltCysC_TDM_RealTime: MET** (met against all comparators in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +34.0 pp (95% CI +31.1 to +37.5); P20 gain +59.8 pp (+53.7 to +65.6); rule met, bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM_RealTime: MdAPE gain +19.4 pp (95% CI +15.8 to +22.8); P20 gain +47.9 pp (+40.9 to +54.6); rule met, bootstrap support 100%
- **H1b (retrospective: biomarkers to Day 5) - Module1b_Full_TDM: MET** (met against all comparators in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +35.8 pp (95% CI +32.7 to +39.4); P20 gain +66.5 pp (+60.9 to +71.7); rule met, bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM: MdAPE gain +17.8 pp (95% CI +13.8 to +22.0); P20 gain +47.6 pp (+39.8 to +55.1); rule met, bootstrap support 100%
- **H1b (retrospective: biomarkers to Day 5) - Module1b_AltCysC_TDM: MET** (met against all comparators in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +35.6 pp (95% CI +32.6 to +39.1); P20 gain +66.3 pp (+60.2 to +71.7); rule met, bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM: MdAPE gain +17.6 pp (95% CI +13.7 to +21.8); P20 gain +47.4 pp (+39.3 to +55.1); rule met, bootstrap support 100%
- **H1b secondary (48-h forecast: nothing after 48 h) - Module1b_AltCysC_TDM_Forecast48h: MET** (met against all comparators in 100% of bootstrap resamples)
  - vs Tier4a_MAP_StaticTDM: MdAPE gain +20.7 pp (95% CI +17.4 to +24.6); P20 gain +24.0 pp (+18.9 to +29.2); rule met, bootstrap support 100%
  - vs Tier4b_MAP_SCrUpdatedTDM_Forecast48h: MdAPE gain +12.4 pp (95% CI +8.7 to +16.1); P20 gain +16.2 pp (+11.2 to +21.1); rule met, bootstrap support 100%

## Table 1: Pre-TDM Benchmarks & VoI Panels (Days 1-5)
                   Method  GFR_MdAPE_pct  AUC_MdPE_pct  AUC_MdAPE_pct  AUC_MdAPE_lo  AUC_MdAPE_hi  AUC_P20_pct  FreeAUC_MdAPE_pct  TargetAttain_400_600_pct  Drift_r  GFR_Cov95_pct  Mean_LogAUC_PostSD
    Tier1a_CockcroftGault          58.91        -24.81          25.50         22.45         28.62        37.73              27.81                     24.13     0.91            NaN                 NaN
         Tier1b_CKDEPI_Cr          60.63        -21.90          26.60         23.11         30.35        37.87              27.99                     29.60     0.78            NaN                 NaN
     Tier2a_CKDEPI_CrCysC          15.69          1.05          12.77         11.31         14.63        69.60              13.00                     58.80     0.96            NaN                 NaN
        Tier2b_EKFC_India          29.61         11.83          22.00         19.10         25.38        46.53              20.71                     32.93     0.83            NaN                 NaN
      Tier3a_Kinetic_eGFR          43.28        -17.12          21.49         18.45         25.30        47.47              22.64                     33.47     0.91            NaN                 NaN
     Tier3b_Raw_TimedCrCl          20.52          1.18          15.44         13.66         17.72        60.00              15.07                     48.80     0.66            NaN                 NaN
       Tier3c_Ullah_CrODE          12.81          2.36          11.27          9.56         12.99        74.27              10.13                     67.33     0.97            NaN                 NaN
         Panel_A_SCr_only          31.03        -13.98          17.77         15.70         20.05        56.40              18.30                     36.80     0.96          90.48                0.26
     Panel_B_SCr_Day0CysC          16.15         -3.11          11.47          9.42         13.63        73.73              11.30                     59.87     0.97          94.30                0.21
  Panel_C1_SCr_AltDayCysC          11.20         -2.03           9.84          8.41         11.55        83.20              10.42                     69.60     0.97          96.55                0.18
   Panel_C2_SCr_DailyCysC          10.58         -1.29           9.56          8.24         11.37        83.47               9.71                     72.13     0.98          95.94                0.18
Panel_D_AltCysC_Day1Urine          10.12         -1.09           8.87          7.33         10.36        86.27               9.51                     74.53     0.97          96.73                0.18
             Panel_E_Full           9.36          0.24           8.79          6.96          9.98        86.40               9.10                     78.40     0.98          97.58                0.17

## Table 3: Days 3-5 after Day-1 TDM (Hypothesis 1b), all patients
Real-time rows (primary) predict each sample from what had been measured up to that hour. Forecast rows use nothing measured after 48 h. Retrospective rows use biomarkers through Day 5, including ones measured after the sample being predicted, so they describe reconstruction of a course afterwards and not bedside prediction.
                              Method                Mode  AUC_MdAPE_pct  AUC_P20_pct  Conc_MdAPE_pct  Conc_MdAPE_lo  Conc_MdAPE_hi  Conc_P20_pct  Drift_r  Drift_NonStat_RMSE_L_h
                Tier4a_MAP_StaticTDM      Day-1 TDM only          26.92        42.67           24.94          21.30          29.06         43.20     0.00                    3.20
   Tier4b_MAP_SCrUpdatedTDM_RealTime real_time (primary)          19.12        50.89           19.53          16.84          22.24         50.93     0.84                    2.05
       Module1b_AltCysC_TDM_RealTime real_time (primary)            NaN          NaN           10.48           9.46          12.14         77.87      NaN                     NaN
Tier4b_MAP_SCrUpdatedTDM_Forecast48h        forecast_48h          21.18        47.33           21.03          17.87          24.54         48.40     0.50                    2.97
    Module1b_AltCysC_TDM_Forecast48h        forecast_48h          18.79        52.44           18.25          16.45          21.61         52.53     0.69                    1.83
            Tier4b_MAP_SCrUpdatedTDM       retrospective          16.59        56.67           17.37          15.37          20.30         54.67     0.88                    1.83
                Module1b_AltCysC_TDM       retrospective           6.77        94.22            9.59           8.69          10.98         83.33     0.98                    0.33
                   Module1b_Full_TDM       retrospective           5.97        96.00            8.97           7.79          10.10         83.07     0.99                    0.31

## Table 6: What each added measurement buys (paired AUC24 MdAPE gain, pp, 95% CI)
                                     Added  MdAPE_gain_pp  gain_lo  gain_hi  CI_excludes_zero
       add Day-0 cystatin C + muscle proxy           6.30     3.81     8.77              True
            add cystatin C on Days 2 and 4           1.63    -0.29     3.42             False
         alternate-day -> daily cystatin C           0.28    -0.38     1.04             False
  add one Day-1 timed 6-h urine creatinine           0.98     0.14     2.15              True
daily cystatin C + second urine collection           0.08    -1.08     1.39             False
