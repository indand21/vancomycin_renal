# Module 1 sampling-design study
- Base cohort N = 35; 2 replicate mock cohorts (seeds 41001, 41002); runtime 722s.
- Every design is the same simulated patients with measurements removed. Daily serum creatinine, charted fluid balance, albumin and drug logs are present in all designs.
- Entries are approximate relative standard errors (%) of the population parameters, from the curvature of the Laplace marginal likelihood at the true values, averaged over the replicates. They include the literature hyperprior, so a value equal to the prior SD means the data add nothing.
- Best case: conditional on the model being right and on between-patient variances being known.

Prior SDs (%), in column order: 15 | 30 | 30 | 25 | 35 | 18

                                                       Design    N  kappa_tub  v1_70  v2_70  q_70  omega_gfr  g_cr_cohort_scale
Planned panel (alt-day CysC, Day-1 urine, MUAC, 9 PK samples) 35.0        4.3    4.0    8.7   6.4        5.6                3.9
                                               No timed urine 35.0        4.7    4.0    8.7   6.5        5.7                4.5
                                     Urine on Day 1 and Day 3 35.0        4.1    4.0    8.6   6.4        5.5                3.7
                                     Cystatin C on Day 0 only 35.0        5.0    4.0    8.8   6.5        5.8                4.5
                                             Daily cystatin C 35.0        4.3    4.0    8.6   6.4        5.6                3.9
                                                No cystatin C 35.0        5.0    4.0    8.8   6.5        5.8                4.5
                                              No muscle proxy 35.0        4.3    4.0    8.6   6.5        5.7                5.4
                                 PK: troughs only (5 samples) 35.0        5.7   13.9   11.6  12.2        5.7                3.9
                         PK: Day-1 peak + troughs (6 samples) 35.0        4.4    4.2    9.2   9.2        5.7                3.9
                                        PK: rich (15 samples) 35.0        4.3    3.9    7.8   5.8        5.5                3.9
                 Minimal (CysC Day 0, no urine, troughs only) 35.0        8.6   13.5   11.4  12.2        6.3                7.1
                                   Planned panel, 20 patients 20.0        5.5    5.2   11.3   8.1        7.0                5.1
                                   Planned panel, 70 patients 70.0        3.2    2.8    6.7   4.7        4.1                2.8

Largest difference between the two replicate cohorts in any entry: 4.4 percentage points.

## Reading the table for the two quantities hypothesis 1a depends on
- Planned panel: creatinine-generation scale to about 3.9% and kappa to about 4.3%. The misspecifications that broke hypothesis 1a in the robustness study were 20% and 15%, so a cohort of this size and design would detect and correct errors of that size, if the model is otherwise right.
- Dropping the timed urine multiplies the uncertainty of the generation scale by 1.14 and of kappa by 1.09; a second urine on Day 3 multiplies them by 0.94 and 0.95.
- Dropping cystatin C altogether multiplies them by 1.13 and 1.16; Day 0 only by 1.13 and 1.15; daily by 0.98 and 0.99.
- Dropping the muscle proxy multiplies them by 1.39 and 1.00.
- Troughs-only PK multiplies the uncertainty of kappa by 1.30, of V1 by 3.50 and of V2 by 1.34; adding a single Day-1 peak brings V1 back to 1.06 of the planned design's uncertainty.
- Cohort size: 20 patients multiplies the generation-scale uncertainty by 1.29, 70 patients by 0.72.
