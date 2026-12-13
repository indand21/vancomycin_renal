# Independent full-Bayes check of the Module 1 calibration
- Data: `example_icu35`, 33 patients with a full 120-h record (the 2 RRT-censored patients are left out of both fits so the two models are identical).
- Sampler: NUTS, 4 chains x 500 samples after 500 warm-up; divergent transitions: 0; runtime 715s.
- Forward-model agreement: with identical latent states the JAX and NumPy implementations predict vancomycin concentrations that differ by at most 9.8e-15 (relative).

## What agreement means
The Laplace estimator (NumPy forward model, latent states integrated out by Laplace's method, finite-difference optimiser) and this sampler (separate JAX implementation, latent states integrated exactly by MCMC, automatic differentiation) target the same posterior. Agreement supports the forward-model code, the Laplace approximation and the optimiser. It says nothing about whether the model is right: both encode the same assumptions.

The Laplace estimate is a posterior mode and the MCMC column a posterior median; for a parameter with a skewed posterior the two can differ by a fraction of a posterior SD without either being wrong.

        Parameter  Laplace_estimate  Laplace_RSE_pct  MCMC_median  MCMC_log_SD_pct  MCMC_95CrI_lo  MCMC_95CrI_hi  Difference_in_posterior_SDs  Laplace_inside_95CrI  R_hat      ESS  Mock_truth
        kappa_tub             1.036            4.696        1.036            4.646          0.946          1.134                       -0.006                  True  1.026  223.723       1.020
            v1_70            45.702            4.083       45.847            4.259         42.256         49.981                       -0.074                  True  1.003  294.384      46.000
            v2_70            49.527            9.516       49.876            9.278         41.211         59.202                       -0.076                  True  1.000 1422.551      50.000
             q_70             3.239            7.150        3.257            7.172          2.814          3.734                       -0.077                  True  1.000 1469.878       3.220
        omega_gfr             0.266            5.849        0.271            5.802          0.244          0.305                       -0.292                  True  1.005  752.664         NaN
g_cr_cohort_scale             0.826            4.268        0.830            4.329          0.766          0.907                       -0.101                  True  1.015  286.787       0.850

**Verdict:** every Laplace estimate lies inside the MCMC 95% credible interval: yes. Largest standardised difference: 0.29 posterior SDs. Largest R-hat: 1.026; smallest effective sample size: 224.
