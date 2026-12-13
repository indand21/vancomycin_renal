"""Module 1 robustness to model misspecification (breaking the inverse crime).

The nominal Step-3 study simulates patients from the same structural model and the same
population prior centres that the estimator assumes. Here the SAME patients are re-simulated
with the truth moved away from the estimator's priors, one assumption at a time and then all
together, and the benchmark ladder and pre-specified gates are re-evaluated. The estimator is
never told about the shift.

Each scenario answers: "if this Module 1 assumption is wrong by a plausible amount, does the
advantage over the simpler comparators survive?"

Outputs results/module1_sim/table7_misspecification_robustness.csv, robustness_summary.md and
Fig5_Misspecification_Robustness.png.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.cohort import TruthPerturbation, generate_virtual_cohort
from module1.estimator import (
    PANEL_M1B_ALT_CYSC_TDM,
    PANEL_M1B_ALT_CYSC_TDM_FORECAST,
    VOI_PANELS,
)
from module1.run_sim_study import (
    auc_ape_matrix,
    conc_ape_matrix,
    evaluate_gates,
    evaluate_method_cohort,
    run_all_methods,
)
from module1.stats import bootstrap_patient_indices, percentile_ci, pooled_mdape

OUT_DIR = ROOT / "results" / "module1_sim"

# Magnitudes are deliberately plausible rather than extreme: each is within the range the
# cited literature leaves open for an Indian ICU population. They are assumptions of this
# stress test, not estimates.
SCENARIOS: List[TruthPerturbation] = [
    TruthPerturbation(name="Nominal"),
    TruthPerturbation(name="Cr_generation_-20pct", g_cr_scale=0.80),
    TruthPerturbation(name="Cr_generation_+20pct", g_cr_scale=1.20),
    TruthPerturbation(name="CysC_nonGFR_production_+20pct", g_cysc_scale=1.20),
    TruthPerturbation(name="CysC_nonrenal_CL_-30pct", cl_nr_cysc_scale=0.70),
    TruthPerturbation(name="Secretion_law_weaker_flatter", f_sec_0=0.10, gamma_sec=0.15),
    TruthPerturbation(
        name="Noisy_assays_x1.6_and_charted_fluid_error",
        assay_noise_scale=1.6, cfb_chart_bias=1.3, cfb_chart_log_sd=0.30,
    ),
    TruthPerturbation(name="Vanc_kappa_-15pct", kappa_scale=0.85),
    # Piperacillin-tazobactam blocks 80% of tubular creatinine secretion on average (0.80 +/- 0.15
    # between patients); the estimator assumes 50% in everyone
    TruthPerturbation(name="PipTazo_block_80pct", theta_block_mean=0.80, theta_block_sd=0.15),
    TruthPerturbation(
        name="Combined_adverse",
        g_cr_scale=0.80, g_cysc_scale=1.20, cl_nr_cysc_scale=0.85, f_sec_0=0.10, gamma_sec=0.15,
        assay_noise_scale=1.6, cfb_chart_bias=1.3, cfb_chart_log_sd=0.30, kappa_scale=0.85,
    ),
    # Case mix rather than misspecification: 40% unremarkable stable renal function and
    # low muscle mass in a quarter rather than half of patients
    TruthPerturbation(
        name="Representative_case_mix",
        phenotype_probs=(0.12, 0.18, 0.10, 0.12, 0.08, 0.40), p_low_muscle=0.25,
    ),
]

PRE_METHODS = [
    "Tier1b_CKDEPI_Cr",
    "Tier2a_CKDEPI_CrCysC",
    "Tier3a_Kinetic_eGFR",
    "Tier3c_Ullah_CrODE",
    "Panel_A_SCr_only",
    "Panel_C1_SCr_AltDayCysC",
    "Panel_D_AltCysC_Day1Urine",
]
POST_METHODS = [
    "Tier4a_MAP_StaticTDM",
    "Tier4b_MAP_SCrUpdatedTDM",
    PANEL_M1B_ALT_CYSC_TDM.name,
    "Tier4b_MAP_SCrUpdatedTDM_Forecast48h",
    PANEL_M1B_ALT_CYSC_TDM_FORECAST.name,
]
PANELS = {k: VOI_PANELS[k] for k in ("Panel_A_SCr_only", "Panel_C1_SCr_AltDayCysC", "Panel_D_AltCysC_Day1Urine")}


def run_scenario(truth: TruthPerturbation, n_patients: int, seed: int, n_boot: int):
    patients = generate_virtual_cohort(n_patients=n_patients, seed=seed, truth=truth)
    preds = run_all_methods(
        patients,
        voi_panels=PANELS,
        m1b_panels=(PANEL_M1B_ALT_CYSC_TDM, PANEL_M1B_ALT_CYSC_TDM_FORECAST),
        compute_laplace=True,
        verbose=False,
    )
    idx = bootstrap_patient_indices(n_patients, n_boot)
    tdm_d35 = patients[0].obs_vanc_t >= 48.0
    rows = []
    for m in PRE_METHODS:
        met = evaluate_method_cohort(patients, preds[m], days_slice=slice(0, 5))
        lo, hi = percentile_ci(pooled_mdape(auc_ape_matrix(patients, preds[m]), idx))
        rows.append({
            "Scenario": truth.name, "Stage": "pre_TDM_AUC24_Days1-5", "Method": m,
            "MdAPE_pct": met["AUC_MdAPE_pct"], "MdAPE_lo": lo, "MdAPE_hi": hi,
            "MdPE_pct": met["AUC_MdPE_pct"], "P20_pct": met["AUC_P20_pct"],
            "GFR_MdAPE_pct": met["GFR_MdAPE_pct"], "GFR_Cov95_pct": met["GFR_Cov95_pct"],
        })
    for m in POST_METHODS:
        met = evaluate_method_cohort(patients, preds[m], days_slice=slice(2, 5), tdm_mask=tdm_d35)
        lo, hi = percentile_ci(pooled_mdape(conc_ape_matrix(patients, preds[m], tdm_d35), idx))
        rows.append({
            "Scenario": truth.name, "Stage": "post_TDM_conc_Days3-5", "Method": m,
            "MdAPE_pct": met["Conc_MdAPE_pct"], "MdAPE_lo": lo, "MdAPE_hi": hi,
            "MdPE_pct": float("nan"), "P20_pct": met["Conc_P20_pct"],
            "GFR_MdAPE_pct": met["GFR_MdAPE_pct"], "GFR_Cov95_pct": met["GFR_Cov95_pct"],
        })
    gates = evaluate_gates(
        patients, preds, n_boot=n_boot,
        h1a_models=("Panel_D_AltCysC_Day1Urine", "Panel_C1_SCr_AltDayCysC"),
        h1b_models=(PANEL_M1B_ALT_CYSC_TDM.name,),
    )
    return rows, gates


def make_figure(df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    scen = list(dict.fromkeys(df["Scenario"]))
    pre = df[df["Stage"] == "pre_TDM_AUC24_Days1-5"]
    show = [
        ("Tier2a_CKDEPI_CrCysC", "CKD-EPI Cr-CysC", "#e9c46a", "s"),
        ("Tier3c_Ullah_CrODE", "Cr-only dynamic ODE + 2 urines", "#6b8ba4", "^"),
        ("Panel_C1_SCr_AltDayCysC", "Module 1a, alt-day CysC", "#2a9d8f", "o"),
        ("Panel_D_AltCysC_Day1Urine", "Module 1a, alt-day CysC + Day-1 urine", "#0d3b66", "o"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = np.arange(len(scen))[::-1]
    off = np.linspace(0.27, -0.27, len(show))
    for (m, lbl, col, mk), dy in zip(show, off):
        sub = pre[pre["Method"] == m].set_index("Scenario").loc[scen]
        ax.errorbar(
            sub["MdAPE_pct"], y + dy,
            xerr=[sub["MdAPE_pct"] - sub["MdAPE_lo"], sub["MdAPE_hi"] - sub["MdAPE_pct"]],
            fmt=mk, color=col, ms=6, capsize=2.5, lw=1.2, label=lbl,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("_", " ") for s in scen])
    ax.set_xlabel("Pre-TDM vancomycin AUC24 MdAPE, Days 1-5 (%; 95% patient-bootstrap CI)")
    ax.set_title("Module 1 under model misspecification: truth shifted, estimator priors unchanged")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "Fig5_Misspecification_Robustness.png", bbox_inches="tight")
    plt.close(fig)


def main(n_patients: int = 150, seed: int = 20261209, n_boot: int = 1000) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, object]] = []
    gate_lines: List[str] = []
    gate_rows_out: List[Dict[str, object]] = []
    for truth in SCENARIOS:
        ts = time.perf_counter()
        rows, gates = run_scenario(truth, n_patients, seed, n_boot)
        all_rows.extend(rows)
        for g in gates:
            worst = min(g.comparisons, key=lambda c: (c.support, c.d_mdape_pp))
            gate_rows_out.append({
                "Scenario": truth.name, "Hypothesis": g.hypothesis, "Model": g.model,
                "Verdict": g.verdict, "Support_pct": g.support * 100.0,
                "Hardest_comparator": worst.comparator,
                "dMdAPE_pp_vs_hardest": worst.d_mdape_pp,
                "dMdAPE_lo": worst.d_mdape_ci[0], "dMdAPE_hi": worst.d_mdape_ci[1],
            })
        print(f"[robustness] {truth.name}: {time.perf_counter() - ts:.0f}s")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "table7_misspecification_robustness.csv", index=False)
    df_g = pd.DataFrame(gate_rows_out)
    df_g.to_csv(OUT_DIR / "table8_misspecification_gates.csv", index=False)
    make_figure(df)

    pre = df[df["Stage"] == "pre_TDM_AUC24_Days1-5"].pivot(index="Scenario", columns="Method", values="MdAPE_pct")
    pre = pre.loc[[s.name for s in SCENARIOS], PRE_METHODS]
    bias = df[df["Stage"] == "pre_TDM_AUC24_Days1-5"].pivot(index="Scenario", columns="Method", values="MdPE_pct")
    bias = bias.loc[[s.name for s in SCENARIOS], PRE_METHODS]
    cov = df[(df["Stage"] == "pre_TDM_AUC24_Days1-5") & (df["Method"] == "Panel_D_AltCysC_Day1Urine")].set_index("Scenario")
    post = df[df["Stage"] == "post_TDM_conc_Days3-5"].pivot(index="Scenario", columns="Method", values="MdAPE_pct")
    post = post.loc[[s.name for s in SCENARIOS], POST_METHODS]

    fmt = lambda v: f"{v:.1f}"
    lines = [
        "# Module 1 robustness to model misspecification",
        f"- N = {n_patients} virtual patients per scenario (seed = {seed}; {n_boot} patient-level bootstrap resamples; runtime = {time.perf_counter() - t0:.0f}s)",
        "- Misspecification scenarios contain the same patients as the nominal cohort (common random numbers); only the stated "
        "physiology or measurement process is changed, and the estimator's priors are left untouched. "
        "`Representative_case_mix` instead changes who is in the cohort.",
        "- The perturbation sizes are assumptions chosen to be plausible, not estimates. This table shows which assumptions the "
        "Module 1 advantage depends on; it cannot show that any scenario is the true one.",
        "",
        "## Pre-TDM AUC24 MdAPE (%), Days 1-5",
        pre.to_string(float_format=fmt),
        "",
        "## Pre-TDM AUC24 median signed error (%, bias), Days 1-5",
        bias.to_string(float_format=fmt),
        "",
        "## Module 1a (Panel D): latent GFR error and nominal-95% interval coverage",
        cov.loc[[s.name for s in SCENARIOS], ["GFR_MdAPE_pct", "GFR_Cov95_pct"]].to_string(float_format=fmt),
        "",
        "## Held-out Day 3-5 concentration MdAPE (%) after Day-1 TDM",
        post.to_string(float_format=fmt),
        "",
        "## Pre-specified gates by scenario",
        df_g[["Scenario", "Hypothesis", "Model", "Verdict", "Support_pct", "Hardest_comparator",
              "dMdAPE_pp_vs_hardest", "dMdAPE_lo", "dMdAPE_hi"]].to_string(index=False, float_format=fmt),
    ]
    (OUT_DIR / "robustness_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
