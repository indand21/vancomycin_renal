"""Sampling-design study: which measurements does a ~35-patient cohort need?

Hypothesis 1a is fragile to two quantities: the cohort's creatinine generation relative to the
prior (g_cr_cohort_scale) and the GFR-to-vancomycin-clearance proportionality (kappa_tub). This
study asks how precisely a calibration cohort would estimate them, and the other population
parameters, under alternative sampling designs.

Method. A mock cohort is simulated in which EVERY candidate measurement is present (daily
cystatin C, timed urine on Day 1 and Day 3, a muscle proxy in everyone, 15 vancomycin samples).
Each design is that cohort with measurements removed, so designs are compared on identical
patients and identical assay noise. Precision is the approximate relative standard error of
each population parameter from the curvature of the Laplace marginal likelihood at the true
parameter values (expected information; no model fitting needed), which includes the literature
hyperprior. A parameter whose RSE equals its prior SD is not informed by the data at all.

Caveats. Precision is conditional on the model being right and on the between-patient
variances being known; it is a best case. It says how well a design can estimate a parameter,
not whether estimating it rescues the hypothesis in patients.

Outputs results/module1_design/design_precision.csv, design_summary.md and Fig_Design_Precision.png.
"""

from __future__ import annotations

import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module1.calibrate import (
    HYPERPRIOR_LOG_SD,
    POP_PARAM_NAMES,
    PRIOR_POP,
    PopCalibrationParams,
    laplace_parameter_rse,
)
from module1.data_io import PatientRecord, load_clinical_dataset
from module1.make_example_cohort import MOCK_TRUE_SHIFT, generate_example_icu35

OUT_DIR = ROOT / "results" / "module1_design"

# Every candidate vancomycin sample (h after the first dose; doses at 0, 12, 24, ... with 1-h infusions)
RICH_PK = (2.0, 4.0, 6.0, 11.5, 14.0, 23.5, 35.5, 47.5, 50.0, 59.5, 71.5, 83.5, 95.5, 98.0, 107.5)
PLANNED_PK = (2.0, 6.0, 11.5, 35.5, 50.0, 59.5, 83.5, 98.0, 107.5)


@dataclass(frozen=True)
class Design:
    name: str
    cysc_days: Tuple[int, ...] = (0, 2, 4)
    urine_days: Tuple[int, ...] = (1,)       # 1 = Day-1 window (6-12 h), 3 = Day-3 window (54-60 h)
    muscle_proxy: bool = True
    pk_times: Tuple[float, ...] = PLANNED_PK
    n_patients: Optional[int] = None         # None = all patients in the base cohort


DESIGNS: List[Design] = [
    Design("Planned panel (alt-day CysC, Day-1 urine, MUAC, 9 PK samples)"),
    Design("No timed urine", urine_days=()),
    Design("Urine on Day 1 and Day 3", urine_days=(1, 3)),
    Design("Cystatin C on Day 0 only", cysc_days=(0,)),
    Design("Daily cystatin C", cysc_days=(0, 1, 2, 3, 4, 5)),
    Design("No cystatin C", cysc_days=()),
    Design("No muscle proxy", muscle_proxy=False),
    Design("PK: troughs only (5 samples)", pk_times=(11.5, 35.5, 59.5, 83.5, 107.5)),
    Design("PK: Day-1 peak + troughs (6 samples)", pk_times=(2.0, 11.5, 35.5, 59.5, 83.5, 107.5)),
    Design("PK: rich (15 samples)", pk_times=RICH_PK),
    Design("Minimal (CysC Day 0, no urine, troughs only)", cysc_days=(0,), urine_days=(), pk_times=(11.5, 35.5, 59.5, 83.5, 107.5)),
    Design("Planned panel, 20 patients", n_patients=20),
    Design("Planned panel, 70 patients", n_patients=70),
]


def apply_design(rec: PatientRecord, d: Design) -> PatientRecord:
    """Thin a fully measured record down to what a design would have collected."""
    cys_keep = np.isin(np.round(rec.cysc_t / 24.0).astype(int), d.cysc_days) if len(rec.cysc_t) else np.zeros(0, dtype=bool)
    win_day = {1: (6.0, 12.0), 3: (54.0, 60.0)}
    wanted = {win_day[k] for k in d.urine_days}
    u_keep = [i for i, w in enumerate(rec.ucr_windows) if (float(w[0]), float(w[1])) in wanted]
    pk_keep = np.array([any(abs(t - p) < 1e-6 for p in d.pk_times) for t in rec.vanc_t], dtype=bool)
    return replace(
        rec,
        cysc_t=rec.cysc_t[cys_keep], cysc_mg_L=rec.cysc_mg_L[cys_keep],
        ucr_windows=[rec.ucr_windows[i] for i in u_keep], ucr_mg=rec.ucr_mg[u_keep], ucr_sigma=rec.ucr_sigma[u_keep],
        muscle_ratio_obs=rec.muscle_ratio_obs if d.muscle_proxy else None,
        vanc_t=rec.vanc_t[pk_keep], vanc_mg_L=rec.vanc_mg_L[pk_keep],
    )


def simulate_full_cohort(n_patients: int, seed: int) -> List[PatientRecord]:
    """A mock cohort with every candidate measurement, no RRT censoring."""
    with tempfile.TemporaryDirectory() as tmp:
        generate_example_icu35(
            tmp, n_patients=n_patients, seed=seed, pk_times=RICH_PK, cysc_days=(0, 1, 2, 3, 4, 5), p_cysc=1.0,
            urine_windows=((6.0, 12.0), (54.0, 60.0)), p_urine=1.0, p_muscle=1.0, include_rrt_censoring=False,
        )
        records, _ = load_clinical_dataset(Path(tmp))
    return records


def _design_job(records: List[PatientRecord], d: Design, truth: PopCalibrationParams, replicate: int) -> Dict[str, object]:
    recs = records if d.n_patients is None else records[: d.n_patients]
    thinned = [apply_design(r, d) for r in recs]
    rse = laplace_parameter_rse(thinned, truth)
    row: Dict[str, object] = {
        "Design": d.name, "Replicate": replicate, "N": len(thinned),
        "Samples_per_patient_vanc": len(d.pk_times), "CysC_per_patient": len(d.cysc_days), "Urines_per_patient": len(d.urine_days),
    }
    row.update({f"RSE_{k}": rse[k] for k in POP_PARAM_NAMES})
    return row


def make_figure(df_mean: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), sharey=True)
    y = np.arange(len(df_mean))[::-1]
    for ax, key, title in (
        (axes[0], "g_cr_cohort_scale", "Creatinine-generation scale"),
        (axes[1], "kappa_tub", "GFR-to-clearance proportionality (kappa)"),
    ):
        prior = HYPERPRIOR_LOG_SD[key] * 100.0
        ax.barh(y, df_mean[f"RSE_{key}"], color="#1b6ca8", height=0.62)
        ax.axvline(prior, color="#c1121f", ls="--", lw=1.4, label=f"prior SD ({prior:.0f}%): no information")
        for yi, v in zip(y, df_mean[f"RSE_{key}"]):
            ax.text(v + 0.25, yi, f"{v:.1f}%", va="center", fontsize=8.5)
        ax.set_xlabel("Approximate relative standard error (%)")
        ax.set_title(title)
        ax.set_xlim(0, prior * 1.12)
        ax.legend(fontsize=8.5, frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df_mean["Design"])
    fig.suptitle("How precisely each sampling design estimates the two quantities hypothesis 1a depends on", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "Fig_Design_Precision.png", bbox_inches="tight")
    plt.close(fig)


def main(n_base: int = 35, seeds: Tuple[int, ...] = (41001, 41002), n_jobs: int = 6) -> None:
    from joblib import Parallel, delayed

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    truth = PopCalibrationParams(**{k: (MOCK_TRUE_SHIFT[k] if MOCK_TRUE_SHIFT.get(k) is not None else getattr(PRIOR_POP, k))
                                    for k in POP_PARAM_NAMES})
    n_max = max([d.n_patients or n_base for d in DESIGNS])
    jobs = []
    for rep, seed in enumerate(seeds):
        cohort = simulate_full_cohort(n_max, seed)
        for d in DESIGNS:
            recs = cohort[:n_base] if d.n_patients is None else cohort
            jobs.append(delayed(_design_job)(recs, d, truth, rep))
    print(f"[design] {len(DESIGNS)} designs x {len(seeds)} replicate cohorts on {n_jobs} processes...", flush=True)
    df = pd.DataFrame(Parallel(n_jobs=n_jobs)(jobs))
    df.to_csv(OUT_DIR / "design_precision.csv", index=False)

    order = [d.name for d in DESIGNS]
    rse_cols = [f"RSE_{k}" for k in POP_PARAM_NAMES]
    df_mean = df.groupby("Design")[["N"] + rse_cols].mean().loc[order].reset_index()
    spread = df.groupby("Design")[rse_cols].agg(lambda v: float(np.max(v) - np.min(v))).loc[order]
    make_figure(df_mean)

    planned = df_mean.iloc[0]
    def rel(name: str, key: str) -> float:
        return float(df_mean.set_index("Design").loc[name, f"RSE_{key}"] / planned[f"RSE_{key}"])

    prior_row = " | ".join(f"{HYPERPRIOR_LOG_SD[k] * 100:.0f}" for k in POP_PARAM_NAMES)
    lines = [
        "# Module 1 sampling-design study",
        f"- Base cohort N = {n_base}; {len(seeds)} replicate mock cohorts (seeds {', '.join(map(str, seeds))}); runtime {time.perf_counter() - t0:.0f}s.",
        "- Every design is the same simulated patients with measurements removed. Daily serum creatinine, charted fluid balance, "
        "albumin and drug logs are present in all designs.",
        "- Entries are approximate relative standard errors (%) of the population parameters, from the curvature of the Laplace "
        "marginal likelihood at the true values, averaged over the replicates. They include the literature hyperprior, so a value "
        "equal to the prior SD means the data add nothing.",
        "- Best case: conditional on the model being right and on between-patient variances being known.",
        "",
        "Prior SDs (%), in column order: " + prior_row,
        "",
        df_mean.rename(columns={c: c.replace("RSE_", "") for c in rse_cols}).to_string(index=False, float_format=lambda v: f"{v:.1f}"),
        "",
        f"Largest difference between the two replicate cohorts in any entry: {float(spread.values.max()):.1f} percentage points.",
        "",
        "## Reading the table for the two quantities hypothesis 1a depends on",
        f"- Planned panel: creatinine-generation scale to about {planned['RSE_g_cr_cohort_scale']:.1f}% and kappa to about "
        f"{planned['RSE_kappa_tub']:.1f}%. The misspecifications that broke hypothesis 1a in the robustness study were 20% and 15%, "
        "so a cohort of this size and design would detect and correct errors of that size, if the model is otherwise right.",
        f"- Dropping the timed urine multiplies the uncertainty of the generation scale by {rel('No timed urine', 'g_cr_cohort_scale'):.2f} "
        f"and of kappa by {rel('No timed urine', 'kappa_tub'):.2f}; a second urine on Day 3 multiplies them by "
        f"{rel('Urine on Day 1 and Day 3', 'g_cr_cohort_scale'):.2f} and {rel('Urine on Day 1 and Day 3', 'kappa_tub'):.2f}.",
        f"- Dropping cystatin C altogether multiplies them by {rel('No cystatin C', 'g_cr_cohort_scale'):.2f} and "
        f"{rel('No cystatin C', 'kappa_tub'):.2f}; Day 0 only by {rel('Cystatin C on Day 0 only', 'g_cr_cohort_scale'):.2f} and "
        f"{rel('Cystatin C on Day 0 only', 'kappa_tub'):.2f}; daily by {rel('Daily cystatin C', 'g_cr_cohort_scale'):.2f} and "
        f"{rel('Daily cystatin C', 'kappa_tub'):.2f}.",
        f"- Dropping the muscle proxy multiplies them by {rel('No muscle proxy', 'g_cr_cohort_scale'):.2f} and {rel('No muscle proxy', 'kappa_tub'):.2f}.",
        f"- Troughs-only PK multiplies the uncertainty of kappa by {rel('PK: troughs only (5 samples)', 'kappa_tub'):.2f}, of V1 by "
        f"{rel('PK: troughs only (5 samples)', 'v1_70'):.2f} and of V2 by {rel('PK: troughs only (5 samples)', 'v2_70'):.2f}; "
        f"adding a single Day-1 peak brings V1 back to {rel('PK: Day-1 peak + troughs (6 samples)', 'v1_70'):.2f} of the planned design's uncertainty.",
        f"- Cohort size: 20 patients multiplies the generation-scale uncertainty by {rel('Planned panel, 20 patients', 'g_cr_cohort_scale'):.2f}, "
        f"70 patients by {rel('Planned panel, 70 patients', 'g_cr_cohort_scale'):.2f}.",
    ]
    (OUT_DIR / "design_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
