"""Patient-clustered bootstrap for accuracy metrics and pre-specified hypothesis gates.

Accuracy in this project is pooled over patient-days (5 daily AUC24 values or several TDM
samples per patient). Those repeated measures are strongly correlated within a patient, so
uncertainty must be obtained by resampling PATIENTS, not patient-days. Methods are always
compared on the same resampled patients (paired bootstrap).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

# Section 7 of Module1_Latent_Renal_State_Spec.md
H1A_MIN_MDAPE_GAIN_PP = 3.0
H1A_MIN_P20_GAIN_PP = 5.0
# A gate is called robust only if it is met in at least this share of bootstrap resamples
ROBUST_SUPPORT = 0.95


def ape_pct(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Absolute percentage error, same shape as the inputs."""
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return np.abs(pred - true) / np.maximum(np.abs(true), 1e-9) * 100.0


def bootstrap_patient_indices(n_patients: int, n_boot: int = 2000, seed: int = 20261210) -> np.ndarray:
    """(n_boot, n_patients) array of patient indices resampled with replacement."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_patients, size=(n_boot, n_patients))


def pooled_mdape(ape: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray | float:
    """Median APE pooled over all patient-days; per-resample if idx is given."""
    ape = np.asarray(ape, dtype=float)
    if idx is None:
        return float(np.median(ape))
    return np.median(ape[idx].reshape(idx.shape[0], -1), axis=1)


def pooled_p20(ape: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray | float:
    """Share (%) of patient-days with APE <= 20 %; per-resample if idx is given."""
    ape = np.asarray(ape, dtype=float)
    if idx is None:
        return float(np.mean(ape <= 20.0) * 100.0)
    return np.mean(ape[idx].reshape(idx.shape[0], -1) <= 20.0, axis=1) * 100.0


def percentile_ci(boot: np.ndarray, level: float = 0.95) -> Tuple[float, float]:
    a = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(boot, [a, 100.0 - a])
    return float(lo), float(hi)


@dataclass(frozen=True)
class GateComparison:
    comparator: str
    d_mdape_pp: float              # comparator MdAPE - model MdAPE (positive = model better)
    d_mdape_ci: Tuple[float, float]
    d_p20_pp: float                # model P20 - comparator P20 (positive = model better)
    d_p20_ci: Tuple[float, float]
    met_point: bool
    support: float                 # share of bootstrap resamples in which the rule is met


@dataclass(frozen=True)
class GateResult:
    hypothesis: str
    model: str
    comparisons: Tuple[GateComparison, ...]
    met_point: bool                # rule met against every comparator at the point estimate
    support: float                 # share of resamples in which it is met against every comparator

    @property
    def verdict(self) -> str:
        if self.met_point and self.support >= ROBUST_SUPPORT:
            return "MET"
        if self.met_point:
            return "MET AT POINT ESTIMATE ONLY (not robust to resampling)"
        if self.support <= 1.0 - ROBUST_SUPPORT:
            return "NOT MET"
        return "NOT MET AT POINT ESTIMATE (resampling does not exclude it)"


def h1a_gate(
    model: str,
    ape_model: np.ndarray,
    ape_comparators: Mapping[str, np.ndarray],
    idx: np.ndarray,
) -> GateResult:
    """Hypothesis 1a rule exactly as pre-specified in spec section 7.

    The model must, against EACH comparator, either cut pooled AUC24 MdAPE by >= 3 percentage
    points OR raise P20 by >= 5 percentage points.
    """
    md_m, p20_m = pooled_mdape(ape_model), pooled_p20(ape_model)
    md_m_b, p20_m_b = pooled_mdape(ape_model, idx), pooled_p20(ape_model, idx)
    comps = []
    all_met_b = np.ones(idx.shape[0], dtype=bool)
    for name, ape_c in ape_comparators.items():
        d_md = pooled_mdape(ape_c) - md_m
        d_p20 = p20_m - pooled_p20(ape_c)
        d_md_b = pooled_mdape(ape_c, idx) - md_m_b
        d_p20_b = p20_m_b - pooled_p20(ape_c, idx)
        met_b = (d_md_b >= H1A_MIN_MDAPE_GAIN_PP) | (d_p20_b >= H1A_MIN_P20_GAIN_PP)
        all_met_b &= met_b
        comps.append(
            GateComparison(
                comparator=name,
                d_mdape_pp=float(d_md),
                d_mdape_ci=percentile_ci(d_md_b),
                d_p20_pp=float(d_p20),
                d_p20_ci=percentile_ci(d_p20_b),
                met_point=bool(d_md >= H1A_MIN_MDAPE_GAIN_PP or d_p20 >= H1A_MIN_P20_GAIN_PP),
                support=float(np.mean(met_b)),
            )
        )
    return GateResult(
        hypothesis="H1a",
        model=model,
        comparisons=tuple(comps),
        met_point=all(c.met_point for c in comps),
        support=float(np.mean(all_met_b)),
    )


def h1b_gate(
    model: str,
    ape_model: np.ndarray,
    ape_comparators: Mapping[str, np.ndarray],
    idx: np.ndarray,
    label: str = "H1b",
) -> GateResult:
    """Hypothesis 1b rule: lower held-out Day 3-5 concentration MdAPE than EACH Tier 4 comparator.

    Pass the arrays already restricted to the patients the rule applies to (spec: those with
    non-stationary renal function), with idx drawn for that subgroup size.
    """
    md_m, p20_m = pooled_mdape(ape_model), pooled_p20(ape_model)
    md_m_b, p20_m_b = pooled_mdape(ape_model, idx), pooled_p20(ape_model, idx)
    comps = []
    all_met_b = np.ones(idx.shape[0], dtype=bool)
    for name, ape_c in ape_comparators.items():
        d_md = pooled_mdape(ape_c) - md_m
        d_md_b = pooled_mdape(ape_c, idx) - md_m_b
        d_p20_b = p20_m_b - pooled_p20(ape_c, idx)
        met_b = d_md_b > 0.0
        all_met_b &= met_b
        comps.append(
            GateComparison(
                comparator=name,
                d_mdape_pp=float(d_md),
                d_mdape_ci=percentile_ci(d_md_b),
                d_p20_pp=float(p20_m - pooled_p20(ape_c)),
                d_p20_ci=percentile_ci(d_p20_b),
                met_point=bool(d_md > 0.0),
                support=float(np.mean(met_b)),
            )
        )
    return GateResult(
        hypothesis=label,
        model=model,
        comparisons=tuple(comps),
        met_point=all(c.met_point for c in comps),
        support=float(np.mean(all_met_b)),
    )


def gate_rows(gate: GateResult) -> list[Dict[str, object]]:
    """Flatten a gate into table rows (one per comparator)."""
    return [
        {
            "Hypothesis": gate.hypothesis,
            "Model": gate.model,
            "Comparator": c.comparator,
            "dMdAPE_pp": c.d_mdape_pp,
            "dMdAPE_lo": c.d_mdape_ci[0],
            "dMdAPE_hi": c.d_mdape_ci[1],
            "dP20_pp": c.d_p20_pp,
            "dP20_lo": c.d_p20_ci[0],
            "dP20_hi": c.d_p20_ci[1],
            "Rule_met_point": c.met_point,
            "Bootstrap_support_pct": c.support * 100.0,
            "Gate_verdict_all_comparators": gate.verdict,
            "Gate_support_all_comparators_pct": gate.support * 100.0,
        }
        for c in gate.comparisons
    ]


def gate_from_patient_lists(
    hypothesis: str,
    model: str,
    ape_model: Sequence[np.ndarray],
    ape_comparators: Mapping[str, Sequence[np.ndarray]],
    rule: str,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> GateResult:
    """The same gates for real cohorts, where patients have different numbers of samples.

    ape_model and each comparator are lists with one array of absolute % errors per patient, in
    the same patient order. rule = "h1a" (>= 3 pp MdAPE gain OR >= 5 pp P20 gain against every
    comparator) or "h1b" (lower MdAPE than every comparator). Patients are resampled, not samples.
    """
    if rule not in ("h1a", "h1b"):
        raise ValueError("rule must be 'h1a' or 'h1b'")
    n = len(ape_model)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    def stats_for(lists: Sequence[np.ndarray]) -> Tuple[float, float, np.ndarray, np.ndarray]:
        pooled = np.concatenate([np.asarray(a, dtype=float) for a in lists])
        md_b = np.empty(n_boot)
        p20_b = np.empty(n_boot)
        for b in range(n_boot):
            x = np.concatenate([lists[i] for i in idx[b]])
            md_b[b] = np.median(x) if len(x) else np.nan
            p20_b[b] = np.mean(x <= 20.0) * 100.0 if len(x) else np.nan
        return float(np.median(pooled)), float(np.mean(pooled <= 20.0) * 100.0), md_b, p20_b

    def met(d_md, d_p20):
        if rule == "h1a":
            return (d_md >= H1A_MIN_MDAPE_GAIN_PP) | (d_p20 >= H1A_MIN_P20_GAIN_PP)
        return d_md > 0.0

    md_m, p20_m, md_m_b, p20_m_b = stats_for(ape_model)
    comps = []
    all_met_b = np.ones(n_boot, dtype=bool)
    for name, lists in ape_comparators.items():
        md_c, p20_c, md_c_b, p20_c_b = stats_for(lists)
        d_md_b, d_p20_b = md_c_b - md_m_b, p20_m_b - p20_c_b
        met_b = np.asarray(met(d_md_b, d_p20_b))
        all_met_b &= met_b
        comps.append(GateComparison(
            comparator=name,
            d_mdape_pp=md_c - md_m, d_mdape_ci=percentile_ci(d_md_b[np.isfinite(d_md_b)]),
            d_p20_pp=p20_m - p20_c, d_p20_ci=percentile_ci(d_p20_b[np.isfinite(d_p20_b)]),
            met_point=bool(met(md_c - md_m, p20_m - p20_c)),
            support=float(np.mean(met_b)),
        ))
    return GateResult(
        hypothesis=hypothesis, model=model, comparisons=tuple(comps),
        met_point=all(c.met_point for c in comps), support=float(np.mean(all_met_b)),
    )
