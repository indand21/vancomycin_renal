"""Tests for the sampling-design tooling and the independent Bayesian implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from module1.data_io import load_clinical_dataset
from module1.make_example_cohort import generate_example_icu35
from module1.run_design_study import DESIGNS, PLANNED_PK, RICH_PK, Design, apply_design, simulate_full_cohort


def test_default_mock_cohort_is_unchanged_by_the_new_generator_arguments(tmp_path: Path):
    """The shipped example cohort must stay reproducible from the default arguments."""
    generate_example_icu35(tmp_path)
    root = Path(__file__).resolve().parents[1] / "data" / "example_icu35"
    for name in ("patients", "dosing", "labs_biomarkers", "urine_collections", "conmeds"):
        new = (tmp_path / f"{name}.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
        old = (root / f"{name}.csv").read_text(encoding="utf-8").replace("\r\n", "\n")
        assert new == old, name


def test_designs_only_remove_measurements_from_the_same_patients():
    cohort = simulate_full_cohort(3, seed=5)
    full = cohort[0]
    assert len(full.cysc_t) == 6 and len(full.ucr_windows) == 2 and len(full.vanc_t) == len(RICH_PK)
    assert full.muscle_ratio_obs is not None

    planned = apply_design(full, DESIGNS[0])
    assert list(planned.cysc_t) == [0.0, 48.0, 96.0]
    assert planned.ucr_windows == [(6.0, 12.0)]
    assert list(planned.vanc_t) == list(PLANNED_PK)
    # what is kept is the identical measurement, not a new draw
    assert np.array_equal(planned.cysc_mg_L, full.cysc_mg_L[[0, 2, 4]])
    assert np.array_equal(planned.scr_mg_L, full.scr_mg_L)

    bare = apply_design(full, Design("bare", cysc_days=(), urine_days=(), muscle_proxy=False, pk_times=(11.5,)))
    assert len(bare.cysc_t) == 0 and bare.ucr_windows == [] and bare.muscle_ratio_obs is None and list(bare.vanc_t) == [11.5]


def test_jax_forward_model_reproduces_the_numpy_forward_model(tmp_path: Path):
    """The independent implementation must predict the same concentrations from the same latent states."""
    pytest.importorskip("numpyro")
    from module1.bayes_check import HORIZON_H, build_arrays, forward_agreement
    from module1.calibrate import PRIOR_POP

    generate_example_icu35(tmp_path, n_patients=5, seed=77, include_rrt_censoring=False)
    recs, _ = load_clinical_dataset(tmp_path)
    recs = [r for r in recs if r.horizon_h == HORIZON_H and len(r.vanc_t) > 0]
    assert len(recs) >= 4
    assert forward_agreement(recs, build_arrays(recs), PRIOR_POP) < 1e-8
