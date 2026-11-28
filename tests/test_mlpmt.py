"""Tests for the boosted (ML) PMT comparator. Synthetic data only."""
import numpy as np
import pytest

from displaced_testimony import mlpmt, pmt, synthetic


@pytest.fixture(scope="module")
def hh():
    return synthetic.make_synthetic_households(seed=4, n_clusters=60)


def test_features_are_the_pmt_inputs_without_constant(hh):
    X = mlpmt.features(hh)
    assert "const" not in X.columns
    assert list(X.columns) == [c for c in pmt.design_matrix(hh).columns if c != "const"]


def test_cross_validation_is_deterministic_and_complete(hh):
    r2a, a = mlpmt.cross_validated(hh, seed=0)
    r2b, b = mlpmt.cross_validated(hh, seed=0)
    assert r2a == r2b and np.array_equal(a, b)
    assert not np.isnan(a).any()


def test_no_leakage_from_a_fold_into_its_own_predictions(hh):
    """Changing the outcomes of fold-0 households must not change their predictions."""
    folds = pmt.cluster_folds(hh, 5, 0)
    _, base = mlpmt.cross_validated(hh, seed=0)
    hh2 = hh.copy()
    hh2.loc[folds == 0, "pcexp"] *= 3.0
    _, pert = mlpmt.cross_validated(hh2, seed=0)
    assert np.allclose(base[folds == 0], pert[folds == 0])
    assert not np.allclose(base[folds != 0], pert[folds != 0])


def test_boosting_captures_nonlinearity_the_linear_pmt_misses(hh):
    """With an interaction-driven outcome, the boosted PMT should beat the linear one."""
    hh2 = hh.copy()
    signal = 1.2 * hh2["tv"] * hh2["fridge"] + 0.8 * (hh2["head_age"] > 50) * hh2["any_bank"]
    noise = np.random.default_rng(0).normal(0, 0.1, len(hh2))
    hh2["pcexp"] = np.exp(12.5 + signal + noise)
    gb_r2, _ = mlpmt.cross_validated(hh2, seed=0)
    lin_r2, _ = pmt.cross_validated(hh2, seed=0)
    assert gb_r2 > lin_r2


def test_fit_report_rows(hh):
    rep = mlpmt.fit_report(hh)
    assert set(rep["model"]) == {"linear PMT", "boosted PMT"}
    assert set(rep["weight"]) == {"household", "person"}
    assert rep.loc[rep["weight"] == "household", "recall"].notna().all()
