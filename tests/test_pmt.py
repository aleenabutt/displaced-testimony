"""Tests for the simplified PMT. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from displaced_testimony import pmt, synthetic


@pytest.fixture
def hh():
    return synthetic.make_synthetic_households(seed=2)


def test_design_matrix_columns_fixed_across_samples():
    a = pmt.design_matrix(synthetic.make_synthetic_households(seed=0))
    b = pmt.design_matrix(synthetic.make_synthetic_households(seed=5, n_clusters=10))
    assert list(a.columns) == list(b.columns)
    assert not a.isna().any().any()
    assert "const" in a.columns and "n_15_64" not in a.columns


def test_weighted_r2_basic_cases():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.array([1.0, 2.0, 1.0, 3.0])
    assert pmt.weighted_r2(y, y, w) == pytest.approx(1.0)
    assert pmt.weighted_r2(y, np.full(4, np.average(y, weights=w)), w) == pytest.approx(0.0)


def test_fit_recovers_exact_linear_relationship(hh):
    X = pmt.design_matrix(hh)
    beta = np.random.default_rng(0).normal(0, 0.05, X.shape[1])
    beta[0] = 12.5
    hh = hh.copy()
    hh["pcexp"] = np.exp(X.to_numpy() @ beta)
    model = pmt.fit(hh)
    y = np.log(hh["pcexp"].to_numpy())
    assert pmt.weighted_r2(y, model.predict(hh), pmt.survey_weight(hh)) == pytest.approx(1.0)


def test_weights_change_the_fit(hh):
    a = pmt.fit(hh, "household").coef
    b = pmt.fit(hh, "person").coef
    assert not np.allclose(a, b)


def test_unknown_weight_raises(hh):
    with pytest.raises(ValueError, match="weight"):
        pmt.survey_weight(hh, "individual")


def test_cluster_folds_keep_clusters_together(hh):
    folds = pmt.cluster_folds(hh, n_folds=5, seed=0)
    per_cluster = pd.Series(folds).groupby(hh["grappe"].to_numpy()).nunique()
    assert (per_cluster == 1).all()
    assert set(folds) == set(range(5))


def test_cross_validation_is_deterministic_and_complete(hh):
    r2a, oofa = pmt.cross_validated(hh, seed=1)
    r2b, oofb = pmt.cross_validated(hh, seed=1)
    assert r2a == r2b and np.array_equal(oofa, oofb)
    assert not np.isnan(oofa).any()


def test_cv_r2_below_in_sample_on_synthetic(hh):
    rep = pmt.fit_report(hh)
    assert (rep["r2_cv"] < rep["r2_in_sample"]).all()
    assert (rep["r2_in_sample"] > 0.3).all()
    assert set(rep["weight"]) == {"household", "person"}
