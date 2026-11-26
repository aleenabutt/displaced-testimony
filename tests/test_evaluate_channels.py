"""Tests for evaluation measures and the calibrated ML channel. Synthetic data only."""
import itertools

import numpy as np
import pytest

from displaced_testimony import channels, evaluate, pmt, synthetic


# ---------- evaluate ----------

def test_weighted_rank_is_monotone_and_in_unit_interval():
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=200), rng.uniform(0.5, 2, 200)
    r = evaluate.weighted_rank(x, w)
    assert ((r > 0) & (r < 1)).all()
    assert (np.diff(r[np.argsort(x)]) > 0).all()


def test_spearman_invariant_to_monotone_transform():
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=300), rng.uniform(0.5, 2, 300)
    assert evaluate.weighted_spearman(x, np.exp(x), w) == pytest.approx(1.0)
    assert evaluate.weighted_spearman(x, -x ** 3, w) == pytest.approx(-1.0)


def test_select_lowest_covers_share_of_weight():
    rng = np.random.default_rng(2)
    x, w = rng.normal(size=1000), rng.uniform(0.5, 2, 1000)
    m = evaluate.select_lowest(x, w, 0.3)
    assert w[m].sum() / w.sum() == pytest.approx(0.3, abs=0.005)
    assert x[m].max() < x[~m].min()
    with pytest.raises(ValueError):
        evaluate.select_lowest(x, w, 1.2)


def test_perfect_score_has_no_targeting_error():
    rng = np.random.default_rng(3)
    y, w = rng.normal(size=500), rng.uniform(0.5, 2, 500)
    r = evaluate.evaluate_score(y, y, w, 0.29)
    assert r["recall"] == pytest.approx(1.0)
    assert r["exclusion_error"] == pytest.approx(0.0)
    assert r["auc"] == pytest.approx(1.0)
    assert r["exclusion_error"] + r["recall"] == pytest.approx(1.0)


def test_auc_matches_brute_force_unweighted():
    rng = np.random.default_rng(4)
    s, t = rng.normal(size=60), rng.random(60) < 0.3
    pairs = [(a, b) for a, b in itertools.product(s[t], s[~t])]
    brute = np.mean([a < b for a, b in pairs])
    assert evaluate.auc(s, t, np.ones(60)) == pytest.approx(brute)


def test_random_score_auc_near_half():
    rng = np.random.default_rng(5)
    y = rng.normal(size=20000)
    r = evaluate.evaluate_score(rng.normal(size=20000), y, np.ones(20000), 0.29)
    assert r["auc"] == pytest.approx(0.5, abs=0.02)
    assert r["recall"] == pytest.approx(0.29, abs=0.02)


def test_poverty_line_evaluation_selects_headcount_share():
    hh = synthetic.make_synthetic_households(seed=0)
    w = pmt.survey_weight(hh, "person")
    r = evaluate.evaluate_against_line(np.log(hh["pcexp"]), hh["poor"], w)
    assert r["share"] == pytest.approx(np.average(hh["poor"], weights=w))
    assert r["exclusion_error"] < 0.01


# ---------- channels ----------

@pytest.fixture
def df():
    hh = synthetic.make_synthetic_households(seed=1, n_clusters=60)
    _, oof = pmt.cross_validated(hh, seed=0)
    return hh.assign(pmt_oof=oof)


def test_calibration_hits_target_spearman(df):
    ml = channels.build_ml_channels(df, seed=0)
    y, w = np.log(df["pcexp"]), pmt.survey_weight(df)
    for c in ml.values():
        assert c.spearman == pytest.approx(channels.TARGET_SPEARMAN, abs=1e-3)
        assert evaluate.weighted_spearman(c.score, y, w) == pytest.approx(c.spearman)
        assert c.sigma > 0


def test_calibration_is_deterministic_by_seed(df):
    a = channels.build_ml_channels(df, seed=3)["ml_random"].score
    b = channels.build_ml_channels(df, seed=3)["ml_random"].score
    c = channels.build_ml_channels(df, seed=4)["ml_random"].score
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_structured_variant_shares_pmt_errors(df):
    """Structured channel should track the PMT more closely than the random one."""
    ml = channels.build_ml_channels(df, seed=0)
    w = pmt.survey_weight(df)
    pmt_score = df["pmt_oof"].to_numpy()
    s_struct = evaluate.weighted_spearman(ml["ml_structured"].score, pmt_score, w)
    s_rand = evaluate.weighted_spearman(ml["ml_random"].score, pmt_score, w)
    assert s_struct > s_rand


def test_calibrate_rejects_base_below_target(df):
    y, w = np.log(df["pcexp"]).to_numpy(), pmt.survey_weight(df)
    noise = np.random.default_rng(0).normal(size=len(y))
    with pytest.raises(ValueError, match="below target"):
        channels.calibrate(noise, y, w)


def test_run_produces_summary_for_all_scores_and_specs(df):
    summary, calib, seed0 = channels.run(df, n_seeds=2)
    assert set(summary["score"]) == {"pmt_oof", "ml_random", "ml_structured"}
    assert summary["spec"].nunique() == 5
    assert set(seed0) == {"ml_random", "ml_structured"}
    assert len(calib) == 4
