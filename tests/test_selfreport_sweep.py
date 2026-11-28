"""Tests for the self-report channel and the misreporting sweep. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from displaced_testimony import evaluate, mlpmt, pmt, selfreport, sweep, synthetic


@pytest.fixture
def setup():
    hh = synthetic.make_synthetic_households(seed=3, n_clusters=50)
    y = np.log(hh["pcexp"].to_numpy())
    w = pmt.survey_weight(hh)
    target = evaluate.select_lowest(y, w, 0.29)
    return hh, y, w, target, selfreport.make_draws(y, w, target, seed=0)


def excl(rep, y, w, target, share=0.29):
    return evaluate.targeting_errors(evaluate.select_lowest(rep, w, share), target, w)["exclusion_error"]


def test_honest_noiseless_report_is_ground_truth(setup):
    _, y, w, target, d = setup
    rep = selfreport.report(y, w, target, d, rate=0.0, noise_sd=0.0)
    assert np.allclose(rep, y)
    assert excl(rep, y, w, target) == pytest.approx(0.0)


def test_everyone_understating_equally_leaves_targeting_unchanged(setup):
    _, y, w, target, d = setup
    rep = selfreport.report(y, w, target, d, rate=1.0, pattern="uniform",
                            size="proportional", noise_sd=0.0)
    assert np.allclose(rep, y + np.log(1 - selfreport.DELTA))
    assert excl(rep, y, w, target) == pytest.approx(0.0)


def test_uniform_misreporters_are_nested_across_rates(setup):
    _, y, w, target, d = setup
    m1 = selfreport.misreporters("uniform", 0.2, y, w, target, d)
    m2 = selfreport.misreporters("uniform", 0.5, y, w, target, d)
    assert (m1 <= m2).all() and m2.sum() > m1.sum()


def test_concentrated_misreporters_sit_just_above_cutoff(setup):
    _, y, w, target, d = setup
    m = selfreport.misreporters("concentrated", 0.2, y, w, target, d)
    assert not (m & target).any()
    assert w[m].sum() / w.sum() == pytest.approx(0.2, abs=0.02)
    assert y[m].max() <= y[~target & ~m].min()          # nearest the cutoff first
    cap = selfreport.misreporters("concentrated", 1.0, y, w, target, d)
    assert (cap == ~target).all()


def test_claim_poor_only_understates(setup):
    _, y, w, target, d = setup
    rep = selfreport.report(y, w, target, d, rate=1.0, size="claim_poor", noise_sd=0.0)
    assert (rep <= y + 1e-12).all()


def test_exclusion_rises_with_concentrated_claim_poor(setup):
    _, y, w, target, d = setup
    e = [excl(selfreport.report(y, w, target, d, r, "concentrated", "claim_poor", 0.0), y, w, target)
         for r in [0.0, 0.1, 0.2, 0.4]]
    assert e[0] == pytest.approx(0.0)
    assert all(b >= a - 1e-12 for a, b in zip(e, e[1:])) and e[-1] > 0.2


def test_invalid_arguments_raise(setup):
    _, y, w, target, d = setup
    with pytest.raises(ValueError):
        selfreport.report(y, w, target, d, rate=1.5)
    with pytest.raises(ValueError, match="pattern"):
        selfreport.report(y, w, target, d, rate=0.1, pattern="random")
    with pytest.raises(ValueError, match="size"):
        selfreport.report(y, w, target, d, rate=0.1, size="huge")


def test_draws_are_deterministic_by_seed(setup):
    _, y, w, target, _ = setup
    a = selfreport.make_draws(y, w, target, 5)
    b = selfreport.make_draws(y, w, target, 5)
    c = selfreport.make_draws(y, w, target, 6)
    assert np.array_equal(a.noise, b.noise) and not np.array_equal(a.noise, c.noise)


# ---------- break-even ----------

def _toy_curves(sr_values, comp_value):
    rates = np.linspace(0, 1, len(sr_values))
    rows = [{"spec": "s", "channel": c, "pattern": "", "size": "", "noise": "", "rate": np.nan,
             "exclusion_error_mean": comp_value} for c in sweep.COMPARATORS]
    rows += [{"spec": "s", "channel": "self_report", "pattern": "uniform", "size": "proportional",
              "noise": "low", "rate": r, "exclusion_error_mean": v} for r, v in zip(rates, sr_values)]
    return pd.DataFrame(rows)


def test_break_even_interpolates_crossing():
    be = sweep.break_even(_toy_curves([0.1, 0.2, 0.4, 0.6, 0.8], 0.3))
    row = be.iloc[0]
    assert row["status"] == "crossed"
    assert row["break_even_rate"] == pytest.approx(0.375)   # halfway between 0.25 and 0.5


def test_break_even_edge_cases():
    never_better = sweep.break_even(_toy_curves([0.5, 0.6, 0.7], 0.3)).iloc[0]
    assert never_better["status"] == "self-report never better" and never_better["break_even_rate"] == 0
    not_reached = sweep.break_even(_toy_curves([0.1, 0.15, 0.2], 0.3)).iloc[0]
    assert not_reached["status"] == "not reached" and np.isnan(not_reached["break_even_rate"])


@pytest.mark.parametrize("with_mlpmt", [True, False])
def test_run_sweep_end_to_end_on_synthetic(with_mlpmt):
    hh = synthetic.make_synthetic_households(seed=1, n_clusters=40)
    _, oof = pmt.cross_validated(hh, seed=0)
    df = hh.assign(pmt_oof=oof)
    if with_mlpmt:
        df = df.assign(mlpmt_oof=mlpmt.cross_validated(hh, seed=0)[1])
    long = sweep.run_sweep(df, n_seeds=1, step=0.5, noise_levels={"low": 0.1})
    curves = sweep.summarise(long)
    be = sweep.break_even(curves)
    comps = set(sweep.COMPARATORS) if with_mlpmt else set(sweep.COMPARATORS) - {"mlpmt_oof"}
    n_specs = 5
    assert set(curves["channel"]) == {"self_report", *comps}
    assert set(be["comparator"]) == comps
    assert len(be) == n_specs * 2 * 2 * 1 * len(comps)  # specs x patterns x sizes x noise x comparators
    assert set(be["status"]) <= {"crossed", "not reached", "self-report never better"}


def test_apply_subset_phone_keeps_only_phone_households():
    hh = synthetic.make_synthetic_households(seed=2)
    sub = sweep.apply_subset(hh, "phone")
    assert (sub["any_phone"] == 1).all()
    assert len(sub) == int((hh["any_phone"] == 1).sum()) < len(hh)
    assert sweep.apply_subset(hh, "all") is hh
    with pytest.raises(ValueError, match="subset"):
        sweep.apply_subset(hh, "rural")
