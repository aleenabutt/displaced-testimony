"""Tests for figure generation, from a small synthetic sweep. No real data."""
import pandas as pd
import pytest

from displaced_testimony import figures, mlpmt, pmt, sweep, synthetic


@pytest.fixture(scope="module")
def tables():
    hh = synthetic.make_synthetic_households(seed=1, n_clusters=40)
    _, oof = pmt.cross_validated(hh, seed=0)
    _, gb = mlpmt.cross_validated(hh, seed=0)
    curves = sweep.summarise(sweep.run_sweep(hh.assign(pmt_oof=oof, mlpmt_oof=gb),
                                             n_seeds=2, step=0.25))
    return curves, sweep.break_even(curves)


def test_comparator_levels_cover_all_comparators(tables):
    curves, _ = tables
    levels = figures.comparator_levels(curves, figures.PRIMARY)
    assert set(levels) == set(sweep.COMPARATORS)
    assert all(0 <= v <= 1 for v in levels.values())


def test_coverage_parsing():
    assert figures._coverage("secondary: person, poorest 20%") == pytest.approx(0.2)
    assert figures._coverage(figures.PRIMARY) is None
    assert figures._coverage("secondary: person, poverty line") is None


def test_figures_build_and_save(tables, tmp_path):
    curves, be = tables
    f1 = figures.fig_sweep(curves)
    assert len(f1.axes) == 4
    f2 = figures.fig_break_even_by_coverage(be)
    assert len(f2.axes) == 2
    paths = figures.save(f1, "a", tmp_path) + figures.save(f2, "b", tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_main_reads_tables_from_csv(tables, tmp_path):
    curves, be = tables
    curves.to_csv(tmp_path / "sweep_curves.csv", index=False)
    be.to_csv(tmp_path / "break_even.csv", index=False)
    figures.main(["--tables", str(tmp_path), "--out", str(tmp_path / "figs")])
    assert len(list((tmp_path / "figs").glob("*.png"))) == 2


# ---- supplementary figures -------------------------------------------------
def _be_rows(rows):
    cols = ["spec", "pattern", "size", "noise", "comparator", "comparator_exclusion",
            "self_report_exclusion_at_0", "break_even_rate", "status"]
    return pd.DataFrame(rows, columns=cols)


def _row(comp, rate, spec="primary: household, poorest 29%", noise="low"):
    return (spec, "uniform", "claim_poor", noise, comp, 0.4, 0.1, rate,
            "crossed" if rate == rate else "not reached")


def test_paired_break_even_keeps_only_configurations_crossing_both():
    nan = float("nan")
    be = _be_rows([_row("pmt_oof", 0.30), _row("mlpmt_oof", 0.25),
                   _row("pmt_oof", 0.20, noise="medium"), _row("mlpmt_oof", nan, noise="medium")])
    p = figures.paired_break_even(be, "pmt_oof", "mlpmt_oof")
    assert len(p) == 1
    assert p["x"].iloc[0] == pytest.approx(0.30) and p["y"].iloc[0] == pytest.approx(0.25)


def test_phone_pairs_shift_is_phone_minus_full():
    be = _be_rows([_row("pmt_oof", 0.30), _row("ml_random", 0.50)])
    ph = _be_rows([_row("pmt_oof", 0.36), _row("ml_random", float("nan"))])
    p = figures.phone_pairs(be, ph)
    assert len(p) == 1  # only configurations that cross in both samples
    assert p["shift"].iloc[0] == pytest.approx(0.06)


def test_supplementary_figures_build(tables):
    curves, be = tables
    ce = pd.DataFrame({"spec": [figures.PRIMARY] * 4,
                       "score": ["pmt_oof", "mlpmt_oof", "ml_random", "ml_structured"],
                       "exclusion_error_mean": [0.38, 0.36, 0.51, 0.53],
                       "exclusion_error_std": [0.0, 0.0, 0.01, 0.01]})
    figs = [figures.fig_s1_starting_points(ce, be),
            figures.fig_s2_break_even_primary(be),
            figures.fig_s3_boosted_vs_linear(be),
            figures.fig_s4_phone_sensitivity(be, be),
            figures.fig_s5_reading_break_even(curves, be)]
    assert [len(f.axes) for f in figs] == [1, 4, 1, 1, 2]
    for f in figs:
        figures.plt.close(f)


def test_supplementary_figures_handle_no_crossings():
    be = _be_rows([_row("pmt_oof", float("nan")), _row("mlpmt_oof", float("nan"))])
    f3 = figures.fig_s3_boosted_vs_linear(be)
    f4 = figures.fig_s4_phone_sensitivity(be, be)
    assert len(f3.axes) == 1 and len(f4.axes) == 1
    figures.plt.close(f3)
    figures.plt.close(f4)


def test_main_supplementary_set_writes_five_figures(tables, tmp_path):
    curves, be = tables
    curves.to_csv(tmp_path / "sweep_curves.csv", index=False)
    be.to_csv(tmp_path / "break_even.csv", index=False)
    be.to_csv(tmp_path / "break_even_phone.csv", index=False)
    pd.DataFrame({"spec": [figures.PRIMARY], "score": ["pmt_oof"], "exclusion_error_mean": [0.38],
                  "exclusion_error_std": [0.0]}).to_csv(tmp_path / "channel_evaluation.csv", index=False)
    figures.main(["--tables", str(tmp_path), "--out", str(tmp_path / "figs"), "--set", "supplementary"])
    names = sorted(p.name for p in (tmp_path / "figs").glob("*.png"))
    assert names == ["fig_s1_starting_points.png", "fig_s2_break_even_primary.png",
                     "fig_s3_boosted_vs_linear.png", "fig_s4_phone_sensitivity.png",
                     "fig_s5_reading_break_even.png"]
