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
