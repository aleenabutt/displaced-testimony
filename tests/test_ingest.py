"""Tests for the ingest pipeline and synthetic generator. No real data is used."""
import numpy as np
import pandas as pd
import pytest

from displaced_testimony import ingest, schema, synthetic


@pytest.fixture
def raw():
    return synthetic.make_synthetic_raw(n_clusters=20, hh_per_cluster=10, seed=1)


def test_synthetic_raw_has_raw_file_columns(raw):
    for name, cols in [("welfare", ingest.WELFARE_COLS), ("menage", ingest.MENAGE_COLS),
                       ("individu", ingest.INDIVIDU_COLS),
                       ("ponderations", ingest.PONDERATIONS_COLS)]:
        assert set(cols) <= set(raw[name].columns), name


def test_build_conforms_to_schema(raw):
    hh = ingest.build_households(**raw)
    assert list(hh.columns) == schema.COLUMNS
    assert len(hh) == 200
    schema.validate(hh)  # raises on failure


def test_synthetic_is_deterministic():
    a = synthetic.make_synthetic_households(seed=3)
    b = synthetic.make_synthetic_households(seed=3)
    c = synthetic.make_synthetic_households(seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["pcexp"].equals(c["pcexp"])


def test_non_residents_excluded(raw):
    hh = ingest.build_households(**raw)
    ind = raw["individu"]
    assert (ind["resid"] == 0).any()  # the fixture actually exercises this
    n_res = ind[ind["resid"] == 1].groupby("hhid").size()
    assert (hh.set_index("hhid")["hhsize"] == n_res.reindex(hh["hhid"]).values).all()


def test_skip_pattern_missing_becomes_zero(raw):
    assert raw["menage"]["grosrum"].isna().any()
    hh = ingest.build_households(**raw)
    no_stock = raw["menage"].set_index("hhid")["grosrum"].isna()
    assert (hh.set_index("hhid").loc[no_stock[no_stock].index, "large_rum"] == 0).all()


def test_missing_occupation_coded_zero(raw):
    hh = ingest.build_households(**raw)
    missing = raw["welfare"].set_index("hhid")["hcsp"].isna()
    assert (hh.set_index("hhid").loc[missing[missing].index, "head_csp"] == 0).all()


def test_head_female_and_poor_derivation(raw):
    hh = ingest.build_households(**raw).set_index("hhid")
    w = raw["welfare"].set_index("hhid").loc[hh.index]
    assert (hh["head_female"] == (w["hgender"] == 2).astype(int)).all()
    assert (hh["poor"] == (w["pcexp"] < w["zref"]).astype(int)).all()


def test_weight_mismatch_raises(raw):
    raw["ponderations"].loc[0, "hhweight"] *= 2
    with pytest.raises(ValueError, match="ponderations"):
        ingest.build_households(**raw)


def test_duplicate_hhid_raises(raw):
    raw["welfare"] = pd.concat([raw["welfare"], raw["welfare"].iloc[[0]]])
    with pytest.raises(ValueError, match="unique"):
        ingest.build_households(**raw)


def test_validate_catches_bad_codes(raw):
    hh = ingest.build_households(**raw)
    bad = hh.copy()
    bad.loc[0, "region"] = 9
    with pytest.raises(ValueError, match="region"):
        schema.validate(bad)
    bad = hh.copy()
    bad.loc[0, "tv"] = 2
    with pytest.raises(ValueError, match="tv"):
        schema.validate(bad)


def test_synthetic_consumption_is_predictable_from_assets():
    """Sanity check that the generator gives a PMT something to learn."""
    hh = synthetic.make_synthetic_households(seed=0)
    r = np.corrcoef(np.log(hh["pcexp"]), hh[["tv", "fridge", "elec_grid_access"]].sum(axis=1))[0, 1]
    assert r > 0.3
    assert 0.2 < hh["poor"].mean() < 0.8
