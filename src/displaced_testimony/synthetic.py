"""Synthetic stand-in for the EHCVM harmonised files.

Written from scratch for this project (no third-party data or code). It produces
frames with the same column names, codes and skip-pattern missingness as the
raw files read by ``ingest.read_raw``, so ``ingest.build_households`` can be
tested end-to-end without the real survey. Values are generated from a single
latent wealth index so that consumption is predictable from the PMT inputs,
but nothing is calibrated to the real joint distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ingest

ZREF = 350_000.0  # synthetic poverty line (annual, per capita)


def _logit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic_raw(
    n_clusters: int = 40, hh_per_cluster: int = 12, seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Return {'welfare','menage','individu','ponderations'} synthetic frames."""
    rng = np.random.default_rng(seed)
    n = n_clusters * hh_per_cluster

    # Cluster design: region, zone, urban/rural, weight.
    g = np.arange(1, n_clusters + 1)
    c_region = rng.integers(1, 7, n_clusters)
    c_milieu = np.where(c_region == 6, 1, rng.choice([1, 2], n_clusters, p=[0.3, 0.7]))
    c_zae = np.where(c_region == 6, 5, rng.integers(1, 5, n_clusters))
    c_weight = rng.lognormal(np.log(300), 0.4, n_clusters)
    pond = pd.DataFrame({"grappe": g, "hhweight": c_weight})

    grappe = np.repeat(g, hh_per_cluster)
    menage = np.tile(np.arange(1, hh_per_cluster + 1), n_clusters)
    idx = grappe - 1
    milieu, region, zae = c_milieu[idx], c_region[idx], c_zae[idx]
    urban = (milieu == 1).astype(float)
    hhid = grappe * 100 + menage

    wealth = rng.normal(0, 1, n) + 0.8 * urban          # latent index
    hhsize = 1 + rng.poisson(np.where(urban == 1, 3.0, 4.5) - 0.4 * wealth.clip(-2, 2))
    def bern(a, b):                                     # P(x=1) rises with wealth
        return rng.binomial(1, _logit(a + b * wealth))

    # Individuals: member 1 is the head; ~2% extra non-residents.
    rows = []
    for h, s in zip(hhid, hhsize):
        head_age = int(rng.integers(20, 81))
        ages = [head_age] + list(rng.integers(0, 90, s - 1) if s > 1 else [])
        ages = [min(int(a), 109) for a in ages]
        for k, a in enumerate(ages, start=1):
            rows.append((h, k, 1, a))
        if rng.random() < 0.02:
            rows.append((h, s + 1, 0, int(rng.integers(15, 60))))
    ind = pd.DataFrame(rows, columns=["hhid", "numind", "resid", "age"])
    w_ind = pd.Series(wealth, index=hhid).reindex(ind["hhid"]).to_numpy()
    adult = (ind["age"] >= 15).to_numpy()
    ind["telpor"] = (adult & (rng.random(len(ind)) < _logit(0.2 + 0.9 * w_ind))).astype(int)
    ind["bank"] = (adult & (rng.random(len(ind)) < _logit(-2.0 + 1.0 * w_ind))).astype(int)
    head_age = ind[ind["numind"] == 1].set_index("hhid")["age"].reindex(hhid).to_numpy()

    heduc = np.clip(np.round(2 + 1.8 * wealth + rng.normal(0, 1.2, n)), 1, 9)
    hcsp = rng.integers(1, 11, n).astype(float)
    hcsp[rng.random(n) < 0.09] = np.nan                 # head with no occupation
    log_pc = 12.75 + 0.55 * wealth + 0.25 * urban - 0.04 * hhsize + rng.normal(0, 0.35, n)
    pcexp = np.exp(log_pc)
    welfare = pd.DataFrame({
        "hhid": hhid, "grappe": grappe, "menage": menage, "zae": zae,
        "region": region, "milieu": milieu, "hhweight": c_weight[idx],
        "hhsize": hhsize, "hgender": 1 + bern(-1.2, -0.1), "hage": head_age,
        "halfab": bern(0.0, 1.3), "heduc": heduc, "hcsp": hcsp,
        "pcexp": pcexp, "dtot": pcexp * hhsize, "zref": ZREF,
    })

    farm = rng.random(n) < np.where(urban == 1, 0.15, 0.8)
    stock = rng.random(n) < np.where(urban == 1, 0.2, 0.65)
    def count(lam):                                     # NaN when not asked
        x = rng.poisson(lam, n).astype(float)
        x[~stock] = np.nan
        return x
    superf = np.where(farm, rng.gamma(2.0, 0.8, n), np.nan)
    menage_df = pd.DataFrame({
        "hhid": hhid, "logem": rng.choice([1, 2, 3, 4], n, p=[0.3, 0.35, 0.3, 0.05]),
        "mur": bern(0.0, 1.2), "toit": bern(0.5, 1.0), "sol": bern(0.8, 1.2),
        "eauboi_ss": bern(0.7, 0.9), "elec_ac": bern(0.3, 1.5),
        "toilet": bern(-0.8, 1.2), "tv": bern(-0.7, 1.6), "fer": bern(-1.5, 1.4),
        "frigo": bern(-2.5, 1.6), "cuisin": bern(-3.0, 1.5), "ordin": bern(-3.5, 1.5),
        "decod": bern(-1.5, 1.4), "car": bern(-4.0, 1.4),
        "superf": superf, "grosrum": count(0.8), "petitrum": count(3.0),
        "porc": count(0.7), "volail": count(8.0),
    })
    return {
        "welfare": welfare, "menage": menage_df,
        "individu": ind[ingest.INDIVIDU_COLS], "ponderations": pond,
    }


def make_synthetic_households(seed: int = 0, **kwargs) -> pd.DataFrame:
    """Synthetic household table in the clean schema (via the real ingest code)."""
    return ingest.build_households(**make_synthetic_raw(seed=seed, **kwargs))
