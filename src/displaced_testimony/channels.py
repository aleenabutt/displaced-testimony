"""Calibrated machine-learning channel (proposal §3.3 step 2).

The phone data behind Aiken et al. (2022) are proprietary, so the ML channel is
simulated: a base score plus noise, with the noise scale chosen so that the
weighted Spearman correlation between the channel and log consumption equals
the published national figure (0.45; Aiken et al., 2022, Table 1).

Two variants (proposal §3.3):
- random     : base = actual log consumption; errors are independent of
               household characteristics.
- structured : base = out-of-fold PMT score; errors inherit the PMT's, so the
               channel tends to miss the same kinds of household.

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.channels

Reads data/interim/households.parquet and data/interim/pmt_scores.parquet;
writes data/interim/ml_scores.parquet (not tracked) and aggregate tables to
results/tables/. Only aggregates are printed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate, pmt, schema

TARGET_SPEARMAN = 0.45   # Aiken et al. (2022), Table 1, national scenario
PRIMARY_SHARE = 0.29     # Aiken et al. (2022) quota
SECONDARY_SHARES = [0.10, 0.20, 0.30]
HH_PATH = Path("data/interim/households.parquet")
PMT_PATH = Path("data/interim/pmt_scores.parquet")
MLPMT_PATH = Path("data/interim/mlpmt_scores.parquet")
OUT_PATH = Path("data/interim/ml_scores.parquet")
TABLES_DIR = Path("results/tables")


@dataclass
class Calibrated:
    score: np.ndarray
    sigma: float       # noise sd relative to the standardised base
    spearman: float    # achieved weighted Spearman with log consumption


def calibrate(base: np.ndarray, log_cons: np.ndarray, w: np.ndarray,
              target: float = TARGET_SPEARMAN, seed: int = 0,
              tol: float = 1e-4, max_iter: int = 100) -> Calibrated:
    """Add seeded N(0, sigma²) noise to the standardised base so that
    weighted Spearman(score, log_cons) ≈ target. Bisection on sigma with the
    noise draw held fixed, so the result is deterministic given the seed."""
    base, log_cons, w = (np.asarray(v, float) for v in (base, log_cons, w))
    m = np.average(base, weights=w)
    z = (base - m) / np.sqrt(np.average((base - m) ** 2, weights=w))
    start = evaluate.weighted_spearman(z, log_cons, w)
    if start < target:
        raise ValueError(f"base Spearman {start:.3f} is already below target {target}")
    e = np.random.default_rng(seed).standard_normal(len(z))

    def rho(s: float) -> float:
        return evaluate.weighted_spearman(z + s * e, log_cons, w)

    lo, hi = 0.0, 1.0
    while rho(hi) > target:          # expand until the target is bracketed
        hi *= 2
        if hi > 1e4:
            raise RuntimeError("could not bracket target Spearman")
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        r = rho(mid)
        if abs(r - target) < tol:
            break
        lo, hi = (mid, hi) if r > target else (lo, mid)
    return Calibrated(z + mid * e, float(mid), float(r))


def build_ml_channels(df: pd.DataFrame, seed: int = 0,
                      weight: str = "household") -> dict[str, Calibrated]:
    """Both ML variants for a table with pcexp, pmt_oof and weights."""
    y = np.log(df["pcexp"].to_numpy(float))
    w = pmt.survey_weight(df, weight)
    return {
        "ml_random": calibrate(y, y, w, seed=seed),
        "ml_structured": calibrate(df["pmt_oof"].to_numpy(float), y, w, seed=seed),
    }


def evaluation_table(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Primary (household weights, poorest 29%) and secondary (person weights,
    10/20/30% and the poverty line) measures for each score; one row per
    score x specification."""
    y = np.log(df["pcexp"].to_numpy(float))
    poor = df["poor"].to_numpy()
    rows = []
    for name, s in scores.items():
        w = pmt.survey_weight(df, "household")
        rows.append({"score": name, "spec": "primary: household, poorest 29%",
                     **evaluate.evaluate_score(s, y, w, PRIMARY_SHARE)})
        w = pmt.survey_weight(df, "person")
        for share in SECONDARY_SHARES:
            rows.append({"score": name, "spec": f"secondary: person, poorest {share:.0%}",
                         **evaluate.evaluate_score(s, y, w, share)})
        rows.append({"score": name, "spec": "secondary: person, poverty line",
                     **evaluate.evaluate_against_line(s, poor, w)})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, n_seeds: int = 20) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calibrate over seeds; return (summary, calibration, seed-0 scores)."""
    long, calib, seed0 = [], [], None
    for seed in range(n_seeds):
        ml = build_ml_channels(df, seed=seed)
        scores = {"pmt_oof": df["pmt_oof"].to_numpy(float)}
        if "mlpmt_oof" in df.columns:
            scores["mlpmt_oof"] = df["mlpmt_oof"].to_numpy(float)
        scores.update({k: v.score for k, v in ml.items()})
        t = evaluation_table(df, scores)
        t["seed"] = seed
        long.append(t)
        calib += [{"variant": k, "seed": seed, "sigma": v.sigma,
                   "spearman_household": v.spearman} for k, v in ml.items()]
        if seed == 0:
            seed0 = {k: v.score for k, v in ml.items()}
    long = pd.concat(long, ignore_index=True)
    metrics = ["spearman", "auc", "recall", "exclusion_error", "inclusion_error"]
    summary = (long.groupby(["spec", "score"], sort=False)[["share"] + metrics]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.drop(columns="share_std").reset_index()
    summary.insert(2, "n_seeds", n_seeds)
    return summary, pd.DataFrame(calib), seed0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build and evaluate the calibrated ML channel.")
    p.add_argument("--seeds", type=int, default=20)
    a = p.parse_args(argv)

    hh = schema.validate(pd.read_parquet(HH_PATH))
    df = hh.merge(pd.read_parquet(PMT_PATH), on="hhid", validate="one_to_one")
    if MLPMT_PATH.exists():
        df = df.merge(pd.read_parquet(MLPMT_PATH), on="hhid", validate="one_to_one")
    summary, calib, seed0 = run(df, a.seeds)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hhid": df["hhid"], **seed0}).to_parquet(OUT_PATH, index=False)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "channel_evaluation.csv", index=False)
    cal = calib.groupby("variant")[["sigma", "spearman_household"]].agg(["mean", "std"])
    cal.columns = [f"{a}_{b}" for a, b in cal.columns]   # flat header for readability
    cal.reset_index().to_csv(TABLES_DIR / "ml_calibration.csv", index=False)

    cols = ["spec", "score", "spearman_mean", "auc_mean", "recall_mean",
            "exclusion_error_mean", "exclusion_error_std", "inclusion_error_mean"]
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))
    print(f"wrote {OUT_PATH}, {TABLES_DIR}/channel_evaluation.csv, {TABLES_DIR}/ml_calibration.csv")


if __name__ == "__main__":
    main()
