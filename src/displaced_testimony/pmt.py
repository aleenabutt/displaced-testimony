"""Simplified proxy means test (proposal §3.3 step 1; risk R2 fallback).

Weighted least squares of log per-capita consumption (``pcexp``) on the
household characteristics in ``schema.PMT_FEATURES``. Categorical inputs are
one-hot encoded against fixed code sets (so real and synthetic data give the
same design matrix); land and livestock enter as log(1 + x).

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.pmt

Reads data/interim/households.parquet; writes household scores to
data/interim/pmt_scores.parquet (not tracked) and aggregate fit statistics and
coefficients to results/tables/. Only aggregates are printed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema

IN_PATH = Path("data/interim/households.parquet")
SCORES_PATH = Path("data/interim/pmt_scores.parquet")
TABLES_DIR = Path("results/tables")
BENCHMARK_R2 = 0.48  # proposal §3.3: "roughly 48% of variation in consumption"

CATEGORICAL = ["region", "milieu", "zae", "head_educ", "head_csp", "tenure"]
LOG1P = list(schema.AGRI_COLS)
# n_15_64 is dropped: the four age-band counts sum to hhsize (exact collinearity).
NUMERIC = [c for c in schema.PMT_FEATURES
           if c not in CATEGORICAL + LOG1P + ["n_15_64"]]


def design_matrix(hh: pd.DataFrame) -> pd.DataFrame:
    """Constant, dummies (first code dropped), numeric and log1p columns."""
    parts = [pd.DataFrame({"const": 1.0}, index=hh.index)]
    for c in CATEGORICAL:
        for code in sorted(schema.CODE_SETS[c])[1:]:
            parts.append(pd.DataFrame({f"{c}_{code}": (hh[c] == code).astype(float)}))
    parts.append(hh[NUMERIC].astype(float))
    parts.append(np.log1p(hh[LOG1P].astype(float)).add_prefix("log1p_"))
    return pd.concat(parts, axis=1)


def survey_weight(hh: pd.DataFrame, weight: str = "household") -> np.ndarray:
    """'household' = hhweight; 'person' = hhweight * hhsize."""
    if weight == "household":
        return hh["hhweight"].to_numpy(float)
    if weight == "person":
        return (hh["hhweight"] * hh["hhsize"]).to_numpy(float)
    raise ValueError(f"unknown weight {weight!r}")


@dataclass
class PMTModel:
    coef: pd.Series   # indexed by design-matrix column
    weight: str
    rank: int         # numerical rank of the weighted design matrix

    def predict(self, hh: pd.DataFrame) -> np.ndarray:
        """Predicted log per-capita consumption."""
        X = design_matrix(hh)[self.coef.index]
        return X.to_numpy() @ self.coef.to_numpy()


def fit(hh: pd.DataFrame, weight: str = "household") -> PMTModel:
    """Weighted least squares; minimum-norm solution if columns are collinear."""
    X = design_matrix(hh)
    y = np.log(hh["pcexp"].to_numpy(float))
    sw = np.sqrt(survey_weight(hh, weight))
    beta, _, rank, _ = np.linalg.lstsq(X.to_numpy() * sw[:, None], y * sw, rcond=None)
    return PMTModel(pd.Series(beta, index=X.columns), weight, int(rank))


def weighted_r2(y: np.ndarray, yhat: np.ndarray, w: np.ndarray) -> float:
    ybar = np.average(y, weights=w)
    return 1.0 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2)


def cluster_folds(hh: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per household; whole clusters (grappe) assigned to one fold."""
    clusters = np.sort(hh["grappe"].unique())
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(clusters), np.arange(len(clusters)) % n_folds))
    return hh["grappe"].map(fold_of).to_numpy()


def cross_validated(hh: pd.DataFrame, n_folds: int = 5, seed: int = 0,
                    weight: str = "household") -> tuple[float, np.ndarray]:
    """Out-of-fold weighted R² and out-of-fold predictions (cluster folds)."""
    folds = cluster_folds(hh, n_folds, seed)
    oof = np.full(len(hh), np.nan)
    for k in range(n_folds):
        test = folds == k
        model = fit(hh.loc[~test], weight)
        oof[test] = model.predict(hh.loc[test])
    y = np.log(hh["pcexp"].to_numpy(float))
    return weighted_r2(y, oof, survey_weight(hh, weight)), oof


def fit_report(hh: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """In-sample and cross-validated R² under both weightings (aggregates only)."""
    y = np.log(hh["pcexp"].to_numpy(float))
    rows = []
    for weight in ["household", "person"]:
        model = fit(hh, weight)
        w = survey_weight(hh, weight)
        cv_r2, _ = cross_validated(hh, n_folds, seed, weight)
        rows.append({
            "weight": weight, "n_households": len(hh),
            "n_parameters": len(model.coef), "rank": model.rank,
            "r2_in_sample": weighted_r2(y, model.predict(hh), w),
            "r2_cv": cv_r2, "n_folds": n_folds, "seed": seed,
            "benchmark_r2": BENCHMARK_R2,
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fit the simplified PMT.")
    p.add_argument("--in", dest="in_path", type=Path, default=IN_PATH)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args(argv)

    hh = pd.read_parquet(a.in_path)
    schema.validate(hh)
    report = fit_report(hh, a.folds, a.seed)
    model = fit(hh, "household")
    _, oof = cross_validated(hh, a.folds, a.seed, "household")

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hhid": hh["hhid"], "pmt_in_sample": model.predict(hh),
                  "pmt_oof": oof}).to_parquet(SCORES_PATH, index=False)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(TABLES_DIR / "pmt_fit.csv", index=False)
    model.coef.rename("coef").to_csv(TABLES_DIR / "pmt_coefficients.csv",
                                     index_label="term")

    with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
        print(report.to_string(index=False))
    print(f"wrote {SCORES_PATH}, {TABLES_DIR}/pmt_fit.csv, {TABLES_DIR}/pmt_coefficients.csv")


if __name__ == "__main__":
    main()
