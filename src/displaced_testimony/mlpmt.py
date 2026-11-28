"""Supplementary comparator: a machine-learning PMT (gradient-boosted trees).

Answers a separate question from the calibrated ML channel: if an agency replaced
the linear PMT with machine learning trained on the *same* survey
characteristics, how would self-report's break-even rates change?

- Model: scikit-learn HistGradientBoostingRegressor on log per-capita consumption.
- Inputs: exactly the PMT's (``pmt.design_matrix`` without the constant), so the
  only difference from the linear PMT is the model.
- Weights: survey weights as sample weights.
- Evaluation: the same cluster-grouped folds as the linear PMT
  (``pmt.cluster_folds``); predictions for each fold come from a model that
  never saw that fold.
- Hyperparameters are fixed in advance (``PARAMS``) and not tuned, so the
  cross-validated scores are not flattered by selection on the evaluation folds.

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.mlpmt

Reads data/interim/households.parquet; writes data/interim/mlpmt_scores.parquet
(not tracked) and results/tables/mlpmt_fit.csv. Only aggregates are printed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import evaluate, pmt, schema

IN_PATH = Path("data/interim/households.parquet")
SCORES_PATH = Path("data/interim/mlpmt_scores.parquet")
TABLES_DIR = Path("results/tables")

# Fixed a priori (moderate depth, shrinkage and leaf size for ~5,000 rows); not tuned.
PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


def features(hh: pd.DataFrame) -> pd.DataFrame:
    """The linear PMT's inputs, without the constant."""
    return pmt.design_matrix(hh).drop(columns="const")


def fit(hh: pd.DataFrame, weight: str = "household", seed: int = 0) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(**PARAMS, random_state=seed)
    model.fit(features(hh).to_numpy(), np.log(hh["pcexp"].to_numpy(float)),
              sample_weight=pmt.survey_weight(hh, weight))
    return model


def cross_validated(hh: pd.DataFrame, n_folds: int = 5, seed: int = 0,
                    weight: str = "household") -> tuple[float, np.ndarray]:
    """Out-of-fold weighted R² and predictions, on the linear PMT's cluster folds."""
    folds = pmt.cluster_folds(hh, n_folds, seed)
    X = features(hh).to_numpy()
    oof = np.full(len(hh), np.nan)
    for k in range(n_folds):
        test = folds == k
        model = fit(hh.loc[~test], weight, seed)
        oof[test] = model.predict(X[test])
    y = np.log(hh["pcexp"].to_numpy(float))
    return pmt.weighted_r2(y, oof, pmt.survey_weight(hh, weight)), oof


def fit_report(hh: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Linear vs boosted PMT: R² (in-sample and CV) under both weightings, plus
    targeting measures for the primary specification (household, poorest 29%)."""
    y = np.log(hh["pcexp"].to_numpy(float))
    rows = []
    for weight in ["household", "person"]:
        w = pmt.survey_weight(hh, weight)
        lin = pmt.fit(hh, weight)
        lin_cv, lin_oof = pmt.cross_validated(hh, n_folds, seed, weight)
        gb_cv, gb_oof = cross_validated(hh, n_folds, seed, weight)
        gb_in = pmt.weighted_r2(y, fit(hh, weight, seed).predict(features(hh).to_numpy()), w)
        for model, r2_in, r2_cv, oof in [("linear PMT", pmt.weighted_r2(y, lin.predict(hh), w), lin_cv, lin_oof),
                                         ("boosted PMT", gb_in, gb_cv, gb_oof)]:
            row = {"model": model, "weight": weight, "r2_in_sample": r2_in, "r2_cv": r2_cv}
            if weight == "household":
                m = evaluate.evaluate_score(oof, y, w, 0.29)
                row.update({k: m[k] for k in ["spearman", "auc", "recall", "exclusion_error"]})
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fit the boosted (ML) PMT comparator.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args(argv)

    hh = schema.validate(pd.read_parquet(IN_PATH))
    report = fit_report(hh, a.folds, a.seed)
    _, oof = cross_validated(hh, a.folds, a.seed, "household")

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hhid": hh["hhid"], "mlpmt_oof": oof}).to_parquet(SCORES_PATH, index=False)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(TABLES_DIR / "mlpmt_fit.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print(report.to_string(index=False))
    print(f"wrote {SCORES_PATH}, {TABLES_DIR}/mlpmt_fit.csv")


if __name__ == "__main__":
    main()
