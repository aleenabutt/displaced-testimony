"""Misreporting sweep and break-even rates (proposal §3.3 steps 3-4; RQ3).

For each targeting specification, misreporting pattern, misreporting size and
noise level, the share of households who misreport (`rate`) is swept from 0 to
1. Self-report's exclusion error is compared with the PMT's and with each ML
variant's under the same specification. The break-even rate is the lowest
misreporting share at which self-report's mean exclusion error (over seeds)
reaches the comparator's, linearly interpolated between grid points.

- break_even = 0   : self-report is no better even with nobody misreporting
- break_even = NaN : self-report stays better at every rate (not reached)

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.sweep

Reads data/interim/households.parquet and data/interim/pmt_scores.parquet;
writes results/tables/sweep_curves.csv and results/tables/break_even.csv.
Only aggregates are printed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import channels, evaluate, pmt, schema, selfreport

HH_PATH = Path("data/interim/households.parquet")
PMT_PATH = Path("data/interim/pmt_scores.parquet")
MLPMT_PATH = Path("data/interim/mlpmt_scores.parquet")
TABLES_DIR = Path("results/tables")
# mlpmt_oof (boosted PMT, supplementary) is used when present in the input table
COMPARATORS = ("pmt_oof", "mlpmt_oof", "ml_random", "ml_structured")


SUBSETS = ("all", "phone")


def apply_subset(df: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    """'all' households, or 'phone': households with at least one resident phone
    owner (sensitivity: Aiken et al.'s national ML accuracy was measured on
    phone-matched households only). Everything downstream is recomputed on the
    subset: targets, ML calibration and comparators."""
    if subset == "all":
        return df
    if subset == "phone":
        return df[df["any_phone"] == 1].reset_index(drop=True)
    raise ValueError(f"unknown subset {subset!r}")


def specs(df: pd.DataFrame) -> list[dict]:
    """Primary and secondary targeting specifications: weights, share, target."""
    y = np.log(df["pcexp"].to_numpy(float))
    out = []
    w = pmt.survey_weight(df, "household")
    out.append({"spec": "primary: household, poorest 29%", "w": w, "share": 0.29,
                "target": evaluate.select_lowest(y, w, 0.29)})
    w = pmt.survey_weight(df, "person")
    for s in channels.SECONDARY_SHARES:
        out.append({"spec": f"secondary: person, poorest {s:.0%}", "w": w, "share": s,
                    "target": evaluate.select_lowest(y, w, s)})
    poor = df["poor"].to_numpy().astype(bool)
    out.append({"spec": "secondary: person, poverty line", "w": w,
                "share": float(w[poor].sum() / w.sum()), "target": poor})
    return out


def run_sweep(df: pd.DataFrame, n_seeds: int = 20, step: float = 0.05,
              noise_levels: dict | None = None) -> pd.DataFrame:
    """Long table: one row per spec x channel config x rate x seed."""
    noise_levels = noise_levels or selfreport.NOISE_LEVELS
    y = np.log(df["pcexp"].to_numpy(float))
    rates = np.round(np.arange(0, 1 + 1e-9, step), 4)
    sp = specs(df)
    rows = []
    for seed in range(n_seeds):
        ml = channels.build_ml_channels(df, seed=seed)
        comp_scores = {"pmt_oof": df["pmt_oof"].to_numpy(float)}
        if "mlpmt_oof" in df.columns:
            comp_scores["mlpmt_oof"] = df["mlpmt_oof"].to_numpy(float)
        comp_scores.update({k: v.score for k, v in ml.items()})
        for s in sp:
            w, share, target = s["w"], s["share"], s["target"]
            for name, sc in comp_scores.items():
                e = evaluate.targeting_errors(evaluate.select_lowest(sc, w, share), target, w)
                rows.append({"spec": s["spec"], "channel": name, "pattern": "", "size": "",
                             "noise": "", "rate": np.nan, "seed": seed, **e})
            draws = selfreport.make_draws(y, w, target, seed)
            for pattern in selfreport.PATTERNS:
                for size in selfreport.SIZES:
                    for nname, nsd in noise_levels.items():
                        for r in rates:
                            rep = selfreport.report(y, w, target, draws, r, pattern, size, nsd)
                            e = evaluate.targeting_errors(
                                evaluate.select_lowest(rep, w, share), target, w)
                            rows.append({"spec": s["spec"], "channel": "self_report",
                                         "pattern": pattern, "size": size, "noise": nname,
                                         "rate": r, "seed": seed, **e})
    return pd.DataFrame(rows)


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    keys = ["spec", "channel", "pattern", "size", "noise", "rate"]
    g = long.fillna({"rate": -1}).groupby(keys, sort=False)
    out = g[["exclusion_error", "inclusion_error"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.reset_index()
    out["rate"] = out["rate"].replace(-1, np.nan)
    out["n_seeds"] = long["seed"].nunique()
    return out


def break_even(curves: pd.DataFrame) -> pd.DataFrame:
    """Lowest misreporting rate at which self-report's mean exclusion error
    reaches each comparator's, per spec x pattern x size x noise."""
    comp = (curves[curves["channel"].isin(COMPARATORS)]
            .set_index(["spec", "channel"])["exclusion_error_mean"])
    sr = curves[curves["channel"] == "self_report"]
    rows = []
    for (spec, pattern, size, noise), g in sr.groupby(["spec", "pattern", "size", "noise"], sort=False):
        g = g.sort_values("rate")
        r, e = g["rate"].to_numpy(), g["exclusion_error_mean"].to_numpy()
        for c in [c for c in COMPARATORS if (spec, c) in comp.index]:
            target = comp[(spec, c)]
            above = np.flatnonzero(e >= target)
            if len(above) == 0:
                be, status = np.nan, "not reached"
            elif above[0] == 0:
                be, status = 0.0, "self-report never better"
            else:
                i = above[0]
                be = r[i - 1] + (target - e[i - 1]) * (r[i] - r[i - 1]) / (e[i] - e[i - 1])
                status = "crossed"
            rows.append({"spec": spec, "pattern": pattern, "size": size, "noise": noise,
                         "comparator": c, "comparator_exclusion": target,
                         "self_report_exclusion_at_0": e[0], "break_even_rate": be,
                         "status": status})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the misreporting sweep.")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--subset", choices=SUBSETS, default="all",
                   help="'phone' = sensitivity on households with a phone owner")
    a = p.parse_args(argv)

    hh = schema.validate(pd.read_parquet(HH_PATH))
    df = hh.merge(pd.read_parquet(PMT_PATH), on="hhid", validate="one_to_one")
    if not MLPMT_PATH.exists():
        raise SystemExit(f"{MLPMT_PATH} missing: run `python -m displaced_testimony.mlpmt` first")
    df = df.merge(pd.read_parquet(MLPMT_PATH), on="hhid", validate="one_to_one")
    df = apply_subset(df, a.subset)
    print(f"subset: {a.subset} ({len(df):,} households)")
    curves = summarise(run_sweep(df, a.seeds, a.step))
    be = break_even(curves)
    suffix = "" if a.subset == "all" else f"_{a.subset}"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    curves.to_csv(TABLES_DIR / f"sweep_curves{suffix}.csv", index=False)
    be.to_csv(TABLES_DIR / f"break_even{suffix}.csv", index=False)

    prim = be[be["spec"].str.startswith("primary")]
    wide = prim.pivot_table(index=["pattern", "size", "noise"], columns="comparator",
                            values="break_even_rate", sort=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print("Break-even misreporting share, primary spec (NaN = not reached):")
        print(wide.to_string())
        print("\nSelf-report exclusion error with nobody misreporting (primary):")
        print(prim.drop_duplicates(["noise"])[["noise", "self_report_exclusion_at_0"]]
              .to_string(index=False))
    print(f"wrote {TABLES_DIR}/sweep_curves{suffix}.csv, {TABLES_DIR}/break_even{suffix}.csv")


if __name__ == "__main__":
    main()
