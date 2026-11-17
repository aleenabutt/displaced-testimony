"""Ingest the EHCVM Togo 2018/19 harmonised files into one household-level table.

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.ingest

Reads data/raw/TGO_2018_EHCVM_v02_M_Stata/ and writes
data/interim/households.parquet. Only aggregate summaries are printed;
no household-level records are ever shown.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema

RAW_DIR = Path("data/raw/TGO_2018_EHCVM_v02_M_Stata")
OUT_PATH = Path("data/interim/households.parquet")

WELFARE_COLS = [
    "hhid", "grappe", "menage", "zae", "region", "milieu", "hhweight", "hhsize",
    "hgender", "hage", "halfab", "heduc", "hcsp", "pcexp", "zref",
]
MENAGE_COLS = [
    "hhid", "logem", "mur", "toit", "sol", "eauboi_ss", "elec_ac", "toilet",
    "tv", "fer", "frigo", "cuisin", "ordin", "decod", "car",
    "superf", "grosrum", "petitrum", "porc", "volail",
]
INDIVIDU_COLS = ["hhid", "numind", "resid", "age", "telpor", "bank"]
PONDERATIONS_COLS = ["grappe", "hhweight"]

RENAME_MENAGE = {
    "logem": "tenure", "mur": "wall_durable", "toit": "roof_durable",
    "sol": "floor_durable", "eauboi_ss": "water_safe_dry",
    "elec_ac": "elec_grid_access", "toilet": "toilet_improved",
    "fer": "iron", "frigo": "fridge", "cuisin": "stove", "ordin": "computer",
    "decod": "decoder", "superf": "land_area", "grosrum": "large_rum",
    "petitrum": "small_rum", "porc": "pigs", "volail": "poultry",
}
# Missing land/livestock = household not asked (no farm / no livestock) -> 0.
# See docs/decision_log.md.
ZERO_FILL = ["land_area", "large_rum", "small_rum", "pigs", "poultry"]


def read_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Read only the needed columns of the four harmonised files, codes not labels."""
    import pyreadstat  # imported here so tests on synthetic data don't need it

    spec = {
        "welfare": WELFARE_COLS, "menage": MENAGE_COLS,
        "individu": INDIVIDU_COLS, "ponderations": PONDERATIONS_COLS,
    }
    out = {}
    for name, cols in spec.items():
        df, _ = pyreadstat.read_dta(
            raw_dir / f"ehcvm_{name}_tgo2018.dta", usecols=cols,
            apply_value_formats=False,
        )
        out[name] = df
    return out


def _member_aggregates(individu: pd.DataFrame) -> pd.DataFrame:
    """Household counts by age group and phone/bank access, residents only."""
    r = individu[individu["resid"] == 1]
    age = r["age"]
    agg = pd.DataFrame({
        "hhid": r["hhid"],
        "n_0_4": (age <= 4).astype(int),
        "n_5_14": age.between(5, 14).astype(int),
        "n_15_64": age.between(15, 64).astype(int),
        "n_65p": (age >= 65).astype(int),
        "any_phone": (r["telpor"] == 1).astype(int),
        "any_bank": (r["bank"] == 1).astype(int),
    })
    return agg.groupby("hhid").agg(
        n_0_4=("n_0_4", "sum"), n_5_14=("n_5_14", "sum"),
        n_15_64=("n_15_64", "sum"), n_65p=("n_65p", "sum"),
        any_phone=("any_phone", "max"), any_bank=("any_bank", "max"),
    ).reset_index()


def build_households(
    welfare: pd.DataFrame, menage: pd.DataFrame,
    individu: pd.DataFrame, ponderations: pd.DataFrame,
) -> pd.DataFrame:
    """Merge and clean the raw frames into the schema.HOUSEHOLD table."""
    if not welfare["hhid"].is_unique or not menage["hhid"].is_unique:
        raise ValueError("hhid must be unique in welfare and menage")
    if set(welfare["hhid"]) != set(menage["hhid"]):
        raise ValueError("welfare and menage cover different households")

    # Cross-check welfare weights against the cluster weight file.
    chk = welfare[["grappe", "hhweight"]].merge(
        ponderations, on="grappe", how="left", suffixes=("", "_pond"))
    if chk["hhweight_pond"].isna().any():
        raise ValueError("clusters missing from ponderations file")
    if not np.allclose(chk["hhweight"], chk["hhweight_pond"]):
        raise ValueError("welfare hhweight disagrees with ponderations file")

    w = welfare.rename(columns={
        "hage": "head_age", "halfab": "head_literate", "heduc": "head_educ",
    }).copy()
    w["head_female"] = (w["hgender"] == 2).astype(int)
    # hcsp is missing when the head has no recorded occupation -> code 0.
    w["head_csp"] = w["hcsp"].fillna(0)
    w["poor"] = (w["pcexp"] < w["zref"]).astype(int)

    m = menage[MENAGE_COLS].rename(columns=RENAME_MENAGE)
    m[ZERO_FILL] = m[ZERO_FILL].fillna(0)

    members = _member_aggregates(individu)
    hh = w.merge(m, on="hhid", how="inner", validate="one_to_one")
    hh = hh.merge(members, on="hhid", how="left", validate="one_to_one")
    if hh[["n_0_4", "n_15_64"]].isna().any().any():
        raise ValueError("households with no resident members in individu")
    deps = hh["n_0_4"] + hh["n_5_14"] + hh["n_65p"]
    hh["dependent_share"] = deps / hh["hhsize"]

    hh = hh[schema.COLUMNS].copy()
    for c, t in schema.DTYPES.items():
        hh[c] = hh[c].astype(t)
    hh = hh.sort_values("hhid").reset_index(drop=True)
    return schema.validate(hh)


def summarise(hh: pd.DataFrame) -> str:
    """Aggregate-only summary safe to print."""
    pw = hh["hhweight"] * hh["hhsize"]
    lines = [
        f"households: {len(hh)}  clusters: {hh['grappe'].nunique()}  columns: {hh.shape[1]}",
        f"weighted households: {hh['hhweight'].sum():,.0f}  weighted persons: {pw.sum():,.0f}",
        f"weighted poverty headcount (persons): {(pw * hh['poor']).sum() / pw.sum():.4f}",
        f"weighted urban share (households): "
        f"{(hh['hhweight'] * (hh['milieu'] == 1)).sum() / hh['hhweight'].sum():.4f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    a = p.parse_args(argv)
    hh = build_households(**read_raw(a.raw_dir))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hh.to_parquet(a.out, index=False)
    print(summarise(hh))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
