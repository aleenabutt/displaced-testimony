"""Schema for the clean household-level table (one row per household).

The same schema is produced by ``ingest.build_households`` (from the raw EHCVM
files) and by ``synthetic.make_synthetic_households`` (from generated data), so
downstream simulation code and tests never need the real survey.
"""
from __future__ import annotations

import pandas as pd

ID_COLS = ["hhid", "grappe", "menage"]
DESIGN_COLS = ["region", "milieu", "zae", "hhweight"]
OUTCOME_COLS = ["pcexp", "zref", "poor"]
HEAD_COLS = ["head_female", "head_age", "head_literate", "head_educ", "head_csp"]
DEMOG_COLS = ["hhsize", "n_0_4", "n_5_14", "n_15_64", "n_65p", "dependent_share"]
DWELLING_COLS = [
    "tenure", "wall_durable", "roof_durable", "floor_durable",
    "water_safe_dry", "elec_grid_access", "toilet_improved",
]
ASSET_COLS = [
    "tv", "iron", "fridge", "stove", "computer", "decoder", "car",
    "any_phone", "any_bank",
]
AGRI_COLS = ["land_area", "large_rum", "small_rum", "pigs", "poultry"]

# Candidate PMT inputs (everything observable without measuring consumption).
PMT_FEATURES = (
    ["region", "milieu", "zae"] + HEAD_COLS + DEMOG_COLS + DWELLING_COLS
    + ASSET_COLS + AGRI_COLS
)
COLUMNS = ID_COLS + DESIGN_COLS + OUTCOME_COLS + PMT_FEATURES[3:]

BINARY_COLS = [
    "poor", "head_female", "head_literate", "wall_durable", "roof_durable",
    "floor_durable", "water_safe_dry", "elec_grid_access", "toilet_improved",
    "tv", "iron", "fridge", "stove", "computer", "decoder", "car",
    "any_phone", "any_bank",
]
FLOAT_COLS = ["hhweight", "pcexp", "zref", "dependent_share", "land_area"]

# Allowed code sets for categorical variables (EHCVM value labels).
CODE_SETS = {
    "region": set(range(1, 7)),     # 1 Maritime ... 6 Lome commune
    "milieu": {1, 2},               # 1 urban, 2 rural
    "zae": set(range(1, 6)),        # agro-ecological zone
    "head_educ": set(range(1, 10)), # 1 none ... 9 higher
    "head_csp": set(range(0, 11)),  # 0 = no occupation recorded (added code)
    "tenure": set(range(1, 5)),     # 1 owner w/ title ... 4 other
}

DTYPES = {c: ("float64" if c in FLOAT_COLS else "int64") for c in COLUMNS}


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError if ``df`` does not conform to the schema; return df."""
    errors = []
    if list(df.columns) != COLUMNS:
        missing = set(COLUMNS) - set(df.columns)
        extra = set(df.columns) - set(COLUMNS)
        raise ValueError(f"column mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    for c, t in DTYPES.items():
        if str(df[c].dtype) != t:
            errors.append(f"{c}: dtype {df[c].dtype}, expected {t}")
    nulls = df.columns[df.isna().any()].tolist()
    if nulls:
        errors.append(f"nulls in {nulls}")
    if not df["hhid"].is_unique:
        errors.append("hhid not unique")
    for c in BINARY_COLS:
        if not df[c].isin([0, 1]).all():
            errors.append(f"{c} not binary")
    for c, allowed in CODE_SETS.items():
        if not df[c].isin(allowed).all():
            errors.append(f"{c} has codes outside {sorted(allowed)}")
    for c in ["hhweight", "pcexp", "zref", "hhsize"]:
        if not (df[c] > 0).all():
            errors.append(f"{c} must be > 0")
    for c in ["n_0_4", "n_5_14", "n_15_64", "n_65p", "land_area"] + AGRI_COLS:
        if not (df[c] >= 0).all():
            errors.append(f"{c} must be >= 0")
    if not df["dependent_share"].between(0, 1).all():
        errors.append("dependent_share outside [0, 1]")
    if not (df[["n_0_4", "n_5_14", "n_15_64", "n_65p"]].sum(axis=1) == df["hhsize"]).all():
        errors.append("age-group counts do not sum to hhsize")
    if not (df["poor"] == (df["pcexp"] < df["zref"]).astype(int)).all():
        errors.append("poor inconsistent with pcexp < zref")
    if errors:
        raise ValueError("schema validation failed:\n  " + "\n  ".join(errors))
    return df
