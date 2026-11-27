"""Self-report channel (proposal §3.3 step 2).

A household's reported log consumption is its survey value, plus non-strategic
reporting noise, plus a strategic understatement if it is a misreporter:

    reported = strategic_value + noise_sd * N(0, 1)

where strategic_value is the survey value for honest reporters and, for
misreporters, either
- "proportional": survey value + log(1 - delta), i.e. understating by delta; or
- "claim_poor":   the survey value of a household drawn (by weight) from the
                  target group, i.e. presenting as a typical eligible household
                  (never above the household's own survey value).

Who misreports (`pattern`):
- "uniform":      each household independently with probability `rate`;
- "concentrated": the households just above the eligibility cutoff, nearest
                  first, until `rate` of total weight misreports (capped at
                  everyone outside the target group). These are the
                  households with most to gain.

Uniform understatement by everyone leaves the ranking unchanged, so only the
share who misreport (`rate`) can affect quota targeting; it is the swept
variable. Random draws use common random numbers: for a given seed the set of
uniform misreporters only grows as `rate` rises, giving smooth curves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PATTERNS = ("uniform", "concentrated")
SIZES = ("proportional", "claim_poor")
NOISE_LEVELS = {"low": 0.10, "medium": 0.25, "high": 0.50}  # log-scale sd
DELTA = 0.25  # proportional understatement


@dataclass(frozen=True)
class Draws:
    """Per-seed random numbers, reused across misreporting rates."""
    u: np.ndarray        # uniform(0,1) for choosing uniform misreporters
    noise: np.ndarray    # standard normal reporting noise
    claim: np.ndarray    # claimed log consumption for claim_poor misreporters


def make_draws(log_cons: np.ndarray, w: np.ndarray, target: np.ndarray,
               seed: int) -> Draws:
    rng = np.random.default_rng([seed, 7237])
    n = len(log_cons)
    tw = np.where(target, w, 0.0)
    claim = log_cons[rng.choice(n, size=n, p=tw / tw.sum())]
    return Draws(rng.random(n), rng.standard_normal(n), claim)


def misreporters(pattern: str, rate: float, log_cons: np.ndarray, w: np.ndarray,
                 target: np.ndarray, draws: Draws) -> np.ndarray:
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    if pattern == "uniform":
        return draws.u < rate
    if pattern == "concentrated":
        idx = np.flatnonzero(~target)
        idx = idx[np.argsort(log_cons[idx], kind="stable")]   # nearest the cutoff first
        cum = np.cumsum(w[idx]) / w.sum()
        mask = np.zeros(len(log_cons), dtype=bool)
        mask[idx[cum <= rate]] = True
        return mask
    raise ValueError(f"unknown pattern {pattern!r}")


def report(log_cons: np.ndarray, w: np.ndarray, target: np.ndarray, draws: Draws,
           rate: float, pattern: str = "uniform", size: str = "proportional",
           noise_sd: float = NOISE_LEVELS["medium"], delta: float = DELTA) -> np.ndarray:
    """Reported log consumption for every household."""
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}")
    m = misreporters(pattern, rate, log_cons, w, target, draws)
    value = log_cons.astype(float).copy()
    if size == "proportional":
        value[m] += np.log(1 - delta)
    else:
        value[m] = np.minimum(value[m], draws.claim[m])  # understatement only
    return value + noise_sd * draws.noise
