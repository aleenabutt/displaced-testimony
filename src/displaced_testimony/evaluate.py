"""Targeting evaluation measures, shared by every channel.

Definitions follow Aiken et al. (2022, Methods, 'Measures of targeting quality'):
a quota-based rule selects the units with the lowest score until a given share
of total weight is covered, and is judged against the units with the lowest
actual consumption covering the same share (the 'target group').

- recall            = weight(selected & target) / weight(target)
- exclusion error   = 1 - recall
- precision         = weight(selected & target) / weight(selected)
- inclusion error   = 1 - precision
- Spearman          = weighted Pearson correlation of weighted mid-ranks
- AUC               = weighted P(score of a target unit < score of a non-target unit)

All functions take NumPy arrays and survey weights; nothing here reads data.
"""
from __future__ import annotations

import numpy as np


def weighted_rank(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mid-rank of each unit, as a share of total weight in (0, 1)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    cum = np.cumsum(w[order])
    r = np.empty(len(x))
    r[order] = (cum - w[order] / 2) / w.sum()
    return r


def weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    a, b, w = (np.asarray(v, float) for v in (a, b, w))
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - ma) * (b - mb), weights=w)
    return float(cov / np.sqrt(np.average((a - ma) ** 2, weights=w)
                               * np.average((b - mb) ** 2, weights=w)))


def weighted_spearman(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    return weighted_corr(weighted_rank(a, w), weighted_rank(b, w), w)


def select_lowest(score: np.ndarray, w: np.ndarray, share: float) -> np.ndarray:
    """Boolean mask of the lowest-score units whose cumulative weight <= share."""
    if not 0 < share < 1:
        raise ValueError("share must be in (0, 1)")
    score, w = np.asarray(score, float), np.asarray(w, float)
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(w[order]) / w.sum()
    mask = np.zeros(len(score), dtype=bool)
    mask[order[cum <= share]] = True
    return mask


def targeting_errors(selected: np.ndarray, target: np.ndarray, w: np.ndarray) -> dict:
    w = np.asarray(w, float)
    hit = w[selected & target].sum()
    recall = hit / w[target].sum()
    precision = hit / w[selected].sum()
    return {"recall": recall, "exclusion_error": 1 - recall,
            "precision": precision, "inclusion_error": 1 - precision}


def auc(score: np.ndarray, target: np.ndarray, w: np.ndarray) -> float:
    """Weighted AUC for identifying `target` units by low `score` (ties ignored)."""
    score, w = np.asarray(score, float), np.asarray(w, float)
    order = np.argsort(score, kind="stable")
    t, ww = np.asarray(target)[order], w[order]
    cum_t_before = np.cumsum(ww * t) - ww * t
    return float((ww * ~t * cum_t_before).sum() / ((ww * t).sum() * (ww * ~t).sum()))


def evaluate_score(score: np.ndarray, log_cons: np.ndarray, w: np.ndarray,
                   share: float = 0.29) -> dict:
    """All measures for one score, targeting the poorest `share` by consumption."""
    target = select_lowest(log_cons, w, share)
    selected = select_lowest(score, w, share)
    out = {"share": share, "spearman": weighted_spearman(score, log_cons, w),
           "auc": auc(score, target, w)}
    out.update(targeting_errors(selected, target, w))
    return out


def evaluate_against_line(score: np.ndarray, poor: np.ndarray, w: np.ndarray) -> dict:
    """Select the headcount share by score; judge against those below the line."""
    poor = np.asarray(poor).astype(bool)
    share = float(np.asarray(w, float)[poor].sum() / np.sum(w))
    out = {"share": share}
    out.update(targeting_errors(select_lowest(score, w, share), poor, w))
    return out
