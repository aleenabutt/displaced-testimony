"""Dissertation figures, generated from the aggregate result tables only.

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.figures

Reads results/tables/sweep_curves.csv and results/tables/break_even.csv
(written by ``python -m displaced_testimony.sweep``) and writes PNG (300 dpi)
and PDF versions of each figure to results/figures/. No household data are read.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")
PRIMARY = "primary: household, poorest 29%"

NOISE_STYLE = {  # colour-blind-safe (Okabe-Ito); distinguishable in greyscale by marker
    "low": {"color": "#0072B2", "marker": "o", "label": "Self-report, low noise (sd 0.10)"},
    "medium": {"color": "#E69F00", "marker": "s", "label": "Self-report, medium noise (sd 0.25)"},
    "high": {"color": "#CC79A7", "marker": "^", "label": "Self-report, high noise (sd 0.50)"},
}
COMP_STYLE = {
    "pmt_oof": {"color": "black", "ls": "-", "label": "PMT (out-of-fold)"},
    "ml_random": {"color": "#555555", "ls": "--", "label": "ML, random error"},
    "ml_structured": {"color": "#555555", "ls": ":", "label": "ML, structured error"},
}
PATTERN_TITLE = {"uniform": "Uniform: random households misreport",
                 "concentrated": "Concentrated: households just above the cutoff"}
SIZE_TITLE = {"proportional": "understate by 25%", "claim_poor": "claim to be poor"}


def comparator_levels(curves: pd.DataFrame, spec: str) -> dict[str, float]:
    c = curves[(curves["spec"] == spec) & (curves["channel"] != "self_report")]
    return dict(zip(c["channel"], c["exclusion_error_mean"]))


def self_report_curve(curves: pd.DataFrame, spec: str, pattern: str, size: str,
                      noise: str) -> pd.DataFrame:
    sel = ((curves["spec"] == spec) & (curves["channel"] == "self_report")
           & (curves["pattern"] == pattern) & (curves["size"] == size)
           & (curves["noise"] == noise))
    return curves[sel].sort_values("rate")


def fig_sweep(curves: pd.DataFrame, spec: str = PRIMARY) -> plt.Figure:
    """2x2 grid: exclusion error vs share misreporting, with comparator lines."""
    comps = comparator_levels(curves, spec)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2), sharex=True, sharey=True)
    for i, pattern in enumerate(["uniform", "concentrated"]):
        for j, size in enumerate(["proportional", "claim_poor"]):
            ax = axes[i, j]
            for name, st in COMP_STYLE.items():
                ax.axhline(comps[name], color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
            for noise, st in NOISE_STYLE.items():
                g = self_report_curve(curves, spec, pattern, size, noise)
                x, m = g["rate"].to_numpy(), g["exclusion_error_mean"].to_numpy()
                s = g["exclusion_error_std"].fillna(0).to_numpy()
                ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.15, lw=0)
                ax.plot(x, m, color=st["color"], marker=st["marker"], ms=3.5, lw=1.4,
                        markevery=2, label=st["label"])
            ax.set_title(f"{PATTERN_TITLE[pattern]};\nmisreporters {SIZE_TITLE[size]}", fontsize=9.5)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 0.8)
            ax.grid(alpha=0.3, lw=0.5)
            if i == 1:
                ax.set_xlabel("Share of households misreporting")
            if j == 0:
                ax.set_ylabel("Exclusion error")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def _coverage(spec: str) -> float | None:
    m = re.search(r"person, poorest (\d+)%", spec)
    return int(m.group(1)) / 100 if m else None


def fig_break_even_by_coverage(be: pd.DataFrame, noise: str = "medium",
                               size: str = "claim_poor") -> plt.Figure:
    """Break-even misreporting share against coverage (person weights)."""
    d = be[(be["noise"] == noise) & (be["size"] == size)].copy()
    d["coverage"] = d["spec"].map(_coverage)
    d = d.dropna(subset=["coverage"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, pattern in zip(axes, ["uniform", "concentrated"]):
        for comp, st in COMP_STYLE.items():
            g = d[(d["pattern"] == pattern) & (d["comparator"] == comp)].sort_values("coverage")
            ax.plot(g["coverage"], g["break_even_rate"], color=st["color"], ls=st["ls"],
                    marker="o", ms=4, lw=1.4, label=f"vs {st['label']}")
        ax.set_title(PATTERN_TITLE[pattern], fontsize=9.5)
        ax.set_xlabel("Coverage (share of persons selected)")
        ax.set_xticks([0.1, 0.2, 0.3])
        ax.set_xticklabels(["10%", "20%", "30%"])
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("Break-even share misreporting")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def save(fig: plt.Figure, stem: str, out_dir: Path = FIG_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", metadata={"Software": None})
    # no creation timestamp, so the PDF is byte-identical on every run
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None, "Producer": None})
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate dissertation figures.")
    p.add_argument("--tables", type=Path, default=TABLES_DIR)
    p.add_argument("--out", type=Path, default=FIG_DIR)
    a = p.parse_args(argv)
    curves = pd.read_csv(a.tables / "sweep_curves.csv", keep_default_na=True)
    be = pd.read_csv(a.tables / "break_even.csv")
    for col in ["pattern", "size", "noise"]:
        curves[col] = curves[col].fillna("")
    written = save(fig_sweep(curves), "fig_sweep_primary", a.out)
    written += save(fig_break_even_by_coverage(be), "fig_break_even_by_coverage", a.out)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
