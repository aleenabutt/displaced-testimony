"""Dissertation figures, generated from the aggregate result tables only.

Usage (from the repo root, inside .venv)::

    python -m displaced_testimony.figures                      # main figures (5.1, 5.2)
    python -m displaced_testimony.figures --set supplementary  # supplementary S1-S5
    python -m displaced_testimony.figures --set all

Reads results/tables/sweep_curves.csv and results/tables/break_even.csv
(written by ``python -m displaced_testimony.sweep``); the supplementary set also reads
channel_evaluation.csv and break_even_phone.csv. It writes PNG (300 dpi)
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


# ---------------------------------------------------------------------------
# Supplementary figures (S1-S5). Aggregate tables only.
# ---------------------------------------------------------------------------
ALL_COMP_STYLE = {  # all four comparators; distinct hue and marker (readable in greyscale)
    "pmt_oof": {"color": "black", "marker": "o", "ls": "-", "label": "Linear PMT"},
    "mlpmt_oof": {"color": "#009E73", "marker": "s", "ls": "-.", "label": "Boosted PMT"},
    "ml_random": {"color": "#D55E00", "marker": "^", "ls": "--", "label": "ML, random error"},
    "ml_structured": {"color": "#CC79A7", "marker": "v", "ls": ":", "label": "ML, structured error"},
}
SR_BLUE = "#0072B2"
SR_SHADES = {"low": "#9ecae1", "medium": "#4292c6", "high": "#08519c"}  # light to dark = low to high noise
NOISE_ORDER = ["low", "medium", "high"]
NOISE_LABEL = {"low": "low (sd 0.10)", "medium": "medium (sd 0.25)", "high": "high (sd 0.50)"}
KEY = ["spec", "pattern", "size", "noise", "comparator"]


def paired_break_even(be: pd.DataFrame, a: str = "pmt_oof", b: str = "mlpmt_oof") -> pd.DataFrame:
    """Configurations where self-report crosses BOTH comparators a and b.

    Returns one row per configuration with columns ``x`` (break-even vs a) and ``y`` (vs b).
    """
    keys = [k for k in KEY if k != "comparator"]
    x = be[(be["comparator"] == a) & be["break_even_rate"].notna()][keys + ["break_even_rate"]]
    y = be[(be["comparator"] == b) & be["break_even_rate"].notna()][keys + ["break_even_rate"]]
    m = x.merge(y, on=keys, suffixes=("_a", "_b"))
    return m.rename(columns={"break_even_rate_a": "x", "break_even_rate_b": "y"})


def phone_pairs(be: pd.DataFrame, be_phone: pd.DataFrame) -> pd.DataFrame:
    """Break-even rates in the full sample (``full``) and phone-owner sample (``phone``),
    for configurations that cross in both. ``shift`` = phone - full."""
    m = be.merge(be_phone, on=KEY, suffixes=("_full", "_phone"))
    m = m[m["break_even_rate_full"].notna() & m["break_even_rate_phone"].notna()].copy()
    m["full"] = m["break_even_rate_full"]
    m["phone"] = m["break_even_rate_phone"]
    m["shift"] = m["phone"] - m["full"]
    return m


def fig_s1_starting_points(ce: pd.DataFrame, be: pd.DataFrame, spec: str = PRIMARY) -> plt.Figure:
    """Exclusion error of every channel before any misreporting (primary specification)."""
    rows = []
    for key, st in ALL_COMP_STYLE.items():
        r = ce[(ce["spec"] == spec) & (ce["score"] == key)]
        if len(r):
            rows.append((st["label"], float(r["exclusion_error_mean"].iloc[0]),
                         float(r["exclusion_error_std"].fillna(0).iloc[0]), st["color"]))
    sr = be[(be["spec"] == spec) & (be["size"] == "claim_poor") & (be["pattern"] == "uniform")
            & (be["comparator"] == "pmt_oof")].set_index("noise")["self_report_exclusion_at_0"]
    for noise in NOISE_ORDER:
        if noise in sr.index:
            rows.append((f"Self-report, {NOISE_LABEL[noise]}, no misreporting", float(sr[noise]), 0.0,
                         SR_SHADES[noise]))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    errs = [r[2] for r in rows][::-1]
    cols = [r[3] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(labels, vals, xerr=errs, color=cols, height=0.62, ecolor="black", capsize=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("Exclusion error at a 29% quota (share of poor households not selected)")
    ax.grid(axis="x", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def fig_s2_break_even_primary(be: pd.DataFrame, spec: str = PRIMARY) -> plt.Figure:
    """Break-even share misreporting by noise, comparator, pattern and form (primary spec).
    Hollow markers at the right edge mean the break-even was not reached."""
    d = be[be["spec"] == spec]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True, sharey=True)
    ypos = {n: i for i, n in enumerate(NOISE_ORDER[::-1])}
    for i, pattern in enumerate(["uniform", "concentrated"]):
        for j, size in enumerate(["proportional", "claim_poor"]):
            ax = axes[i, j]
            for k, (comp, st) in enumerate(ALL_COMP_STYLE.items()):
                g = d[(d["pattern"] == pattern) & (d["size"] == size) & (d["comparator"] == comp)]
                for _, r in g.iterrows():
                    y = ypos[r["noise"]] + (k - 1.5) * 0.12
                    if pd.notna(r["break_even_rate"]):
                        ax.plot(r["break_even_rate"], y, st["marker"], color=st["color"], ms=6.5)
                    else:
                        ax.plot(1.05, y, st["marker"], mfc="white", mec=st["color"], ms=6.5, mew=1.2)
            ax.axvspan(1.0, 1.1, color="#eeeeee", zorder=0)
            ax.set_title(f"{PATTERN_TITLE[pattern]};\nmisreporters {SIZE_TITLE[size]}", fontsize=9.5)
            ax.set_xlim(0, 1.1)
            ax.set_ylim(-0.6, 2.6)
            ax.set_yticks(list(ypos.values()))
            ax.set_yticklabels([f"{n} noise" for n in ypos])
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(axis="x", alpha=0.3, lw=0.5)
            if i == 1:
                ax.set_xlabel("Break-even share of households misreporting")
    handles = [plt.Line2D([], [], marker=st["marker"], ls="", color=st["color"], label=f"vs {st['label']}")
               for st in ALL_COMP_STYLE.values()]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec="grey", label="not reached (shaded)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_s3_boosted_vs_linear(be: pd.DataFrame) -> plt.Figure:
    """Does a stronger statistical comparator lower the break-even? Linear vs boosted PMT."""
    p = paired_break_even(be, "pmt_oof", "mlpmt_oof")
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 0.45], [0, 0.45], color="grey", lw=1, ls="--")
    prim = p["spec"] == PRIMARY
    ax.scatter(p.loc[~prim, "x"], p.loc[~prim, "y"], s=26, color="#999999", label="secondary specifications")
    ax.scatter(p.loc[prim, "x"], p.loc[prim, "y"], s=40, color=ALL_COMP_STYLE["mlpmt_oof"]["color"],
               marker="s", label="primary specification")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 0.45)
    ax.set_aspect("equal")
    ax.set_xlabel("Break-even vs linear PMT")
    ax.set_ylabel("Break-even vs boosted PMT")
    below = int((p["y"] < p["x"]).sum())
    msg = (f"{len(p)} configurations cross both\nboosted lower in {below}\n"
           f"mean difference {float((p['y'] - p['x']).mean()):+.3f}") if len(p) else "no configuration crosses both"
    ax.text(0.03, 0.97, msg, transform=ax.transAxes, va="top", fontsize=8.5)
    ax.text(0.43, 0.405, "boosted = linear", rotation=45, ha="right", va="bottom", fontsize=8, color="grey")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


def fig_s4_phone_sensitivity(be: pd.DataFrame, be_phone: pd.DataFrame, tol: float = 0.05) -> plt.Figure:
    """Break-even in the full sample against the phone-owner subsample."""
    p = phone_pairs(be, be_phone)
    big = p["shift"].abs() > tol
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    ax.fill_between([0, 1], [-tol, 1 - tol], [tol, 1 + tol], color="#dddddd", alpha=0.6, lw=0,
                    label=f"within ±{tol:.2f}")
    ax.scatter(p.loc[~big, "full"], p.loc[~big, "phone"], s=22, color=SR_BLUE, label="shift within band")
    ax.scatter(p.loc[big, "full"], p.loc[big, "phone"], s=40, color="#D55E00", marker="D",
               label="shift beyond band")
    top = max(0.4, float(max(p["full"].max(), p["phone"].max())) + 0.06) if len(p) else 0.8
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("Break-even, all households")
    ax.set_ylabel("Break-even, phone-owner households")
    ax.text(0.03, 0.97, f"{len(p)} configurations cross in both\n{int(big.sum())} shift by more than {tol:.2f}",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


def fig_s5_reading_break_even(curves: pd.DataFrame, be: pd.DataFrame, spec: str = PRIMARY,
                              size: str = "claim_poor", noise: str = "medium") -> plt.Figure:
    """How to read a break-even: one self-report curve against all four comparators, with each
    crossing marked and dropped to the axis."""
    comps = comparator_levels(curves, spec)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, pattern in zip(axes, ["uniform", "concentrated"]):
        g = self_report_curve(curves, spec, pattern, size, noise)
        x, m = g["rate"].to_numpy(), g["exclusion_error_mean"].to_numpy()
        ax.plot(x, m, color=SR_BLUE, lw=2, label=f"Self-report ({noise} noise)")
        for k, (comp, st) in enumerate(ALL_COMP_STYLE.items()):
            if comp not in comps:
                continue
            ax.axhline(comps[comp], color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
            r = be[(be["spec"] == spec) & (be["pattern"] == pattern) & (be["size"] == size)
                   & (be["noise"] == noise) & (be["comparator"] == comp)]
            if len(r) and pd.notna(r["break_even_rate"].iloc[0]):
                b = float(r["break_even_rate"].iloc[0])
                ax.plot([b, b], [0, comps[comp]], color=st["color"], ls=":", lw=1)
                ax.plot(b, comps[comp], st["marker"], color=st["color"], ms=6)
                ax.text(b, 0.02 + 0.06 * k, f"{b:.2f}", color=st["color"], fontsize=8, ha="center",
                        va="bottom", bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))
        ax.set_title(PATTERN_TITLE[pattern], fontsize=9.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Share of households misreporting (claim to be poor)")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("Exclusion error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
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
    p.add_argument("--set", choices=["main", "supplementary", "all"], default="main",
                   help="which figures to write (default: main)")
    a = p.parse_args(argv)
    written: list[Path] = []
    if a.set in ("main", "all"):
        curves = pd.read_csv(a.tables / "sweep_curves.csv", keep_default_na=True)
        be = pd.read_csv(a.tables / "break_even.csv")
        for col in ["pattern", "size", "noise"]:
            curves[col] = curves[col].fillna("")
        written += save(fig_sweep(curves), "fig_sweep_primary", a.out)
        written += save(fig_break_even_by_coverage(be), "fig_break_even_by_coverage", a.out)
    if a.set in ("supplementary", "all"):
        curves = pd.read_csv(a.tables / "sweep_curves.csv", keep_default_na=True)
        for col in ["pattern", "size", "noise"]:
            curves[col] = curves[col].fillna("")
        be = pd.read_csv(a.tables / "break_even.csv")
        be_phone = pd.read_csv(a.tables / "break_even_phone.csv")
        ce = pd.read_csv(a.tables / "channel_evaluation.csv")
        written += save(fig_s1_starting_points(ce, be), "fig_s1_starting_points", a.out)
        written += save(fig_s2_break_even_primary(be), "fig_s2_break_even_primary", a.out)
        written += save(fig_s3_boosted_vs_linear(be), "fig_s3_boosted_vs_linear", a.out)
        written += save(fig_s4_phone_sensitivity(be, be_phone), "fig_s4_phone_sensitivity", a.out)
        written += save(fig_s5_reading_break_even(curves, be), "fig_s5_reading_break_even", a.out)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
