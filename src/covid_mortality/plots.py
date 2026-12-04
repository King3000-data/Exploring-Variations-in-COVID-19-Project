"""README figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def _save(fig, out: Path, name: str, note: str | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    path = out / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def age_risk(rates: pd.DataFrame, out: Path) -> Path:
    """Two panels: where deaths happened (share) and how risky each age was (rate, log scale)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6))
    ages = rates.index.tolist()
    x = np.arange(len(ages))

    share = rates["ShareOfDeaths"] * 100
    bars = a.bar(x, share, color=BLUE, width=0.62)
    a.bar_label(bars, labels=[f"{s:.0f}%" if s >= 1 else f"{s:.1f}%" for s in share], padding=3, fontsize=11)
    a.set_title("Share of all COVID-19 deaths")
    a.set_ylabel("% of deaths, 2020–2022")
    a.set_ylim(0, share.max() * 1.18)

    bars = b.bar(x, rates["Rate"], color=BLUE, width=0.62)
    b.errorbar(
        x,
        rates["Rate"],
        yerr=[rates["Rate"] - rates["RateLow"], rates["RateHigh"] - rates["Rate"]],
        fmt="none",
        ecolor=TEXT,
        elinewidth=1,
        capsize=0,
    )
    b.set_yscale("log")
    b.bar_label(bars, labels=[f"{r:,.0f}" if r >= 10 else f"{r:.1f}" for r in rates["Rate"]], padding=3, fontsize=11)
    b.set_title("Deaths per 100,000 people per year (log scale)")
    b.set_ylabel("Deaths per 100,000 person-years")
    b.set_ylim(0.5, rates["Rate"].max() * 3)
    b.text(
        0.03,
        0.95,
        f"People 85+ died at {rates['RateRatio'].iloc[-1]:,.0f}×\nthe rate of people under 25",
        transform=b.transAxes,
        fontsize=11.5,
        va="top",
        color=TEXT,
    )

    for ax in (a, b):
        ax.set_xticks(x, ages)
        ax.set_xlabel("Age group")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    return _save(
        fig,
        out,
        "deaths-by-age.png",
        "Source: NCHS provisional COVID-19 deaths (2023-06-25 release); U.S. Census Bureau Vintage 2025 population "
        "estimates. 95% confidence intervals are narrower than the bar tops.",
    )


def rate_heatmap(rates_year: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6.4))
    data = rates_year.copy()
    labels = [str(c) + ("*" if c == 2023 else "") for c in data.columns]
    norm = LogNorm(vmin=max(data.min().min(), 0.1), vmax=data.max().max())
    im = ax.imshow(data.to_numpy(), cmap=SEQUENTIAL, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        dark = norm(v) > 0.62
        ax.text(
            j,
            i,
            f"{v:,.0f}" if v >= 10 else f"{v:.1f}",
            ha="center",
            va="center",
            fontsize=12,
            color="white" if dark else TEXT,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(data.index)), data.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("COVID-19 deaths per 100,000 people, by age and year")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Deaths per 100,000 (log scale)", color=MUTED)
    cbar.outline.set_visible(False)
    return _save(fig, out, "year-age-heatmap.png", "*2023 covers January–June only and is not annualized.")


def condition_share(share: pd.Series, out: Path, top: int = 12) -> Path:
    s = (share.head(top) * 100).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = [BLUE if c == "Influenza and pneumonia" else BLUE_LIGHT for c in s.index]
    bars = ax.barh(s.index, s.values, color=colors, height=0.62)
    ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=11)
    ax.set_title("Other conditions listed on COVID-19 death certificates")
    ax.set_xlabel("% of COVID-19 deaths that list the condition, 2020–2022")
    ax.set_xlim(0, s.max() * 1.12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    return _save(
        fig,
        out,
        "contributing-conditions.png",
        "A certificate can list several conditions, so shares add up to more than 100%.",
    )
