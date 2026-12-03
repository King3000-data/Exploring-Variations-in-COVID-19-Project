"""README figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def deaths_by_age(by_age: pd.Series, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    share = by_age / by_age.sum() * 100
    bars = ax.bar(by_age.index, by_age.values / 1000, color=sns.color_palette("rocket_r", len(by_age)))
    ax.bar_label(bars, labels=[f"{s:.0f}%" if s >= 1 else "<1%" for s in share], padding=3, fontsize=12)
    ax.set(title="U.S. COVID-19 deaths by age group, 2020–2022", xlabel="Age group", ylabel="Deaths (thousands)")
    return _save(fig, out, "deaths-by-age.png")


def year_age_heatmap(by_year_age: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    data = by_year_age / 1000
    data.columns = [str(c) + ("*" if c == 2023 else "") for c in data.columns]
    sns.heatmap(data, annot=True, fmt=".0f", cmap="rocket_r", cbar_kws={"label": "Deaths (thousands)"}, ax=ax)
    ax.set(title="COVID-19 deaths by age and year (thousands)", xlabel="Year  (*2023 = Jan–Jun only)", ylabel="")
    return _save(fig, out, "year-age-heatmap.png")


def condition_share(share: pd.Series, out: Path, top: int = 12) -> Path:
    s = share.head(top) * 100
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(x=s.values, y=s.index, ax=ax, color="#c0392b")
    ax.bar_label(ax.containers[0], fmt="%.0f%%", padding=3, fontsize=12)
    ax.set(
        title="Conditions listed on COVID-19 death certificates", xlabel="% of COVID-19 deaths, 2020–2022", ylabel=""
    )
    ax.set_xlim(0, s.max() * 1.15)
    return _save(fig, out, "contributing-conditions.png")
