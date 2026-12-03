"""Three hypothesis tests on COVID-19 mortality.

H1  COVID-19 deaths differ across age groups.
H2  Influenza and pneumonia is a more common contributing condition than chronic lower respiratory disease.
H3  COVID-19 deaths differ across the full pandemic years 2020-2022.

Death counts are right-skewed and vary hugely by state population, so each test uses a
rank-based method (robust to skew and outliers) and reports an effect size. One-way ANOVA
on log counts is reported next to H1 for comparison with the original 2023 analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .data import AGE_ORDER

FULL_YEARS = [2020, 2021, 2022]
COVID = "COVID-19"
FLU = "Influenza and pneumonia"
CLRD = "Chronic lower respiratory diseases"


@dataclass
class TestResult:
    hypothesis: str
    test: str
    statistic: float
    p_value: float
    effect: str
    n: int

    def row(self) -> dict:
        return {
            "Hypothesis": self.hypothesis,
            "Test": self.test,
            "Statistic": round(self.statistic, 2),
            "p-value": f"{self.p_value:.1e}" if self.p_value >= 1e-300 else "< 1e-300",
            "Effect size": self.effect,
            "n": self.n,
        }


def _covid_rows(state_df: pd.DataFrame) -> pd.DataFrame:
    return state_df[(state_df["Condition"] == COVID) & state_df["AgeGroup"].isin(AGE_ORDER)]


def test_age(state_df: pd.DataFrame) -> tuple[TestResult, TestResult]:
    d = _covid_rows(state_df).dropna(subset=["CovidDeaths"])
    d = d[d["Year"].isin(FULL_YEARS)]
    groups = [d.loc[d["AgeGroup"] == a, "CovidDeaths"].to_numpy() for a in AGE_ORDER]
    h, p = stats.kruskal(*groups)
    n, k = len(d), len(groups)
    eps2 = (h - k + 1) / (n - k)  # epsilon-squared for Kruskal-Wallis
    kw = TestResult("H1 Age group", "Kruskal-Wallis", h, p, f"ε² = {eps2:.2f}", n)

    logs = [np.log1p(g) for g in groups]
    f, p_f = stats.f_oneway(*logs)
    grand = np.concatenate(logs)
    ss_between = sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in logs)
    ss_total = ((grand - grand.mean()) ** 2).sum()
    an = TestResult("H1 Age group", "One-way ANOVA (log counts)", f, p_f, f"η² = {ss_between / ss_total:.2f}", n)
    return kw, an


def test_conditions(state_df: pd.DataFrame) -> TestResult:
    d = state_df[(state_df["AgeGroup"] == "All Ages") & state_df["Year"].isin(FULL_YEARS)]
    wide = d.pivot_table(index=["State", "Year"], columns="Condition", values="Mentions").dropna(subset=[FLU, CLRD])
    w, p = stats.wilcoxon(wide[FLU], wide[CLRD])
    ratio = (wide[FLU] / wide[CLRD]).median()
    return TestResult(
        "H2 Flu/pneumonia vs CLRD",
        "Wilcoxon signed-rank (paired by state-year)",
        w,
        p,
        f"median ratio = {ratio:.1f}×",
        len(wide),
    )


def test_years(state_df: pd.DataFrame) -> TestResult:
    d = _covid_rows(state_df)
    d = d[(d["AgeGroup"].isin(AGE_ORDER)) & d["Year"].isin(FULL_YEARS)]
    tot = d.groupby(["State", "Year"])["CovidDeaths"].sum(min_count=1).unstack("Year").dropna()
    chi2, p = stats.friedmanchisquare(*[tot[y] for y in FULL_YEARS])
    w = chi2 / (len(tot) * (len(FULL_YEARS) - 1))  # Kendall's W
    return TestResult("H3 Year (2020-2022)", "Friedman (paired by state)", chi2, p, f"Kendall's W = {w:.2f}", len(tot))


def run_all(state_df: pd.DataFrame) -> pd.DataFrame:
    kw, an = test_age(state_df)
    results = [kw, an, test_conditions(state_df), test_years(state_df)]
    return pd.DataFrame([r.row() for r in results])


def national_summary(nat: pd.DataFrame) -> dict[str, pd.DataFrame]:
    covid = nat[(nat["Condition"] == COVID) & nat["AgeGroup"].isin(AGE_ORDER)]
    by_age = covid[covid["Year"].isin(FULL_YEARS)].groupby("AgeGroup")["CovidDeaths"].sum().reindex(AGE_ORDER)
    by_year_age = covid.pivot_table(index="AgeGroup", columns="Year", values="CovidDeaths", aggfunc="sum").reindex(
        AGE_ORDER
    )

    all_ages = nat[(nat["AgeGroup"] == "All Ages") & nat["Year"].isin(FULL_YEARS)]
    total_covid = all_ages.loc[all_ages["Condition"] == COVID, "CovidDeaths"].sum()
    cond = (
        all_ages[~all_ages["Condition"].isin([COVID, "All other conditions and causes (residual)"])]
        .groupby("Condition")["CovidDeaths"]
        .sum()
        .sort_values(ascending=False)
    )
    cond_share = (cond / total_covid).rename("Share of COVID-19 deaths")
    return {"by_age": by_age, "by_year_age": by_year_age, "condition_share": cond_share, "total": total_covid}
