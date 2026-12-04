"""Hypothesis tests and summaries for U.S. COVID-19 mortality.

H1  COVID-19 deaths rise with age.
H2  Influenza and pneumonia is a more common contributing condition than chronic lower respiratory disease.
H3  COVID-19 deaths differ across the full pandemic years 2020-2022.

Design choices
--------------
* Death counts are right-skewed and scale with state population, so every test is rank-based
  and blocked on the state (or state-year). Each state is compared only with itself, which
  removes population size from the comparison without needing state population data.
* NCHS suppresses counts from 1 to 9. A suppressed cell is always smaller than any reported
  cell (10 or more), so for ranking it can be filled with 5 without changing any comparison
  between a suppressed and a reported cell. That keeps every state-year in the test instead of
  dropping the small cells, which would bias the youngest age groups upward.
* Counts answer "where did deaths happen". Risk needs a denominator, so `age_rates` divides
  national deaths by Census population estimates for each age group and year.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import stats

from .data import AGE_ORDER

FULL_YEARS = [2020, 2021, 2022]
COVID = "COVID-19"
FLU = "Influenza and pneumonia"
CLRD = "Chronic lower respiratory diseases"
RESIDUAL = "All other conditions and causes (residual)"
SUPPRESSED_FILL = 5.0  # midpoint of the suppressed range 1-9, used for ranking only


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


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def _covid_rows(state_df: pd.DataFrame) -> pd.DataFrame:
    d = state_df[(state_df["Condition"] == COVID) & state_df["AgeGroup"].isin(AGE_ORDER)]
    return d[d["Year"].isin(FULL_YEARS)]


def age_blocks(state_df: pd.DataFrame) -> pd.DataFrame:
    """State-year x age-group table of COVID-19 deaths, suppressed cells filled for ranking."""
    d = _covid_rows(state_df)
    wide = d.pivot_table(
        index=["State", "Year"], columns="AgeGroup", values="CovidDeaths", aggfunc="first", dropna=False
    )
    return wide.reindex(columns=AGE_ORDER).fillna(SUPPRESSED_FILL)


def test_age(state_df: pd.DataFrame) -> tuple[TestResult, TestResult]:
    """Page's L test for an increasing trend with age, plus the Friedman omnibus, blocked by state-year."""
    blocks = age_blocks(state_df)
    k = blocks.shape[1]
    page = stats.page_trend_test(blocks.to_numpy(), ranked=False)
    # Page's L rescaled to a rank correlation between age order and within-block rank (1 = perfectly ordered).
    n = len(blocks)
    l_min = n * sum(i * (k + 1 - i) for i in range(1, k + 1))
    l_max = n * sum(i * i for i in range(1, k + 1))
    rho = 2 * (page.statistic - l_min) / (l_max - l_min) - 1
    trend = TestResult(
        "H1 Deaths rise with age",
        "Page's L trend test (blocked by state-year)",
        page.statistic,
        page.pvalue,
        f"rank correlation = {rho:.2f}",
        n,
    )
    chi2, p = stats.friedmanchisquare(*[blocks[a] for a in AGE_ORDER])
    w = chi2 / (n * (k - 1))
    omnibus = TestResult(
        "H1 Deaths differ by age", "Friedman (blocked by state-year)", chi2, p, f"Kendall's W = {w:.2f}", n
    )
    return trend, omnibus


def test_conditions(state_df: pd.DataFrame) -> TestResult:
    d = state_df[(state_df["AgeGroup"] == "All Ages") & state_df["Year"].isin(FULL_YEARS)]
    wide = d.pivot_table(index=["State", "Year"], columns="Condition", values="Mentions").dropna(subset=[FLU, CLRD])
    w, p = stats.wilcoxon(wide[FLU], wide[CLRD], alternative="greater")
    ratio = (wide[FLU] / wide[CLRD]).median()
    wins = int((wide[FLU] > wide[CLRD]).sum())
    return TestResult(
        "H2 Flu/pneumonia > CLRD",
        "Wilcoxon signed-rank, one-sided (paired by state-year)",
        w,
        p,
        f"median ratio = {ratio:.1f}×; higher in {wins}/{len(wide)}",
        len(wide),
    )


def state_year_totals(state_df: pd.DataFrame) -> pd.DataFrame:
    """State x year COVID-19 deaths (all ages), 2020-2022."""
    d = state_df[(state_df["Condition"] == COVID) & (state_df["AgeGroup"] == "All Ages")]
    d = d[d["Year"].isin(FULL_YEARS)]
    return d.pivot_table(index="State", columns="Year", values="CovidDeaths").dropna()


def test_years(state_df: pd.DataFrame) -> TestResult:
    tot = state_year_totals(state_df)
    chi2, p = stats.friedmanchisquare(*[tot[y] for y in FULL_YEARS])
    w = chi2 / (len(tot) * (len(FULL_YEARS) - 1))  # Kendall's W
    return TestResult("H3 Year (2020-2022)", "Friedman (paired by state)", chi2, p, f"Kendall's W = {w:.2f}", len(tot))


def year_posthoc(state_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Wilcoxon tests between years, Holm-adjusted, with the number of states that went up."""
    tot = state_year_totals(state_df)
    pairs = [(2020, 2021), (2021, 2022), (2020, 2022)]
    rows = []
    for a, b in pairs:
        _, p = stats.wilcoxon(tot[a], tot[b])
        rows.append(
            {
                "Comparison": f"{a} vs {b}",
                "Median change": f"{(tot[b] / tot[a] - 1).median():+.0%}",
                "States higher in later year": f"{int((tot[b] > tot[a]).sum())}/{len(tot)}",
                "p": p,
            }
        )
    out = pd.DataFrame(rows)
    out["p (Holm)"] = [f"{x:.1e}" for x in holm(out.pop("p"))]
    return out


def age_posthoc(state_df: pd.DataFrame) -> pd.DataFrame:
    """Each age group vs the next-younger one: share of state-years where the older group had more deaths."""
    blocks = age_blocks(state_df)
    rows, ps = [], []
    for young, old in pairwise(AGE_ORDER):
        diff = blocks[old] - blocks[young]
        ps.append(stats.wilcoxon(blocks[old], blocks[young]).pvalue)
        rows.append({"Comparison": f"{old} vs {young}", "Older group higher": f"{int((diff > 0).sum())}/{len(diff)}"})
    out = pd.DataFrame(rows)
    out["p (Holm)"] = [f"{x:.1e}" for x in holm(ps)]
    return out


def run_all(state_df: pd.DataFrame) -> pd.DataFrame:
    trend, omnibus = test_age(state_df)
    results = [trend, omnibus, test_conditions(state_df), test_years(state_df)]
    return pd.DataFrame([r.row() for r in results])


def age_rates(nat: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Deaths per 100,000 people by age group, with 95% CIs (normal approximation to Poisson).

    Columns: Deaths, PersonYears, Rate, RateLow, RateHigh, RateRatio (vs. 0-24), ShareOfDeaths.
    Pools 2020-2022, so the rate is per 100,000 person-years.
    """
    covid = nat[(nat["Condition"] == COVID) & nat["AgeGroup"].isin(AGE_ORDER) & nat["Year"].isin(FULL_YEARS)]
    deaths = covid.groupby("AgeGroup")["CovidDeaths"].sum().reindex(AGE_ORDER)
    person_years = population[FULL_YEARS].sum(axis=1).reindex(AGE_ORDER)
    rate = deaths / person_years * 1e5
    half = 1.96 * np.sqrt(deaths) / person_years * 1e5
    out = pd.DataFrame(
        {
            "Deaths": deaths,
            "PersonYears": person_years,
            "Rate": rate,
            "RateLow": rate - half,
            "RateHigh": rate + half,
        }
    )
    out["RateRatio"] = out["Rate"] / out.loc[AGE_ORDER[0], "Rate"]
    out["ShareOfDeaths"] = out["Deaths"] / out["Deaths"].sum()
    out.index.name = "AgeGroup"
    return out


def rates_by_year(nat: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Deaths per 100,000 people, age group x year (2023 is January-June only, not annualized)."""
    covid = nat[(nat["Condition"] == COVID) & nat["AgeGroup"].isin(AGE_ORDER)]
    deaths = covid.pivot_table(index="AgeGroup", columns="Year", values="CovidDeaths", aggfunc="sum").reindex(AGE_ORDER)
    years = [y for y in deaths.columns if y in population.columns]
    return deaths[years] / population[years].reindex(AGE_ORDER) * 1e5


def national_summary(nat: pd.DataFrame) -> dict:
    covid = nat[(nat["Condition"] == COVID) & nat["AgeGroup"].isin(AGE_ORDER)]
    by_age = covid[covid["Year"].isin(FULL_YEARS)].groupby("AgeGroup")["CovidDeaths"].sum().reindex(AGE_ORDER)
    by_year_age = covid.pivot_table(index="AgeGroup", columns="Year", values="CovidDeaths", aggfunc="sum").reindex(
        AGE_ORDER
    )

    all_ages = nat[(nat["AgeGroup"] == "All Ages") & nat["Year"].isin(FULL_YEARS)]
    total_covid = all_ages.loc[all_ages["Condition"] == COVID, "CovidDeaths"].sum()
    cond = (
        all_ages[~all_ages["Condition"].isin([COVID, RESIDUAL])]
        .groupby("Condition")["CovidDeaths"]
        .sum()
        .sort_values(ascending=False)
    )
    cond_share = (cond / total_covid).rename("Share of COVID-19 deaths")
    return {"by_age": by_age, "by_year_age": by_year_age, "condition_share": cond_share, "total": total_covid}
