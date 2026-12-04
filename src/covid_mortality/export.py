"""Export every number the portfolio's interactive COVID page shows, straight from the analysis.

python -m covid_mortality.pipeline --export-json path/to/covid.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from . import analysis
from .data import AGE_ORDER


def _r(x, nd=2):
    x = float(x)
    return None if math.isnan(x) else round(x, nd)


def _test(t: analysis.TestResult) -> dict:
    return {
        "hypothesis": t.hypothesis,
        "test": t.test,
        "statistic": _r(t.statistic, 2),
        "p": float(f"{t.p_value:.3g}"),
        "effect": t.effect,
        "n": t.n,
    }


def build(states: pd.DataFrame, nat: pd.DataFrame, pop: pd.DataFrame) -> dict:
    trend, omnibus = analysis.test_age(states)
    tests = [trend, omnibus, analysis.test_conditions(states), analysis.test_years(states)]
    summary = analysis.national_summary(nat)
    rates = analysis.age_rates(nat, pop)
    rates_year = analysis.rates_by_year(nat, pop)

    covid = states[(states["Condition"] == analysis.COVID)]
    totals = covid[covid["AgeGroup"] == "All Ages"].pivot_table(index="State", columns="Year", values="CovidDeaths")
    by_age = (
        covid[covid["AgeGroup"].isin(AGE_ORDER) & covid["Year"].isin(analysis.FULL_YEARS)]
        .pivot_table(index="State", columns="AgeGroup", values="CovidDeaths", aggfunc="sum")
        .reindex(columns=AGE_ORDER)
    )
    suppressed = (
        covid[covid["AgeGroup"].isin(AGE_ORDER) & covid["Year"].isin(analysis.FULL_YEARS)]
        .assign(s=lambda d: d["CovidDeaths"].isna())
        .pivot_table(index="State", columns="AgeGroup", values="s", aggfunc="sum")
        .reindex(columns=AGE_ORDER)
    )
    state_rows = []
    for st in totals.index:
        state_rows.append(
            {
                "state": st,
                "byYear": {str(int(y)): _r(totals.loc[st, y], 0) for y in totals.columns},
                "byAge": [_r(v, 0) for v in by_age.loc[st].fillna(0)],
                "suppressedCells": [int(v) for v in suppressed.loc[st].fillna(0)],
            }
        )

    return {
        "source": "King3000-data/Exploring-Variations-in-COVID-19-Project, python -m covid_mortality.pipeline",
        "dataRelease": "2023-06-25",
        "totalDeaths2020to2022": int(summary["total"]),
        "ages": AGE_ORDER,
        "rates": [
            {
                "age": a,
                "deaths": int(r.Deaths),
                "personYears": int(r.PersonYears),
                "rate": _r(r.Rate, 3),
                "low": _r(r.RateLow, 3),
                "high": _r(r.RateHigh, 3),
                "ratio": _r(r.RateRatio, 1),
                "share": _r(r.ShareOfDeaths, 4),
            }
            for a, r in rates.iterrows()
        ],
        "ratesByYear": {
            "years": [int(y) for y in rates_year.columns],
            "partialYear": 2023,
            "values": [[_r(v, 2) for v in row] for row in rates_year.to_numpy()],
        },
        "deathsByYearAge": {
            "years": [int(y) for y in summary["by_year_age"].columns],
            "values": [[_r(v, 0) for v in row] for row in summary["by_year_age"].to_numpy()],
        },
        "population": {str(int(y)): [int(v) for v in pop[y]] for y in pop.columns},
        "tests": [_test(t) for t in tests],
        "agePosthoc": analysis.age_posthoc(states).to_dict(orient="records"),
        "yearPosthoc": analysis.year_posthoc(states).to_dict(orient="records"),
        "conditions": [{"condition": c, "share": _r(v, 4)} for c, v in summary["condition_share"].items()],
        "states": state_rows,
    }


def write(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return path
