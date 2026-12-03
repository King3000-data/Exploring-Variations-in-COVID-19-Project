import gzip

import numpy as np
import pandas as pd
import pytest

from covid_mortality import analysis, data

STATES = [f"State {i}" for i in range(12)]


def _raw_rows():
    rng = np.random.default_rng(1)
    rows = []
    for year in [2020, 2021, 2022, 2023]:
        for state in [*STATES, "United States", "New York City"]:
            for cond in [analysis.COVID, analysis.FLU, analysis.CLRD]:
                for i, age in enumerate([*data.AGE_ORDER, "All Ages"]):
                    base = 10 * (i + 1) ** 2 if age != "All Ages" else 2000
                    base *= {2020: 1.0, 2021: 1.6, 2022: 0.7, 2023: 0.2}[year]
                    base *= {analysis.COVID: 1.0, analysis.FLU: 0.5, analysis.CLRD: 0.1}[cond]
                    n = int(base * rng.uniform(0.8, 1.2)) + 10
                    rows.append(
                        {
                            "Data As Of": "06/25/2023",
                            "Group": "By Year",
                            "Year": f"{year:,}",
                            "State": state,
                            "Condition Group": "x",
                            "Condition": cond,
                            "Age Group": age,
                            "COVID-19 Deaths": f"{n:,}",
                            "Number of Mentions": f"{n + 3:,}",
                            "Flag": None,
                        }
                    )
    rows.append({**rows[0], "Group": "By Month"})  # must be ignored
    return pd.DataFrame(rows)


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "snap.csv.gz"
    with gzip.open(path, "wt") as fh:
        _raw_rows().to_csv(fh, index=False)
    return path


def test_load_parses_numbers_with_commas(snapshot):
    df = data.load(snapshot)
    assert set(df["Year"].dropna().unique()) == {2020, 2021, 2022, 2023}
    assert df["CovidDeaths"].dtype.kind == "f"
    assert (df["CovidDeaths"] > 0).all()


def test_by_state_drops_aggregate_and_merges_nyc(snapshot):
    df = data.load(snapshot)
    st = data.by_state(df)
    assert "United States" not in set(st["State"])
    assert "New York City" not in set(st["State"])
    ny = st[(st["State"] == "New York") & (st["Year"] == 2020) & (st["Condition"] == analysis.COVID)]
    assert len(ny) == len(data.AGE_ORDER) + 1  # one row per age group, NYC folded in


def test_hypotheses_detect_built_in_effects(snapshot):
    st = data.by_state(data.load(snapshot))
    kw, an = analysis.test_age(st)
    assert kw.p_value < 1e-6 and an.p_value < 1e-6
    cond = analysis.test_conditions(st)
    assert cond.p_value < 0.01
    years = analysis.test_years(st)
    assert years.p_value < 0.01
    table = analysis.run_all(st)
    assert list(table["Hypothesis"]) == [
        "H1 Age group",
        "H1 Age group",
        "H2 Flu/pneumonia vs CLRD",
        "H3 Year (2020-2022)",
    ]


def test_national_summary_excludes_partial_year(snapshot):
    nat = data.national(data.load(snapshot))
    summary = analysis.national_summary(nat)
    assert list(summary["by_age"].index) == data.AGE_ORDER
    assert 2023 in summary["by_year_age"].columns
    assert summary["condition_share"].index[0] == analysis.FLU


def test_snapshot_shipped_with_repo_loads():
    df = data.load()
    assert len(df) > 40_000
    assert df["Year"].max() == 2023
