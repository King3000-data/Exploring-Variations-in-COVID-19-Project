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
    trend, omnibus = analysis.test_age(st)
    assert trend.p_value < 1e-6 and omnibus.p_value < 1e-6
    cond = analysis.test_conditions(st)
    assert cond.p_value < 0.01
    years = analysis.test_years(st)
    assert years.p_value < 0.01
    table = analysis.run_all(st)
    assert list(table["Hypothesis"]) == [
        "H1 Deaths rise with age",
        "H1 Deaths differ by age",
        "H2 Flu/pneumonia > CLRD",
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


def test_suppressed_cells_are_ranked_below_reported_ones(snapshot):
    df = data.load(snapshot)
    young = (df["AgeGroup"] == "0-24") & (df["State"] == "State 0") & (df["Condition"] == analysis.COVID)
    df.loc[young, ["CovidDeaths", "Suppressed"]] = [np.nan, True]
    blocks = analysis.age_blocks(data.by_state(df))
    assert blocks.loc[("State 0", 2021), "0-24"] == analysis.SUPPRESSED_FILL
    assert len(blocks) == (len(STATES) + 1) * 3  # no state-year dropped (NYC becomes New York)


def test_holm_adjustment():
    adj = analysis.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_age_rates_use_population_denominator(snapshot):
    nat = data.national(data.load(snapshot))
    pop = pd.DataFrame({y: [1_000_000] * len(data.AGE_ORDER) for y in [2020, 2021, 2022, 2023]}, index=data.AGE_ORDER)
    rates = analysis.age_rates(nat, pop)
    expected = rates["Deaths"] / 3_000_000 * 1e5
    assert rates["Rate"].to_numpy() == pytest.approx(expected.to_numpy())
    assert rates["RateRatio"].iloc[0] == 1
    assert rates["ShareOfDeaths"].sum() == pytest.approx(1)
    assert (rates["RateLow"] < rates["Rate"]).all() and (rates["Rate"] < rates["RateHigh"]).all()


def test_year_posthoc_counts_states(snapshot):
    post = analysis.year_posthoc(data.by_state(data.load(snapshot)))
    assert list(post["Comparison"]) == ["2020 vs 2021", "2021 vs 2022", "2020 vs 2022"]
    assert post.loc[0, "States higher in later year"].endswith(f"/{len(STATES) + 1}")  # + New York (from NYC)


def test_population_file_matches_census_total():
    pop = data.load_population()
    assert list(pop.index) == data.AGE_ORDER
    # Census Vintage 2025, U.S. resident population on July 1, 2021 (all ages, both sexes)
    assert pop[2021].sum() == 332_100_166


def test_export_matches_analysis(snapshot, tmp_path):
    from covid_mortality import export

    df = data.load(snapshot)
    pop = pd.DataFrame({y: [1_000_000] * len(data.AGE_ORDER) for y in [2020, 2021, 2022, 2023]}, index=data.AGE_ORDER)
    payload = export.build(data.by_state(df), data.national(df), pop)
    export.write(payload, tmp_path / "covid.json")
    rates = analysis.age_rates(data.national(df), pop)
    assert [r["deaths"] for r in payload["rates"]] == rates["Deaths"].astype(int).tolist()
    assert len(payload["tests"]) == 4
    assert len(payload["states"]) == len(STATES) + 1
    assert all(len(s["byAge"]) == len(data.AGE_ORDER) for s in payload["states"])
