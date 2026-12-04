"""Run the full analysis: python -m covid_mortality.pipeline"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import analysis, data, export, plots

ROOT = Path(__file__).resolve().parents[2]


def run(
    path: Path = data.SNAPSHOT,
    fig_dir: Path = ROOT / "figures",
    out_dir: Path = ROOT / "output",
    export_json: Path | None = None,
) -> pd.DataFrame:
    df = data.load(path)
    states = data.by_state(df)
    nat = data.national(df)
    pop = data.load_population()

    results = analysis.run_all(states)
    age_post = analysis.age_posthoc(states)
    year_post = analysis.year_posthoc(states)
    summary = analysis.national_summary(nat)
    rates = analysis.age_rates(nat, pop)
    rates_year = analysis.rates_by_year(nat, pop)

    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "hypothesis_tests.csv", index=False)
    age_post.to_csv(out_dir / "age_posthoc.csv", index=False)
    year_post.to_csv(out_dir / "year_posthoc.csv", index=False)
    rates.to_csv(out_dir / "death_rates_by_age.csv")
    rates_year.to_csv(out_dir / "death_rates_by_age_year.csv")
    summary["condition_share"].to_csv(out_dir / "condition_share.csv")

    plots.age_risk(rates, fig_dir)
    plots.rate_heatmap(rates_year, fig_dir)
    plots.condition_share(summary["condition_share"], fig_dir)

    if export_json:
        export.write(export.build(states, nat, pop), export_json)
        print(f"Wrote {export_json}\n")

    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(f"Total U.S. COVID-19 deaths 2020-2022: {summary['total']:,.0f}\n")
        print(results.to_string(index=False))
        print("\nAge groups vs next-younger group:\n" + age_post.to_string(index=False))
        print("\nYear comparisons:\n" + year_post.to_string(index=False))
        print("\nDeaths per 100,000 person-years, 2020-2022:")
        print(rates[["Deaths", "Rate", "RateRatio", "ShareOfDeaths"]].round(3).to_string())
        print("\nDeaths per 100,000 by year:\n" + rates_year.round(1).to_string())
        print("\nTop contributing conditions (% of COVID-19 deaths):")
        print((summary["condition_share"].head(10) * 100).round(1).to_string())
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh", action="store_true", help="Download the latest CDC release first")
    p.add_argument(
        "--export-json", type=Path, help="Also write every result the portfolio page shows to this JSON file"
    )
    args = p.parse_args()
    if args.refresh:
        data.refresh()
    run(export_json=args.export_json)


if __name__ == "__main__":
    main()
