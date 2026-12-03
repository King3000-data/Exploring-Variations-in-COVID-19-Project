"""Run the full analysis: python -m covid_mortality.pipeline"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import analysis, data, plots

ROOT = Path(__file__).resolve().parents[2]


def run(path: Path = data.SNAPSHOT, fig_dir: Path = ROOT / "figures", out_dir: Path = ROOT / "output") -> pd.DataFrame:
    df = data.load(path)
    states = data.by_state(df)
    nat = data.national(df)

    results = analysis.run_all(states)
    summary = analysis.national_summary(nat)

    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "hypothesis_tests.csv", index=False)
    summary["by_age"].to_csv(out_dir / "deaths_by_age.csv")
    summary["condition_share"].to_csv(out_dir / "condition_share.csv")

    plots.deaths_by_age(summary["by_age"], fig_dir)
    plots.year_age_heatmap(summary["by_year_age"], fig_dir)
    plots.condition_share(summary["condition_share"], fig_dir)

    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(f"Total U.S. COVID-19 deaths 2020-2022: {summary['total']:,.0f}\n")
        print(results.to_string(index=False))
        print("\nTop contributing conditions:")
        print((summary["condition_share"].head(8) * 100).round(1).to_string())
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh", action="store_true", help="Download the latest CDC release first")
    args = p.parse_args()
    if args.refresh:
        data.refresh()
    run()


if __name__ == "__main__":
    main()
