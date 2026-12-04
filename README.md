# Exploring Variations in U.S. COVID-19 Mortality

[![CI](https://github.com/King3000-data/Exploring-Variations-in-COVID-19-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/King3000-data/Exploring-Variations-in-COVID-19-Project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![SciPy](https://img.shields.io/badge/SciPy-hypothesis%20testing-8caae6)

**How did COVID-19 mortality vary by age, by year, and by the other conditions listed on the death certificate?** This project tests three hypotheses on the CDC/NCHS record of 1.09 million U.S. COVID-19 deaths from 2020 to 2022 and turns counts into risk with U.S. Census population estimates.

![COVID-19 deaths by age: share of deaths and death rate](figures/deaths-by-age.png)

## Key findings

1. **Age is the dominant risk factor, by three orders of magnitude.** From 2020 to 2022, people 85 and older died of COVID-19 at **1,527 per 100,000 per year**, about **1,170 times** the rate for people under 25 (1.3 per 100,000). The rate rises 2 to 2.7 times with each decade of age. People 65 and older were 17% of the population but **75%** of deaths.
2. **2021 was the deadliest year for every age group under 85.** For people 85+, 2020 was worse (1,943 vs 1,501 per 100,000). Deaths then fell in 2022 in **50 of 52** jurisdictions, a median drop of 40%.
3. **Pneumonia is the leading companion condition.** Influenza and pneumonia appear on **47%** of COVID-19 death certificates, five times the share for chronic lower respiratory disease (9%). The next most common are respiratory failure (38%), hypertension (19%) and diabetes (15%).

![COVID-19 deaths per 100,000 by age and year](figures/year-age-heatmap.png)

## Hypothesis tests

| Hypothesis | Test | Statistic | p-value | Effect size | n |
| --- | --- | ---: | ---: | --- | ---: |
| H1: deaths rise with age | Page's L trend test, blocked by state-year | L = 31,541 | 1.0e-219 | trend correlation 0.96 | 156 state-years |
| H1: deaths differ by age (omnibus) | Friedman, blocked by state-year | χ² = 1,031 | 2.2e-218 | Kendall's W = 0.94 | 156 state-years |
| H2: influenza and pneumonia is more common than CLRD | Wilcoxon signed-rank, one-sided, paired by state-year | W = 12,090 | 1.7e-27 | median ratio 4.1×, higher in 155 of 156 | 156 state-years |
| H3: deaths differ across 2020–2022 | Friedman, paired by state | χ² = 56.6 | 5.2e-13 | Kendall's W = 0.54 | 52 jurisdictions |

All three hypotheses are supported. The one state-year where influenza and pneumonia did not outnumber CLRD is Vermont in 2020, a tie (30 and 30).

**Follow-up comparisons (Holm-corrected).** Within each state-year, every age group up to 75–84 had more deaths than the next-younger group (all p < 1e-15). The exception is 85+ vs 75–84 (more deaths in only 85 of 156 state-years, p = 0.37), which is a population effect: there are 2.7 times as many people aged 75–84 as 85+, and the 85+ group's death *rate* is 2.7 times higher. Between years, deaths rose from 2020 to 2021 in 37 of 52 jurisdictions (median +34%, p = 0.002) and fell from 2021 to 2022 in 50 of 52 (median −40%, p = 2.5e-9).

### Method

- **Counts vs. risk.** Raw counts show where deaths happened, but they also reflect how many people are in each group. The death rates divide national deaths by U.S. Census Bureau resident population estimates (July 1 of each year), so they measure risk. The rate figure's 95% confidence intervals are too narrow to see at this sample size.
- **Why these tests.** Death counts are right-skewed and scale with state population, so every test is rank-based and compares each state only with itself (blocked or paired designs). That controls for state size without needing state population data. Age has a natural order, so Page's L test checks the specific claim "deaths rise with age" rather than just "groups differ". Pairwise follow-ups use Holm's correction for multiple comparisons.
- **Suppressed counts.** NCHS hides counts from 1 to 9 (33% of under-25 cells, under 1% of cells for ages 45+). A hidden count is always smaller than any reported one, so for ranking it is filled with 5. This keeps all 156 state-years in the test. Dropping those cells instead would leave only the larger young-age counts and bias the comparison.
- **Data handling.** Only the yearly rows are used, because the monthly and cumulative rows repeat the same deaths. The national "United States" row is used for totals and rates but kept out of the tests, so deaths aren't counted twice. New York City is merged into New York State. The 52 jurisdictions are the 50 states, the District of Columbia and Puerto Rico. 2023 covers January to June only, so it appears in the heatmap (not annualized) but not in the year test. The 23 deaths with no recorded age are in the total but not in the age analysis.
- **Limits.** These are provisional counts from the 2023-06-25 release. Rates are crude within each age band and national only; state rates by age would need state population by age. A condition on the certificate shows it was present, not that it caused the death.

![Conditions listed on COVID-19 death certificates](figures/contributing-conditions.png)

## Report

A four-page write-up with every chart, the test results and the method: [reports/covid-mortality-report.pdf](reports/covid-mortality-report.pdf). There is also an [interactive version](https://portfolio-jk-xi.vercel.app/projects/covid) on my portfolio.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m covid_mortality.pipeline            # uses the bundled 2023-06-25 snapshot
PYTHONPATH=src python -m covid_mortality.pipeline --refresh  # downloads the latest CDC release first
```

Outputs go to `output/` (test table, follow-up comparisons, death rates by age and year, condition shares) and `figures/`. Add `--export-json covid.json` to also write every number shown on the [interactive project page](https://portfolio-jk-xi.vercel.app/projects/covid).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build a synthetic dataset with known age, year and condition effects. They check that comma-formatted counts parse correctly, that aggregate and monthly rows are excluded, that NYC is merged into New York, that suppressed cells rank below reported ones without dropping any state-year, that rates use the population denominator, that the Holm correction is right, that the bundled population file matches the Census total, and that each test detects its built-in effect. CI runs them on Python 3.11 and 3.13.

## Project structure

```
src/covid_mortality/
  data.py       load, clean, de-duplicate jurisdictions, refresh from CDC
  analysis.py   H1–H3 tests, effect sizes, Holm-corrected follow-ups, death rates
  plots.py      README figures
  export.py     JSON export for the portfolio page
  pipeline.py   end-to-end CLI
data/           yearly extract of the 2023-06-25 CDC release (370 KB, gzip)
                and Census population by age group, 2020–2023
tests/          pytest suite (synthetic data)
reports/        PDF report and its HTML source
```

## Data

National Center for Health Statistics, [*Conditions Contributing to COVID-19 Deaths, by State and Age, Provisional 2020–2023*](https://data.cdc.gov/d/hk9y-quqm). Public domain (U.S. Government work). The counts are provisional and may differ from later releases.

U.S. Census Bureau, [*Annual Estimates of the Resident Population by Single Year of Age and Sex for the United States: April 1, 2020 to July 1, 2025* (NC-EST2025-AGESEX-RES)](https://www.census.gov/data/datasets/time-series/demo/popest/2020s-national-detail.html), summed into the NCHS age groups. Public domain.

## Author

**Jared King**: [portfolio](https://portfolio-jk-xi.vercel.app) · [LinkedIn](https://www.linkedin.com/in/jarednking/)
