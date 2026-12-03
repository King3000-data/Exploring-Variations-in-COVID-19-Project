# Exploring Variations in U.S. COVID-19 Mortality

[![CI](https://github.com/King3000-data/Exploring-Variations-in-COVID-19-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/King3000-data/Exploring-Variations-in-COVID-19-Project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![SciPy](https://img.shields.io/badge/SciPy-hypothesis%20testing-8caae6)
[![Tableau](https://img.shields.io/badge/Tableau-live%20dashboard-E97627)](https://public.tableau.com/views/ExploringVariationsinCOVID-19MortalityAnAnalysisofUnderlyingConditionsandAgeGroups/ExploringVariationsinCOVID-19MortalityAnAnalysisofUnderlyingConditionsandAgeGroups)

**How did COVID-19 mortality vary by age, by year, and by the other conditions listed on the death certificate?** This project tests three hypotheses on the CDC/NCHS record of 1.09 million U.S. COVID-19 deaths from 2020 to 2022 and visualizes the results in Python and Tableau.

![COVID-19 deaths by age and year](figures/year-age-heatmap.png)

## Key findings

1. **Age is the dominant factor.** People 65 and older account for **75%** of deaths, and the 85+ group alone accounts for 27%. People under 35 account for 1.5%.
2. **2021 was the deadliest year for every group under 85.** For people 85+, 2020 was worse. Deaths fell sharply in 2022 across every age group.
3. **Pneumonia is the leading companion condition.** Influenza and pneumonia appear on **47%** of COVID-19 death certificates, about four times as often as chronic lower respiratory disease (9%). The next most common are respiratory failure (38%), hypertension (19%) and diabetes (15%).

![Conditions listed on COVID-19 death certificates](figures/contributing-conditions.png)

## Hypothesis tests

| Hypothesis | Test | Statistic | p-value | Effect size | n |
| --- | --- | ---: | ---: | --- | ---: |
| H1: deaths differ by age group | Kruskal-Wallis | 630.5 | 6.5e-132 | ε² = 0.54 (large) | 1,158 state-year-age cells |
| H1 (as in the original report) | One-way ANOVA on log counts | 196.0 | 4.0e-191 | η² = 0.54 (large) | 1,158 |
| H2: influenza and pneumonia is more common than CLRD | Wilcoxon signed-rank, paired by state-year | 0 | 3.5e-27 | median ratio 4.1× | 156 state-years |
| H3: deaths differ across 2020–2022 | Friedman, paired by state | 56.6 | 5.2e-13 | Kendall's W = 0.54 | 52 jurisdictions |

All three hypotheses are supported. A Wilcoxon statistic of 0 means influenza and pneumonia outnumbered CLRD in **every** state and year.

**Why these tests:** death counts are heavily right-skewed and scale with state population, so the main tests are rank-based (no normality assumption), and states are paired with themselves where possible. ANOVA on log counts is kept next to H1 for comparison with the original 2023 report. It reaches the same conclusion.

**Data handling:** only the yearly rows are used. The monthly and cumulative rows repeat the same deaths. The national "United States" row is used for totals but excluded from the tests, so deaths aren't counted twice. New York City is merged into New York State. NCHS suppresses counts between 1 and 9, which are left out. This mostly affects the youngest age groups in small states, and it makes the age effect slightly conservative. 2023 covers January to June only, so it appears in the heatmap but not in the year test.

![Deaths by age group](figures/deaths-by-age.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m covid_mortality.pipeline            # uses the bundled 2023-06-25 snapshot
PYTHONPATH=src python -m covid_mortality.pipeline --refresh  # downloads the latest CDC release first
```

Outputs go to `output/` (test table, deaths by age, condition shares) and `figures/`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build a synthetic dataset with known age, year and condition effects. They check that comma-formatted counts parse correctly, that aggregate and monthly rows are excluded, that NYC is merged into New York, and that each test detects its built-in effect. CI runs them on Python 3.11 and 3.13.

## Project structure

```
src/covid_mortality/
  data.py       load, clean, de-duplicate jurisdictions, refresh from CDC
  analysis.py   H1–H3 tests and effect sizes, national summaries
  plots.py      README figures
  pipeline.py   end-to-end CLI
data/           yearly extract of the 2023-06-25 CDC release (370 KB, gzip)
reports/        original written report (PDF)
tests/          pytest suite (synthetic data)
```

## Data

National Center for Health Statistics, [*Conditions Contributing to COVID-19 Deaths, by State and Age, Provisional 2020–2023*](https://data.cdc.gov/d/hk9y-quqm). Public domain (U.S. Government work). The counts are provisional and may differ from later releases.

## Author

**Jared King**: [portfolio](https://portfolio-jk-xi.vercel.app) · [LinkedIn](https://www.linkedin.com/in/jarednking/)
