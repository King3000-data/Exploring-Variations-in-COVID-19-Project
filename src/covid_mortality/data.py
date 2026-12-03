"""Load and clean the CDC/NCHS 'Conditions Contributing to COVID-19 Deaths' dataset.

Source: https://data.cdc.gov/d/hk9y-quqm (NCHS, provisional counts).
The repository ships a 370 KB extract of the yearly rows from the 2023-06-25 release
so the analysis is reproducible. `refresh()` rebuilds it from the live dataset.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "data" / "covid_conditions_by_year_2023-06-25.csv.gz"
CDC_CSV = "https://data.cdc.gov/api/views/hk9y-quqm/rows.csv?accessType=DOWNLOAD"

AGE_ORDER = ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75-84", "85+"]
# Rows that are aggregates of other rows. Keeping them would double count.
AGGREGATE_STATES = {"United States"}
# NYC is reported separately from New York State; merge it so each row is one jurisdiction.
MERGE_STATES = {"New York City": "New York"}


def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce").astype(float)


def load(path: Path = SNAPSHOT) -> pd.DataFrame:
    """Load yearly rows and return a tidy frame.

    Columns: Year, State, ConditionGroup, Condition, AgeGroup, CovidDeaths, Mentions, Suppressed
    Counts between 1 and 9 are suppressed by NCHS; they are kept as NaN with Suppressed=True.
    """
    raw = pd.read_csv(path, dtype=str)
    raw = raw[raw["Group"] == "By Year"]
    df = pd.DataFrame(
        {
            "Year": _to_number(raw["Year"]).astype("Int64"),
            "State": raw["State"].replace(MERGE_STATES),
            "ConditionGroup": raw["Condition Group"],
            "Condition": raw["Condition"],
            "AgeGroup": raw["Age Group"],
            "CovidDeaths": _to_number(raw["COVID-19 Deaths"]),
            "Mentions": _to_number(raw["Number of Mentions"]),
            "Suppressed": raw["Flag"].notna(),
        }
    )
    return df.reset_index(drop=True)


def national(df: pd.DataFrame) -> pd.DataFrame:
    """National rows only (published by NCHS, no suppression issues)."""
    return df[df["State"].isin(AGGREGATE_STATES)].copy()


def by_state(df: pd.DataFrame) -> pd.DataFrame:
    """State-level rows with NYC merged into New York; aggregates removed."""
    st = df[~df["State"].isin(AGGREGATE_STATES)]
    keys = ["Year", "State", "ConditionGroup", "Condition", "AgeGroup"]
    out = st.groupby(keys, as_index=False, dropna=False).agg(
        CovidDeaths=("CovidDeaths", lambda s: s.sum(min_count=1)),
        Mentions=("Mentions", lambda s: s.sum(min_count=1)),
        Suppressed=("Suppressed", "any"),
    )
    return out


def refresh(dest: Path = SNAPSHOT) -> Path:
    """Download the current CDC release and save only the yearly rows."""
    print(f"Downloading {CDC_CSV} (about 100 MB) ...")
    tmp = dest.with_suffix(".download.csv")
    urllib.request.urlretrieve(CDC_CSV, tmp)
    full = pd.read_csv(tmp, dtype=str)
    full[full["Group"] == "By Year"].to_csv(dest, index=False, compression={"method": "gzip", "mtime": 0})
    tmp.unlink()
    return dest
