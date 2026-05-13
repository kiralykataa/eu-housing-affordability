"""
transform.py
------------
Reads two Eurostat datasets and produces eu_affordability.db (SQLite):

  prc_hpi_q.tsv.gz    -> House Price Index, quarterly, all dwellings, 2015=100
  earn_nt_net.tsv.gz  -> Annual net earnings, single person no kids @ 100% of avg wage, EUR

Produces 3 SQLite tables:
  hpi_quarterly   : per country per quarter HPI (2015=100)
  earnings_annual : per country per year net earnings (EUR)
  affordability   : the merged/derived view that powers most of the dashboard

The "affordability" table is the headline output. For each (country, year)
where both series exist, it stores:
  - hpi_index_2015   : the HPI on its native 2015=100 base
  - net_earnings_eur : annual net pay in euros
  - hpi_rebased_2010 : HPI rebased to 2010=100 (so the country is its own
                       baseline and growth is directly readable)
  - wage_rebased_2010: same for earnings
  - gap_pp           : wage_rebased - hpi_rebased, in percentage points
                       (negative = housing outpaced wages = affordability lost)
"""

from __future__ import annotations

import gzip
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HPI_SRC = ROOT / "data" / "prc_hpi_q.tsv.gz"
EARN_SRC = ROOT / "data" / "earn_nt_net.tsv.gz"
DB = ROOT / "data" / "eu_affordability.db"

# ISO 3166-1 alpha-2 (with Eurostat extras) -> human-readable name.
# Used so the dashboard shows "Hungary" not "HU".
COUNTRY_NAMES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CH": "Switzerland",
    "CY": "Cyprus", "CZ": "Czechia", "DE": "Germany", "DK": "Denmark",
    "EE": "Estonia", "EL": "Greece", "ES": "Spain", "FI": "Finland",
    "FR": "France", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland",
    "IS": "Iceland", "IT": "Italy", "LT": "Lithuania", "LU": "Luxembourg",
    "LV": "Latvia", "MK": "North Macedonia", "MT": "Malta",
    "NL": "Netherlands", "NO": "Norway", "PL": "Poland", "PT": "Portugal",
    "RO": "Romania", "RS": "Serbia", "SE": "Sweden", "SI": "Slovenia",
    "SK": "Slovakia", "TR": "Türkiye", "UK": "United Kingdom",
    "EA": "Euro area", "EA19": "Euro area (19)", "EA20": "Euro area (20)",
    "EU27_2020": "EU (27)", "EU28": "EU (28)",
}


def parse_eurostat_value(raw: object) -> float | None:
    """
    Eurostat values come with flags after the number:
        '96.33 '       -> 96.33
        '101.64 p'     -> 101.64 (provisional)
        '122.42 e'     -> 122.42 (estimated)
        ': '           -> None   (not available)
        ': c'          -> None   (confidential)
        '107.17 @N'    -> 107.17 (footnote)
    Strip the flag, return float or None.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.startswith(":"):
        return None
    # Keep only the leading numeric token (digits, dot, optional sign)
    m = re.match(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def melt_eurostat(path: Path) -> pd.DataFrame:
    """
    Read a Eurostat gzipped TSV into a long-format DataFrame.

    Wide layout in the source:
        freq,purchase,unit,geo\\TIME_PERIOD    2005-Q1   2005-Q2  ...
        Q,DW_EXST,I10_Q,AT                     :         :        ...
        Q,DW_EXST,I10_Q,BE                     72.31     74.46    ...

    Returned long layout: one row per (dimension..., time, value).
    """
    # The 1st column header packs the dimension names: "d1,d2,...,dN\TIME_PERIOD"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header_cell = f.readline().rstrip("\n").split("\t")[0]
    dim_names = header_cell.split("\\")[0].split(",")

    df = pd.read_csv(path, sep="\t", compression="gzip", dtype=str, na_filter=False)
    key_col = df.columns[0]

    # Split the packed key column into one column per dimension
    dims = df[key_col].str.split(",", expand=True)
    dims.columns = dim_names

    # Strip whitespace from time-column headers ("2005-Q1 " -> "2005-Q1")
    time_cols = [c for c in df.columns if c != key_col]
    df = df[time_cols].copy()
    df.columns = [c.strip() for c in df.columns]

    # Glue dims + values, melt
    out = pd.concat([dims, df], axis=1)
    long = out.melt(id_vars=dim_names, var_name="time", value_name="raw_value")
    long["value"] = long["raw_value"].map(parse_eurostat_value)
    long = long.drop(columns="raw_value").dropna(subset=["value"])

    return long


def build_hpi_quarterly(hpi_long: pd.DataFrame) -> pd.DataFrame:
    """Filter HPI to: all dwellings, 2015=100 index."""
    df = hpi_long[(hpi_long["purchase"] == "TOTAL") & (hpi_long["unit"] == "I15_Q")].copy()
    df = df.rename(columns={"geo": "country_code", "value": "hpi_index_2015"})
    # 2005-Q1 -> year=2005, quarter=1
    parts = df["time"].str.extract(r"(\d{4})-Q([1-4])")
    df["year"] = parts[0].astype(int)
    df["quarter"] = parts[1].astype(int)
    df["country"] = df["country_code"].map(COUNTRY_NAMES).fillna(df["country_code"])
    return df[["country", "country_code", "year", "quarter", "hpi_index_2015"]].sort_values(
        ["country", "year", "quarter"]
    )


def build_earnings_annual(earn_long: pd.DataFrame) -> pd.DataFrame:
    """Filter earnings to: EUR, NET, single person no kids @ 100% average wage."""
    df = earn_long[
        (earn_long["currency"] == "EUR")
        & (earn_long["estruct"] == "NET")
        & (earn_long["ecase"] == "P1_NCH_AW100")
    ].copy()
    df = df.rename(columns={"geo": "country_code", "value": "net_earnings_eur"})
    df["year"] = df["time"].astype(int)
    df["country"] = df["country_code"].map(COUNTRY_NAMES).fillna(df["country_code"])
    return df[["country", "country_code", "year", "net_earnings_eur"]].sort_values(
        ["country", "year"]
    )


def build_affordability(hpi_q: pd.DataFrame, earn_a: pd.DataFrame) -> pd.DataFrame:
    """
    Headline merged table. For each (country, year):
      - average the 4 quarterly HPI values to one annual HPI
      - join with annual net earnings
      - rebase both series to 100 at the country's earliest year >= 2010
        (so each country is benchmarked against its own 2010 starting point)
      - affordability_gap_pp = wage_rebased - hpi_rebased
    """
    # Quarterly -> annual mean. Only keep years where all 4 quarters are present.
    hpi_a = (
        hpi_q.groupby(["country", "country_code", "year"])
        .agg(hpi_index_2015=("hpi_index_2015", "mean"),
             quarters_in_year=("quarter", "nunique"))
        .reset_index()
    )
    hpi_a = hpi_a[hpi_a["quarters_in_year"] == 4].drop(columns="quarters_in_year")

    merged = hpi_a.merge(earn_a, on=["country", "country_code", "year"], how="inner")

    # Rebase each country's series to 100 at its first available year >= 2010
    pieces: list[pd.DataFrame] = []
    for country, group in merged.groupby("country", sort=False):
        eligible = group[group["year"] >= 2010].sort_values("year")
        if eligible.empty:
            continue
        base_year = int(eligible.iloc[0]["year"])
        hpi_base = float(eligible.iloc[0]["hpi_index_2015"])
        wage_base = float(eligible.iloc[0]["net_earnings_eur"])
        sub = group[group["year"] >= base_year].copy()
        sub["base_year"] = base_year
        sub["hpi_rebased_2010"] = sub["hpi_index_2015"] / hpi_base * 100.0
        sub["wage_rebased_2010"] = sub["net_earnings_eur"] / wage_base * 100.0
        sub["gap_pp"] = sub["wage_rebased_2010"] - sub["hpi_rebased_2010"]
        pieces.append(sub)

    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True).sort_values(["country", "year"]).reset_index(drop=True)


def main() -> None:
    print(f"Reading {HPI_SRC.name} ...")
    hpi_long = melt_eurostat(HPI_SRC)
    print(f"  raw long rows: {len(hpi_long):,}")

    print(f"Reading {EARN_SRC.name} ...")
    earn_long = melt_eurostat(EARN_SRC)
    print(f"  raw long rows: {len(earn_long):,}")

    hpi_q = build_hpi_quarterly(hpi_long)
    earn_a = build_earnings_annual(earn_long)
    afford = build_affordability(hpi_q, earn_a)

    print()
    print(f"hpi_quarterly:    {len(hpi_q):,} rows  ({hpi_q['country'].nunique()} countries, "
          f"{hpi_q['year'].min()}-{hpi_q['year'].max()})")
    print(f"earnings_annual:  {len(earn_a):,} rows  ({earn_a['country'].nunique()} countries, "
          f"{earn_a['year'].min()}-{earn_a['year'].max()})")
    print(f"affordability:    {len(afford):,} rows  ({afford['country'].nunique()} countries)")
    print()

    DB.unlink(missing_ok=True)
    with sqlite3.connect(DB) as conn:
        hpi_q.to_sql("hpi_quarterly", conn, index=False)
        earn_a.to_sql("earnings_annual", conn, index=False)
        afford.to_sql("affordability", conn, index=False)
        conn.executescript(
            """
            CREATE INDEX idx_hpi_q_country     ON hpi_quarterly(country);
            CREATE INDEX idx_earn_country      ON earnings_annual(country);
            CREATE INDEX idx_afford_country    ON affordability(country);
            CREATE INDEX idx_afford_year       ON affordability(year);
            """
        )
    print(f"Wrote {DB}")


if __name__ == "__main__":
    main()
