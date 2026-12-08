"""
Build the Perspective-ready feed: data/dashboard_feed.arrow

One row per ticker per week, combining alt-data signals with SEC fundamentals.

Signal features (per ticker, weekly)
    search_4wk_avg            4-week rolling mean of search interest
    search_4wk_yoy_pct        4-week average vs the same 4 weeks a year earlier
    search_wow_pct            week-over-week % change in search interest
    markdown_4wk_avg          4-week rolling mean of % of catalog on markdown
    markdown_yoy_pts          markdown share vs same week last year (pts)
    markdown_wow_pts          week-over-week change (pts)
    discount_depth_wow_pts    week-over-week change in average discount depth (pts)
    sku_count_wow_pct         week-over-week change in catalog size

Peer spreads (ticker minus the average of the other two)
    search_yoy_vs_peers_pts, markdown_vs_peers_pts

Fundamentals, two ways (this distinction prevents look-ahead bias)
    asof_*   the latest quarter that had been FILED by that week. Use these for
             anything that pretends to be "what we knew at the time".
    qtr_*    the actual results of the fiscal quarter the week belongs to, which
             are only known after the quarter is reported. Use these to test
             whether the signals predicted the outcome.

Consensus variance proxies (no consensus feed is used; these are simple gaps)
    search_vs_reported_gap_pts  quarter-to-date search YoY minus the last reported
                                revenue YoY. Positive = demand running ahead of
                                the last print.
    markdown_pressure_pts       quarter-to-date markdown YoY change. Positive =
                                more discounting than a year ago (margin risk).

Usage
-----
    python src/build_arrow_feed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SIGNALS_CSV = DATA_DIR / "alt_data_signals.csv"
SEC_CSV = DATA_DIR / "historical_sec_kpis.csv"
ARROW_OUT = DATA_DIR / "dashboard_feed.arrow"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    for p in (SIGNALS_CSV, SEC_CSV):
        if not p.exists():
            sys.exit(f"ERROR: {p.relative_to(ROOT)} not found. Run the step 1 scripts first.")
    sig = pd.read_csv(SIGNALS_CSV, parse_dates=["week_end"])
    sec = pd.read_csv(SEC_CSV, parse_dates=["period_start", "period_end", "first_filed_date"])
    if "first_filed_date" not in sec.columns:
        sys.exit("ERROR: historical_sec_kpis.csv is from an older fetcher. Rerun src/sec_edgar_fetcher.py.")
    for col in ("search_source", "pricing_source"):
        if col not in sig.columns:
            sig[col] = sig["data_source"]
    return sig, sec


def add_signal_features(sig: pd.DataFrame) -> pd.DataFrame:
    sig = sig.sort_values(["ticker", "week_end"]).copy()
    g = sig.groupby("ticker", group_keys=False)

    sig["search_4wk_avg"] = g["search_interest"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    sig["markdown_4wk_avg"] = g["pct_on_markdown"].transform(lambda s: s.rolling(4, min_periods=4).mean())
    sig["search_wow_pct"] = g["search_interest"].pct_change(fill_method=None) * 100
    sig["markdown_wow_pts"] = g["pct_on_markdown"].diff()
    sig["discount_depth_wow_pts"] = g["avg_discount_depth_pct"].diff()
    sig["sku_count_wow_pct"] = g["sku_count"].pct_change(fill_method=None) * 100

    # Year-over-year: match on the date exactly 52 weeks earlier (keeps retail weeks aligned).
    prior = sig[["ticker", "week_end", "search_4wk_avg", "pct_on_markdown"]].copy()
    prior["week_end"] = prior["week_end"] + pd.Timedelta(weeks=52)
    prior = prior.rename(columns={"search_4wk_avg": "_search_4wk_ly", "pct_on_markdown": "_markdown_ly"})
    sig = sig.merge(prior, on=["ticker", "week_end"], how="left")
    sig["search_4wk_yoy_pct"] = (sig["search_4wk_avg"] / sig["_search_4wk_ly"] - 1) * 100
    sig["markdown_yoy_pts"] = sig["pct_on_markdown"] - sig["_markdown_ly"]
    return sig.drop(columns=["_search_4wk_ly", "_markdown_ly"])


def add_peer_spreads(sig: pd.DataFrame) -> pd.DataFrame:
    def spread(col: str) -> pd.Series:
        total = sig.groupby("week_end")[col].transform("sum")
        count = sig.groupby("week_end")[col].transform("count")
        others = (total - sig[col]) / (count - 1)
        return sig[col] - others.where(count > 1)

    sig["search_yoy_vs_peers_pts"] = spread("search_4wk_yoy_pct")
    sig["markdown_vs_peers_pts"] = spread("pct_on_markdown")
    return sig


def add_fundamentals(sig: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    # Point-in-time: latest quarter FILED on or before the week end.
    asof_cols = {"fiscal_year": "asof_fiscal_year", "fiscal_quarter": "asof_fiscal_quarter",
                 "revenue_usd": "asof_revenue_usd", "revenue_yoy_pct": "asof_revenue_yoy_pct",
                 "gross_margin_pct": "asof_gross_margin_pct", "gross_margin_yoy_bps": "asof_gross_margin_yoy_bps",
                 "first_filed_date": "asof_filed_date"}
    right = sec.sort_values("first_filed_date")[["ticker", *asof_cols]].rename(columns=asof_cols)
    sig = pd.merge_asof(sig.sort_values("week_end"), right, left_on="week_end", right_on="asof_filed_date",
                        by="ticker", direction="backward")

    # Outcome: actual results of the quarter this week sits in (blank until reported).
    qtr = sec[["ticker", "fiscal_year", "fiscal_quarter", "revenue_usd", "revenue_yoy_pct",
               "gross_margin_pct", "gross_margin_yoy_bps", "first_filed_date"]].rename(columns={
        "revenue_usd": "qtr_revenue_usd", "revenue_yoy_pct": "qtr_revenue_yoy_pct",
        "gross_margin_pct": "qtr_gross_margin_pct", "gross_margin_yoy_bps": "qtr_gross_margin_yoy_bps",
        "first_filed_date": "qtr_filed_date"})
    sig = sig.merge(qtr, on=["ticker", "fiscal_year", "fiscal_quarter"], how="left")
    return sig


def add_variance_proxies(sig: pd.DataFrame) -> pd.DataFrame:
    sig = sig.sort_values(["ticker", "week_end"]).copy()
    key = ["ticker", "fiscal_year", "fiscal_quarter"]
    sig["qtd_search_yoy_pct"] = sig.groupby(key)["search_4wk_yoy_pct"].transform(lambda s: s.expanding().mean())
    sig["markdown_pressure_pts"] = sig.groupby(key)["markdown_yoy_pts"].transform(lambda s: s.expanding().mean())
    sig["search_vs_reported_gap_pts"] = sig["qtd_search_yoy_pct"] - sig["asof_revenue_yoy_pct"]
    return sig


def finish(sig: pd.DataFrame) -> pd.DataFrame:
    sig["fiscal_period"] = sig["fiscal_year"].astype(str) + "-" + sig["fiscal_quarter"]
    latest = sig.groupby("ticker")["week_end"].transform("max")
    sig["is_latest_week"] = sig["week_end"] == latest

    round_cols = [c for c in sig.columns if sig[c].dtype.kind == "f"
                  and not c.endswith("_usd")]
    sig[round_cols] = sig[round_cols].round(2)

    order = [
        "week_end", "ticker", "fiscal_period", "fiscal_year", "fiscal_quarter", "quarter_reported", "is_latest_week",
        "search_interest", "search_4wk_avg", "search_wow_pct", "search_4wk_yoy_pct", "qtd_search_yoy_pct",
        "search_yoy_vs_peers_pts",
        "sku_count", "sku_count_wow_pct", "pct_on_markdown", "markdown_4wk_avg", "markdown_wow_pts",
        "markdown_yoy_pts", "markdown_vs_peers_pts", "avg_discount_depth_pct", "discount_depth_wow_pts",
        "search_vs_reported_gap_pts", "markdown_pressure_pts",
        "asof_fiscal_year", "asof_fiscal_quarter", "asof_filed_date", "asof_revenue_usd", "asof_revenue_yoy_pct",
        "asof_gross_margin_pct", "asof_gross_margin_yoy_bps",
        "qtr_revenue_usd", "qtr_revenue_yoy_pct", "qtr_gross_margin_pct", "qtr_gross_margin_yoy_bps",
        "qtr_filed_date",
        "data_source", "search_source", "pricing_source",
    ]
    return sig[order].sort_values(["week_end", "ticker"]).reset_index(drop=True)


def to_arrow(df: pd.DataFrame) -> pa.Table:
    df = df.copy()
    for c in ("week_end", "asof_filed_date", "qtr_filed_date"):
        df[c] = pd.to_datetime(df[c]).dt.date
    for c in ("fiscal_year", "asof_fiscal_year", "sku_count"):
        df[c] = df[c].astype("Int64")
    for c in ("quarter_reported", "is_latest_week"):
        df[c] = df[c].astype(bool)
    table = pa.Table.from_pandas(df, preserve_index=False)
    # Perspective reads date32, int64, float64, bool and utf8 directly.
    fields = []
    for f in table.schema:
        if pa.types.is_large_string(f.type) or pa.types.is_string_view(f.type):
            fields.append(pa.field(f.name, pa.utf8()))
        else:
            fields.append(f)
    return table.cast(pa.schema(fields)).replace_schema_metadata(None)


def main() -> None:
    sig, sec = load()
    sig = add_signal_features(sig)
    sig = add_peer_spreads(sig)
    sig = add_fundamentals(sig, sec)
    sig = add_variance_proxies(sig)
    df = finish(sig)

    table = to_arrow(df)
    with pa.OSFile(str(ARROW_OUT), "wb") as sink, ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)

    kb = ARROW_OUT.stat().st_size / 1024
    print(f"Wrote {table.num_rows} rows x {table.num_columns} columns to {ARROW_OUT.relative_to(ROOT)} ({kb:.0f} KB)")
    print(f"Weeks: {df['week_end'].min().date()} to {df['week_end'].max().date()}")
    print(f"Row sources: {df['data_source'].value_counts().to_dict()}\n")
    latest = df[df["is_latest_week"]].set_index("ticker")
    show = ["search_4wk_yoy_pct", "pct_on_markdown", "markdown_yoy_pts", "search_vs_reported_gap_pts",
            "asof_fiscal_quarter", "asof_gross_margin_pct"]
    print("Latest week snapshot:")
    print(latest[show].to_string())


if __name__ == "__main__":
    main()
