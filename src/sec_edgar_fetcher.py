"""
SEC EDGAR fundamentals fetcher.

Pulls quarterly Revenue, Gross Profit and Gross Margin % for the peer group
from the SEC "companyfacts" XBRL API and writes data/historical_sec_kpis.csv.

How quarters are built
----------------------
* 10-Q filings report 3-month (single quarter) values directly.
* Q4 is never filed on its own. It is derived as:
      Q4 = full fiscal year (10-K)  -  Q1 - Q2 - Q3
* Older filings restate earlier periods. For each (start, end) period we keep
  the value from the most recent filing, so restatements win.
* Retailers use 52/53-week fiscal years ending late Jan / early Feb.
  "Fiscal 2024" is the year that starts in early 2024 (ends early 2025).

Gross profit
------------
Uses the GrossProfit tag when the company files it. Otherwise it is computed
as Revenue - Cost of Revenue (the tag used is recorded in `gross_profit_source`).
Note: ANF reports cost of sales *excluding* depreciation and amortization, so
its gross margin is not perfectly comparable with peers. This is flagged in
the README, not adjusted.

SEC fair-access rules: identify yourself with a User-Agent that contains a
name and email, and stay under 10 requests per second.

Usage
-----
    export SEC_USER_AGENT="Your Name your.email@example.com"
    python src/sec_edgar_fetcher.py
    python src/sec_edgar_fetcher.py --tickers ANF LULU AEO --years 6
    python src/sec_edgar_fetcher.py --offline     # reuse cached JSON in data/raw/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_CSV = DATA_DIR / "historical_sec_kpis.csv"

DEFAULT_TICKERS = ["ANF", "LULU", "AEO"]

# Fallback CIKs if the SEC ticker map cannot be downloaded.
KNOWN_CIKS = {"ANF": 1018840, "LULU": 1397187, "AEO": 919012}

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# XBRL tags in priority order. Companies switch tags over time
# (e.g. after ASC 606 in 2018), so every tag is tried and merged.
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
]
GROSS_PROFIT_TAGS = ["GrossProfit"]
COST_TAGS = [
    "CostOfGoodsAndServicesSold",
    "CostOfRevenue",
    "CostOfGoodsSold",
    "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
]

QUARTER_DAYS = (80, 100)   # 13-week quarter = 91 days, 14-week = 98
ANNUAL_DAYS = (357, 378)   # 52-week = 364 days, 53-week = 371
REQUEST_PAUSE = 0.15       # seconds between requests (well under 10/sec)


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------

def get_user_agent(cli_value: str | None) -> str:
    ua = (cli_value or os.environ.get("SEC_USER_AGENT", "")).strip()
    if not ua or "@" not in ua or "example.com" in ua:
        sys.exit(
            "ERROR: SEC requires a User-Agent with your name and email.\n"
            '  export SEC_USER_AGENT="Your Name your.email@domain.com"\n'
            "  or pass --user-agent \"Your Name your.email@domain.com\""
        )
    return ua


def sec_get(url: str, user_agent: str, retries: int = 3) -> dict:
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    for attempt in range(1, retries + 1):
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            time.sleep(REQUEST_PAUSE)
            return resp.json()
        if resp.status_code in (429, 500, 502, 503) and attempt < retries:
            wait = 2 ** attempt
            print(f"  SEC returned {resp.status_code}, retrying in {wait}s...")
            time.sleep(wait)
            continue
        if resp.status_code == 403:
            sys.exit(
                "ERROR: SEC returned 403 Forbidden. This almost always means the "
                "User-Agent is missing or looks automated. Use your real name and email."
            )
        resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url}")


def resolve_ciks(tickers: list[str], user_agent: str, offline: bool) -> dict[str, int]:
    ciks: dict[str, int] = {}
    if not offline:
        try:
            data = sec_get(TICKER_MAP_URL, user_agent)
            lookup = {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}
            ciks = {t: lookup[t] for t in tickers if t in lookup}
        except Exception as exc:  # network or format problem: fall back
            print(f"  Could not load SEC ticker map ({exc}); using built-in CIKs.")
    for t in tickers:
        if t not in ciks:
            if t not in KNOWN_CIKS:
                sys.exit(f"ERROR: unknown ticker {t} and no CIK fallback available.")
            ciks[t] = KNOWN_CIKS[t]
    return ciks


def load_company_facts(ticker: str, cik: int, user_agent: str | None, offline: bool) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"companyfacts_{ticker}.json"
    if offline:
        if not cache.exists():
            sys.exit(f"ERROR: --offline but no cached file at {cache}")
        return json.loads(cache.read_text())
    facts = sec_get(COMPANY_FACTS_URL.format(cik=cik), user_agent)
    cache.write_text(json.dumps(facts))
    return facts


# ----------------------------------------------------------------------------
# Parsing XBRL facts into clean periods
# ----------------------------------------------------------------------------

def facts_for_tags(facts: dict, tags: list[str]) -> pd.DataFrame:
    """All USD duration facts for the given tags, one row per (tag, period, filing)."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for priority, tag in enumerate(tags):
        for item in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if "start" not in item or item.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            rows.append({
                "tag": tag,
                "priority": priority,
                "start": pd.Timestamp(item["start"]),
                "end": pd.Timestamp(item["end"]),
                "val": float(item["val"]),
                "filed": pd.Timestamp(item["filed"]),
                "form": item["form"],
            })
    if not rows:
        return pd.DataFrame(columns=["tag", "priority", "start", "end", "val", "filed", "form", "days"])
    df = pd.DataFrame(rows)
    df["days"] = (df["end"] - df["start"]).dt.days
    return df


def latest_per_period(df: pd.DataFrame) -> pd.DataFrame:
    """
    One value per (start, end): highest-priority tag, then most recent filing.

    Every 10-Q and 10-K repeats prior-year periods as comparatives, so the most
    recent filing for a period is often a year after the number first went
    public. `first_filed` keeps the ORIGINAL filing date, which is what any
    point-in-time ("what did we know then") analysis needs.
    """
    if df.empty:
        return df.assign(first_filed=pd.Series(dtype="datetime64[ns]"))
    first = df.groupby(["start", "end"])["filed"].min().rename("first_filed")
    df = df.sort_values(["start", "end", "priority", "filed"], ascending=[True, True, True, False])
    df = df.drop_duplicates(["start", "end"], keep="first")
    return df.merge(first, on=["start", "end"]).reset_index(drop=True)


def build_quarters(df: pd.DataFrame) -> pd.DataFrame:
    """Single-quarter values, with Q4 derived from the annual figure."""
    df = latest_per_period(df)
    if df.empty:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "first_filed", "form", "derived"])

    q = df[df["days"].between(*QUARTER_DAYS)].copy()
    q["derived"] = False
    annual = df[df["days"].between(*ANNUAL_DAYS)]

    derived = []
    for _, yr in annual.iterrows():
        inside = q[(q["start"] >= yr["start"] - timedelta(days=3)) & (q["end"] <= yr["end"] + timedelta(days=3))]
        if len(inside) and (inside["end"] - yr["end"]).abs().min() <= timedelta(days=3):
            continue  # the company filed Q4 directly; nothing to derive
        if len(inside) != 3:
            continue  # need exactly Q1-Q3 to back out Q4
        last_q_end = inside["end"].max()
        derived.append({
            "start": last_q_end + timedelta(days=1),
            "end": yr["end"],
            "val": yr["val"] - inside["val"].sum(),
            "filed": yr["filed"],
            "first_filed": yr["first_filed"],
            "form": yr["form"],
            "derived": True,
        })

    out = pd.concat([q[["start", "end", "val", "filed", "first_filed", "form", "derived"]], pd.DataFrame(derived)],
                    ignore_index=True)
    out = out.sort_values("end").drop_duplicates("end", keep="first").reset_index(drop=True)
    return out


def label_fiscal_periods(quarters: pd.DataFrame, annual_ends: list[pd.Timestamp]) -> pd.DataFrame:
    """Assign fiscal_year / fiscal_quarter using the company's fiscal year ends."""
    annual_ends = sorted(set(annual_ends))
    fy_list, fq_list = [], []
    for end in quarters["end"]:
        prior_ends = [e for e in annual_ends if e < end - timedelta(days=3)]
        if prior_ends:
            fy_start = prior_ends[-1] + timedelta(days=1)
        else:
            # Before the first known fiscal year end: step back from the next one.
            next_end = min(e for e in annual_ends if e >= end - timedelta(days=3))
            fy_start = next_end - timedelta(days=363)
        fiscal_year = (fy_start + timedelta(days=30)).year
        quarter_no = int(round((end - fy_start).days / 91.0))
        fy_list.append(fiscal_year)
        fq_list.append(f"Q{min(max(quarter_no, 1), 4)}")
    quarters = quarters.copy()
    quarters["fiscal_year"] = fy_list
    quarters["fiscal_quarter"] = fq_list
    return quarters


def company_kpis(ticker: str, cik: int, facts: dict) -> pd.DataFrame:
    rev_raw = facts_for_tags(facts, REVENUE_TAGS)
    gp_raw = facts_for_tags(facts, GROSS_PROFIT_TAGS)
    cost_raw = facts_for_tags(facts, COST_TAGS)

    revenue = build_quarters(rev_raw)
    if revenue.empty:
        print(f"  WARNING: no revenue facts found for {ticker}")
        return pd.DataFrame()

    annual_ends = list(latest_per_period(rev_raw).query(f"days >= {ANNUAL_DAYS[0]} and days <= {ANNUAL_DAYS[1]}")["end"])
    revenue = label_fiscal_periods(revenue, annual_ends)

    gp = build_quarters(gp_raw).set_index("end")["val"] if not gp_raw.empty else pd.Series(dtype=float)
    cost = build_quarters(cost_raw).set_index("end")["val"] if not cost_raw.empty else pd.Series(dtype=float)

    rows = []
    for _, r in revenue.iterrows():
        if r["end"] in gp.index:
            gross, source = gp[r["end"]], "GrossProfit"
        elif r["end"] in cost.index:
            gross, source = r["val"] - cost[r["end"]], "Revenue - CostOfRevenue"
        else:
            gross, source = float("nan"), "missing"
        rows.append({
            "ticker": ticker,
            "cik": cik,
            "fiscal_year": r["fiscal_year"],
            "fiscal_quarter": r["fiscal_quarter"],
            "period_start": r["start"].date(),
            "period_end": r["end"].date(),
            "first_filed_date": r["first_filed"].date(),
            "latest_filed_date": r["filed"].date(),
            "form": r["form"],
            "revenue_usd": r["val"],
            "gross_profit_usd": gross,
            "gross_margin_pct": gross / r["val"] * 100 if r["val"] else float("nan"),
            "gross_profit_source": source,
            "is_derived_q4": bool(r["derived"]),
        })
    df = pd.DataFrame(rows).sort_values("period_end").reset_index(drop=True)

    # YoY growth: compare with the quarter that ended about one year earlier.
    ends = pd.to_datetime(df["period_end"])
    yoy = []
    for i, end in enumerate(ends):
        gap = (end - ends).dt.days
        match = df.loc[gap.between(*ANNUAL_DAYS), "revenue_usd"]
        yoy.append((df.at[i, "revenue_usd"] / match.iloc[-1] - 1) * 100 if len(match) else float("nan"))
    df["revenue_yoy_pct"] = yoy

    gm_prev = []
    for i, end in enumerate(ends):
        gap = (end - ends).dt.days
        match = df.loc[gap.between(*ANNUAL_DAYS), "gross_margin_pct"]
        gm_prev.append(df.at[i, "gross_margin_pct"] - match.iloc[-1] if len(match) else float("nan"))
    df["gross_margin_yoy_bps"] = [v * 100 if pd.notna(v) else v for v in gm_prev]
    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch quarterly GAAP KPIs from SEC EDGAR.")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--years", type=int, default=6, help="Keep this many years of history (default 6).")
    ap.add_argument("--user-agent", help='e.g. "Jane Doe jane@domain.com" (or set SEC_USER_AGENT)')
    ap.add_argument("--offline", action="store_true", help="Use cached JSON in data/raw/ instead of the API.")
    args = ap.parse_args()

    tickers = [t.upper() for t in args.tickers]
    user_agent = None if args.offline else get_user_agent(args.user_agent)

    print(f"Resolving CIKs for {', '.join(tickers)}...")
    ciks = resolve_ciks(tickers, user_agent, args.offline)

    frames = []
    for t in tickers:
        print(f"Fetching company facts for {t} (CIK {ciks[t]})...")
        facts = load_company_facts(t, ciks[t], user_agent, args.offline)
        df = company_kpis(t, ciks[t], facts)
        if df.empty:
            continue
        cutoff = pd.Timestamp(date.today()) - pd.DateOffset(years=args.years)
        df = df[pd.to_datetime(df["period_end"]) >= cutoff]
        frames.append(df)
        last = df.iloc[-1]
        print(f"  {len(df)} quarters | latest {last['fiscal_quarter']} FY{last['fiscal_year']} "
              f"(ended {last['period_end']}): revenue ${last['revenue_usd'] / 1e6:,.1f}M, "
              f"gross margin {last['gross_margin_pct']:.1f}% [{last['gross_profit_source']}]")

    if not frames:
        sys.exit("ERROR: no data collected.")

    out = pd.concat(frames, ignore_index=True)
    for col in ("gross_margin_pct", "revenue_yoy_pct", "gross_margin_yoy_bps"):
        out[col] = out[col].round(2)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(out)} rows to {OUTPUT_CSV.relative_to(ROOT)}")

    missing = out[out["gross_profit_source"] == "missing"]
    if len(missing):
        print(f"NOTE: {len(missing)} quarters have no gross profit; check the tags listed in COST_TAGS.")


if __name__ == "__main__":
    main()
