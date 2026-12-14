"""
Daily alternative-data collector.

Two signal families, each with its own source tag so live and synthetic data
are never confused:

1. Search interest (revenue / comps signal)
   Google Trends weekly interest for each brand, queried in ONE request so the
   three brands share a scale. Trends rescales every request to 0-100, so each
   new pull is stitched onto the stored history using the overlapping weeks.
   pytrends is archived and often gets HTTP 429. The collector retries with
   backoff and, if Trends still refuses, leaves search data unchanged and
   records the failure in data/collector_status.json. The daily job never fails
   because of it.

2. Promotional intensity (gross margin signal)
   A modular set of PricingCollector classes. Each returns a catalog snapshot:
   SKU count, % of items marked down, average discount depth. Snapshots are
   stored daily in data/pricing_snapshots.csv and averaged into weeks.
   Built-in collectors:
     * ManualCsvCollector   reads data/manual_pricing/<TICKER>.csv (always works)
     * JsonLdListingCollector  reads schema.org Product data from a listing page
       you configure. It checks robots.txt first, sends one polite request, and
       returns nothing if blocked. Disabled until you add a URL and confirm the
       site's terms allow automated access.
   When no live snapshot exists for a completed week, the week is filled with a
   carried-forward value tagged pricing_source = "fallback_carry_forward".

Weeks end on Saturday. A week is only written once its Saturday has passed.

Usage
-----
    python src/alt_data_collector.py                 # normal daily run
    python src/alt_data_collector.py --skip-trends   # pricing only
    python src/alt_data_collector.py --trends-timeframe "today 5-y"   # one-off backfill
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SIGNALS_CSV = DATA_DIR / "alt_data_signals.csv"
SEC_CSV = DATA_DIR / "historical_sec_kpis.csv"
SNAPSHOTS_CSV = DATA_DIR / "pricing_snapshots.csv"
MANUAL_DIR = DATA_DIR / "manual_pricing"
STATUS_JSON = DATA_DIR / "collector_status.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_historical_data import last_saturday, quarter_lookup  # noqa: E402

# Search terms per ticker. Brand names, not tickers: that is what shoppers type.
TRENDS_TERMS = {"ANF": "Abercrombie", "LULU": "lululemon", "AEO": "American Eagle"}
TRENDS_GEO = "US"

# Configure live pricing sources here. Leave url as None until you have checked
# the retailer's robots.txt and terms of use for the specific page.
PRICING_SOURCES = {
    "ANF":  {"listing_url": None, "sale_listing_url": None},
    "LULU": {"listing_url": None, "sale_listing_url": None},
    "AEO":  {"listing_url": None, "sale_listing_url": None},
}
USER_AGENT = "retail-alt-data-tracker/1.0 (research; contact: set CONTACT_EMAIL)"

SIGNAL_COLUMNS = [
    "week_end", "ticker", "search_interest", "sku_count", "pct_on_markdown",
    "avg_discount_depth_pct", "fiscal_year", "fiscal_quarter", "quarter_reported",
    "data_source", "search_source", "pricing_source",
]


# ----------------------------------------------------------------------------
# Status log
# ----------------------------------------------------------------------------

def write_status(status: dict) -> None:
    status["run_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    STATUS_JSON.write_text(json.dumps(status, indent=2, default=str))


# ----------------------------------------------------------------------------
# Google Trends
# ----------------------------------------------------------------------------

def fetch_trends(timeframe: str, retries: int = 4) -> pd.DataFrame | None:
    """Weekly Trends interest for all brands in one request. None if unavailable."""
    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("  pytrends is not installed; skipping search interest.")
        return None

    terms = list(TRENDS_TERMS.values())
    for attempt in range(1, retries + 1):
        try:
            client = TrendReq(hl="en-US", tz=300, timeout=(10, 30))
            client.build_payload(terms, timeframe=timeframe, geo=TRENDS_GEO)
            df = client.interest_over_time()
            if df is None or df.empty:
                raise RuntimeError("empty response")
            break
        except Exception as exc:
            wait = 20 * attempt + random.uniform(0, 10)
            print(f"  Trends attempt {attempt}/{retries} failed ({type(exc).__name__}: {exc}).")
            if attempt == retries:
                return None
            print(f"  Waiting {wait:.0f}s before retrying...")
            time.sleep(wait)

    if "isPartial" in df.columns:
        df = df[~df["isPartial"].astype(bool)].drop(columns="isPartial")

    # Weekly Trends rows are labelled by the Sunday that starts the week.
    df.index = pd.to_datetime(df.index)
    if not (df.index.day_of_week == 6).all():
        print("  Trends returned non-weekly data (timeframe too short?); skipping.")
        return None
    term_to_ticker = {v: k for k, v in TRENDS_TERMS.items()}
    long = df.rename(columns=term_to_ticker).reset_index(names="week_start").melt(
        id_vars="week_start", var_name="ticker", value_name="search_interest")
    long["week_end"] = (long["week_start"] + pd.Timedelta(days=6)).dt.date
    return long[["week_end", "ticker", "search_interest"]]


def stitch_search(signals: pd.DataFrame, fresh: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Rescale stored history onto the new Trends scale using overlapping weeks."""
    fresh = fresh.assign(search_interest=fresh["search_interest"].astype(float))
    merged = signals.merge(fresh, on=["week_end", "ticker"], how="left", suffixes=("", "_new"))
    overlap = merged.dropna(subset=["search_interest", "search_interest_new"])
    overlap = overlap[overlap["search_interest"] > 0]
    if len(overlap) >= 4:
        factor = overlap["search_interest_new"].sum() / overlap["search_interest"].sum()
    else:
        factor = 1.0
    note = f"stitched on {len(overlap)} overlapping ticker-weeks, scale factor {factor:.3f}"

    old = merged["search_interest_new"].isna()
    merged.loc[old, "search_interest"] = (merged.loc[old, "search_interest"] * factor).round(1)
    merged.loc[~old, "search_interest"] = merged.loc[~old, "search_interest_new"]
    merged.loc[~old, "search_source"] = "google_trends"
    merged = merged.drop(columns="search_interest_new")

    # Weeks Trends returned that are not in the file yet.
    new_rows = fresh.merge(signals[["week_end", "ticker"]], on=["week_end", "ticker"],
                           how="left", indicator=True)
    new_rows = new_rows[new_rows["_merge"] == "left_only"].drop(columns="_merge")
    if len(new_rows):
        new_rows = new_rows.assign(search_source="google_trends")
        merged = pd.concat([merged, new_rows], ignore_index=True)
    return merged, note


# ----------------------------------------------------------------------------
# Pricing collectors
# ----------------------------------------------------------------------------

@dataclass
class PricingSnapshot:
    sku_count: int
    pct_on_markdown: float
    avg_discount_depth_pct: float
    collector: str


class PricingCollector(ABC):
    name = "base"

    @abstractmethod
    def collect(self, ticker: str) -> PricingSnapshot | None:
        """Return today's catalog snapshot, or None if unavailable."""


class ManualCsvCollector(PricingCollector):
    """
    Reads the newest row dated today (or the latest row) from
    data/manual_pricing/<TICKER>.csv with columns:
        date,sku_count,items_on_markdown,avg_discount_depth_pct
    Useful for counts taken by hand or exported from another tool.
    """
    name = "manual_csv"

    def collect(self, ticker: str) -> PricingSnapshot | None:
        path = MANUAL_DIR / f"{ticker}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, parse_dates=["date"])
        today = df[df["date"].dt.date == date.today()]
        if today.empty:
            return None
        row = today.iloc[-1]
        return PricingSnapshot(
            sku_count=int(row["sku_count"]),
            pct_on_markdown=round(100 * row["items_on_markdown"] / row["sku_count"], 2),
            avg_discount_depth_pct=float(row["avg_discount_depth_pct"]),
            collector=self.name,
        )


class JsonLdListingCollector(PricingCollector):
    """
    Counts products and markdowns from schema.org JSON-LD on a listing page.
    A product counts as marked down when its offer has both a current price and
    a higher list price (priceSpecification / highPrice).
    Respects robots.txt and sends a single request per page. Many large retailers
    block automated requests or render products client-side; in that case this
    returns None and the pipeline falls back.
    """
    name = "jsonld_listing"

    def __init__(self, sources: dict):
        self.sources = sources

    @staticmethod
    def allowed(url: str) -> bool:
        parts = urlparse(url)
        rp = robotparser.RobotFileParser(f"{parts.scheme}://{parts.netloc}/robots.txt")
        try:
            rp.read()
        except Exception:
            return False
        return rp.can_fetch(USER_AGENT, url)

    @staticmethod
    def products(html: str) -> list[dict]:
        import re
        found = []
        for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S | re.I):
            try:
                data = json.loads(block.strip())
            except json.JSONDecodeError:
                continue
            stack = data if isinstance(data, list) else [data]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if node.get("@type") == "Product":
                        found.append(node)
                    stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
                elif isinstance(node, list):
                    stack.extend(node)
        return found

    def collect(self, ticker: str) -> PricingSnapshot | None:
        url = self.sources.get(ticker, {}).get("listing_url")
        if not url:
            return None
        if not self.allowed(url):
            print(f"  {ticker}: robots.txt disallows {url}; skipping.")
            return None
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        except requests.RequestException as exc:
            print(f"  {ticker}: request failed ({exc}).")
            return None
        if resp.status_code != 200:
            print(f"  {ticker}: listing page returned HTTP {resp.status_code}.")
            return None
        items = self.products(resp.text)
        if not items:
            print(f"  {ticker}: no JSON-LD products on the page (likely rendered by JavaScript).")
            return None
        discounts = []
        for p in items:
            offers = p.get("offers") or {}
            offers = offers[0] if isinstance(offers, list) and offers else offers
            try:
                price = float(offers.get("price") or offers.get("lowPrice"))
                spec = offers.get("priceSpecification") or {}
                spec = spec[0] if isinstance(spec, list) and spec else spec
                list_price = float(spec.get("price") or offers.get("highPrice") or price)
            except (TypeError, ValueError, AttributeError):
                continue
            discounts.append(max(0.0, 1 - price / list_price) if list_price > 0 else 0.0)
        if not discounts:
            return None
        marked = [d for d in discounts if d >= 0.01]
        return PricingSnapshot(
            sku_count=len(discounts),
            pct_on_markdown=round(100 * len(marked) / len(discounts), 2),
            avg_discount_depth_pct=round(100 * float(np.mean(marked)), 2) if marked else 0.0,
            collector=self.name,
        )


def collect_pricing(tickers: list[str]) -> tuple[pd.DataFrame, dict]:
    collectors: list[PricingCollector] = [ManualCsvCollector(), JsonLdListingCollector(PRICING_SOURCES)]
    rows, status = [], {}
    for t in tickers:
        snap = None
        for c in collectors:
            snap = c.collect(t)
            if snap:
                break
        if snap:
            rows.append({"date": date.today(), "ticker": t, **snap.__dict__})
            status[t] = f"live ({snap.collector})"
        else:
            status[t] = "no live snapshot"
    return pd.DataFrame(rows), status


def append_snapshots(new: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(SNAPSHOTS_CSV, parse_dates=["date"]) if SNAPSHOTS_CSV.exists() else pd.DataFrame()
    if len(new):
        new = new.assign(date=pd.to_datetime(new["date"]))
        allrows = pd.concat([old, new], ignore_index=True)
        allrows = allrows.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"])
        allrows.to_csv(SNAPSHOTS_CSV, index=False, date_format="%Y-%m-%d")
        return allrows
    return old


# ----------------------------------------------------------------------------
# Weekly rows
# ----------------------------------------------------------------------------

def load_signals() -> pd.DataFrame:
    if not SIGNALS_CSV.exists():
        sys.exit("ERROR: data/alt_data_signals.csv not found. Run src/seed_historical_data.py first.")
    df = pd.read_csv(SIGNALS_CSV)
    df["week_end"] = pd.to_datetime(df["week_end"]).dt.date
    # Keep signal columns as floats: rescaling and averaging produce decimals, and
    # pandas 3 refuses to write decimals into a whole-number column.
    for col in ("search_interest", "pct_on_markdown", "avg_discount_depth_pct"):
        df[col] = df[col].astype(float)
    for col in ("search_source", "pricing_source"):
        if col not in df.columns:
            df[col] = df["data_source"]
    return df


def add_missing_weeks(signals: pd.DataFrame, snapshots: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, list]:
    """Create rows for completed weeks after the last stored week."""
    latest_done = last_saturday(date.today())
    added = []
    new_rows = []
    for t in tickers:
        hist = signals[signals["ticker"] == t].sort_values("week_end")
        week = hist["week_end"].max() + timedelta(days=7)
        while week <= latest_done:
            start = pd.Timestamp(week - timedelta(days=6))
            snap = (snapshots[(snapshots["ticker"] == t) & (snapshots["date"] >= start)
                              & (snapshots["date"] <= pd.Timestamp(week))] if len(snapshots) else pd.DataFrame())
            if len(snap):
                pricing = {
                    "sku_count": int(round(snap["sku_count"].mean())),
                    "pct_on_markdown": round(snap["pct_on_markdown"].mean(), 1),
                    "avg_discount_depth_pct": round(snap["avg_discount_depth_pct"].mean(), 1),
                    "pricing_source": "live",
                }
            else:
                last4 = hist.tail(4)
                pricing = {
                    "sku_count": int(round(last4["sku_count"].mean())),
                    "pct_on_markdown": round(last4["pct_on_markdown"].mean(), 1),
                    "avg_discount_depth_pct": round(last4["avg_discount_depth_pct"].mean(), 1),
                    "pricing_source": "fallback_carry_forward",
                }
            new_rows.append({
                "week_end": week, "ticker": t,
                "search_interest": np.nan, "search_source": "pending",
                **pricing,
            })
            added.append(f"{t} {week}")
            week += timedelta(days=7)
    if new_rows:
        signals = pd.concat([signals, pd.DataFrame(new_rows)], ignore_index=True)
    return signals, added


def finalize(signals: pd.DataFrame) -> pd.DataFrame:
    """Fiscal labels, carry search forward where Trends was unavailable, row-level source."""
    sec = pd.read_csv(SEC_CSV)
    out = []
    for t, g in signals.groupby("ticker", sort=False):
        g = g.sort_values("week_end").copy()
        if t in set(sec["ticker"]):
            find = quarter_lookup(sec, t)
            labels = [find(pd.Timestamp(d)) for d in g["week_end"]]
            g["fiscal_year"] = [int(r["fiscal_year"]) for r, _ in labels]
            g["fiscal_quarter"] = [r["fiscal_quarter"] for r, _ in labels]
            g["quarter_reported"] = [not carried for _, carried in labels]
        missing = g["search_interest"].isna()
        if missing.any():
            g["search_interest"] = g["search_interest"].ffill()
            g.loc[missing, "search_source"] = "fallback_carry_forward"
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["pricing_source"] = df["pricing_source"].fillna("none")
    live = (df["search_source"] == "google_trends") | (df["pricing_source"] == "live")
    synthetic = (df["search_source"] == "synthetic_seed") & (df["pricing_source"] == "synthetic_seed")
    df["data_source"] = np.where(live, "live", np.where(synthetic, "synthetic_seed", "mixed_fallback"))
    df["search_interest"] = df["search_interest"].round(1)
    return df[SIGNAL_COLUMNS].sort_values(["week_end", "ticker"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Collect daily alt-data and update data/alt_data_signals.csv")
    ap.add_argument("--skip-trends", action="store_true")
    ap.add_argument("--trends-timeframe", default="today 12-m",
                    help='Google Trends window. Weekly data needs >= ~9 months, e.g. "today 12-m" or "today 5-y".')
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    MANUAL_DIR.mkdir(exist_ok=True)
    signals = load_signals()
    tickers = list(dict.fromkeys(signals["ticker"]))
    status: dict = {}

    print("Pricing snapshots...")
    snaps_today, status["pricing"] = collect_pricing(tickers)
    snapshots = append_snapshots(snaps_today)
    for t, s in status["pricing"].items():
        print(f"  {t}: {s}")

    signals, added = add_missing_weeks(signals, snapshots, tickers)
    status["weeks_added"] = added
    print(f"New completed weeks: {len(added)}")

    if args.skip_trends:
        status["trends"] = "skipped"
    else:
        print(f"Google Trends ({args.trends_timeframe}, geo={TRENDS_GEO})...")
        fresh = fetch_trends(args.trends_timeframe)
        if fresh is None:
            status["trends"] = "unavailable; search interest carried forward"
            print("  Trends unavailable. Search interest carried forward for new weeks.")
        else:
            signals, note = stitch_search(signals, fresh)
            status["trends"] = f"ok: {len(fresh)} ticker-weeks, {note}"
            print(f"  OK: {note}")

    signals = finalize(signals)
    signals.to_csv(SIGNALS_CSV, index=False)
    write_status(status)

    mix = signals.groupby("data_source").size().to_dict()
    print(f"\nWrote {len(signals)} rows to {SIGNALS_CSV.relative_to(ROOT)} | row sources: {mix}")
    print(f"Status written to {STATUS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
