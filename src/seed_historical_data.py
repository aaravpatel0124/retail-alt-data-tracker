"""
Seed two years of SYNTHETIC weekly alt-data so the dashboard works on day one.

Every row is labelled data_source = "synthetic_seed". These numbers are NOT
real observations. They are simulated to behave like real signals and are
anchored to the actual SEC-reported fundamentals in data/historical_sec_kpis.csv:

* search_interest     Google-Trends-style 0-100 index. Its year-over-year change
                      tracks each quarter's reported revenue growth (plus noise),
                      with holiday and back-to-school seasonality.
* pct_on_markdown     Share of the online catalog on sale. Moves opposite to the
                      quarter's reported gross margin (more markdowns, lower margin),
                      with January and July clearance spikes.
* avg_discount_depth  Average % off on marked-down items.
* sku_count           Size of the online catalog.

Live data from the step 2 collector is appended with data_source = "live", so the
two can always be told apart (and the synthetic rows dropped later).

Weeks end on Saturday, matching the retail 4-5-4 calendar.

Usage
-----
    python src/seed_historical_data.py              # requires historical_sec_kpis.csv
    python src/seed_historical_data.py --weeks 104 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SEC_CSV = DATA_DIR / "historical_sec_kpis.csv"
OUTPUT_CSV = DATA_DIR / "alt_data_signals.csv"

# Per-brand baselines for the simulation (illustrative, not measured).
PROFILE = {
    "ANF":  {"search_base": 45, "sku_base": 2400, "markdown_base": 22.0, "depth_base": 32.0},
    "LULU": {"search_base": 70, "sku_base": 1900, "markdown_base": 12.0, "depth_base": 27.0},
    "AEO":  {"search_base": 60, "sku_base": 3100, "markdown_base": 30.0, "depth_base": 38.0},
}
DEFAULT_PROFILE = {"search_base": 50, "sku_base": 2500, "markdown_base": 20.0, "depth_base": 30.0}

SEARCH_BETA = 0.8      # search YoY moves ~0.8x revenue YoY
MARKDOWN_BETA = 1.6    # +1 pt of gross margin vs normal -> ~1.6 pts fewer items on sale

# Quarter-level shocks unrelated to fundamentals. Without them the synthetic signals
# line up with reported KPIs almost perfectly (corr ~0.98), which would make any
# backtest on demo data look far better than real alt-data ever does. With them the
# quarterly correlation lands roughly in the 0.5-0.8 range.
SEARCH_QTR_NOISE = 0.10     # +/- 10% search level shock per fiscal quarter
MARKDOWN_QTR_NOISE = 2.5    # +/- 2.5 pts markdown shock per fiscal quarter


def last_saturday(today: date) -> date:
    return today - timedelta(days=(today.weekday() - 5) % 7)


def seasonal_search(week_end: pd.Timestamp) -> float:
    """Holiday peak (Nov-Dec), back-to-school bump (Aug), quiet Jan-Feb."""
    doy = week_end.day_of_year
    holiday = 0.45 * np.exp(-((doy - 350) / 18.0) ** 2) + 0.25 * np.exp(-((doy - 330) / 10.0) ** 2)
    bts = 0.15 * np.exp(-((doy - 225) / 14.0) ** 2)
    lull = -0.12 * np.exp(-((doy - 30) / 20.0) ** 2)
    return 1.0 + holiday + bts + lull


def seasonal_markdown(week_end: pd.Timestamp) -> float:
    """Clearance in January and July, Black Friday promotions in late November."""
    doy = week_end.day_of_year
    return (8.0 * np.exp(-((doy - 15) / 12.0) ** 2)
            + 6.0 * np.exp(-((doy - 195) / 12.0) ** 2)
            + 7.0 * np.exp(-((doy - 332) / 5.0) ** 2))


def quarter_lookup(sec: pd.DataFrame, ticker: str):
    """Return a function mapping a week-end date to that ticker's fiscal quarter row."""
    q = sec[sec["ticker"] == ticker].sort_values("period_end").reset_index(drop=True)
    starts = pd.to_datetime(q["period_start"]).values
    ends = pd.to_datetime(q["period_end"]).values

    def find(d: pd.Timestamp) -> tuple[pd.Series, bool]:
        hit = np.where((starts <= d.to_datetime64()) & (ends >= d.to_datetime64()))[0]
        if len(hit):
            return q.iloc[hit[0]], False
        # Week falls after the latest reported quarter. Keep that quarter's KPIs, but
        # roll the fiscal calendar forward (13-week quarters) so the label is right.
        last = q.iloc[-1].copy()
        steps = int((d - pd.Timestamp(last["period_end"])).days // 91) + 1
        qn = int(str(last["fiscal_quarter"])[1]) + steps
        last["fiscal_year"] = int(last["fiscal_year"]) + (qn - 1) // 4
        last["fiscal_quarter"] = f"Q{(qn - 1) % 4 + 1}"
        return last, True

    return find


def simulate_ticker(ticker: str, sec: pd.DataFrame, weeks: pd.DatetimeIndex,
                    rng: np.random.Generator) -> pd.DataFrame:
    prof = PROFILE.get(ticker, DEFAULT_PROFILE)
    find = quarter_lookup(sec, ticker)
    q_all = sec[sec["ticker"] == ticker]
    gm_mean = q_all["gross_margin_pct"].mean()
    gm_mean_by_q = q_all.groupby("fiscal_quarter")["gross_margin_pct"].mean().to_dict()

    # Simulate one extra year so week 1 has a "same week last year" to grow from.
    full = pd.date_range(weeks[0] - pd.Timedelta(weeks=52), weeks[-1], freq="W-SAT")
    level = {}
    rows = []
    shocks: dict[tuple, tuple[float, float]] = {}
    for d in full:
        qrow, carried = find(d)
        g = qrow["revenue_yoy_pct"] / 100 if pd.notna(qrow["revenue_yoy_pct"]) else 0.0
        qkey = (qrow["fiscal_year"], qrow["fiscal_quarter"])
        if qkey not in shocks:
            shocks[qkey] = (rng.normal(0, SEARCH_QTR_NOISE), rng.normal(0, MARKDOWN_QTR_NOISE))
        s_shock, m_shock = shocks[qkey]

        # Search interest: last year's level grown by ~0.8x revenue growth, plus noise.
        prev = level.get(d - pd.Timedelta(weeks=52))
        base = prof["search_base"] * seasonal_search(d)
        if prev is None:
            lvl = base * (1 + rng.normal(0, 0.03))
        else:
            season_ratio = seasonal_search(d) / seasonal_search(d - pd.Timedelta(weeks=52))
            lvl = prev * season_ratio * (1 + SEARCH_BETA * g + s_shock + rng.normal(0, 0.04))
        level[d] = max(lvl, 1.0)

        if d < weeks[0]:
            continue

        # Markdowns: inverse to the quarter's gross margin vs its usual level for that quarter.
        gm = qrow["gross_margin_pct"]
        gm_norm = gm_mean_by_q.get(qrow["fiscal_quarter"], gm_mean)
        gm_gap = (gm - gm_norm) if pd.notna(gm) and pd.notna(gm_norm) else 0.0
        markdown = (prof["markdown_base"] - MARKDOWN_BETA * gm_gap + seasonal_markdown(d)
                    + m_shock + rng.normal(0, 1.2))
        depth = prof["depth_base"] + 0.35 * (markdown - prof["markdown_base"]) + rng.normal(0, 1.0)
        skus = prof["sku_base"] * (1 + 0.06 * np.sin(2 * np.pi * (d.day_of_year - 60) / 365)) * (1 + rng.normal(0, 0.015))

        rows.append({
            "week_end": d.date(),
            "ticker": ticker,
            "search_interest_raw": level[d],
            "sku_count": int(round(skus)),
            "pct_on_markdown": float(np.clip(markdown, 0, 95)),
            "avg_discount_depth_pct": float(np.clip(depth, 5, 80)),
            "fiscal_year": int(qrow["fiscal_year"]),
            "fiscal_quarter": qrow["fiscal_quarter"],
            "quarter_reported": not carried,
            "data_source": "synthetic_seed",
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed synthetic historical alt-data (clearly labelled).")
    ap.add_argument("--weeks", type=int, default=104, help="Weeks of history (default 104 = 2 years).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducible output.")
    ap.add_argument("--end", help="Last week-ending Saturday, YYYY-MM-DD (default: most recent Saturday).")
    args = ap.parse_args()

    if not SEC_CSV.exists():
        sys.exit(f"ERROR: {SEC_CSV.relative_to(ROOT)} not found. Run src/sec_edgar_fetcher.py first.")

    sec = pd.read_csv(SEC_CSV)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp(last_saturday(date.today()))
    if end.weekday() != 5:
        sys.exit("ERROR: --end must be a Saturday.")
    weeks = pd.date_range(end=end, periods=args.weeks, freq="W-SAT")

    earliest_needed = weeks[0] - pd.Timedelta(weeks=52)
    if pd.to_datetime(sec["period_start"]).min() > earliest_needed:
        print("NOTE: SEC history is shorter than 3 years; early weeks reuse the oldest quarter.")

    rng = np.random.default_rng(args.seed)
    tickers = list(dict.fromkeys(sec["ticker"]))
    df = pd.concat([simulate_ticker(t, sec, weeks, rng) for t in tickers], ignore_index=True)

    # Google Trends scales all compared terms together so the single highest point = 100.
    df["search_interest"] = (df["search_interest_raw"] / df["search_interest_raw"].max() * 100).round(0).astype(int)
    df = df.drop(columns="search_interest_raw")
    df["pct_on_markdown"] = df["pct_on_markdown"].round(1)
    df["avg_discount_depth_pct"] = df["avg_discount_depth_pct"].round(1)

    cols = ["week_end", "ticker", "search_interest", "sku_count", "pct_on_markdown",
            "avg_discount_depth_pct", "fiscal_year", "fiscal_quarter", "quarter_reported", "data_source"]
    df = df[cols].sort_values(["week_end", "ticker"]).reset_index(drop=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Wrote {len(df)} rows ({args.weeks} weeks x {len(tickers)} tickers) to {OUTPUT_CSV.relative_to(ROOT)}")
    print(f"Range: {df['week_end'].min()} to {df['week_end'].max()} (weeks end Saturday)")
    print("All rows are data_source=synthetic_seed. They are simulated, not observed.\n")
    print(df.groupby("ticker")[["search_interest", "pct_on_markdown", "avg_discount_depth_pct", "sku_count"]]
            .mean().round(1).to_string())
    carried = (~df["quarter_reported"]).sum()
    if carried:
        print(f"\n{carried} rows fall after the latest reported quarter. Their fiscal labels are projected "
              "forward and they reuse the latest reported KPIs.")


if __name__ == "__main__":
    main()
