# Retail Alternative Data & KPI Tracker
### Specialty Apparel: ANF · LULU · AEO

**Coverage:** Abercrombie & Fitch (ANF), Lululemon Athletica (LULU), American Eagle Outfitters (AEO)
**Signals:** Search interest (revenue / comps), promotional intensity (gross margin)
**Benchmark:** Quarterly GAAP revenue and gross margin from SEC EDGAR XBRL
**Dashboard:** FINOS Perspective (WebAssembly), static, served from GitHub Pages

> **Data status.** Out of the box, every alt-data row is `synthetic_seed`: simulated data
> anchored to real reported fundamentals so the dashboard works on day one. Live rows are
> tagged `live` (or `mixed_fallback` when one signal is carried forward). The header badge
> shows the live vs. synthetic mix at all times. Do not draw conclusions from synthetic rows.

---

## 1. Investment question

Specialty apparel earnings move on two things the market only sees once a quarter:
**top-line momentum** (comps) and **merchandise margin** (how much product had to be
marked down to clear). Both leave footprints in public data weeks before the print:

| Fundamental | Alt-data proxy | Expected relationship |
|---|---|---|
| Revenue growth / comps | Google Trends brand search interest, 4-week rolling YoY | Positive: rising search leads rising sales |
| Gross margin % | Share of online catalog on markdown, average discount depth | Negative: more and deeper markdowns compress margin |

The tracker aligns weekly signals with each company's fiscal calendar so a quarter's
signals can be compared with that quarter's reported results, and with peers.

## 2. Data sources and construction

**SEC EDGAR (`src/sec_edgar_fetcher.py`).** Quarterly revenue and gross profit from the
`companyfacts` XBRL API. Single quarters come from 10-Qs. Q4 is derived as fiscal year
(10-K) minus Q1–Q3, because companies never file Q4 on its own. Year-to-date values are
excluded, restated values use the most recent filing, and both the **first** and **latest**
filing dates are kept. Fiscal years are 52/53 weeks ending late January / early February;
"fiscal 2026" is the year that starts in early 2026.

**Search interest (`src/alt_data_collector.py`).** Weekly Google Trends interest for
"Abercrombie", "lululemon" and "American Eagle" (US), pulled in a single request so the
brands share a scale. Trends rescales every request to 0–100, so each pull is stitched
onto stored history using the ratio over overlapping weeks.

**Promotional intensity (`src/alt_data_collector.py`).** Pluggable collectors return a daily
catalog snapshot (SKU count, % on markdown, average discount depth), averaged into weeks.
Included: a manual CSV importer and a schema.org JSON-LD listing reader that checks
robots.txt first. Retailer URLs are deliberately left blank: check each site's terms of use
before enabling automated collection.

**Feed (`src/build_arrow_feed.py`).** Merges everything into one weekly table and writes
`data/dashboard_feed.arrow` (Apache Arrow IPC), which the browser loads straight into a
Perspective WebAssembly worker. No server is involved.

## 3. Point-in-time discipline

Two sets of fundamental columns are carried on every week:

* `asof_*`: the latest quarter **first filed** on or before that week. This is what an
  analyst could actually have known. Use it for signals and screens.
* `qtr_*`: the actual results of the fiscal quarter the week belongs to, known only after
  the company reports. Use it to test whether a signal predicted the outcome.

10-Qs and 10-Ks repeat prior-year quarters as comparatives, so a quarter's most recent filing
date is often a year after the number went public. Using that date would make every
point-in-time column lag by a year; the build uses `first_filed_date` instead.

## 4. Signals in the feed

| Column | Definition |
|---|---|
| `search_4wk_yoy_pct` | 4-week avg search vs. the same 4 weeks a year earlier |
| `search_yoy_vs_peers_pts` | Ticker's search YoY minus the average of the other two |
| `pct_on_markdown`, `markdown_yoy_pts` | Share of catalog on sale; change vs. same week last year |
| `markdown_vs_peers_pts` | Markdown share minus the peer average |
| `search_vs_reported_gap_pts` | Quarter-to-date search YoY minus last reported revenue YoY. Positive = demand running ahead of the last print |
| `markdown_pressure_pts` | Quarter-to-date markdown YoY change. Positive = more discounting than last year (margin risk) |

The last two are labelled *consensus variance proxies*: no consensus estimates are used.
They show where alt data disagrees with the most recent reported trend.

## 5. Dashboard views

1. **Cross-Peer Discounting vs. Gross Margin.** Average markdown share and reported gross
   margin by fiscal quarter and ticker (grouped bars), plus a scatter tab with one dot per
   ticker-quarter.
2. **Search Momentum.** 4-week rolling YoY search interest by ticker, to spot inflections
   ahead of earnings.
3. **Raw Signal & Fundamental Screener.** Latest week per ticker with green/red heat maps.
   Markdown columns are color-inverted: a rise is shown red because it is margin-negative.

Every Perspective panel can be re-pivoted, filtered or switched to another chart type from
its settings menu.

## 6. Known limitations

* **pytrends is unmaintained.** The library is archived and Google frequently returns HTTP 429.
  The collector retries with backoff, then carries search interest forward and records the
  failure in `data/collector_status.json` rather than failing the job. Google's official
  Trends API is in limited alpha; a paid Trends API can be swapped into `fetch_trends()`.
* **Retail sites block bots.** Large retailers commonly use bot protection and render
  products with JavaScript, so the JSON-LD reader may return nothing. The manual CSV
  collector always works.
* **Gross margin definitions differ.** ANF reports cost of sales *excluding* depreciation and
  amortization, so its gross margin reads higher than a fully loaded figure and is not
  strictly comparable with LULU and AEO. Comparisons over time within a ticker are cleaner.
* **2026 tariff refunds distort margins.** Several retailers recorded IEEPA tariff refunds as
  a reduction of cost of sales in 2026. Lululemon, for example, said refunds added 560 bps to
  Q2 FY2026 gross margin. In affected quarters, reported margin overstates underlying
  merchandise margin, and the markdown-to-margin relationship will look weaker.
* **Two years of seed history leaves one year of YoY.** Year-over-year features need a full
  prior year. Run `python src/seed_historical_data.py --weeks 156` for two full years of YoY.
* **Synthetic data is synthetic.** Seed rows are built to correlate with reported KPIs at
  realistic strength (roughly 0.5–0.8 at the quarterly level) so the dashboard behaves
  plausibly. They are not evidence of anything.

## 7. Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name you@domain.com"

python src/sec_edgar_fetcher.py        # quarterly fundamentals
python src/seed_historical_data.py     # synthetic history (once)
python src/alt_data_collector.py       # daily live collection
python src/build_arrow_feed.py         # rebuild data/dashboard_feed.arrow

python -m http.server 8000             # then open http://localhost:8000
```

`index.html` must be served over HTTP (not opened as a file) so the browser can fetch the
Arrow feed. GitHub Pages does this automatically.

**Inside FINOS Workspace (no GitHub needed).** The portfolio-analytics FastAPI backend has a
`/retail_alt_data` widget that reads this folder's `index.html` and `data/dashboard_feed.arrow`
on every request and embeds the feed in the page. Run the pipeline, refresh the widget, and the
new data appears. Point it at a different folder with the `TRACKER_DIR` environment variable.

**Automation.** `.github/workflows/daily_ingest.yml` runs daily at 11:00 UTC (6:00 AM EST),
refreshes SEC data on Mondays, collects alt data, rebuilds the feed and commits it. Add a
repository secret `SEC_USER_AGENT` with your name and email.

---
*For research and educational use. Not investment advice.*
