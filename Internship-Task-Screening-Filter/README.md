# LLM Narrator Screening Layer — STI 30

A prototype **deterministic screen** that decides which of the 30 Straits Times Index
constituents are worth passing to an LLM for narration, and which can be filtered out
cheaply. Names that pass are handed to the narrator as a structured JSON payload that
carries the numbers, the reasons, and the data-quality caveats behind each signal.

**Latest run (data as of 2026-12-10): 12 of 30 names pass, 18 are filtered out.**

---

## Quick start

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name sti-screen --display-name "Python (sti-screen)"
```

The last line registers the `.venv` as a Jupyter kernel. Without it, Jupyter may run the
notebook on a different Python (e.g. an existing Anaconda `python3` kernel) that does not
have the packages installed.

Run the whole pipeline headless (re-executes the notebook in place):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=sti-screen screen.ipynb
```

…or open `screen.ipynb` in Jupyter / VS Code, select the **Python (sti-screen)** kernel,
and run all cells.

By default the notebook reads the **cached snapshot in `data/`**, so it reproduces the
exact results below with no network access. To pull fresh data from Yahoo Finance, set
`REFRESH = True` in the Parameters cell (takes about a minute; new files are written to
`data/` with today's date and become the snapshot used on later runs).

### Parameters (notebook section 2)

| Parameter | Default | Meaning |
|---|---|---|
| `YEARS` | `1` | Price history in years. Change to `n` for `n` years. |
| `REFRESH` | `False` | `True` pulls fresh data from Yahoo instead of the cache. |
| `THRESHOLD` | `1.0` | \|z\| at or above this flags a filter (either tail). |
| `MIN_FLAGS` | `2` | Number of flagged filters needed to pass a name to the LLM. |

---

## Outputs

Written to `output/` on every run:

| File | Contents |
|---|---|
| `screen_<date>.csv` | One row per name: each filter's z-score, number of flags, PASS / filter out, and why. |
| `llm_payload_<date>.json` | What the narrator receives: a batch `header` plus one entry per passing name. |
| `cleaning_log_<date>.csv` | Every data-cleaning rule that fired: ticker, rule, filters affected, plain-English note. |

---

## How it works

```
Universe ──► DataLoader ──► DataCleaner ──► Filters (×5) ──► ScreeningPipeline ──► JSON payload
 30 names     yfinance,      classify,       z-score,         pass if ≥2            header +
 + ^STI       cached CSVs    clean, build    flag tails       filters flag          one entry per
                             metrics,                                               passing name
                             winsorise, z
```

All logic lives in the `screener/` package; the notebook is a short walkthrough that calls it.

| Module | Class | Responsibility |
|---|---|---|
| `universe.py` | `Universe` | Pulls the STI constituent list from Yahoo Finance (cached as `data/universe_sti_<date>.csv`); benchmark `^STI`. |
| `data.py` | `DataLoader` | Pulls prices, `Ticker.info` fields, cash-flow / balance-sheet / income-statement items, sector & industry, and FX rates from yfinance. Caches each dataset as a dated CSV. |
| `data.py` | `DataCleaner` | Classifies banks since FCF was used as a factor for other stocks but does not behave the same for Banks, cleans prices, converts currencies, builds raw factor metrics, winsorises and z-scores them, and logs every rule that fires. |
| `filters.py` | `Filter` + 5 subclasses | Each turns data into one score per name, re-z-scores it across the universe, and flags either tail. |
| `pipeline.py` | `ScreeningPipeline` | Runs the filters, applies the pass rule, and builds the JSON payload. |

### The five filters

| Filter | Score | High tail | Low tail | Min coverage (standard / bank) |
|---|---|---|---|---|
| Momentum | 12-1 month price return (skips the latest month) | strong momentum | weak momentum | 1/1 |
| Value | equal-weight z of earnings yield, forward earnings yield, book-to-price, EBITDA/EV | cheap | expensive | 3/4 / 3/3 |
| Earnings | equal-weight z of earnings growth, revenue growth, change in FCF ÷ market cap | strong growth | weak growth | 2/3 / 1/2 |
| Capital allocation | equal-weight z of shareholder yield (dividends + net buybacks), FCF yield | high cash return | low cash return | 1/2 / 1/1 |
| Volatility | beta to `^STI` from weekly (Friday) returns | high beta | low beta | 1/1 |

**Design choices**

- **Both tails flag.** The screen asks *what is worth narrating*, not *what is worth
  buying*: "cheapest bank on 3 of 4 measures" and "momentum has collapsed" are both stories.
  A name sitting near the average on everything is not.
- **Pass rule: at least 2 of 5 filters flag.** One extreme on its own is often noise
  (a one-off special dividend); two or more is usually a real story.
- **Equal weights over available factors.** If a name is missing a factor, the weights are
  spread over the factors it has, subject to the minimum coverage above. Missing data is
  never imputed.
- **One threshold for every filter.** Composite scores are re-z-scored across the 30 names,
  so `|z| ≥ 1` means the same thing for every filter.
- **Value metrics are yields** (earnings / price, not price / earnings), so negative
  earnings rank as expensive instead of breaking the ordering.

---

## Data handling

All data comes from Yahoo Finance via `yfinance`. Notable cleaning steps — each is written to
the cleaning log and, where it affects a flagged signal, into the LLM payload:

| Issue | Handling |
|---|---|
| **Currencies.** DFI Retail, Hongkong Land and Jardine Matheson trade in USD on SGX; Wilmar, Yangzijiang and ThaiBev report in USD, CNY and THB. | Prices are converted to SGD (the benchmark's currency) at daily FX. Statement figures are converted to the quote currency before forming any ratio. |
| **Banks** (DBS, OCBC, UOB, identified by Yahoo industry "Banks – …"). FCF and EBITDA are not meaningful for banks, and Yahoo's growth fields are missing or wrong (UOB `revenueGrowth` = +53% while its statements show net interest income −3%). | `is_bank` flag. EBITDA/EV, FCF yield and FCF change are dropped from the bank's factor set (not counted as missing). Bank earnings growth = annual net income growth; bank revenue growth = annual net interest income growth. |
| **Outliers.** With 30 names, one extreme value (City Developments' FCF change of −47% of market cap) would dominate the mean and standard deviation. | Each factor is winsorised at its 5th / 95th percentile before z-scoring. No names are dropped. Caps are noted in the payload. |
| **Free cash flow growth off small bases** (e.g. +557% for Singtel). | Replaced by change in FCF ÷ market cap, which is always defined and comparable across names. |
| **SGX tick sizes.** Low-priced stocks often close flat for several days. | Stale-price check only fires after 10 identical closes. |

---

## The LLM payload

`output/llm_payload_<date>.json` has two parts:

- **`header`** (sent once): universe, as-of date, benchmark, base currency, pass rule, how to
  read `z` / `inputs` / `coverage` / `factor_set`, what each filter's tails mean, and narrator
  instructions (e.g. *narrate only what is in the payload; do not invent figures*).
- **`names`**: one entry per passing name with its identity (name, type, sector, industry),
  the decision, and all five signals — flagged ones first. Each signal has its `z`, `signal`,
  `coverage`, `factor_set` and raw `inputs` (as decimals). Flagged and insufficient-data
  signals also carry `data_quality`: the cleaning notes that affect that filter.

Abridged example (UOB):

```json
{
  "ticker": "U11.SI", "name": "United Overseas Bank", "type": "Bank",
  "decision": {"passed": true, "n_flags": 3, "flagged": ["volatility", "capital_allocation", "earnings"]},
  "signals": [
    {"filter": "earnings", "flagged": true, "signal": "weak growth", "z": -1.415,
     "coverage": "2/2", "factor_set": "bank",
     "inputs": {"earnings_growth": -0.229, "revenue_growth": -0.033},
     "data_quality": ["Yahoo's revenue growth figure (+53.3%) is unreliable for banks; used net interest income growth from the annual statements instead (-3.3%, fiscal year ending 2025-12-31 vs 2024-12-31).", "..."]},
    "..."
  ]
}
```

---

## Universe

The 30 STI constituents are pulled from Yahoo Finance's STI components table
(https://sg.finance.yahoo.com/quote/%5ESTI/components/) and cached as
`data/universe_sti_<date>.csv`. Later runs reuse the latest cached list unless
`REFRESH = True`; if the page cannot be fetched (e.g. a layout change), the pipeline falls
back to the cached list. The current snapshot is from 2026-12-10. Each name's type
(19 companies, 8 REITs, 3 banks) is derived from its Yahoo industry. The official source
is the FTSE Russell / SGX STI factsheet, and membership should be checked against it before
relying on the list.

---

## Known limitations

- **Survivorship bias.** The universe is today's constituents; a backtest specific to the behaviour of STI stocks would need
  point-in-time membership.
- **REITs** issue units to fund acquisitions, so their net buyback yield is structurally
  negative, and their earnings include property revaluations. They are scored like other
  companies here.
- **Property developers and shipbuilders** have lumpy FCF and earnings (development spend,
  divestment gains, long contracts) that a one-year window reads as extreme.
- **Group overlap.** Jardine Matheson owns large stakes in Hongkong Land and DFI Retail, so
  one corporate story can surface as several names.
- **Staleness.** Bank growth and FCF change use the latest fiscal year (FY2025); other
  growth fields come from Yahoo's more recent figures.
- **Yahoo Finance** is a free, unofficial source; fields occasionally come back partial (the
  loader retries) or wrong (see banks above).

---

## Project layout

```
├── requirements.txt
├── screen.ipynb            # walkthrough: run top to bottom
├── screener/
│   ├── __init__.py
│   ├── universe.py         # Universe
│   ├── data.py             # DataLoader, DataCleaner
│   ├── filters.py          # Filter base, 5 filters, ScreenData
│   └── pipeline.py         # ScreeningPipeline, JSON payload
├── data/                   # universe list + cached Yahoo snapshot (dated CSVs)
└── output/                 # screen, LLM payload, cleaning log (dated)
```
