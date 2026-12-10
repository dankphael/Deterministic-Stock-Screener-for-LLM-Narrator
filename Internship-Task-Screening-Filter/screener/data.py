"""Data layer: fetch from yfinance (DataLoader) and clean/standardise (DataCleaner)."""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# --------------------------------------------------------------------------- #
# DataLoader
# --------------------------------------------------------------------------- #

INFO_FIELDS = [
    "shortName", "sector", "industry", "country", "currency", "financialCurrency",
    "marketCap", "currentPrice", "forwardPE", "trailingPE", "priceToBook",
    "enterpriseToEbitda", "netIncomeToCommon", "ebitda", "totalDebt", "totalCash",
    "earningsGrowth", "revenueGrowth", "dividendYield", "trailingAnnualDividendYield",
]

# Factors that are not defined for banks (excluded from banks' composites, not counted as missing).
BANK_NOT_APPLICABLE = ["ebitda_to_ev", "fcf_change_to_mcap", "fcf_yield"]

INCOME_ROWS = {
    "Net Interest Income": "nii",
    "Net Income Common Stockholders": "net_income",
}

CASHFLOW_ROWS = {
    "Free Cash Flow": "fcf",
    "Repurchase Of Capital Stock": "repurchase",
    "Issuance Of Capital Stock": "issuance",
    "Cash Dividends Paid": "dividends_paid",
}


class DataLoader:
    """Pulls prices, fundamentals and statements from yfinance.

    Every dataset is cached to ``data_dir`` as ``<name>_<YYYY-MM-DD>.csv``. By default
    the most recent cache is reused, so a rerun reproduces the same numbers; pass
    ``refresh=True`` to pull fresh data.
    """

    def __init__(self, tickers: list[str], benchmark: str = "^STI", years: int = 1,
                 data_dir: Path = Path("data"), refresh: bool = False):
        self.tickers = list(tickers)
        self.benchmark = benchmark
        self.years = years
        self.data_dir = Path(data_dir)
        self.refresh = refresh
        self.data_dir.mkdir(exist_ok=True)
        self.snapshot_dates: dict[str, str] = {}  # dataset -> date of the cache file used

    # ---- caching --------------------------------------------------------- #
    def _cached(self, name: str, fetch, index_col=0, parse_dates=False) -> pd.DataFrame:
        files = sorted(self.data_dir.glob(f"{name}_*.csv"))
        if files and not self.refresh:
            self.snapshot_dates[name] = files[-1].stem.rsplit("_", 1)[-1]
            return pd.read_csv(files[-1], index_col=index_col, parse_dates=parse_dates)
        df = fetch()
        today = date.today().isoformat()
        df.to_csv(self.data_dir / f"{name}_{today}.csv", index=index_col is not None)
        self.snapshot_dates[name] = today
        return df

    @property
    def snapshot_date(self) -> str | None:
        """Date of the oldest dataset used in this run (the effective as-of date)."""
        return min(self.snapshot_dates.values()) if self.snapshot_dates else None

    # ---- datasets -------------------------------------------------------- #
    def prices(self) -> pd.DataFrame:
        """Daily adjusted close in each ticker's quote currency. index=date, columns=tickers (+ benchmark)."""
        def fetch():
            px = yf.download(self.tickers + [self.benchmark], period=f"{self.years}y",
                             auto_adjust=True, progress=False)["Close"]
            px.index = pd.to_datetime(px.index).tz_localize(None)
            return px
        return self._cached(f"prices_{self.years}y", fetch, parse_dates=True)

    def info(self) -> pd.DataFrame:
        """One row per ticker with the ``Ticker.info`` fields we use."""
        def fetch():
            rows = {}
            for t in self.tickers:
                for attempt in range(3):  # Yahoo sometimes returns a partial payload
                    try:
                        inf = yf.Ticker(t).info
                    except Exception:  # noqa: BLE001 - yfinance raises many types
                        inf = {}
                    if all(inf.get(k) is not None for k in ("marketCap", "netIncomeToCommon", "revenueGrowth")):
                        break
                    time.sleep(2 * (attempt + 1))
                rows[t] = {f: inf.get(f) for f in INFO_FIELDS}
            return pd.DataFrame.from_dict(rows, orient="index")
        return self._cached("info", fetch)

    def sectors(self) -> pd.DataFrame:
        """Sector and industry per ticker (Yahoo classification), from ``info()``.

        Raises if any ticker lacks an industry, because the bank flag depends on it.
        """
        sec = self.info()[["sector", "industry"]]
        missing = sec.index[sec["industry"].isna()].tolist()
        if missing:
            raise ValueError(f"No industry classification for {missing}; cannot identify banks")
        return sec

    def statements(self) -> pd.DataFrame:
        """Cash-flow and balance-sheet items per ticker (in ``financialCurrency``).

        TTM figures are the sum of the last 4 quarters when 4 are available, else the
        latest fiscal year (semi-annual reporters). FCF change uses the last two fiscal years.
        Annual net interest income and net income (FY0, FY-1) are kept for the bank earnings factors.
        """
        def fetch():
            rows = {}
            for t in self.tickers:
                tk = yf.Ticker(t)
                row: dict = {}
                try:
                    q, a, bs, inc = tk.quarterly_cashflow, tk.cashflow, tk.balance_sheet, tk.income_stmt
                except Exception:  # noqa: BLE001
                    rows[t] = row
                    continue
                use_q = q is not None and q.shape[1] >= 4 and "Free Cash Flow" in q.index \
                    and q.loc["Free Cash Flow"].iloc[:4].notna().all()
                row["ttm_source"] = "quarterly" if use_q else "annual"
                for src, col in CASHFLOW_ROWS.items():
                    if use_q and src in q.index:
                        row[f"{col}_ttm"] = q.loc[src].iloc[:4].sum(min_count=4)
                    elif a is not None and src in a.index:
                        row[f"{col}_ttm"] = a.loc[src].iloc[0]
                if a is not None and "Free Cash Flow" in a.index and a.shape[1] >= 2:
                    row["fcf_fy0"], row["fcf_fy1"] = a.loc["Free Cash Flow"].iloc[:2].tolist()
                if bs is not None and "Stockholders Equity" in bs.index:
                    row["equity"] = bs.loc["Stockholders Equity"].iloc[0]
                # Annual income lines, used for banks (Yahoo's growth fields are unreliable for them)
                for src, col in INCOME_ROWS.items():
                    if inc is not None and src in inc.index and inc.shape[1] >= 2:
                        row[f"{col}_fy0"], row[f"{col}_fy1"] = inc.loc[src].iloc[:2].tolist()
                if inc is not None and inc.shape[1] >= 2:
                    row["income_fy0_end"], row["income_fy1_end"] = [d.date().isoformat() for d in inc.columns[:2]]
                rows[t] = row
            return pd.DataFrame.from_dict(rows, orient="index")
        return self._cached("statements", fetch)

    def fx(self, currencies: list[str]) -> pd.DataFrame:
        """Daily USD per 1 unit of each currency. index=date, columns=currency codes (USD=1)."""
        ccys = sorted({c for c in currencies if isinstance(c, str) and c != "USD"})
        def fetch():
            raw = yf.download([f"{c}USD=X" for c in ccys], period=f"{self.years}y",
                              auto_adjust=True, progress=False)["Close"]
            raw = raw if isinstance(raw, pd.DataFrame) else raw.to_frame()
            raw.columns = [c.replace("USD=X", "") for c in raw.columns]
            raw.index = pd.to_datetime(raw.index).tz_localize(None)
            return raw
        out = self._cached(f"fx_{self.years}y", fetch, parse_dates=True)
        out["USD"] = 1.0
        return out


def _fmt_pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.1%}"


def _fmt_metric(metric: str, x) -> str:
    """Book-to-price reads as a ratio; everything else as a percentage."""
    if pd.isna(x):
        return "n/a"
    return f"{x:.2f}" if metric == "book_to_price" else _fmt_pct(x)


def _sentence(text: str) -> str:
    """Capitalise only the first letter (keeps 'EBITDA/EV' intact)."""
    return text[:1].upper() + text[1:]


METRIC_LABELS = {
    "earnings_yield": "earnings yield",
    "fwd_earnings_yield": "forward earnings yield",
    "book_to_price": "book-to-price",
    "ebitda_to_ev": "EBITDA/EV",
    "earnings_growth": "earnings growth",
    "revenue_growth": "revenue growth",
    "fcf_change_to_mcap": "change in free cash flow relative to market cap",
    "dividend_yield": "dividend yield",
    "net_buyback_yield": "net buyback yield",
    "shareholder_yield": "shareholder yield",
    "fcf_yield": "free cash flow yield",
}

PRICE_FILTERS = ["momentum", "volatility"]
STATEMENT_FILTERS = ["value", "earnings", "capital_allocation"]


# --------------------------------------------------------------------------- #
# DataCleaner
# --------------------------------------------------------------------------- #

class DataCleaner:
    """Stage A cleans raw data; stage B builds raw factor metrics and z-scores them.

    Every rule that fires is recorded in ``self.log`` with columns
        ticker   the name it applies to
        rule     short code for the rule (for counting)
        affects  comma-separated filters whose score this changes
        note     a plain-English sentence, passed to the LLM narrator
    """

    FACTOR_GROUPS = {
        "value": ["earnings_yield", "fwd_earnings_yield", "book_to_price", "ebitda_to_ev"],
        "earnings": ["earnings_growth", "revenue_growth", "fcf_change_to_mcap"],
        "capital_allocation": ["shareholder_yield", "fcf_yield"],  # shareholder = dividend + net buyback
    }

    # Which filter each metric feeds (helper columns feed their composite's filter).
    METRIC_FILTER = {**{m: g for g, ms in FACTOR_GROUPS.items() for m in ms},
                     "dividend_yield": "capital_allocation", "net_buyback_yield": "capital_allocation"}

    def __init__(self, base_ccy: str = "SGD", ffill_limit: int = 3, max_missing: float = 0.10, stale_run: int = 10,
                 winsor: tuple[float, float] = (0.05, 0.95), winsor_note_min: float = 0.25):
        self.base_ccy = base_ccy
        self.ffill_limit = ffill_limit
        self.max_missing = max_missing
        self.stale_run = stale_run
        self.winsor = winsor
        self.winsor_note_min = winsor_note_min  # note a cap only if it moves the value by >= this share of the 5-95 range
        self._log: list[dict] = []

    @property
    def log(self) -> pd.DataFrame:
        return pd.DataFrame(self._log, columns=["ticker", "rule", "affects", "note"])

    def _note(self, ticker: str, rule: str, affects: list[str], note: str):
        self._log.append({"ticker": ticker, "rule": rule, "affects": ",".join(affects), "note": note})

    # ---- Stage A: classification ----------------------------------------- #
    BANK_INDUSTRY_PATTERN = r"^Banks"

    REIT_INDUSTRY_PATTERN = r"^REIT"

    def classify(self, sectors: pd.DataFrame) -> pd.DataFrame:
        """Add ``is_bank``, ``is_reit`` and ``type`` (Bank / REIT / Company) from Yahoo's industry.

        Banks: industries starting with "Banks". Exchanges (SGX) and payment networks are
        Financial Services but not banks. REITs: industries starting with "REIT".
        """
        out = sectors.copy()
        out["is_bank"] = out["industry"].str.contains(self.BANK_INDUSTRY_PATTERN, regex=True)
        out["is_reit"] = out["industry"].str.contains(self.REIT_INDUSTRY_PATTERN, regex=True)
        out["type"] = "Company"
        out.loc[out["is_reit"], "type"] = "REIT"
        out.loc[out["is_bank"], "type"] = "Bank"
        for t in out.index[out["is_bank"]]:
            self._note(t, "bank_factor_set", STATEMENT_FILTERS,
                       f"Classified as a bank (Yahoo industry: {out.at[t, 'industry']}), so EBITDA/EV, "
                       "free cash flow yield and change in free cash flow are not used: for banks, "
                       "deposits and loans run through cash flow and interest is revenue.")
        return out

    # ---- Stage A: prices -------------------------------------------------- #
    def clean_prices(self, prices: pd.DataFrame, info: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
        """Convert to the base currency, fill short gaps, drop thin histories, flag stale prints.

        Tickers not in ``info`` (the benchmark) are assumed to be quoted in the base currency.
        """
        px = prices.copy().sort_index()
        fx = fx.reindex(px.index).ffill().bfill()
        for t in px.columns:
            ccy = info.at[t, "currency"] if t in info.index else self.base_ccy
            if ccy != self.base_ccy:
                px[t] = px[t] * fx[ccy] / fx[self.base_ccy]
                self._note(t, "price_currency", PRICE_FILTERS,
                           f"Shares trade in {ccy}; prices were converted to {self.base_ccy} at daily "
                           "exchange rates, so returns and beta include currency moves.")

        missing = px.isna().mean()
        px = px.ffill(limit=self.ffill_limit)
        for t, m in missing.items():
            if m > self.max_missing:
                self._note(t, "thin_price_history", PRICE_FILTERS,
                           f"{m:.0%} of daily prices are missing, so momentum and beta were not computed.")
        px = px.loc[:, missing <= self.max_missing]

        for t in px.columns:
            s = px[t]
            run = s.diff().eq(0).astype(int).groupby(s.diff().ne(0).cumsum()).cumsum().max()
            if run + 1 >= self.stale_run:
                self._note(t, "stale_price", PRICE_FILTERS,
                           f"The closing price was unchanged for {run + 1} trading days in a row; "
                           "the price feed may be stale.")
        return px

    # ---- Stage A: fundamentals -> raw metrics ----------------------------- #
    def build_metrics(self, info: pd.DataFrame, statements: pd.DataFrame, fx: pd.DataFrame,
                      classification: pd.DataFrame) -> pd.DataFrame:
        """Raw factor metrics, all unit-free ratios with higher = more attractive.

        Statement amounts are in ``financialCurrency`` while market cap is in the quote
        ``currency``; we convert statements to the quote currency before dividing.
        """
        info = info.copy()
        st = statements.reindex(info.index)
        num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
        latest_fx = fx.ffill().iloc[-1]

        conv = pd.Series(1.0, index=info.index)
        for t in info.index:
            q, f = info.at[t, "currency"], info.at[t, "financialCurrency"]
            if isinstance(q, str) and isinstance(f, str) and q != f:
                if q in latest_fx and f in latest_fx:
                    conv[t] = latest_fx[f] / latest_fx[q]
                    self._note(t, "statement_currency", STATEMENT_FILTERS,
                               f"Reports its financials in {f} but trades in {q}; statement figures were "
                               f"converted at {conv[t]:.4g} {q} per {f} before calculating ratios.")
                else:
                    conv[t] = np.nan
                    self._note(t, "missing_fx", STATEMENT_FILTERS,
                               f"Reports in {f} but no {f}-to-{q} exchange rate was available, so "
                               "measures based on its financial statements are unknown.")

        mcap = num(info["marketCap"])
        stmt = lambda col: num(st[col]) * conv if col in st else pd.Series(np.nan, index=info.index)  # noqa: E731
        info_amt = lambda col: num(info[col]) * conv  # noqa: E731

        m = pd.DataFrame(index=info.index)
        # Value (yields, so negative earnings rank low rather than breaking the order)
        m["earnings_yield"] = info_amt("netIncomeToCommon") / mcap
        fpe = num(info["forwardPE"])
        m["fwd_earnings_yield"] = 1 / fpe.where(fpe != 0)
        m["book_to_price"] = stmt("equity") / mcap
        ev = mcap + info_amt("totalDebt").fillna(0) - info_amt("totalCash").fillna(0)
        m["ebitda_to_ev"] = info_amt("ebitda") / ev.where(ev > 0)
        # Earnings
        m["earnings_growth"] = num(info["earningsGrowth"])
        m["revenue_growth"] = num(info["revenueGrowth"])
        # Change in FCF scaled by market cap: defined even when last year's FCF was ~0 or
        # negative, where % growth explodes (e.g. +700% off a near-zero base).
        m["fcf_change_to_mcap"] = (stmt("fcf_fy0") - stmt("fcf_fy1")) / mcap
        # Capital allocation (dividends and repurchases are negative cash flows in yfinance)
        # A missing dividend/repurchase row means "none paid" only if the cash-flow statement exists.
        has_cf = stmt("fcf_ttm").notna()
        zero_if_cf = lambda s: s.where(s.notna() | ~has_cf, 0.0)  # noqa: E731
        m["dividend_yield"] = -zero_if_cf(stmt("dividends_paid_ttm")) / mcap
        m["net_buyback_yield"] = (-zero_if_cf(stmt("repurchase_ttm")) - zero_if_cf(stmt("issuance_ttm"))) / mcap
        m["shareholder_yield"] = m["dividend_yield"] + m["net_buyback_yield"]
        m["fcf_yield"] = stmt("fcf_ttm") / mcap

        # Bank earnings: Yahoo's info growth fields are missing or wrong for SGX banks (UOB
        # revenueGrowth = +53% while its statements show NII -3%), so for banks we use the
        # annual statements: net income growth as earnings growth and net interest income
        # (a bank's core revenue) growth as revenue growth.
        growth = lambda a, b: (a - b) / b.abs().where(b != 0)  # noqa: E731
        bank_mask = classification["is_bank"].reindex(m.index).fillna(False).astype(bool)
        for col, src in [("earnings_growth", "net_income"), ("revenue_growth", "nii")]:
            g = growth(stmt(f"{src}_fy0"), stmt(f"{src}_fy1"))
            src_label = {"net_income": "net income", "nii": "net interest income"}[src]
            for t in m.index[bank_mask]:
                fy0 = st["income_fy0_end"].get(t) if "income_fy0_end" in st else "latest"
                fy1 = st["income_fy1_end"].get(t) if "income_fy1_end" in st else "prior year"
                was = (f"Yahoo's {METRIC_LABELS[col]} figure ({_fmt_pct(m.at[t, col])}) is unreliable for banks"
                       if pd.notna(m.at[t, col]) else f"Yahoo has no {METRIC_LABELS[col]} figure for this bank")
                self._note(t, "bank_growth_from_statements", ["earnings"],
                           f"{was}; used {src_label} growth from the annual statements instead "
                           f"({_fmt_pct(g[t])}, fiscal year ending {fy0} vs {fy1}).")
            m.loc[bank_mask, col] = g[bank_mask]

        # Metrics that do not apply to banks: deposits and loans run through operating cash
        # flow (so FCF is meaningless) and interest is a bank's revenue (so EBITDA is too).
        banks = classification.index[classification["is_bank"]]
        m.loc[banks, BANK_NOT_APPLICABLE] = np.nan

        for col in m.columns:
            for t in m.index[m[col].isna()]:
                if t in banks and col in BANK_NOT_APPLICABLE:
                    continue  # not applicable, not missing
                self._note(t, "missing_metric", [self.METRIC_FILTER[col]],
                           f"{_sentence(METRIC_LABELS[col])} is not available from Yahoo; it was left "
                           "blank rather than estimated, and the score uses the remaining measures.")
        return m

    # ---- Stage B: standardise --------------------------------------------- #
    def standardise(self, metrics: pd.DataFrame) -> pd.DataFrame:
        """Winsorise each factor column at the configured percentiles (caps values, keeps every name), then z-score.

        Only the columns in ``FACTOR_GROUPS`` are standardised; helper columns such as
        dividend_yield and net_buyback_yield stay in ``metrics`` for transparency.
        """
        lo, hi = self.winsor
        z = pd.DataFrame(index=metrics.index)
        for col in [c for group in self.FACTOR_GROUPS.values() for c in group]:
            s = metrics[col]
            floor, cap = s.quantile(lo), s.quantile(hi)
            capped = s.clip(floor, cap)
            z[f"{col}_z"] = (capped - capped.mean()) / capped.std(ddof=1)
            material = (s - capped).abs() >= self.winsor_note_min * (cap - floor)
            for t in s.index[material]:
                side = "low" if s[t] < floor else "high"
                bound = capped[t]
                self._note(t, "winsorised", [self.METRIC_FILTER[col]],
                           f"{_sentence(METRIC_LABELS[col])} of {_fmt_metric(col, s[t])} is unusually {side} "
                           f"for this universe; it was capped at {_fmt_metric(col, bound)} when scoring, so "
                           "the raw figure is more extreme than its effect on the score.")
        return z
