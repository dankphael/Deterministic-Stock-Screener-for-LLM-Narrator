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

    # ---- caching --------------------------------------------------------- #
    def _cached(self, name: str, fetch, index_col=0, parse_dates=False) -> pd.DataFrame:
        files = sorted(self.data_dir.glob(f"{name}_*.csv"))
        if files and not self.refresh:
            return pd.read_csv(files[-1], index_col=index_col, parse_dates=parse_dates)
        df = fetch()
        df.to_csv(self.data_dir / f"{name}_{date.today().isoformat()}.csv", index=index_col is not None)
        return df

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

    def statements(self) -> pd.DataFrame:
        """Cash-flow and balance-sheet items per ticker (in ``financialCurrency``).

        TTM figures are the sum of the last 4 quarters when 4 are available, else the
        latest fiscal year (semi-annual reporters). FCF growth uses the last two fiscal years.
        """
        def fetch():
            rows = {}
            for t in self.tickers:
                tk = yf.Ticker(t)
                row: dict = {}
                try:
                    q, a, bs = tk.quarterly_cashflow, tk.cashflow, tk.balance_sheet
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


# --------------------------------------------------------------------------- #
# DataCleaner
# --------------------------------------------------------------------------- #

class DataCleaner:
    """Stage A cleans raw data; stage B builds raw factor metrics and z-scores them.

    Every rule that fires is recorded in ``self.log`` (ticker, issue, action).
    """

    FACTOR_GROUPS = {
        "value": ["earnings_yield", "fwd_earnings_yield", "book_to_price", "ebitda_to_ev"],
        "earnings": ["earnings_growth", "revenue_growth", "fcf_growth"],
        "capital_allocation": ["shareholder_yield", "fcf_yield"],  # shareholder = dividend + net buyback
    }

    def __init__(self, base_ccy: str = "SGD", ffill_limit: int = 3, max_missing: float = 0.10, stale_run: int = 10,
                 winsor: tuple[float, float] = (0.05, 0.95)):
        self.base_ccy = base_ccy
        self.ffill_limit = ffill_limit
        self.max_missing = max_missing
        self.stale_run = stale_run
        self.winsor = winsor
        self._log: list[dict] = []

    @property
    def log(self) -> pd.DataFrame:
        return pd.DataFrame(self._log, columns=["ticker", "issue", "action"])

    def _note(self, ticker, issue, action):
        self._log.append({"ticker": ticker, "issue": issue, "action": action})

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
                self._note(t, f"quoted in {ccy}", f"converted price series to {self.base_ccy}")

        missing = px.isna().mean()
        px = px.ffill(limit=self.ffill_limit)
        for t, m in missing.items():
            if m > self.max_missing:
                self._note(t, f"{m:.0%} of price history missing", "dropped from price-based filters")
        px = px.loc[:, missing <= self.max_missing]

        for t in px.columns:
            s = px[t]
            run = s.diff().eq(0).astype(int).groupby(s.diff().ne(0).cumsum()).cumsum().max()
            if run + 1 >= self.stale_run:
                self._note(t, f"{run + 1} identical consecutive closes", "flagged as possibly stale")
        return px

    # ---- Stage A: fundamentals -> raw metrics ----------------------------- #
    def build_metrics(self, info: pd.DataFrame, statements: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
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
                    self._note(t, f"financials in {f}, quoted in {q}",
                               f"converted statement amounts at {conv[t]:.4g} {q}/{f}")
                else:
                    conv[t] = np.nan
                    self._note(t, f"no FX for {f}->{q}", "statement-based metrics set to NaN")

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
        fy0, fy1 = stmt("fcf_fy0"), stmt("fcf_fy1")
        m["fcf_growth"] = (fy0 - fy1) / fy1.abs().where(fy1 != 0)
        # Capital allocation (dividends and repurchases are negative cash flows in yfinance)
        # A missing dividend/repurchase row means "none paid" only if the cash-flow statement exists.
        has_cf = stmt("fcf_ttm").notna()
        zero_if_cf = lambda s: s.where(s.notna() | ~has_cf, 0.0)  # noqa: E731
        m["dividend_yield"] = -zero_if_cf(stmt("dividends_paid_ttm")) / mcap
        m["net_buyback_yield"] = (-zero_if_cf(stmt("repurchase_ttm")) - zero_if_cf(stmt("issuance_ttm"))) / mcap
        m["shareholder_yield"] = m["dividend_yield"] + m["net_buyback_yield"]
        m["fcf_yield"] = stmt("fcf_ttm") / mcap

        # Bank cash flows mix deposits/loans into operating cash flow, so FCF is not meaningful.
        banks = info.index[info["industry"].fillna("").str.contains("Bank|Capital Markets")]
        for t in banks:
            self._note(t, "bank/broker: FCF not meaningful", "fcf_yield and fcf_growth set to NaN")
        m.loc[banks, ["fcf_yield", "fcf_growth"]] = np.nan

        for col in m.columns:
            for t in m.index[m[col].isna()]:
                self._note(t, f"{col} unavailable", "left as NaN (no imputation)")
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
            capped = s.clip(s.quantile(lo), s.quantile(hi))
            z[f"{col}_z"] = (capped - capped.mean()) / capped.std(ddof=1)
        return z
