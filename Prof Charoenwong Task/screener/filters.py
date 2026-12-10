"""Filter layer: each filter scores every ticker, flags the tails, and explains why.

Every filter returns a FilterResult: a DataFrame indexed by ticker with columns
    z           cross-sectional z-score of the filter's final score
    flag        True when |z| >= threshold (either tail is a story worth narrating)
    tail        "high" / "low" / "" (no flag)
    signal      plain-English meaning, e.g. "cheap", "high beta", "neutral", "insufficient data"
    coverage    factors used / factors applicable, e.g. "3/4"
    factor_set  "standard" or "bank"
    inputs      dict of the raw numbers behind the score (decimals, not percentages)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import BANK_NOT_APPLICABLE, DataCleaner

FilterResult = pd.DataFrame

TRADING_DAYS_PER_MONTH = 21


@dataclass
class ScreenData:
    """Everything the filters and the LLM payload need, after cleaning."""
    prices: pd.DataFrame          # daily close in base currency, tickers + benchmark
    benchmark: str
    metrics: pd.DataFrame         # raw factor metrics from DataCleaner.build_metrics
    zscores: pd.DataFrame         # winsorised z-scores from DataCleaner.standardise
    classification: pd.DataFrame  # sector, industry, is_bank, is_reit, type from DataCleaner.classify
    universe: pd.DataFrame = field(default_factory=pd.DataFrame)      # name per ticker
    cleaning_log: pd.DataFrame = field(default_factory=pd.DataFrame)  # ticker, issue, action
    meta: dict = field(default_factory=dict)  # universe name, base currency, dates

    @property
    def is_bank(self) -> pd.Series:
        return self.classification["is_bank"].reindex(self.tickers).fillna(False).astype(bool)

    @property
    def tickers(self) -> list[str]:
        return self.metrics.index.tolist()


def _zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=1)


class Filter(ABC):
    """Base class: subclasses compute a raw score; the base turns it into flags and signals."""

    name: str = "base"
    description: str = ""
    high_label: str = "high"
    low_label: str = "low"

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    @abstractmethod
    def score(self, data: ScreenData) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Return (score, coverage, factor_set, inputs), each indexed by ticker.

        NaN score means insufficient data. ``inputs`` holds one dict of raw numbers per ticker.
        """

    def spec(self) -> dict:
        """How to read this filter: goes into the LLM batch header."""
        return {"filter": self.name, "measures": self.description,
                "high_tail": self.high_label, "low_tail": self.low_label}

    def evaluate(self, data: ScreenData) -> FilterResult:
        score, coverage, factor_set, inputs = self.score(data)
        z = _zscore(score)
        flag = z.abs() >= self.threshold
        tail = pd.Series(np.where(flag & (z > 0), "high", np.where(flag & (z < 0), "low", "")), index=z.index)
        signal = tail.map({"high": self.high_label, "low": self.low_label, "": "neutral"})
        signal[z.isna()] = "insufficient data"
        return pd.DataFrame({"z": z, "flag": flag, "tail": tail, "signal": signal, "coverage": coverage,
                             "factor_set": factor_set, "inputs": inputs}, index=z.index)


class CompositeFilter(Filter):
    """Equal-weight mean of the available z-scores in one factor group.

    Banks use a reduced factor set: factors in ``BANK_NOT_APPLICABLE`` are dropped from
    their group entirely (not counted as missing), and ``bank_min_factors`` applies.
    Within either set, weights are spread over the factors present (1/k for k available),
    and the composite is only computed when the minimum coverage is met.
    """

    group: str = ""
    min_factors: int = 1
    bank_min_factors: int = 1

    def factor_set(self, is_bank: bool) -> list[str]:
        factors = DataCleaner.FACTOR_GROUPS[self.group]
        return [f for f in factors if f not in BANK_NOT_APPLICABLE] if is_bank else factors

    def score(self, data):
        composite, coverage, fset, inputs = {}, {}, {}, {}
        for t, bank in data.is_bank.items():
            factors = self.factor_set(bank)
            z = data.zscores.loc[t, [f"{f}_z" for f in factors]]
            n, need = int(z.notna().sum()), (self.bank_min_factors if bank else self.min_factors)
            composite[t] = z.mean() if n >= need else np.nan
            coverage[t] = f"{n}/{len(factors)}"
            fset[t] = "bank" if bank else "standard"
            inputs[t] = {f: data.metrics.at[t, f] for f in factors}
        return pd.Series(composite), pd.Series(coverage), pd.Series(fset), pd.Series(inputs)


class ValueFilter(CompositeFilter):
    name, group, min_factors, bank_min_factors = "value", "value", 3, 3      # banks: 3/3
    description = "equal-weight z of earnings yield, forward earnings yield, book-to-price, EBITDA/EV"
    high_label, low_label = "cheap", "expensive"


class EarningsFilter(CompositeFilter):
    name, group, min_factors, bank_min_factors = "earnings", "earnings", 2, 1  # banks: 1/2
    description = ("equal-weight z of earnings growth, revenue growth, change in FCF / market cap "
                   "(banks: annual net income growth and net interest income growth)")
    high_label, low_label = "strong growth", "weak growth"


class CapitalAllocationFilter(CompositeFilter):
    name, group, min_factors, bank_min_factors = "capital_allocation", "capital_allocation", 1, 1  # banks: 1/1
    description = "equal-weight z of shareholder yield (dividends + net buybacks) and FCF yield"
    high_label, low_label = "high cash return", "low cash return"


class MomentumFilter(Filter):
    """12-1 momentum: return from 12 months ago to 1 month ago (skips the latest month)."""

    name = "momentum"
    description = "12-1 month price return (skips the most recent month)"
    high_label, low_label = "strong momentum", "weak momentum"

    def __init__(self, lookback_months: int = 12, skip_months: int = 1, threshold: float = 1.0):
        super().__init__(threshold)
        self.lookback = lookback_months * TRADING_DAYS_PER_MONTH
        self.skip = skip_months * TRADING_DAYS_PER_MONTH

    def score(self, data):
        px = data.prices[data.tickers]
        lookback = min(self.lookback, len(px) - 1)  # 1y of daily data has ~252 rows
        ret = px.iloc[-1 - self.skip] / px.iloc[-1 - lookback] - 1
        coverage = ret.notna().map({True: "1/1", False: "0/1"})
        fset = pd.Series("standard", index=ret.index)
        inputs = pd.Series({t: {"return_12_1": r} for t, r in ret.items()})
        return ret, coverage, fset, inputs


class VolatilityFilter(Filter):
    """Beta to the benchmark from weekly (Friday close) returns over the full price window."""

    name = "volatility"
    description = "beta to the benchmark from weekly returns"
    high_label, low_label = "high beta", "low beta"

    def score(self, data):
        weekly = data.prices.resample("W-FRI").last().pct_change().dropna(how="all")
        mkt = weekly[data.benchmark]
        betas = {}
        for t in data.tickers:
            pair = pd.concat([weekly[t], mkt], axis=1).dropna()
            betas[t] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var() if len(pair) > 20 else np.nan
        beta = pd.Series(betas)
        coverage = beta.notna().map({True: "1/1", False: "0/1"})
        fset = pd.Series("standard", index=beta.index)
        inputs = pd.Series({t: {"beta": b, "weekly_obs": len(weekly)} for t, b in beta.items()})
        return beta, coverage, fset, inputs
