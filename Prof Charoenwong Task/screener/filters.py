"""Filter layer: each filter flags tickers and explains why."""
from abc import ABC, abstractmethod

import pandas as pd

# A FilterResult is a DataFrame indexed by ticker with columns:
#   value  (float)  - the metric the filter computed
#   flag   (bool)   - True if this filter says "worth narrating"
#   reason (str)    - one-line human-readable explanation
FilterResult = pd.DataFrame


class Filter(ABC):
    """Base class for all deterministic filters."""

    name: str = "base"

    @abstractmethod
    def evaluate(self, prices: pd.DataFrame, fundamentals: pd.DataFrame) -> FilterResult:
        ...

    @staticmethod
    def _result(value: pd.Series, flag: pd.Series, reason: pd.Series) -> FilterResult:
        return pd.DataFrame({"value": value, "flag": flag.astype(bool), "reason": reason})
