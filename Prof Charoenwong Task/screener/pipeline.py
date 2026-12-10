"""Pipeline: runs the layers in order and builds the pass/fail table."""
import pandas as pd

from .filters import Filter


class ScreeningPipeline:
    def __init__(self, filters: list[Filter]):
        self.filters = filters

    def run(self, prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
        """Return one row per ticker with each filter's value/flag/reason and the final decision."""
        raise NotImplementedError
