"""Universe layer: which tickers we screen."""
from pathlib import Path

import pandas as pd


class Universe:
    """Straits Times Index constituents, read from a dated snapshot CSV (source in its header)."""

    def __init__(self, path: Path = Path("data/universe_sti.csv"), benchmark: str = "^STI"):
        self.path = Path(path)
        self.benchmark = benchmark
        self._df: pd.DataFrame | None = None

    def build(self) -> pd.DataFrame:
        if self._df is None:
            df = pd.read_csv(self.path, comment="#")
            if df["yf_ticker"].duplicated().any():
                raise ValueError("Duplicate tickers in universe file")
            self._df = df.set_index("yf_ticker")
        return self._df

    @property
    def tickers(self) -> list[str]:
        return self.build().index.tolist()

    def __len__(self) -> int:
        return len(self.build())
