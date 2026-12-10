"""Universe layer: which tickers we screen."""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import pandas as pd
from curl_cffi import requests  # installed with yfinance; looks like a normal browser to Yahoo

COMPONENTS_URL = "https://sg.finance.yahoo.com/quote/%5ESTI/components/"


class Universe:
    """Straits Times Index constituents, pulled from Yahoo Finance's ^STI components page.

    The list is cached to ``data_dir`` as ``universe_sti_<YYYY-MM-DD>.csv``. By default the
    most recent cache is reused (so reruns are reproducible); ``refresh=True`` pulls a fresh
    list. If a fresh pull fails, the most recent cache is used instead.

    Yahoo's page is HTML, not an API, so a layout change will break the fetch; the cache and
    the column check below make that failure loud rather than silent.
    """

    def __init__(self, benchmark: str = "^STI", data_dir: Path = Path("data"),
                 refresh: bool = False, expected_size: int = 30):
        self.benchmark = benchmark
        self.data_dir = Path(data_dir)
        self.refresh = refresh
        self.expected_size = expected_size
        self.source: str | None = None   # where the list came from in this run
        self.as_of: str | None = None    # date of the list used
        self._df: pd.DataFrame | None = None

    def _fetch(self) -> pd.DataFrame:
        html = requests.get(COMPONENTS_URL, impersonate="chrome", timeout=30).text
        table = pd.read_html(io.StringIO(html))[0]
        if not {"Symbol", "Company name"} <= set(table.columns):
            raise ValueError(f"Unexpected components table columns: {list(table.columns)}")
        df = table.rename(columns={"Symbol": "yf_ticker", "Company name": "name"})[["yf_ticker", "name"]]
        if len(df) != self.expected_size:
            raise ValueError(f"Expected {self.expected_size} constituents, got {len(df)}")
        return df

    def build(self) -> pd.DataFrame:
        if self._df is not None:
            return self._df
        self.data_dir.mkdir(exist_ok=True)
        cached = sorted(self.data_dir.glob("universe_sti_*.csv"))
        df = None
        if self.refresh or not cached:
            try:
                df = self._fetch()
                self.as_of = date.today().isoformat()
                path = self.data_dir / f"universe_sti_{self.as_of}.csv"
                with open(path, "w") as f:
                    f.write(f"# STI constituents from {COMPONENTS_URL}, retrieved {self.as_of}\n")
                    df.to_csv(f, index=False)
                self.source = COMPONENTS_URL
            except Exception as e:  # noqa: BLE001 - network / layout errors
                if not cached:
                    raise RuntimeError(f"Could not fetch STI constituents and no cache exists: {e}") from e
                print(f"Universe: fetch failed ({e}); using cached list {cached[-1].name}")
        if df is None:
            df = pd.read_csv(cached[-1], comment="#")
            self.as_of = cached[-1].stem.rsplit("_", 1)[-1]
            self.source = f"{COMPONENTS_URL} (cached {cached[-1].name})"
        if df["yf_ticker"].duplicated().any():
            raise ValueError("Duplicate tickers in universe")
        self._df = df.set_index("yf_ticker")
        return self._df

    @property
    def tickers(self) -> list[str]:
        return self.build().index.tolist()

    def __len__(self) -> int:
        return len(self.build())
