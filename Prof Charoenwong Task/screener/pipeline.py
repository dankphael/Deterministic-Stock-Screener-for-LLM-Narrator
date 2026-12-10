"""Pipeline: runs every filter, decides which names go to the LLM narrator, and builds the
structured JSON payload the narrator receives.

Payload shape (``batch_payload()``)::

    {
      "header": {...how to read everything, sent once...},
      "names":  [ {...one entry per PASS name...}, ... ]
    }
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from .filters import Filter, ScreenData

NARRATOR_INSTRUCTIONS = [
    "Narrate only what is supported by the payload; do not invent figures, events or causes.",
    "Lead with the flagged signals; use neutral signals only as context.",
    "If signals conflict (e.g. cheap but weak growth), say so rather than resolving it.",
    "Each flagged signal carries its own data_quality notes; mention any that change how the signal should be read.",
    "Treat 'insufficient data' as unknown, not as neutral.",
]


def _clean(x):
    """Make a value JSON-safe: NaN/inf -> None, numpy -> python, floats rounded."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):  # numpy scalar
        x = x.item()
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 4)
    return x


class ScreeningPipeline:
    """A name is passed to the LLM when at least ``min_flags`` filters flag it."""

    def __init__(self, filters: list[Filter], min_flags: int = 2):
        self.filters = filters
        self.min_flags = min_flags
        self.results: dict[str, pd.DataFrame] = {}
        self.table: pd.DataFrame | None = None
        self.data: ScreenData | None = None

    # ---- screening -------------------------------------------------------- #
    def run(self, data: ScreenData) -> pd.DataFrame:
        """One row per ticker: each filter's z, number of flags, decision, and why."""
        self.data = data
        self.results = {f.name: f.evaluate(data) for f in self.filters}
        z = pd.DataFrame({n: r["z"] for n, r in self.results.items()})
        flags = pd.DataFrame({n: r["flag"] for n, r in self.results.items()})
        signals = pd.DataFrame({n: r["signal"] for n, r in self.results.items()})

        out = z.add_suffix("_z")
        out["n_flags"] = flags.sum(axis=1)
        out["decision"] = (out["n_flags"] >= self.min_flags).map({True: "PASS", False: "filter out"})
        out["why"] = [", ".join(signals.loc[t, flags.loc[t]]) or "nothing unusual" for t in out.index]
        self.table = out.sort_values("n_flags", ascending=False)
        return self.table

    @property
    def passed(self) -> list[str]:
        return self.table.index[self.table["decision"] == "PASS"].tolist()

    # ---- LLM payload -------------------------------------------------------- #
    def header(self) -> dict:
        """Batch-level context, sent once: how to read every name's payload."""
        meta = self.data.meta
        return _clean({
            "task": "Write a short narrative for each name explaining what is unusual about it.",
            "universe": meta.get("universe"),
            "benchmark": self.data.benchmark,
            "base_currency": meta.get("base_currency"),
            "as_of": meta.get("as_of"),
            "data_source": meta.get("data_source"),
            "n_screened": len(self.table),
            "n_passed": len(self.passed),
            "pass_rule": f"at least {self.min_flags} of {len(self.filters)} filters flagged",
            "how_to_read": {
                "z": "cross-sectional z-score within the universe; positive = high tail, negative = low tail",
                "flagged": f"|z| >= {self.filters[0].threshold}; either tail is flagged",
                "inputs": "raw values as decimals (0.05 = 5%); beta and weekly_obs are plain numbers",
                "coverage": "factors with data / factors applicable to this name",
                "factor_set": "'bank' = bank-specific factor set (no EBITDA/EV or FCF measures)",
                "data_quality": "present on flagged and insufficient-data signals only; notes from cleaning that affect that filter",
            },
            "filters": [f.spec() for f in self.filters],
            "instructions": NARRATOR_INSTRUCTIONS,
        })

    def payload(self, ticker: str) -> dict:
        """Everything the narrator needs about one name."""
        d, row = self.data, self.table.loc[ticker]
        uni = d.universe.loc[ticker] if ticker in d.universe.index else {}
        cls = d.classification.loc[ticker]

        log = d.cleaning_log
        mine = log[log["ticker"] == ticker] if not log.empty else log

        signals = []
        for name, r in self.results.items():
            s = r.loc[ticker]
            sig = {"filter": name, "flagged": bool(s["flag"]), "signal": s["signal"],
                   "z": s["z"], "coverage": s["coverage"], "factor_set": s["factor_set"],
                   "inputs": s["inputs"]}
            # Notes only travel with signals the narrator will talk about or must treat as unknown.
            if sig["flagged"] or sig["signal"] == "insufficient data":
                sig["data_quality"] = [n for n, a in mine[["note", "affects"]].itertuples(index=False)
                                       if name in a.split(",")]
            signals.append(sig)
        signals.sort(key=lambda s: (not s["flagged"], -abs(s["z"]) if s["z"] == s["z"] else 0))

        return _clean({
            "ticker": ticker,
            "name": uni.get("name"),
            "type": cls["type"],
            "sector": cls["sector"],
            "industry": cls["industry"],
            "decision": {"passed": row["decision"] == "PASS", "n_flags": int(row["n_flags"]),
                         "flagged": [s["filter"] for s in signals if s["flagged"]]},
            "signals": signals,
        })

    def batch_payload(self, tickers: list[str] | None = None) -> dict:
        """Header plus one payload per name (default: the names that passed)."""
        tickers = self.passed if tickers is None else tickers
        return {"header": self.header(), "names": [self.payload(t) for t in tickers]}

    def to_json(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.batch_payload(), indent=2, ensure_ascii=False))
        return path
