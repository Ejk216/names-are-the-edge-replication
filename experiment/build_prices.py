"""
build_prices.py — the closes the name-masking experiment's endpoints read.

One file, one source: every close in prices.csv comes from the same panel, the
one both placebo screens and cutoff_test.py's candidate_prices.csv were read
from (logs/paper_hindsight/panel, which reaches back before the window;
data/market on a laptop starts a week inside it). The closes this writes for
the dates candidate_prices.csv already holds are checked against that file.

A column is named for the DATE ASKED FOR (the window's first day, a model's
knowledge bound, the panel's last day) and holds the close of the last session
on or before it: a bound stated as "Jun 01, 2024" falls on a Saturday.

    ./bin/python docs/paper/hindsight/experiment/build_prices.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from engine.config import BACKTEST_START, BASE_DIR  # noqa: E402

OUT = HERE / "prices.csv"
PANEL = BASE_DIR / "logs" / "paper_hindsight" / "panel"
EARLIER = HERE.parent / "data" / "candidate_prices.csv"
MAX_GAP_DAYS = 5      # a close older than this before the date asked for is a hole, not a holiday


def build(dates: list[str], tickers: list[str]) -> list[dict]:
    rows = []
    for t in tickers:
        px = pd.read_parquet(PANEL / f"{t}.parquet")["Close"].dropna()
        row = {"ticker": t}
        for d in dates:
            upto = px.loc[:d]
            if upto.empty or (pd.Timestamp(d) - upto.index[-1]).days > MAX_GAP_DAYS:
                raise SystemExit(f"{t}: no close within {MAX_GAP_DAYS} days before {d}")
            row[f"close_{d}"] = round(float(upto.iloc[-1]), 4)
        rows.append(row)
    return rows


def main() -> int:
    import importlib.util
    spec = importlib.util.spec_from_file_location("nm", HERE / "name_masking.py")
    nm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nm)
    dates = sorted({str(BACKTEST_START), nm.PANEL_END} | {b for _, b, _ in nm.MODELS.values()})
    tickers = [r["ticker"] for r in nm.load_candidates()]
    rows = build(dates, tickers)
    with EARLIER.open() as fh:
        earlier = {r["ticker"]: r for r in csv.DictReader(fh)}
    off = [(r["ticker"], k) for r in rows for k, v in r.items()
           if k.startswith("close_") and k in earlier[r["ticker"]]
           and abs(float(earlier[r["ticker"]][k]) - v) > 0.006]
    if off:
        raise SystemExit(f"{len(off)} closes disagree with {EARLIER.name}, e.g. {off[:5]}: "
                         "this is not the panel that file was built from")
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT.name}: {len(rows)} candidates x {len(dates)} dates: {', '.join(dates)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
