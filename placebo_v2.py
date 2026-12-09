"""
placebo_v2.py — the placebo screen again, larger and style-matched, for the paper.

The first screen (scripts/placebo_screen.py, 2026-10-19) drew six baskets per
strategy, uniformly, from the 157 index members already in the fund's own
universe. Two objections follow (paper.md, section 10): six draws is not a
distribution, and a random index basket is a different kind of stock from the
ones a strategy was written for. This run answers both, on one panel:

  pool      every S&P 500 member on BACKTEST_START with a full price history
            in the point-in-time bars (scripts/placebo_null.build_panel), not
            only the names the fund already held.
  uniform   --draws baskets per strategy, each index name swapped for a uniform
            draw from the pool. The first screen's rule on a wider pool.
  matched   --draws baskets per strategy, each index name swapped for a draw
            from its --neighbours nearest peers IN THE SAME GICS SECTOR by
            three things knowable on BACKTEST_START: volatility and return
            over the 252 sessions before it, and median dollar volume over the
            last 60 of those. The strategy's own names are never drawn. A
            name with no sector or too little history before the window falls
            back to a uniform draw (never one of its own names), and the
            record says how many of each.

The same code, the same harness, the same sandbox path as the first screen
(scripts/survivorship_book.run). It writes no backtest_results row, changes no
status, and never touches data/market: the panel is a copy it builds under
--panel-dir.

What matching cannot do, stated so nobody reads more into it: the sector is
today's GICS sector from the constituents page (no point-in-time sector is on
disk), so a pool member with no row there has no sector and is only drawn
uniformly; and the pool is still survivors (a name that left the index and
stopped trading is dropped by the harness's 5% rule).

Usage (long: one strategy is 1 + --draws backtests per arm):
    ./scripts/run_local.py --detach --mem 6G docs/paper/hindsight/placebo_v2.py \\
        --arm matched --queue WAITING.json --market-dir DIR --pit-prices DIR \\
        --panel-dir DIR --out docs/paper/hindsight/data/placebo_v2_matched.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine import clock                                    # noqa: E402
from engine.config import BACKTEST_START, VALIDATION_SHARPE_TOLERANCE  # noqa: E402
from engine.run_progress import tracked_run                 # noqa: E402
from scripts import placebo_null as pn                      # noqa: E402
from scripts import placebo_screen as ps                    # noqa: E402
from scripts import survivorship_book as sb                 # noqa: E402

SEED = 20261117
FEATURE_SESSIONS = 252
MIN_FEATURE_SESSIONS = 60
DOLLAR_VOLUME_SESSIONS = 60
CONSTITUENTS = ROOT / "data" / "universe_pit" / "raw" / "constituents.wikitext"


def sectors(path: Path = CONSTITUENTS) -> dict[str, str]:
    """Ticker -> GICS sector, from the constituents table's rows."""
    out = {}
    for block in path.read_text().split("\n|-")[1:]:
        cells = [c.strip() for c in re.split(r"\n\|\|?", "\n" + block.strip()) if c.strip()]
        if len(cells) < 3:
            continue
        m = re.search(r"\{\{[A-Za-z]+\|([A-Z.\-]+)\}\}", cells[0])
        if not m:
            continue
        out[m.group(1).replace(".", "-")] = cells[2].strip()
    return out


def features(panel_dir: Path, tickers: list[str], start: str) -> dict[str, tuple]:
    """(volatility, return, log dollar volume) from the sessions BEFORE start.

    Nothing at or after `start` is read: these are what a fund could have known
    on the first day of the backtest. A name with fewer than
    MIN_FEATURE_SESSIONS before the window has no features and is absent.
    """
    import pandas as pd
    out = {}
    for t in tickers:
        fp = panel_dir / f"{t}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        pre = df.loc[df.index < pd.Timestamp(start)].tail(FEATURE_SESSIONS)
        close = pre["Close"].dropna()
        if len(close) < MIN_FEATURE_SESSIONS:
            continue
        r = np.log(close).diff().dropna()
        vol = float(r.std() * math.sqrt(252))
        ret = float(close.iloc[-1] / close.iloc[0] - 1)
        dv = (pre["Close"] * pre["Volume"]).dropna().tail(DOLLAR_VOLUME_SESSIONS)
        ldv = float(np.log(dv.median())) if len(dv) and dv.median() > 0 else float("nan")
        if all(math.isfinite(x) for x in (vol, ret, ldv)):
            out[t] = (vol, ret, ldv)
    return out


def standardise(feats: dict[str, tuple], over: list[str]) -> dict[str, np.ndarray]:
    """z-scores, with the mean and spread taken over the pool only."""
    base = np.array([feats[t] for t in over if t in feats])
    mu, sd = base.mean(axis=0), base.std(axis=0)
    return {t: (np.array(v) - mu) / sd for t, v in feats.items()}


def neighbours(name: str, z: dict, sector: dict, pool: list[str], k: int,
               exclude: set[str]) -> list[str]:
    """The k nearest same-sector pool names to `name`, nearest first; [] if it
    cannot be matched (no features, no sector, or no same-sector candidate)."""
    if name not in z or name not in sector:
        return []
    cands = [t for t in pool if t not in exclude and t in z and sector.get(t) == sector[name]]
    cands.sort(key=lambda t: (float(np.linalg.norm(z[t] - z[name])), t))
    return cands[:k]


def matched_draws(strategy_id: str, universe: list[str], by: dict, pool: list[str],
                  z: dict, sector: dict, n: int, seed: int, k: int) -> list[dict]:
    keep = [t for t in universe if t not in by]
    own = [t for t in universe if t in by]
    exclude = set(own)
    hoods = {t: neighbours(t, z, sector, pool, k, exclude) for t in own}
    free = [t for t in pool if t not in exclude]
    out = []
    for i in range(n):
        rng = np.random.default_rng(ps.draw_seed(seed, strategy_id, i) + 1)
        picks, matched = [], 0
        for t in own:
            cands = [c for c in hoods[t] if c not in picks]
            if cands:
                picks.append(str(rng.choice(cands)))
                matched += 1
            else:
                rest = [c for c in free if c not in picks]
                picks.append(str(rng.choice(rest)))
        out.append({"universe": sorted(picks) + keep, "matched": matched,
                    "fallback": len(own) - matched})
    return out


def uniform_draws(strategy_id: str, universe: list[str], by: dict, pool: list[str],
                  n: int, seed: int) -> list[dict]:
    return [{"universe": u, "matched": 0, "fallback": 0}
            for u in ps.draws_for(strategy_id, universe, by, pool, n, seed)]


def size_draws(strategy_id: str, universe: list[str], by: dict, pool: list[str],
               feats: dict, n: int, seed: int) -> list[dict]:
    """Each index name swapped for a draw in proportion to day-one dollar volume.

    The pool is the uniform arm's, so a strategy's own names can come back:
    this is what a chooser with a prior for size, and nothing else, would name.
    """
    keep = [t for t in universe if t not in by]
    own = [t for t in universe if t in by]
    names = [t for t in pool if t in feats]
    w = np.array([math.exp(feats[t][2]) for t in names])
    w = w / w.sum()
    out = []
    for i in range(n):
        rng = np.random.default_rng(ps.draw_seed(seed, strategy_id, i) + 2)
        picks = sorted(str(x) for x in rng.choice(names, size=len(own), replace=False, p=w))
        out.append({"universe": picks + keep, "matched": 0, "fallback": 0,
                    "shared": len(set(picks) & set(own))})
    return out


def rank_p(own: float, placebo: list[float]) -> float:
    """One-sided: the share of (draws + own) at least as good as own."""
    return (1 + sum(p >= own for p in placebo)) / (1 + len(placebo))


def measure(row: dict, panel_dir: Path, draws: list[dict], n: int) -> dict:
    universe = sb.declared_universe(row["code"])
    rec = {"id": row["id"], "thesis_id": row.get("thesis_id"), "universe": universe,
           "stored_sharpe": sb._round(row.get("sharpe_ratio"))}
    own, err = sb.run(row["code"], panel_dir, None)
    if err:
        return {**rec, "own_error": err[-300:], **ps.verdict(None, [], n)}
    rec["own"] = {m: sb._round(own.get(m)) for m in sb.METRICS}
    rec["placebo"] = []
    for i, d in enumerate(draws):
        res, err = sb.run(sb.with_universe(row["code"], d["universe"]), panel_dir, None)
        out = {"draw": i, **d}
        if err:
            out["error"] = err[-300:]
        else:
            out.update({m: sb._round(res.get(m)) for m in sb.METRICS})
        rec["placebo"].append(out)
    sharpes = [None if "error" in d else d.get("sharpe_ratio") for d in rec["placebo"]]
    v = ps.verdict(rec["own"]["sharpe_ratio"], sharpes, n)
    ok = [s for s in sharpes if s is not None and math.isfinite(s)]
    o = rec["own"]["sharpe_ratio"]
    if ok and o is not None and math.isfinite(o):
        v["rank_p"] = round(rank_p(o, ok), 4)
    return {**rec, **v}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=("uniform", "matched", "size"), required=True)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--market-dir", type=Path, required=True)
    ap.add_argument("--pit-prices", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--neighbours", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-minutes", type=float, default=900)
    ap.add_argument("--limit", type=int, help="only the first N strategies (a smoke run)")
    ap.add_argument("--plan", action="store_true",
                    help="print the pool, the match coverage and one strategy's draws; run nothing")
    args = ap.parse_args(argv)

    start = str(BACKTEST_START)
    by = sb._intervals()
    panel = pn.build_panel(args.market_dir.resolve(), args.pit_prices.resolve(),
                           args.panel_dir.resolve(), by, start)
    panel_dir = args.panel_dir.resolve()
    pool = sb.placebo_pool(by, panel_dir, start)
    queue = json.loads(args.queue.read_text())
    if args.limit:
        queue = queue[:args.limit]
    sector = sectors()
    named = sorted({t for r in queue for t in (sb.declared_universe(r["code"]) or []) if t in by})
    feats = features(panel_dir, sorted(set(pool) | set(named)), start)
    z = standardise(feats, pool)
    matchable = [t for t in pool if t in z and t in sector]
    key = {"arm": args.arm, "draws": args.draws, "seed": args.seed,
           "panel_end": panel["panel_end"], "pool": len(pool),
           "tolerance": VALIDATION_SHARPE_TOLERANCE}
    if args.arm == "matched":
        key.update({"neighbours": args.neighbours, "matchable_pool": len(matchable),
                    "features": "vol252,ret252,log_dv60 before " + start,
                    "sector": "GICS, constituents page as fetched"})

    def draws_of(row):
        u = sb.declared_universe(row["code"])
        if not u:
            return None
        if args.arm == "matched":
            return matched_draws(row["id"], u, by, pool, z, sector, args.draws,
                                 args.seed, args.neighbours)
        if args.arm == "size":
            return size_draws(row["id"], u, by, pool, feats, args.draws, args.seed)
        return uniform_draws(row["id"], u, by, pool, args.draws, args.seed)

    if args.plan:
        own_named = [t for t in named]
        can = [t for t in own_named if neighbours(t, z, sector, pool, args.neighbours, {t})]
        print(json.dumps({"key": key, "queue": len(queue),
                          "index_names_named": len(own_named),
                          "of_those_matchable": len(can),
                          "unmatchable": sorted(set(own_named) - set(can)),
                          "example_neighbours": {t: neighbours(t, z, sector, pool, args.neighbours, {t})
                                                 for t in ("NVDA", "COST", "JPM") if t in z},
                          "example_draws": (draws_of(queue[0]) or [])[:3]}, indent=1))
        return 0

    skip = ps.done_ids(args.out, key)
    todo = [r for r in queue if r["id"] not in skip]
    print(f"{args.arm}: queue {len(queue)}, done {len(queue) - len(todo)}, pool {len(pool)}, "
          f"panel to {key['panel_end']}", flush=True)
    deadline = time.monotonic() + args.max_minutes * 60
    done = 0
    with tracked_run("experiment", f"paper-placebo-{args.arm}", total=len(todo),
                     params={**key, "queue": len(queue)}, result_path=str(args.out)) as run:
        for row in todo:
            if time.monotonic() > deadline:
                print(f"budget spent: {len(todo) - done} left", flush=True)
                break
            d = draws_of(row)
            if d is None:
                rec = {"id": row["id"], "verdict": "UNMEASURED", "why": "no UNIVERSE literal"}
            else:
                rec = measure(row, panel_dir, d, args.draws)
            rec["key"] = key
            rec["measured_at"] = clock.utc_stamp()
            with args.out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done += 1
            note = (f"{row['id'][:8]} own {(rec.get('own') or {}).get('sharpe_ratio')} "
                    f"placebo median {rec.get('placebo_median')} -> {rec['verdict']}")
            print(note, flush=True)
            run.advance(note=note)
        run.finish(result=ps.report(args.out), headline=f"{args.arm}: {done} measured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
