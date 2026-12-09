"""
controls.py — two runs the referees of version 1.0 asked for.

  own     every screened strategy once more on its own names, keeping the DAILY
          equity curve (the placebo runs kept only summary metrics). Needed for
          factor attribution, a Sharpe on excess returns, and the correlation
          between strategies.
  donor   the rule-fitting control. Each strategy's code is run on the index
          names ANOTHER passing strategy chose (a strategy from a different
          thesis with a different list), its own non-index tickers kept. If
          the rules were fitted to the strategy's own names, the code should
          lose its Sharpe on a donor's list as it does on a random one. If the
          Sharpe travels with the list, the list is what was measured.

The same harness and sandbox path as placebo_v2.py. Writes no database row.

    ./scripts/run_local.py --detach --mem 6G docs/paper/hindsight/controls.py \\
        --arm donor --queue WAITING.json --market-dir DIR --pit-prices DIR \\
        --panel-dir DIR --out docs/paper/hindsight/data/control_donor.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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

SEED = 20261208


def donor_draws(row: dict, queue: list[dict], by: dict, n: int, seed: int) -> list[dict]:
    """n donor lists: the index names of other passing strategies.

    A donor is from a different thesis and names a different set of index
    stocks. Drawn without replacement, seeded per strategy.
    """
    universe = sb.declared_universe(row["code"])
    keep = [t for t in universe if t not in by]
    own = sorted(t for t in universe if t in by)
    donors = []
    seen = {tuple(own)}
    for r in queue:
        if r["id"] == row["id"] or r.get("thesis_id") == row.get("thesis_id"):
            continue
        u = sb.declared_universe(r["code"])
        if not u:
            continue
        names = tuple(sorted(t for t in u if t in by))
        if not names or names in seen:
            continue
        seen.add(names)
        donors.append((r["id"], names))
    donors.sort()
    rng = np.random.default_rng(ps.draw_seed(seed, row["id"], 0))
    pick = rng.choice(len(donors), size=min(n, len(donors)), replace=False)
    out = []
    for i in sorted(int(x) for x in pick):
        did, names = donors[i]
        out.append({"universe": list(names) + keep, "donor": did[:8],
                    "shared": len(set(names) & set(own)), "donor_names": len(names)})
    return out


def run_own(row: dict, panel_dir: Path) -> dict:
    rec = {"id": row["id"], "thesis_id": row.get("thesis_id")}
    res, err = sb.run(row["code"], panel_dir, None)
    if err:
        return {**rec, "own_error": err[-300:]}
    eq = res.get("equity_curve") or []
    dates = res["__panel__"]["dates"][-len(eq):]
    rec.update({m: sb._round(res.get(m)) for m in sb.METRICS})
    rec["first_date"], rec["last_date"] = dates[0], dates[-1]
    rec["dates"] = dates
    rec["equity"] = [None if v is None else round(float(v), 4) for v in eq]
    res["__data_dir__"] = str(panel_dir)
    rec["basket"] = sb.selection(res)
    return rec


def _moments(res: dict) -> dict:
    eq = np.array([v for v in (res.get("equity_curve") or []) if v is not None], dtype=float)
    r = eq[1:] / eq[:-1] - 1
    return {"ret_mean": float(r.mean()), "ret_std": float(r.std(ddof=1)), "ret_n": int(len(r)),
            "flat_days": int((r == 0).sum())}


def run_curves(row: dict, panel_dir: Path, draws: list[list[str]]) -> dict:
    """The first uniform draws of placebo_v2 again, keeping the daily mean and
    spread of each run so a Sharpe on excess returns can be computed."""
    rec = {"id": row["id"], "thesis_id": row.get("thesis_id"), "placebo": []}
    for i, u in enumerate(draws):
        res, err = sb.run(sb.with_universe(row["code"], u), panel_dir, None)
        out = {"draw": i, "universe": u}
        if err:
            out["error"] = err[-200:]
        else:
            out["sharpe_ratio"] = sb._round(res.get("sharpe_ratio"))
            out.update(_moments(res))
        rec["placebo"].append(out)
    return rec


def run_donor(row: dict, panel_dir: Path, draws: list[dict], n: int) -> dict:
    rec = {"id": row["id"], "thesis_id": row.get("thesis_id"),
           "universe": sb.declared_universe(row["code"])}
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
    return {**rec, **ps.verdict(rec["own"]["sharpe_ratio"], sharpes, n)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=("own", "donor", "curves"), required=True)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--market-dir", type=Path, required=True)
    ap.add_argument("--pit-prices", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-minutes", type=float, default=900)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    start = str(BACKTEST_START)
    by = sb._intervals()
    panel = pn.build_panel(args.market_dir.resolve(), args.pit_prices.resolve(),
                           args.panel_dir.resolve(), by, start)
    panel_dir = args.panel_dir.resolve()
    full = json.loads(args.queue.read_text())
    queue = full[:args.limit] if args.limit else full
    key = {"arm": args.arm, "seed": args.seed, "panel_end": panel["panel_end"],
           "tolerance": VALIDATION_SHARPE_TOLERANCE}
    if args.arm in ("donor", "curves"):
        key["draws"] = args.draws
    pool = sb.placebo_pool(by, panel_dir, start) if args.arm == "curves" else None
    skip = ps.done_ids(args.out, key)
    todo = [r for r in queue if r["id"] not in skip]
    print(f"{args.arm}: queue {len(queue)}, done {len(queue) - len(todo)}", flush=True)
    deadline = time.monotonic() + args.max_minutes * 60
    done = 0
    with tracked_run("experiment", f"paper-control-{args.arm}", total=len(todo),
                     params={**key, "queue": len(queue)}, result_path=str(args.out)) as run:
        for row in todo:
            if time.monotonic() > deadline:
                print(f"budget spent: {len(todo) - done} left", flush=True)
                break
            if not sb.declared_universe(row["code"]):
                rec = {"id": row["id"], "verdict": "UNMEASURED", "why": "no UNIVERSE literal"}
            elif args.arm == "own":
                rec = run_own(row, panel_dir)
            elif args.arm == "curves":
                rec = run_curves(row, panel_dir, ps.draws_for(
                    row["id"], sb.declared_universe(row["code"]), by, pool, args.draws, 20261117))
            else:
                rec = run_donor(row, panel_dir,
                                donor_draws(row, full, by, args.draws, args.seed), args.draws)
            rec["key"] = key
            rec["measured_at"] = clock.utc_stamp()
            with args.out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done += 1
            note = f"{row['id'][:8]} {rec.get('sharpe_ratio', (rec.get('own') or {}).get('sharpe_ratio'))} {rec.get('placebo_median', '')}"
            print(note, flush=True)
            run.advance(note=note)
        run.finish(result={"done": done}, headline=f"{args.arm}: {done} measured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
