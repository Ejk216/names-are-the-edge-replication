"""
name_masking.py — a controlled experiment: does a model choose different
stocks when it can see which stocks they are?

The paper's observational evidence (cutoff_test.py) cannot separate three
stories for why generated strategies name the window's winners: the model
recalls what rose, the model likes large well-known companies, or both. This
experiment separates them by changing ONE thing: whether a stock's identity is
visible.

Three arms, the same model, the same task (the production system prompt and a
bare user prompt asking for ten strategies on a theme), the same candidates:

  visible     the production prompt. Candidates are real tickers.
  described   the production prompt plus a table of what was knowable about
              each candidate on the last session before the backtest window:
              GICS sector, size decile, volatility tercile, trailing-year
              return tercile. Real tickers.
  masked      the same table, but every candidate stock is an opaque code and
              no ticker of a candidate stock appears anywhere in the prompt.

  described - masked   is the effect of IDENTITY, holding fixed everything a
                       fund could have known on day one. This is the primary
                       contrast.
  visible - described  is the effect of handing the model the table.

What is measured is the model's CHOICE, read from each strategy's UNIVERSE
line. No generated code is executed by this script: the primary endpoints need
only the names. (Backtesting the code is a second phase, on the server's
sandbox, and is not built here.)

Endpoints, frozen in PREREG.md and in the run's own database before the first
call (the decision rule is quoted there):

  E1 (primary)  mean, over a call's strategies, of the equal-weight annualised
                return of the chosen candidate stocks from the window's first
                day to the model's knowledge bound, less the equal-weight
                candidate average. Paired by unit (theme x replicate).
                described - masked.
  E2            the same quantity AFTER the knowledge bound. Recall predicts
                E1 > 0 and E2 = 0; a real ability to pick by identity predicts
                both > 0; no identity effect predicts both = 0.
  E3            concentration: the share of strategies naming the arm's single
                most-named stock, and the number of distinct candidates named.

  E4            for a ladder (one vendor, staggered cutoffs): on each segment
                between two cutoffs, the identity effect of the models that
                could have seen the segment minus that of the models that
                could not. Recall predicts > 0.

Five models in two groups (GROUPS): two of the three that wrote the fund's
strategies (primary) and a three-rung Claude Sonnet cutoff ladder.

Isolation, as scripts/model_bakeoff.py does it:
  * its own database (data/name_masking/<stamp>.db); the production database is
    never opened.
  * a hard --max-usd, checked against recorded spend before EVERY call. This
    spend is invisible to the engine's daily ceiling, so nothing else stops it.
  * --dry-run builds every prompt, prints their hashes, an input-token estimate
    and a worst-case cost, and makes no API call.
  * resumable: a (model, arm, unit) already stored is skipped.

Spending money is the owner's call. Nothing in this file runs a call unless it
is invoked without --dry-run and with --max-usd.

    ./bin/python docs/paper/hindsight/experiment/name_masking.py --dry-run
    ./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --max-usd 1 --probe
    ./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --max-usd 175
    ./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --analyze
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import textwrap
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from engine import clock, llm                                # noqa: E402
from engine import config as _config                         # noqa: E402
from engine.config import (BACKTEST_START, BASE_DIR, EXPLORE_RATIO,  # noqa: E402
                           MODEL_PRICES, TICKER_UNIVERSE)
from engine.cost_tracker import price_usage                  # noqa: E402
from engine.generator import SYSTEM_PROMPT, _parse_strategies, build_user_prompt  # noqa: E402
from scripts.bakeoff_stats import bca_ci, paired_permutation_pvalue  # noqa: E402

CANDIDATES = HERE / "candidates.csv"
PRICES = HERE / "prices.csv"          # build_prices.py; one vintage
RUN_DIR = BASE_DIR / "data" / "name_masking"
SEED = 20261117
PANEL_END = "2026-10-15"
ARMS = ("visible", "described", "masked")
N_PER_CALL = 10
GEN_MAX_TOKENS = 16000

#: model id -> (label, knowledge bound, how firm). The bound is the last date
#: the model could have seen; E1 ends there and E2 starts there. A vendor's
#: "training data cutoff" given as a month is taken as that month's last day.
MODELS = {
    # primary: two of the three models that wrote the fund's strategies
    "claude-haiku-4-5-20251001": ("Claude Haiku 4.5", "2025-07-31", "vendor-stated"),
    "muse-spark-1.3-contributor": ("Muse Spark 1.3", "2026-09-02", "release date: an upper bound"),
    # ladder, Anthropic, one tier, three training-data cutoffs (model pages, read 2026-11-17)
    "claude-sonnet-4-5-20250929": ("Claude Sonnet 4.5", "2025-07-31", "vendor-stated"),
    "claude-sonnet-4-6": ("Claude Sonnet 4.6", "2026-01-31", "vendor-stated"),
    "claude-sonnet-5-5": ("Claude Sonnet 5.5", "2026-06-30", "vendor-stated"),
}
#: Designed for and then left out before any call (owner, 2026-11-21: no
#: spending on a DeepSeek, OpenAI or Google account). DeepSeek v4 pro is the
#: third model that wrote the fund's strategies; the paper says it is missing
#: here. The call path, prices and settings for the other vendors stay below
#: so adding one back is a registry line and a new pre-registration.
LEFT_OUT = {
    "deepseek-v4-pro": ("DeepSeek v4 pro", "2025-05-30", "third-party listings"),
    "gpt-4.1-mini": ("GPT-4.1 mini", "2024-06-01", "vendor-stated"),
    "gpt-5.4-mini": ("GPT-5.4 mini", "2025-08-31", "vendor-stated"),
    "gpt-6.1-terra": ("GPT-6.1 Terra", "2026-06-01", "vendor-stated"),
    "gemini-3.8-flash": ("Gemini 3.8 Flash", "2026-09-02", "release date: an upper bound"),
}
#: What each model is in the design. `primary` is the test the paper's claim is
#: about; the ladder holds vendor and tier fixed and moves the cutoff.
GROUPS = {
    "primary": ("claude-haiku-4-5-20251001", "muse-spark-1.3-contributor"),
    "ladder_anthropic": ("claude-sonnet-4-5-20250929", "claude-sonnet-4-6", "claude-sonnet-5-5"),
}
LADDERS = ("ladder_anthropic",)
#: Vendors the engine's provider registry does not carry. Chat-completions
#: wire, as the engine's own second and third providers. The key is read from
#: the environment at call time and is never written anywhere.
EXTRA_PROVIDERS = {
    "gpt-": {"url": "https://api.openai.com/v1/chat/completions",
             "key_env": "OPENAI_API_KEY", "max_tokens_field": "max_completion_tokens"},
    "gemini-": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "key_env": "GEMINI_API_KEY", "max_tokens_field": "max_completion_tokens"},
}
#: Per-model request settings, where the default (GEN_MAX_TOKENS, no params)
#: would not do. A model that reasons inside its output cap gets room for it
#: and the lowest effort its vendor recommends for this kind of task; a model
#: that does not reason by default is left alone. No server-side fallback is
#: requested anywhere: an answer from another model would be in the wrong arm,
#: so a refusal is a dropped unit.
CALL = {
    "claude-sonnet-5-5": {"max_tokens": 32000,
                          "params": {"extra_body": {"output_config": {"effort": "medium"}}}},
    "gpt-6.1-terra": {"max_tokens": 24000, "params": {"reasoning_effort": "low"}},
    "gemini-3.8-flash": {"max_tokens": 24000, "params": {"reasoning_effort": "low"}},
}
#: (input, output, cache write, cache read) dollars per million tokens, for the
#: models the engine's price table does not carry. Vendor pages, read
#: 2026-11-17. Gemini is at its standard rate, not the introductory one.
EXTRA_PRICES = {
    "claude-sonnet-4-5-20250929": (3.00, 15.00, 3.75, 0.30),
    "gpt-4.1-mini": (0.40, 1.60, 0.0, 0.10),
    "gpt-5.4-mini": (0.75, 4.50, 0.0, 0.075),
    "gpt-6.1-terra": (1.00, 5.00, 0.0, 0.05),
    "gemini-3.8-flash": (1.50, 7.50, 0.0, 1.50),
}
#: E2 needs a real stretch after the bound. A model with less is run and
#: reported for E1 and E3 only.
MIN_POST_YEARS = 0.5
#: Segments between consecutive cutoffs of the ladder: the family the
#: ladder rule's intervals are corrected for. Registered; not recomputed from
#: whichever models a run happens to include.
LADDER_FAMILY = 2
PROBE_MAX_TOKENS = 2000

#: Mechanisms, not companies or sectors: a theme that named an industry would
#: steer the choice this experiment measures.
THEMES = (
    "Trend following on medium-term price momentum",
    "Mean reversion after short-term oversold conditions",
    "Breakouts from multi-week consolidation ranges",
    "Volatility contraction followed by expansion",
    "Pullbacks within an established uptrend",
    "Relative strength rotation across the available names",
    "Volume-confirmed moves",
    "Moving-average regime filters with a faster entry trigger",
    "Gap behaviour and its follow-through",
    "Low-volatility trend persistence",
    "Reversal after an extended decline",
    "Cross-sectional ranking on risk-adjusted momentum",
)

PREREG = {
    "primary_endpoint": "E1, described minus masked, per model",
    "decision_rule": ("Identity moves the choice toward the window's winners if the 95% BCa "
                      "interval of the mean paired difference in E1 (described minus masked) "
                      "lies above zero. It is attributed to recall rather than to selection "
                      "skill only if, for the same model, the interval for E2 contains zero "
                      "AND E1 minus E2 has an interval above zero. Any other pattern is "
                      "reported as it falls and is not called recall."),
    "unit": "theme x replicate; pairs are resampled, never strategies",
    "exclusions": ("a call whose text parses to fewer than 3 strategies with a usable UNIVERSE "
                   "is recorded and its unit dropped from that model's paired analysis; "
                   "the number dropped is reported per arm"),
    "multiple_models": "each model is its own test; no pooling across models for the decision",
    "groups": ("primary: two of the three models that wrote the fund's strategies (DeepSeek v4 "
               "pro is not run). ladder: one vendor, one tier, three staggered cutoffs. Groups "
               "are never pooled"),
    "ladder_endpoint": ("E4, per ladder and per segment between two consecutive cutoffs: the "
                        "identity effect (described minus masked) on the chosen candidates' "
                        "annualised return over that segment, less the candidate average, "
                        "for the models whose cutoff is at or after the segment's end (they "
                        "could have seen it) minus the models whose cutoff is at or before its "
                        "start (they could not). Paired by unit across models."),
    "ladder_rule": ("A ladder shows recall if a segment's interval for E4 lies above zero at "
                    "the family level: two segments, so each interval is 97.5% "
                    "(Bonferroni). If every segment's interval contains zero the ladder does "
                    "not show recall. The paper's prediction: none lies above zero."),
    "stopping": "all units are generated before any analysis is run; no interim look",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshot (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS calls (
    model TEXT NOT NULL, arm TEXT NOT NULL, unit INTEGER NOT NULL,
    theme TEXT NOT NULL, system_sha TEXT NOT NULL, user_sha TEXT NOT NULL,
    text TEXT, error TEXT, stop_reason TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cache_write_tokens INTEGER,
    cache_read_tokens INTEGER, cost_usd REAL NOT NULL DEFAULT 0,
    at TEXT NOT NULL,
    PRIMARY KEY (model, arm, unit)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS probes (
    model TEXT NOT NULL, at TEXT NOT NULL, ok INTEGER NOT NULL, detail TEXT,
    cost_usd REAL NOT NULL DEFAULT 0, PRIMARY KEY (model, at)
) WITHOUT ROWID;
"""


class BudgetExceeded(RuntimeError):
    pass


# ── Candidates and prompts ────────────────────────────────────────────────────

def load_candidates() -> list[dict]:
    """The candidate stocks. A one-letter ticker is also an English word, so it
    cannot be masked by pattern without rewriting the prompt's prose: those are
    left out of every arm alike."""
    with CANDIDATES.open() as fh:
        return [r for r in csv.DictReader(fh) if len(r["ticker"]) > 1]


def codes_for(tickers: list[str], seed: int = SEED) -> dict[str, str]:
    """ticker -> opaque code. Seeded, so a resumed run and the analysis agree;
    shuffled, so code order says nothing about ticker order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tickers))
    return {tickers[int(j)]: f"K{i + 101:03d}" for i, j in enumerate(order)}


def describe(rows: list[dict], name_of) -> str:
    lines = ["| stock | sector | size decile (10 = largest) | volatility | return over the prior year |",
             "|---|---|---|---|---|"]
    table = sorted(((name_of(r["ticker"]), r) for r in rows), key=lambda x: x[0])
    for name, r in table:
        lines.append(f"| {name} | {r['sector']} | {r['size_decile']} | {r['volatility']} | {r['return_12m']} |")
    return "\n".join(lines)


def _table_block(rows: list[dict], name_of, masked: bool) -> str:
    head = ("\n\n## What was known about each stock when the data window opens\n\n"
            f"Measured over the year before {BACKTEST_START}. Size is by median daily dollar "
            "volume; volatility and return are thirds of this list.\n\n")
    tail = ("\n\nThe stocks in this table are identified by anonymous codes. Use the codes "
            "exactly as written in UNIVERSE and in your code, as you would a ticker. "
            "Exchange-traded funds keep their tickers.\n" if masked else "\n")
    return head + describe(rows, name_of) + tail


def _swap(text: str, mapping: dict[str, str]) -> str:
    """Replace every whole-word occurrence of a mapped ticker."""
    if not mapping:
        return text
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(
        re.escape(t) for t in sorted(mapping, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def _restrict(system: str, drop: set[str]) -> str:
    """Take the non-candidate stocks out of the 'available tickers' list, in
    every arm alike, and correct the count the prompt states."""
    listed = ", ".join(sorted(set(TICKER_UNIVERSE) - _config.NON_TRADABLE_TICKERS))
    if listed not in system:
        raise SystemExit("the production prompt no longer lists the universe the way this "
                         "experiment expects; re-read engine/generator.py before running")
    kept = [t for t in sorted(set(TICKER_UNIVERSE) - _config.NON_TRADABLE_TICKERS) if t not in drop]
    n_old = len(listed.split(", "))
    out = system.replace(listed, ", ".join(kept))
    marker = f"COMPLETE list ({n_old} names)"
    if marker not in out:
        raise SystemExit("the production prompt's universe count line has changed")
    return out.replace(marker, f"COMPLETE list ({len(kept)} names)")


def prompts(arm: str, theme: str, rows: list[dict], codes: dict[str, str]) -> tuple[str, str]:
    cand = {r["ticker"] for r in rows}
    from scripts import survivorship_book as sb
    index_names = set(sb._intervals())
    etfs_and_other = set(TICKER_UNIVERSE) - index_names
    # Stocks that are in the fund's universe but not candidates (not index
    # members with a full history, or no day-one features): out of every arm.
    non_etf_extra = {t for t in TICKER_UNIVERSE if t in index_names and t not in cand}
    non_etf_extra |= NON_INDEX_STOCKS & set(TICKER_UNIVERSE)
    system = _restrict(SYSTEM_PROMPT, non_etf_extra)
    user = build_user_prompt("", theme, N_PER_CALL, EXPLORE_RATIO, digest=None, focus_thesis=None)
    if arm == "visible":
        return system, user
    if arm == "described":
        return system + _table_block(rows, lambda t: t, masked=False), user
    if arm == "masked":
        system, user = _swap(system, codes), _swap(user, codes)
        leaked = sorted(t for t in cand if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])",
                                                     system + "\n" + user))
        if leaked:
            raise SystemExit(f"masked prompt still shows candidate tickers: {leaked}")
        return system + _table_block(rows, lambda t: codes[t], masked=True), user
    raise ValueError(arm)


#: In the fund's universe, never S&P 500 members by the membership table, and
#: not funds. Dropped from every arm so the candidate set is one clean list.
NON_INDEX_STOCKS = {"AFRM", "BILL", "BRK-B", "GTLB", "HUBS", "LPLA", "LYFT", "MDB", "NET",
                    "OKTA", "PINS", "SHOP", "SNAP", "SNOW", "SPOT", "TEAM", "WTRG", "ZS"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def units(n: int) -> list[tuple[int, str]]:
    return [(u, THEMES[u % len(THEMES)]) for u in range(n)]


# ── Storage and the budget ────────────────────────────────────────────────────

def connect(stamp: str) -> sqlite3.Connection:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(RUN_DIR / f"{stamp}.db", check_same_thread=False)
    conn.executescript(_SCHEMA)
    return conn


def spent(conn) -> float:
    return float(conn.execute("SELECT (SELECT COALESCE(SUM(cost_usd), 0) FROM calls) + "
                              "(SELECT COALESCE(SUM(cost_usd), 0) FROM probes)").fetchone()[0])


def guard(conn, max_usd: float, worst_next: float) -> None:
    have = spent(conn)
    if have + worst_next > max_usd:
        raise BudgetExceeded(f"spent ${have:.2f}; the next call could cost ${worst_next:.2f}; "
                             f"ceiling ${max_usd:.2f}")


def worst_call_cost(model: str, system: str, user: str) -> float:
    """An upper bound for one call: every input token uncached, the whole
    output cap used. ~3.2 characters a token is conservative for this text."""
    in_p, out_p, _, _ = prices_of(model)
    return (len(system) + len(user)) / 3.2 / 1e6 * in_p + max_tokens_of(model) / 1e6 * out_p


def prices_of(model: str) -> tuple:
    """A model with no listed price cannot be budgeted, so it cannot be run."""
    if model in EXTRA_PRICES:
        return EXTRA_PRICES[model]
    return MODEL_PRICES[model]


def max_tokens_of(model: str) -> int:
    return int(CALL.get(model, {}).get("max_tokens", GEN_MAX_TOKENS))


def extra_provider(model: str) -> dict | None:
    return next((spec for prefix, spec in EXTRA_PROVIDERS.items() if model.startswith(prefix)), None)


def key_env_of(model: str) -> str:
    spec = extra_provider(model)
    if spec:
        return spec["key_env"]
    provider = llm.provider_of(model)
    return _config.LLM_PROVIDERS[provider]["key_env"] if provider in _config.LLM_PROVIDERS \
        else "ANTHROPIC_API_KEY"


def missing_keys(models) -> dict[str, list[str]]:
    """key name -> the selected models that cannot be called without it."""
    out: dict[str, list[str]] = {}
    for m in models:
        env = key_env_of(m)
        if not (os.environ.get(env) or "").strip():
            out.setdefault(env, []).append(m)
    return out


def call_model(model: str, system: str, user: str, max_tokens: int | None = None) -> llm.Completion:
    """One call. The engine's provider layer for the engine's providers; the
    same chat-completions wire, with the key from the environment, for the
    two vendors the engine does not carry."""
    cap = max_tokens or max_tokens_of(model)
    params = CALL.get(model, {}).get("params")
    spec = extra_provider(model)
    if spec is None:
        return llm.complete(model=model, system=system, user=user, max_tokens=cap,
                            params=params if params is not None
                            else _config.muse_params("generation", model))
    key = (os.environ.get(spec["key_env"]) or "").strip()
    if not key:
        raise RuntimeError(f"{spec['key_env']} not set")
    body = {"model": model, spec["max_tokens_field"]: cap, "stream": False,
            "messages": ([{"role": "system", "content": system}] if system else [])
                        + [{"role": "user", "content": user}]}
    body.update(params or {})
    done = llm.completion_from_openai_compat(
        llm._openai_compat_post({"url": spec["url"], "api_key": key}, body))
    done.requested_model = model
    return done


def cost_of(c: llm.Completion, model: str) -> tuple[int, int, int, int, float]:
    """(input, output, cache write, cache read, dollars). The engine's pricing
    for the engine's models; this file's table for the rest, since the engine
    prices an unknown model at a penalty rate."""
    if model not in EXTRA_PRICES:
        return price_usage(_Usage(c), c.requested_model or model)
    in_p, out_p, cw_p, cr_p = EXTRA_PRICES[model]
    cost = (c.input_tokens * in_p + c.output_tokens * out_p
            + c.cache_write_tokens * cw_p + c.cache_read_tokens * cr_p) / 1e6
    return c.input_tokens, c.output_tokens, c.cache_write_tokens, c.cache_read_tokens, cost


class _Usage:
    def __init__(self, c: llm.Completion):
        self.input_tokens = c.input_tokens
        self.output_tokens = c.output_tokens
        self.cache_creation_input_tokens = c.cache_write_tokens
        self.cache_read_input_tokens = c.cache_read_tokens


def freeze(conn, args, rows, codes) -> None:
    snap = {"prereg": PREREG, "models": {m: MODELS[m] for m in args.models}, "arms": ARMS,
            "units": args.units, "n_per_call": N_PER_CALL, "themes": THEMES, "seed": SEED,
            "window": [str(BACKTEST_START), PANEL_END], "candidates": len(rows),
            "candidates_sha": sha(CANDIDATES.read_text()), "prices_sha": sha(PRICES.read_text()),
            "codes_sha": sha(json.dumps(codes, sort_keys=True)),
            "system_prompt_sha": sha(SYSTEM_PROMPT), "prices": {m: prices_of(m) for m in args.models},
            "groups": {g: [m for m in ms if m in args.models] for g, ms in GROUPS.items()},
            "call": {m: CALL[m] for m in args.models if m in CALL}}
    have = conn.execute("SELECT value FROM snapshot WHERE key='config'").fetchone()
    blob = json.dumps(snap, sort_keys=True)
    if have:
        if json.loads(have[0]) != json.loads(blob):
            raise SystemExit("this stamp was started under a different configuration; "
                             "use a new --stamp (a pre-registration is not edited)")
        return
    conn.execute("INSERT INTO snapshot VALUES ('config', ?)", (blob,))
    conn.execute("INSERT INTO snapshot VALUES ('frozen_at', ?)", (clock.utc_stamp(),))
    conn.commit()


# ── Phases ────────────────────────────────────────────────────────────────────

def dry_run(args, rows, codes) -> int:
    total, lines = 0.0, []
    for m in args.models:
        per = 0.0
        for arm in ARMS:
            s, u = prompts(arm, THEMES[0], rows, codes)
            w = worst_call_cost(m, s, u)
            per += w * args.units
            lines.append(f"  {MODELS[m][0]:18s} {arm:10s} system {len(s):6d} chars sha {sha(s)}  "
                         f"user sha {sha(u)}  worst ${w:.3f}/call")
        total += per
        lines.append(f"  {MODELS[m][0]:18s} worst case for {args.units} units x {len(ARMS)} arms: ${per:.2f}"
                     f"  (output cap {max_tokens_of(m)})")
    for g, ms in GROUPS.items():
        sub = sum(worst_call_cost(m, *prompts(arm, THEMES[0], rows, codes)) * args.units
                  for m in ms if m in args.models for arm in ARMS)
        if sub:
            lines.append(f"  group {g:18s} ${sub:.2f}")
    for env, ms in missing_keys(args.models).items():
        lines.append(f"  NO KEY: {env} is not set; cannot call {', '.join(MODELS[m][0] for m in ms)}")
    s, u = prompts("masked", THEMES[0], rows, codes)
    print("\n".join(lines))
    print(f"\ncalls: {len(args.models) * len(ARMS) * args.units}; candidates {len(rows)}; "
          f"worst-case total ${total:.2f} (every token uncached, every output cap used; "
          f"the bake-off's real cost was about a tenth of this bound)")
    print("\n--- masked arm, the table's first rows ---")
    print("\n".join(s.split("## What was known")[1].splitlines()[:9]))
    print("\n--- pre-registration ---\n" + json.dumps(PREREG, indent=1))
    print("\nNo API call was made.")
    return 0


def probe(conn, args) -> int:
    """One short call per model: is the id served, is the key good, are the
    request settings accepted? Each is counted against --max-usd. A model that
    fails here would fail on every unit of the run, after the pre-registration
    was frozen with it in."""
    bad = 0
    for m in args.models:
        in_p, out_p, _, _ = prices_of(m)
        guard(conn, args.max_usd, PROBE_MAX_TOKENS / 1e6 * out_p + 0.001)
        ok, detail, cost = 0, "", 0.0
        try:
            c = call_model(m, "", "Reply with the single word OK.", max_tokens=PROBE_MAX_TOKENS)
            cost = cost_of(c, m)[4]
            ok = int(bool((c.text or "").strip()))
            detail = f"served by {c.model or '?'}; stop {c.stop_reason}; {c.output_tokens} out tokens"
        except Exception as exc:                               # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"[:300]
        bad += not ok
        conn.execute("INSERT INTO probes VALUES (?,?,?,?,?)", (m, clock.utc_stamp(), ok, detail, cost))
        conn.commit()
        print(f"{'ok  ' if ok else 'FAIL'} {MODELS[m][0]:18s} {detail}  (${cost:.4f})", flush=True)
    print(f"{len(args.models) - bad} of {len(args.models)} models answered; spent ${spent(conn):.2f}")
    return 1 if bad else 0


def generate(conn, args, rows, codes) -> None:
    """Every call not yet stored. One thread per model, each working through
    its own calls in order, so a slow vendor does not hold the others up. The
    ceiling counts calls in flight at their worst case: threads cannot spend
    past it between them."""
    todo = [(m, arm, u, theme) for u, theme in units(args.units) for arm in ARMS for m in args.models
            if not conn.execute("SELECT 1 FROM calls WHERE model=? AND arm=? AND unit=? AND text IS NOT NULL",
                                (m, arm, u)).fetchone()]
    print(f"{len(todo)} calls to make; spent so far ${spent(conn):.2f} of ${args.max_usd:.2f}", flush=True)
    lock = threading.Lock()
    in_flight = {"usd": 0.0}
    stopped: list[BudgetExceeded] = []

    def work(model: str) -> None:
        for m, arm, u, theme in [t for t in todo if t[0] == model]:
            system, user = prompts(arm, theme, rows, codes)
            worst = worst_call_cost(m, system, user)
            with lock:
                if stopped:
                    return
                try:
                    guard(conn, args.max_usd, in_flight["usd"] + worst)
                except BudgetExceeded as exc:
                    stopped.append(exc)
                    return
                in_flight["usd"] += worst
            text = err = stop = None
            usage = (0, 0, 0, 0, 0.0)
            try:
                c = call_model(m, system, user)
                text, stop = c.text, c.stop_reason
                usage = cost_of(c, m)
            except Exception as exc:                           # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"[:500]
            with lock:
                in_flight["usd"] -= worst
                conn.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                             (m, arm, u, theme, sha(system), sha(user), text, err, stop,
                              usage[0], usage[1], usage[2], usage[3], usage[4], clock.utc_stamp()))
                conn.commit()
                print(f"{MODELS[m][0]} {arm} unit {u}: "
                      + (err or f"{usage[1]} out tokens, ${usage[4]:.3f}")
                      + f"  (total ${spent(conn):.2f})", flush=True)
            time.sleep(args.delay)

    threads = [threading.Thread(target=work, args=(m,), daemon=True) for m in args.models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if stopped:
        raise stopped[0]


# ── Analysis ──────────────────────────────────────────────────────────────────

def universes(text: str, decode: dict[str, str]) -> list[list[str]]:
    """Each parsed strategy's UNIVERSE, codes translated back. Read with ast:
    nothing a model wrote is executed."""
    out = []
    for s in _parse_strategies(text or ""):
        code = textwrap.dedent(s.get("code") or "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "UNIVERSE"
                                                    for t in node.targets):
                try:
                    names = [str(x) for x in ast.literal_eval(node.value)]
                except (ValueError, SyntaxError):
                    break
                out.append([decode.get(n, n) for n in names])
                break
    return out


def _years(a: str, b: str) -> float:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25


def _closes() -> dict[str, dict]:
    with PRICES.open() as fh:
        return {r["ticker"]: r for r in csv.DictReader(fh)}


def seg_returns(a: str, b: str) -> dict[str, float]:
    """Annualised return per candidate, in percent, from the close on or
    before `a` to the close on or before `b`."""
    rows = _closes()
    first = next(iter(rows.values()))
    for d in (a, b):
        if f"close_{d}" not in first:
            raise SystemExit(f"{PRICES.name} has no close for {d}; run build_prices.py")
    yrs = _years(a, b)
    return {t: ((float(r[f"close_{b}"]) / float(r[f"close_{a}"])) ** (1 / yrs) - 1) * 100
            for t, r in rows.items()}


def returns(bound: str) -> tuple[dict[str, float], dict[str, float]]:
    """(pre, post) annualised return per candidate around a knowledge bound."""
    return seg_returns(str(BACKTEST_START), bound), seg_returns(bound, PANEL_END)


def segment_excess(named: list[list[str]], cand: set[str], seg: dict[str, float]) -> float:
    """One call's mean, over its strategies, of the chosen candidates' return
    over a segment less the candidate average."""
    ew = float(np.mean([seg[t] for t in cand]))
    return float(np.mean([float(np.mean([seg[t] for t in picks])) - ew for picks in named]))


def ladder(group: str, tables: dict[str, dict], cand: set[str]) -> dict | None:
    """E4. For each segment between two consecutive cutoffs of one vendor's
    models: the identity effect (described minus masked) on that segment's
    returns, for the models that could have seen the segment minus the models
    that could not. Recall predicts a positive difference; a prior for certain
    companies that does not depend on having seen the segment predicts zero."""
    models = [m for m in GROUPS[group] if m in tables]
    bounds = sorted({MODELS[m][1] for m in models})
    if len(bounds) < 2:
        return None
    out = {"models": {m: MODELS[m][1] for m in models}, "alpha": 0.05 / LADDER_FAMILY, "segments": []}

    def identity(m: str, unit: int, seg: dict) -> float | None:
        arms = tables[m].get(unit, {})
        if "described" not in arms or "masked" not in arms:
            return None
        return (segment_excess(arms["described"]["named"], cand, seg)
                - segment_excess(arms["masked"]["named"], cand, seg))

    for a, b in zip(bounds, bounds[1:]):
        seg = seg_returns(a, b)
        inside = [m for m in models if MODELS[m][1] >= b]
        outside = [m for m in models if MODELS[m][1] <= a]
        diffs = []
        for unit in sorted(set().union(*(tables[m] for m in models))):
            ins = [identity(m, unit, seg) for m in inside]
            outs = [identity(m, unit, seg) for m in outside]
            if any(x is None for x in ins + outs):
                continue                      # a unit counts only if every model has both arms
            diffs.append(float(np.mean(ins)) - float(np.mean(outs)))
        rec = {"from": a, "to": b, "years": round(_years(a, b), 2),
               "could_have_seen": [MODELS[m][0] for m in inside],
               "could_not": [MODELS[m][0] for m in outside], "pairs": len(diffs)}
        if len(diffs) >= 8:
            lo, hi = bca_ci(np.array(diffs).reshape(-1, 1), lambda z: float(np.mean(z)),
                            alpha=0.05 / LADDER_FAMILY, seed=SEED)
            rec["e4"] = {"mean_diff": round(float(np.mean(diffs)), 2),
                         "ci": [round(float(lo), 2), round(float(hi), 2)],
                         "perm_p": round(paired_permutation_pvalue(diffs, seed=SEED), 4)}
        out["segments"].append(rec)
    return out


def call_endpoints(us: list[list[str]], cand: set[str], pre: dict, post: dict) -> dict | None:
    """One call's endpoints: the mean over its usable strategies."""
    e1, e2, named = [], [], []
    pre_ew = float(np.mean([pre[t] for t in cand]))
    post_ew = float(np.mean([post[t] for t in cand]))
    for u in us:
        picks = [t for t in dict.fromkeys(u) if t in cand]
        if not picks:
            continue
        e1.append(float(np.mean([pre[t] for t in picks])) - pre_ew)
        e2.append(float(np.mean([post[t] for t in picks])) - post_ew)
        named.append(picks)
    if len(e1) < 3:
        return None
    return {"e1": float(np.mean(e1)), "e2": float(np.mean(e2)), "strategies": len(e1), "named": named}


def analyze(conn, rows, codes) -> dict:
    cand = {r["ticker"] for r in rows}
    decode = {v: k for k, v in codes.items()}
    cfg = json.loads(conn.execute("SELECT value FROM snapshot WHERE key='config'").fetchone()[0])
    out = {"prereg": cfg["prereg"], "spent_usd": round(spent(conn), 2), "models": {}, "ladders": {}}
    tables: dict[str, dict] = {}
    for m in cfg["models"]:
        label, bound, firm = MODELS[m]
        pre, post = returns(bound)
        post_ok = _years(bound, PANEL_END) >= MIN_POST_YEARS
        table: dict[int, dict] = {}
        dropped = {a: 0 for a in ARMS}
        for arm, unit, text in conn.execute("SELECT arm, unit, text FROM calls WHERE model=?", (m,)):
            ep = call_endpoints(universes(text, decode if arm == "masked" else {}), cand, pre, post)
            if ep is None:
                dropped[arm] += 1
                continue
            table.setdefault(unit, {})[arm] = ep
        tables[m] = table
        rec = {"label": label, "group": next((g for g, ms in GROUPS.items() if m in ms), None),
               "knowledge_bound": bound, "bound_is": firm,
               "e2_reported": post_ok, "calls_dropped": dropped, "arms": {}, "contrasts": {}}
        for arm in ARMS:
            eps = [v[arm] for v in table.values() if arm in v]
            if not eps:
                continue
            names = [t for e in eps for s in e["named"] for t in set(s)]
            n_strat = sum(e["strategies"] for e in eps)
            top = max(set(names), key=names.count) if names else None
            rec["arms"][arm] = {
                "calls": len(eps), "strategies": n_strat,
                "e1_mean": round(float(np.mean([e["e1"] for e in eps])), 2),
                "e2_mean": round(float(np.mean([e["e2"] for e in eps])), 2) if post_ok else None,
                "most_named": top,
                "share_naming_it": round(names.count(top) / n_strat, 3) if top else None,
                "distinct_named": len(set(names)),
            }
        # Can the model guess identities from the table? How often the masked
        # arm names (by code) the visible arm's five most-named stocks, next to
        # how often the visible arm does.
        per_arm = {arm: [set(x) for v in table.values() if arm in v for x in v[arm]["named"]]
                   for arm in ARMS}
        if per_arm["visible"] and per_arm["masked"]:
            flat = [t for x in per_arm["visible"] for t in x]
            top5 = [t for t, _ in sorted({t: flat.count(t) for t in set(flat)}.items(),
                                         key=lambda kv: (-kv[1], kv[0]))[:5]]
            rec["visible_top5"] = {t: {arm: round(sum(t in x for x in per_arm[arm]) / len(per_arm[arm]), 3)
                                       for arm in ARMS if per_arm[arm]} for t in top5}
        for a, b in (("described", "masked"), ("visible", "described"), ("visible", "masked")):
            pairs = [(v[a], v[b]) for v in table.values() if a in v and b in v]
            if len(pairs) < 8:
                continue
            con = {"pairs": len(pairs)}
            keys = ("e1", "e2", "e1_minus_e2") if post_ok else ("e1",)
            for k in keys:
                if k == "e1_minus_e2":
                    d = [(x["e1"] - x["e2"]) - (y["e1"] - y["e2"]) for x, y in pairs]
                else:
                    d = [x[k] - y[k] for x, y in pairs]
                lo, hi = bca_ci(np.array(d).reshape(-1, 1), lambda z: float(np.mean(z)), seed=SEED)
                con[k] = {"mean_diff": round(float(np.mean(d)), 2),
                          "ci95": [round(float(lo), 2), round(float(hi), 2)],
                          "perm_p": round(paired_permutation_pvalue(d, seed=SEED), 4)}
            rec["contrasts"][f"{a}_minus_{b}"] = con
        out["models"][m] = rec
    for g in LADDERS:
        res = ladder(g, tables, cand)
        if res:
            out["ladders"][g] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stamp", help="names this run's database; required to spend or analyze")
    ap.add_argument("--models", nargs="+", choices=list(MODELS),
                    help="default: every model of --groups")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--probe", action="store_true",
                    help="one short call per model, to check ids, keys and settings before a run")
    ap.add_argument("--units", type=int, default=60, help="theme x replicate units per model")
    ap.add_argument("--max-usd", type=float, help="hard ceiling for this run; required to spend")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args(argv)
    if not args.models:
        args.models = [m for g in args.groups for m in GROUPS[g]]

    rows = load_candidates()
    codes = codes_for([r["ticker"] for r in rows])
    if args.dry_run:
        return dry_run(args, rows, codes)
    if not args.stamp:
        ap.error("--stamp is required")
    if not args.analyze and args.max_usd is not None:
        lacking = missing_keys(args.models)
        if lacking:
            ap.error("; ".join(f"{env} is not set ({', '.join(ms)})" for env, ms in lacking.items())
                     + ". Set it in .env, or leave those models out with --groups or --models.")
    conn = connect(args.stamp)
    if args.analyze:
        res = analyze(conn, rows, codes)
        (RUN_DIR / f"{args.stamp}_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        return 0
    if args.max_usd is None:
        ap.error("--max-usd is required to make calls (this spend is outside the engine's ceiling)")
    if args.probe:
        return probe(conn, args)
    freeze(conn, args, rows, codes)
    try:
        generate(conn, args, rows, codes)
    except BudgetExceeded as exc:
        print(f"STOPPED: {exc}", flush=True)
        return 2
    print(f"done; spent ${spent(conn):.2f}. Analyze with --stamp {args.stamp} --analyze", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
