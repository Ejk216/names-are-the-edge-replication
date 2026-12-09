"""revision.py: the analyses added for version 1.1, after three referee reports.

Everything here is computed from files in data/, the experiment's call
database and the price panel; nothing calls a model or runs a backtest. The
backtests it reads were produced by placebo_v2.py and controls.py.

    ./bin/python docs/paper/hindsight/revision.py            # every section
    ./bin/python docs/paper/hindsight/revision.py placebo    # one section

Sections: placebo, thesis, corpus, experiment, controls, factors.
Writes revision_stats.json (merged, one key per section) and prints tables.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import scipy.stats as ss

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[2]
OUT = HERE / "revision_stats.json"
# Only used to build data/panel_close.csv.gz when that file is missing.
PANEL = Path(os.environ.get("HINDSIGHT_PANEL", ROOT / "logs/paper_hindsight/panel"))
START, END = "2021-04-12", "2026-10-15"
SEED = 20261208
GATE = 1.2
sys.path.insert(0, str(HERE))


def load(name: str) -> dict[str, dict]:
    p = DATA / name
    if not p.exists():
        return {}
    out = {}
    for line in p.open():
        r = json.loads(line)
        if "id" in r:
            out[r["id"]] = r
    return out


def sharpes(r: dict) -> list[float]:
    return [d["sharpe_ratio"] for d in r.get("placebo") or [] if d.get("sharpe_ratio") is not None]


def own(r: dict):
    return (r.get("own") or {}).get("sharpe_ratio")


def measured(r: dict) -> bool:
    return r.get("verdict") in ("HOLDS", "FAILS")


def q(xs, p=(25, 50, 75)):
    xs = np.array([x for x in xs if x is not None], dtype=float)
    return [round(float(v), 3) for v in np.percentile(xs, p)] if len(xs) else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 3) if xs else None


def sign_p(k: int, n: int) -> float:
    """Two-sided exact sign test."""
    return round(float(ss.binomtest(k, n, 0.5).pvalue), 4)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cluster_boot(groups: dict, stat, n=10000, seed=SEED):
    """Percentile interval for stat(list of rows), resampling whole groups."""
    rng = np.random.default_rng(seed)
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        rows = [x for i in pick for x in groups[keys[i]]]
        vals.append(stat(rows))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def _j(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o).__name__)


def save(section: str, payload: dict) -> None:
    cur = json.loads(OUT.read_text()) if OUT.exists() else {}
    cur[section] = payload
    OUT.write_text(json.dumps(cur, indent=1, sort_keys=True, default=_j) + "\n")


# ---------------------------------------------------------------- placebo ---

def placebo() -> dict:
    first = load("placebo_screen_2026-10-19.jsonl")
    uni, mat, fifty = (load("placebo_v2_uniform.jsonl"), load("placebo_v2_matched.jsonl"),
                       load("placebo_v3_uniform50.jsonl"))
    out = {}
    print("## Placebo, in Sharpe units (no ratio)\n")
    rows = []
    for name, arm in (("First screen", first), ("Uniform", uni), ("Matched", mat)):
        m = [r for r in arm.values() if measured(r)]
        diff = [own(r) - float(np.median(sharpes(r))) for r in m]
        pm = [float(np.median(sharpes(r))) for r in m]
        n = len(sharpes(m[0]))
        beats = sum(all(own(r) > s for s in sharpes(r)) for r in m)
        out[name] = {"measured": len(m), "own_median": med(own(r) for r in m),
                     "placebo_median_q": q(pm), "diff_q": q(diff),
                     "placebo_median_negative": sum(p < 0 for p in pm),
                     "placebo_median_at_gate": sum(p >= GATE for p in pm),
                     "beats_all": beats,
                     "own_below_gate": sum(own(r) < GATE for r in m),
                     "own_min": round(min(own(r) for r in m), 3),
                     "own_q": q(own(r) for r in m),
                     "drift_q": q(own(r) - r["stored_sharpe"] for r in m if r.get("stored_sharpe"))}
        o = out[name]
        rows.append([name, len(m), o["own_median"], o["placebo_median_q"][1],
                     f"{o['diff_q'][1]} ({o['diff_q'][0]}, {o['diff_q'][2]})", o["placebo_median_negative"],
                     f"{beats} of {len(m)}", o["own_below_gate"]])
    print(table(["Screen", "Measured", "Own", "Placebo median", "Own minus placebo (quartiles)",
                 "Placebo median below zero", "Beat every draw", "Own below 1.2 on re-run"], rows))

    # thresholds from raw medians, never the rounded stored field
    print("\n## B.1 thresholds from raw medians\n")
    rows = []
    for name, arm in (("First screen", first), ("Uniform", uni), ("Matched", mat)):
        m = [r for r in arm.values() if measured(r)]
        k = [float(np.median(sharpes(r))) / own(r) for r in m]
        rows.append([name, len(m)] + [sum(x >= t for x in k) for t in (0.5, 0.65, 0.8, 1.0)])
        out[name]["hold_at"] = {str(t): sum(x >= t for x in k) for t in (0.5, 0.65, 0.8, 1.0)}
    print(table(["Screen", "Measured", "50%", "65%", "80%", "100%"], rows))

    # the best of 50 random baskets against the gate winner
    m50 = [r for r in fifty.values() if measured(r)]
    best = [max(sharpes(r)) for r in m50]
    out["best_of_50"] = {"measured": len(m50), "best_median": med(best), "best_q": q(best),
                         "own_above_best": sum(own(r) > b for r, b in zip(m50, best)),
                         "best_at_gate": sum(b >= GATE for b in best),
                         "runs": sum(len(sharpes(r)) for r in m50),
                         "runs_at_gate": sum(s >= GATE for r in m50 for s in sharpes(r))}
    print("\n## Best of 50 random baskets\n")
    print(json.dumps(out["best_of_50"]))

    # B.6 under the main screen's own rule (verdict field logic: half the draws)
    print("\n## B.6 under the main rule\n")
    rows, verd = [], {}
    for n in (6, 10, 20, 50):
        v = {}
        for i, r in fifty.items():
            o = own(r)
            draws = (r.get("placebo") or [])[:n]
            s = [d["sharpe_ratio"] for d in draws if d.get("sharpe_ratio") is not None]
            if o is None or o <= 0 or len(s) * 2 < n:
                continue
            v[i] = float(np.median(s)) / o
        verd[n] = v
        rows.append([n, len(v), sum(x >= 0.65 for x in v.values()), f"{100 * np.median(list(v.values())):.0f}%",
                     round(float(np.median([own(fifty[i]) - x * own(fifty[i]) for i, x in v.items()])), 2)])
    common = set(verd[50])
    agree = {n: [sum((verd[n][i] >= 0.65) == (verd[50][i] >= 0.65) for i in common if i in verd[n]),
                 sum(i in verd[n] for i in common)] for n in (6, 10, 20)}
    out["b6"] = {"rows": rows, "agree": agree}
    print(table(["Draws", "Measured", "Hold", "Median share kept", "Median own minus placebo"], rows))
    print("agreement with 50:", agree)

    # without the one name
    print("\n## Without NVIDIA\n")
    no = [r for r in uni.values() if measured(r) and "NVDA" not in r["universe"]]
    yes = [r for r in uni.values() if measured(r) and "NVDA" in r["universe"]]
    ex = {}
    for lab, sel in (("names NVDA", yes), ("does not", no)):
        ex[lab] = {"n": len(sel), "own": med(own(r) for r in sel),
                   "placebo": med(float(np.median(sharpes(r))) for r in sel),
                   "fail": sum(r["verdict"] == "FAILS" for r in sel),
                   "beats_all": sum(all(own(r) > s for s in sharpes(r)) for r in sel)}
    # placebo medians using only draws that did not draw NVDA
    pm = []
    for r in uni.values():
        if not measured(r):
            continue
        s = [d["sharpe_ratio"] for d in r["placebo"]
             if d.get("sharpe_ratio") is not None and "NVDA" not in d["universe"]]
        pm.append(float(np.median(s)))
    ex["placebo_median_ex_nvda_draws"] = med(pm)
    out["nvda"] = ex
    print(json.dumps(ex))

    # 6 of 310, two-sided
    ci = ss.binomtest(6, 310).proportion_ci(0.95, method="exact")
    out["null_6_of_310"] = {"rate": round(6 / 310, 4), "cp95": [round(ci.low, 4), round(ci.high, 4)]}
    ci0 = ss.binomtest(0, 65).proportion_ci(0.95, method="exact")
    out["null_0_of_65_upper"] = round(ci0.high, 4)
    print("\n6 of 310:", out["null_6_of_310"], " 0 of 65 upper:", out["null_0_of_65_upper"])
    save("placebo", out)
    return out


# ----------------------------------------------------------------- thesis ---

def thesis() -> dict:
    """The honest sample: ten theses, one market path."""
    uni, mat = load("placebo_v2_uniform.jsonl"), load("placebo_v2_matched.jsonl")
    ids = [i for i in uni if measured(uni[i]) and measured(mat.get(i, {}))]
    groups: dict = {}
    for i in ids:
        groups.setdefault(uni[i]["thesis_id"], []).append(
            (own(uni[i]), float(np.median(sharpes(uni[i]))), float(np.median(sharpes(mat[i])))))
    rows, tm = [], []
    for t, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        a = np.array(g)
        tm.append((t, len(g), *np.median(a, axis=0), float(np.mean(a[:, 2] - a[:, 1]))))
        rows.append([t, len(g), f"{np.median(a[:, 0]):.2f}", f"{np.median(a[:, 1]):.2f}",
                     f"{np.median(a[:, 2]):.2f}", f"{np.median(a[:, 0] - a[:, 1]):.2f}",
                     f"{np.mean(a[:, 2] - a[:, 1]):+.2f}",
                     f"{int((a[:, 0] > a[:, 1]).sum())} of {len(g)}"])
    print("## By thesis, Sharpe units\n")
    print(table(["Thesis", "Strategies", "Own", "Uniform placebo", "Matched placebo",
                 "Own minus uniform", "Matched minus uniform (mean)", "Own above placebo median"], rows))
    k_own = sum(r[2] > r[3] for r in tm)
    k_mat = sum(r[5] > 0 for r in tm)
    k_own_mat = sum(r[2] > r[4] for r in tm)
    md = lambda col: (lambda rs: float(np.median([r[col] for r in rs])))          # noqa: E731
    out = {
        "theses": len(tm), "strategies": len(ids),
        "largest_two": sorted((r[1] for r in tm), reverse=True)[:2],
        "own_above_uniform": [k_own, len(tm), sign_p(k_own, len(tm))],
        "own_above_matched": [k_own_mat, len(tm), sign_p(k_own_mat, len(tm))],
        "matched_above_uniform": [k_mat, len(tm), sign_p(k_mat, len(tm))],
        "thesis_median_own": med(r[2] for r in tm), "thesis_median_uniform": med(r[3] for r in tm),
        "thesis_median_matched": med(r[4] for r in tm),
        "thesis_range_uniform": [round(min(r[3] for r in tm), 2), round(max(r[3] for r in tm), 2)],
        "thesis_range_matched": [round(min(r[4] for r in tm), 2), round(max(r[4] for r in tm), 2)],
        "thesis_range_own": [round(min(r[2] for r in tm), 2), round(max(r[2] for r in tm), 2)],
        "ci_median_uniform": cluster_boot(groups, md(1)),
        "ci_median_matched": cluster_boot(groups, md(2)),
        "ci_median_own_minus_uniform": cluster_boot(
            groups, lambda rs: float(np.median([r[0] - r[1] for r in rs]))),
        "ci_median_matched_minus_uniform": cluster_boot(
            groups, lambda rs: float(np.median([r[2] - r[1] for r in rs]))),
        "median_matched_minus_uniform": med(mat_ - u for _, u, mat_ in
                                            (x for g in groups.values() for x in g)),
    }
    print("\n" + json.dumps(out, indent=1, default=_j))
    save("thesis", out)
    return out


# ----------------------------------------------------------------- corpus ---

CLOSES = DATA / "panel_close.csv.gz"


def _closes():
    """Daily closes of every name in the panel, 12 April 2021 to 15 October
    2026. Read from the deposited file; built once from the price panel."""
    import pandas as pd
    if not CLOSES.exists() and not PANEL.exists():
        raise SystemExit("data/panel_close.csv.gz is missing: the public files leave prices out. "
                         "See README, \"Prices are not included\".")
    if not CLOSES.exists():
        cl = {}
        for fp in sorted(PANEL.glob("*.parquet")):
            if "_" in fp.stem:
                continue
            c = pd.read_parquet(fp)["Close"]
            cl[fp.stem] = c[(c.index >= "2021-01-01") & (c.index <= END)]
        df = pd.DataFrame(cl).sort_index()
        df.index = pd.to_datetime(df.index).strftime("%Y-%m-%d")
        df.round(4).to_csv(CLOSES, index_label="date")
    df = pd.read_csv(CLOSES, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df


def _returns_frame():
    c = _closes()
    c = c[(c.index >= START) & (c.index <= END)]
    return c.pct_change(fill_method=None).iloc[1:]


def corpus() -> dict:
    """Who is in the screened sample, and how passing depends on the basket held."""
    import cutoff_test as ct
    rows = ct.load_corpus()
    passed = {"promising", "paper_trading", "validated", "demoted"}
    screened = set(i[:8] for i in load("placebo_v2_uniform.jsonl"))
    out = {"generated": len(rows),
           "with_universe_and_model": sum(bool(r["names"]) and r["model"] is not None for r in rows)}
    att = [r for r in rows if r["names"] and r["model"] is not None]
    by = {}
    for r in att:
        d = by.setdefault(r["model"], {"n": 0, "passed": 0, "passed_by_1019": 0, "screened": 0, "status": {}})
        d["n"] += 1
        if r["status"] in passed:
            d["passed"] += 1
            d["status"][r["status"]] = d["status"].get(r["status"], 0) + 1
            d["passed_by_1019"] += r["created"][:10] <= "2026-10-19"
        d["screened"] += r["id"] in screened
    out["by_model"] = by
    out["screened_in_corpus"] = sum(r["id"] in screened for r in rows)
    out["screened_status_now"] = {}
    for r in rows:
        if r["id"] in screened:
            out["screened_status_now"][r["status"]] = out["screened_status_now"].get(r["status"], 0) + 1
    print("## The sample\n")
    print(json.dumps(out, indent=1, default=_j))

    # pass rate against the Sharpe of simply holding the declared names
    R = _returns_frame()
    cache: dict = {}

    def held(names) -> float | None:
        u = tuple(sorted(t for t in names if t in R))
        if len(u) < 1:
            return None
        if u not in cache:
            r = R[list(u)].mean(axis=1, skipna=True).dropna()
            cache[u] = float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 250 and r.std() > 0 else None
        return cache[u]

    pts = [(held(r["names"]), r["status"] in passed, r["model"]) for r in att]
    pts = [p for p in pts if p[0] is not None]
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts], dtype=float)
    edges = np.percentile(x, np.arange(0, 101, 10))
    dec = []
    for k in range(10):
        lo, hi = edges[k], edges[k + 1]
        sel = (x >= lo) & (x <= hi if k == 9 else x < hi)
        dec.append([k + 1, f"{lo:.2f} to {hi:.2f}", int(sel.sum()), int(y[sel].sum()),
                    f"{1e4 * y[sel].mean():.0f}"])
    print("\n## Pass rate by decile of the held-basket Sharpe\n")
    print(table(["Decile", "Held Sharpe", "Strategies", "Passed", "Passed per 10,000"], dec))
    rho = ss.spearmanr(x, y).statistic
    top = x >= edges[9]
    out["held"] = {"n": len(x), "passed": int(y.sum()), "deciles": dec, "spearman": round(float(rho), 3),
                   "top_decile_share_of_passers": round(float(y[top].sum() / y.sum()), 3),
                   "top_two_deciles_share": round(float(y[x >= edges[8]].sum() / y.sum()), 3),
                   "bottom_half_passers": int(y[x < edges[5]].sum()),
                   "held_median_all": round(float(np.median(x)), 3),
                   "held_median_passers": round(float(np.median(x[y == 1])), 3),
                   "held_at_gate_share_all": round(float((x >= GATE).mean()), 4),
                   "held_at_gate_share_passers": round(float((x[y == 1] >= GATE).mean()), 4)}
    print(json.dumps({k: v for k, v in out["held"].items() if k != "deciles"}))
    save("corpus", out)
    return out


# ------------------------------------------------------------- experiment ---

class _NM:
    """The experiment's scoring rules, restated from experiment/name_masking.py
    so this file needs nothing but the deposited data. Checked against the
    registered analysis: Table 5's means reproduce to two decimals."""
    meta = json.loads((DATA / "nm1_meta.json").read_text())
    MODELS = {m: (v["label"], v["bound"], v["bound_is"]) for m, v in meta["models"].items()}
    THEMES = tuple(meta["themes"])
    PANEL_END, START, MIN_POST_YEARS = meta["panel_end"], meta["start"], meta["min_post_years"]
    ARMS = ("visible", "described", "masked")

    @staticmethod
    def load_candidates():
        with (HERE / "experiment" / "candidates.csv").open() as fh:
            return [r for r in csv.DictReader(fh) if len(r["ticker"]) > 1]

    @staticmethod
    def _years(a, b):
        from datetime import date
        return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25

    @classmethod
    def seg_returns(cls, a, b):
        with (HERE / "experiment" / "prices.csv").open() as fh:
            rows = {r["ticker"]: r for r in csv.DictReader(fh)}
        yrs = cls._years(a, b)
        return {t: ((float(r[f"close_{b}"]) / float(r[f"close_{a}"])) ** (1 / yrs) - 1) * 100
                for t, r in rows.items()}

    @classmethod
    def returns(cls, bound):
        return cls.seg_returns(cls.START, bound), cls.seg_returns(bound, cls.PANEL_END)

    @staticmethod
    def call_endpoints(us, cand, pre, post):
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

    @staticmethod
    def calls(model):
        import gzip
        with gzip.open(DATA / "nm1_universes.jsonl.gz", "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["model"] == model:
                    yield r["arm"], r["unit"], r["universes"]


def experiment() -> dict:
    import pandas as pd
    nm = _NM
    rows = nm.load_candidates()
    cand = {r["ticker"] for r in rows}
    out = {}

    # how much the description gives away
    cell = {}
    for r in rows:
        cell.setdefault((r["sector"], r["size_decile"], r["volatility"], r["return_12m"]), []).append(r["ticker"])
    size_of = {t: len(v) for v in cell.values() for t in v}
    out["cells"] = {"candidates": len(rows), "cells": len(cell),
                    "singletons": sum(len(v) == 1 for v in cell.values()),
                    "in_cells_of_5_plus": sum(len(v) for v in cell.values() if len(v) >= 5),
                    "mega": {t: sorted(next(v for v in cell.values() if t in v))
                             for t in ("AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "GOOGL", "META")}}
    print("## What the table gives away\n")
    print(json.dumps(out["cells"]))

    models = list(nm.MODELS)
    T = len(nm.THEMES)

    # closes from the deposited panel, for bounds the registered price file does not hold
    allc = _closes()
    closes = {t: allc[t].dropna() for t in cand}

    def seg(a: str, b: str, names) -> dict:
        yrs = nm._years(a, b)
        o = {}
        for t in names:
            c = closes[t]
            pa, pb = c[c.index <= a], c[c.index <= b]
            o[t] = ((float(pb.iloc[-1]) / float(pa.iloc[-1])) ** (1 / yrs) - 1) * 100
        return o

    def table_for(m: str, bound: str, keep: set, registered_prices: bool):
        if registered_prices:
            pre, post = nm.returns(bound)
        else:
            pre, post = seg(START, bound, keep), seg(bound, nm.PANEL_END, keep)
        tab, dropped = {}, {a: 0 for a in nm.ARMS}
        for arm, unit, us in nm.calls(m):
            ep = nm.call_endpoints(us, keep, pre, post)
            if ep is None:
                dropped[arm] += 1
            else:
                tab.setdefault(unit, {})[arm] = ep
        return tab, dropped

    def theme_t(d_by_unit: dict) -> dict:
        """A t interval on theme means: the cluster is the theme."""
        th = {}
        for u, d in d_by_unit.items():
            th.setdefault(u % T, []).append(d)
        tm = np.array([np.mean(v) for v in th.values()])
        n = len(tm)
        se = tm.std(ddof=1) / math.sqrt(n)
        tcrit = ss.t.ppf(0.975, n - 1)
        p = 2 * ss.t.sf(abs(tm.mean() / se), n - 1)
        return {"mean": round(float(tm.mean()), 2), "themes": n, "se": round(float(se), 2),
                "ci95": [round(float(tm.mean() - tcrit * se), 2), round(float(tm.mean() + tcrit * se), 2)],
                "p": float(p), "mde80": round(float((tcrit + ss.t.ppf(0.8, n - 1)) * se), 2),
                "positive_themes": int((tm > 0).sum())}

    res, fam = {}, []
    for m in models:
        label, bound, firm = nm.MODELS[m]
        post_ok = nm._years(bound, nm.PANEL_END) >= nm.MIN_POST_YEARS
        tab, dropped = table_for(m, bound, cand, True)
        rec = {"label": label, "bound": bound, "dropped": dropped, "post_ok": post_ok}
        pairs = {u: v for u, v in tab.items() if "described" in v and "masked" in v}
        rec["pairs"] = len(pairs)
        rec["e1"] = theme_t({u: v["described"]["e1"] - v["masked"]["e1"] for u, v in pairs.items()})
        fam.append((m, "e1", rec["e1"]["p"]))
        if post_ok:
            rec["e2"] = theme_t({u: v["described"]["e2"] - v["masked"]["e2"] for u, v in pairs.items()})
            rec["e1_minus_e2"] = theme_t({u: (v["described"]["e1"] - v["described"]["e2"])
                                          - (v["masked"]["e1"] - v["masked"]["e2"]) for u, v in pairs.items()})
            fam += [(m, "e2", rec["e2"]["p"]), (m, "e1_minus_e2", rec["e1_minus_e2"]["p"])]
        vp = {u: v for u, v in tab.items() if "visible" in v and "masked" in v}
        rec["vis_e1"] = theme_t({u: v["visible"]["e1"] - v["masked"]["e1"] for u, v in vp.items()})
        if post_ok:
            rec["vis_e2"] = theme_t({u: v["visible"]["e2"] - v["masked"]["e2"] for u, v in vp.items()})

        # attrition: dropped masked units given the masked arm's own 90th / 10th percentile
        masked = np.array([v["masked"]["e1"] for v in tab.values() if "masked" in v])
        desc = {u: v["described"]["e1"] for u, v in tab.items() if "described" in v}
        for lab, pc in (("pessimistic", 90), ("optimistic", 10)):
            fill = float(np.percentile(masked, pc))
            d = {u: e - (tab[u]["masked"]["e1"] if "masked" in tab[u] else fill) for u, e in desc.items()}
            rec[f"e1_attrition_{lab}"] = theme_t(d)

        # without the names a description singles out: top two size deciles out
        small = {r["ticker"] for r in rows if int(r["size_decile"]) <= 8}
        tab2, _ = table_for(m, bound, small, False)
        p2 = {u: v for u, v in tab2.items() if "described" in v and "masked" in v}
        rec["e1_ex_top_deciles"] = {**theme_t({u: v["described"]["e1"] - v["masked"]["e1"]
                                               for u, v in p2.items()}), "pairs": len(p2)}
        # and only among them
        big = cand - small
        tab3, _ = table_for(m, bound, big, False)
        p3 = {u: v for u, v in tab3.items() if "described" in v and "masked" in v}
        if len(p3) >= 8:
            rec["e1_top_deciles_only"] = {**theme_t({u: v["described"]["e1"] - v["masked"]["e1"]
                                                     for u, v in p3.items()}), "pairs": len(p3)}

        # moving the bound
        if post_ok:
            rec["bound_shift"] = {}
            for months in (-6, -3, 0, 3, 6):
                b = (pd.Timestamp(bound) + pd.DateOffset(months=months)).strftime("%Y-%m-%d")
                if nm._years(b, nm.PANEL_END) < nm.MIN_POST_YEARS:
                    continue
                tb, _ = table_for(m, b, cand, False)
                pb = {u: v for u, v in tb.items() if "described" in v and "masked" in v}
                rec["bound_shift"][str(months)] = {
                    "bound": b,
                    "e1": theme_t({u: v["described"]["e1"] - v["masked"]["e1"] for u, v in pb.items()}),
                    "e2": theme_t({u: v["described"]["e2"] - v["masked"]["e2"] for u, v in pb.items()})}
        res[m] = rec

    # Holm over the registered five, and over every reported described-minus-masked test
    def holm(items):
        order = sorted(range(len(items)), key=lambda i: items[i][2])
        adj, run = {}, 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(items) - rank) * items[i][2]))
            adj[(items[i][0], items[i][1])] = round(run, 4)
        return adj
    h5 = holm([f for f in fam if f[1] == "e1"])
    hall = holm(fam)
    for m in models:
        res[m]["e1"]["holm5"] = h5[(m, "e1")]
        for k in ("e1", "e2", "e1_minus_e2"):
            if k in res[m]:
                res[m][k]["holm_all"] = hall[(m, k)]
                res[m][k]["p"] = round(res[m][k]["p"], 4)
    out["family_size"] = len(fam)
    out["models"] = res

    print("\n## The identity effect with the theme as the unit (t interval on theme means)\n")
    rws = []
    for m in models:
        r = res[m]
        c = lambda k: (f"{r[k]['mean']:+.1f} ({r[k]['ci95'][0]:+.1f}, {r[k]['ci95'][1]:+.1f})"   # noqa: E731
                       if k in r else "not measured")
        rws.append([r["label"], r["pairs"], r["e1"]["themes"], c("e1"), r["e1"]["p"], r["e1"]["holm5"],
                    r["e1"]["holm_all"], c("e2"), r.get("e2", {}).get("mde80", ""), c("e1_minus_e2"),
                    r.get("e1_minus_e2", {}).get("holm_all", "")])
    print(table(["Model", "Pairs", "Themes", "E1", "p", "Holm (5)", f"Holm ({len(fam)})", "E2",
                 "E2 detectable at 80% power", "E1 minus E2", f"Holm ({len(fam)})"], rws))
    print("\n## Sensitivity\n")
    rws = []
    for m in models:
        r = res[m]
        c = lambda d: f"{d['mean']:+.1f} ({d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f})"     # noqa: E731
        rws.append([r["label"], sum(r["dropped"].values()), r["dropped"]["masked"],
                    c(r["e1_attrition_pessimistic"]), c(r["e1_attrition_optimistic"]),
                    c(r["e1_ex_top_deciles"]), c(r["e1_top_deciles_only"]) if "e1_top_deciles_only" in r else "n/a",
                    c(r["vis_e1"]), c(r["vis_e2"]) if "vis_e2" in r else "not measured"])
    print(table(["Model", "Calls dropped", "of them masked", "E1, dropped masked units at the arm's 90th pct",
                 "at its 10th", "E1 without size deciles 9 and 10", "E1 among deciles 9 and 10 only",
                 "Visible minus masked E1", "Visible minus masked E2"], rws))
    print("\n## Moving the bound\n")
    rws = []
    for m in models:
        for k, v in (res[m].get("bound_shift") or {}).items():
            rws.append([res[m]["label"], k, v["bound"],
                        f"{v['e1']['mean']:+.1f} ({v['e1']['ci95'][0]:+.1f}, {v['e1']['ci95'][1]:+.1f})",
                        f"{v['e2']['mean']:+.1f} ({v['e2']['ci95'][0]:+.1f}, {v['e2']['ci95'][1]:+.1f})"])
    print(table(["Model", "Months moved", "Bound", "E1", "E2"], rws))
    save("experiment", out)
    return out


# --------------------------------------------------------------- controls ---

def _summ(arm: dict) -> dict:
    m = [r for r in arm.values() if measured(r)]
    pm = [float(np.median(sharpes(r))) for r in m]
    runs = [x for r in m for x in sharpes(r)]
    return {"measured": len(m), "unmeasured": len(arm) - len(m),
            "own_median": med(own(r) for r in m), "placebo_median_q": q(pm),
            "diff_q": q(own(r) - p_ for r, p_ in zip(m, pm)),
            "kept_q": q(p_ / own(r) for r, p_ in zip(m, pm)),
            "hold": sum(p_ / own(r) >= 0.65 for r, p_ in zip(m, pm)),
            "placebo_at_or_above_own": sum(p_ >= own(r) for r, p_ in zip(m, pm)),
            "beats_all": sum(all(own(r) > x for x in sharpes(r)) for r in m),
            "runs": len(runs), "runs_at_gate": sum(x >= GATE for x in runs),
            "run_median": med(runs)}


def controls() -> dict:
    uni = load("placebo_v2_uniform.jsonl")
    donor, size, unsel = load("control_donor.jsonl"), load("control_size.jsonl"), load("control_unselected.jsonl")
    out = {}
    print("## The same code on four kinds of list\n")
    rows = []
    for name, arm in (("Uniform random", uni), ("Size-weighted random", size),
                      ("Another passing strategy's list", donor)):
        if not arm:
            continue
        s = _summ(arm)
        out[name] = s
        rows.append([name, s["measured"], s["own_median"], s["placebo_median_q"][1],
                     f"{s['diff_q'][1]} ({s['diff_q'][0]}, {s['diff_q'][2]})", s["hold"],
                     s["placebo_at_or_above_own"], f"{s['runs_at_gate']} of {s['runs']}"])
    print(table(["List", "Measured", "Own", "Median on the list", "Own minus list (quartiles)",
                 "Hold at 65%", "List median at or above own", "Runs at the 1.2 gate"], rows))

    if donor:
        groups = {}
        for r in donor.values():
            if measured(r):
                groups.setdefault(r["thesis_id"], []).append((own(r), float(np.median(sharpes(r)))))
        tm = {t: (float(np.median([a for a, _ in g])), float(np.median([b for _, b in g])), len(g))
              for t, g in groups.items()}
        out["donor_by_thesis"] = {str(t): [round(a, 2), round(b, 2), n] for t, (a, b, n) in tm.items()}
        out["donor_ci_median"] = cluster_boot(groups, lambda rs: float(np.median([b for _, b in rs])))
        out["donor_thesis_range"] = [round(min(v[1] for v in tm.values()), 2),
                                     round(max(v[1] for v in tm.values()), 2)]
        # does the donor result depend on names shared with the strategy's own list?
        sh_, sr = [], []
        for r in donor.values():
            for d in r.get("placebo") or []:
                if d.get("sharpe_ratio") is not None:
                    sh_.append(d["shared"] / max(1, d["donor_names"])); sr.append(d["sharpe_ratio"])
        sh_, sr = np.array(sh_), np.array(sr)
        out["donor_shared"] = {"none_shared_runs": int((sh_ == 0).sum()),
                               "none_shared_median": med(sr[sh_ == 0].tolist()),
                               "under_half_median": med(sr[sh_ < 0.5].tolist()),
                               "under_half_runs": int((sh_ < 0.5).sum()),
                               "half_or_more_median": med(sr[sh_ >= 0.5].tolist()),
                               "spearman": round(float(ss.spearmanr(sh_, sr).statistic), 3)}
        nv = [(("NVDA" in d["universe"]), d["sharpe_ratio"]) for r in donor.values()
              for d in r.get("placebo") or [] if d.get("sharpe_ratio") is not None]
        out["donor_nvda"] = {"with": [sum(a for a, _ in nv), med(b for a, b in nv if a)],
                             "without": [sum(not a for a, _ in nv), med(b for a, b in nv if not a)]}
        print("\ndonor:", json.dumps({k: out[k] for k in ("donor_ci_median", "donor_thesis_range",
                                                         "donor_shared", "donor_nvda")}, default=_j))
    if size:
        sh_ = [d.get("shared", 0) for r in size.values() for d in r.get("placebo") or []]
        out["size_shared_mean"] = round(float(np.mean(sh_)), 2)

    if unsel:
        R = _returns_frame()

        def held(u):
            u = [t for t in u if t in R]
            r = R[u].mean(axis=1, skipna=True).dropna()
            return float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 250 else None

        m = [r for r in unsel.values() if measured(r) or (own(r) is not None and sharpes(r))]
        full = [r for r in unsel.values() if own(r) is not None and len(sharpes(r)) * 2 >= 10]
        o = np.array([own(r) for r in full])
        pmed = np.array([float(np.median(sharpes(r))) for r in full])
        h = np.array([held(r["universe"]) for r in full], dtype=float)
        hp = np.array([float(np.median([x for x in (held(d["universe"]) for d in r["placebo"]
                                                     if d.get("sharpe_ratio") is not None) if x is not None]))
                       for r in full])
        sel = [r for r in uni.values() if measured(r)]
        so = np.array([own(r) for r in sel]); sp = np.array([float(np.median(sharpes(r))) for r in sel])
        sh2 = np.array([held(r["universe"]) for r in sel], dtype=float)
        shp = np.array([float(np.median([x for x in (held(d["universe"]) for d in r["placebo"]
                                                      if d.get("sharpe_ratio") is not None) if x is not None]))
                        for r in sel])
        out["unselected"] = {
            "sampled": len(unsel), "usable": len(full),
            "own_q": q(o), "placebo_q": q(pmed), "diff_q": q(o - pmed),
            "own_above_placebo": int((o > pmed).sum()),
            "beats_all": sum(all(own(r) > x for x in sharpes(r)) for r in full),
            "held_own_q": q(h), "held_placebo_q": q(hp),
            "rule_minus_hold_own": med((o - h).tolist()), "rule_minus_hold_placebo": med((pmed - hp).tolist()),
        }
        out["selected"] = {"n": len(sel), "own": med(so.tolist()), "placebo": med(sp.tolist()),
                           "diff": med((so - sp).tolist()), "held_own": med(sh2.tolist()),
                           "held_placebo": med(shp.tolist()),
                           "rule_minus_hold_own": med((so - sh2).tolist()),
                           "rule_minus_hold_placebo": med((sp - shp).tolist())}
        # the two-by-two, and the difference in differences
        u_ = out["unselected"]
        print("\n## Two by two: was the code selected, and whose names\n")
        print(table(["Code", "N", "Own names", "Random names", "Own minus random", "Held, own names",
                     "Held, random names", "Held: own minus random"],
                    [["Passed the gates", len(sel), med(so.tolist()), med(sp.tolist()), med((so - sp).tolist()),
                      med(sh2.tolist()), med(shp.tolist()), med((sh2 - shp).tolist())],
                     ["Did not pass", len(full), u_["own_q"][1], u_["placebo_q"][1], u_["diff_q"][1],
                      u_["held_own_q"][1], u_["held_placebo_q"][1], med((h - hp).tolist())]]))
        out["unselected"]["held_diff"] = med((h - hp).tolist())
        out["selected"]["held_diff"] = med((sh2 - shp).tolist())
        # by the unselected strategy's own Sharpe: does the gap need selection?
        rows = []
        for lo, hi in ((-9, 0), (0, 0.5), (0.5, 0.9), (0.9, 9)):
            k = (o >= lo) & (o < hi)
            if k.sum():
                rows.append([f"{lo} to {hi}" if lo > -9 and hi < 9 else ("below 0" if lo == -9 else f"{lo} or more"),
                             int(k.sum()), round(float(np.median(o[k])), 2), round(float(np.median(pmed[k])), 2),
                             round(float(np.median((o - pmed)[k])), 2), round(float(np.median(h[k])), 2)])
        out["unselected"]["by_own"] = rows
        print("\n" + table(["Own Sharpe (not passed)", "N", "Own", "Random names", "Gap", "Held, own names"], rows))
        # regression to the mean: what does the unselected relation predict at the passers' own Sharpe?
        b = np.polyfit(o, pmed, 1)
        out["unselected"]["placebo_on_own_slope"] = round(float(b[0]), 3)
        out["unselected"]["predicted_placebo_at_1.25"] = round(float(np.polyval(b, 1.255)), 3)
        b2 = np.polyfit(h, o, 1)
        out["unselected"]["own_on_held_slope"] = round(float(b2[0]), 3)
        out["unselected"]["own_held_spearman"] = round(float(ss.spearmanr(h, o).statistic), 3)
        # thesis-resampled intervals: non-passers and passers resampled separately
        gu, gs_ = {}, {}
        for r in full:
            gu.setdefault(r.get("thesis_id"), []).append((own(r), float(np.median(sharpes(r)))))
        for r in sel:
            gs_.setdefault(r["thesis_id"], []).append((own(r), float(np.median(sharpes(r)))))
        rng = np.random.default_rng(SEED)
        ku, ks, dd, dp = list(gu), list(gs_), [], []
        for _ in range(10000):
            a_ = [x for i in rng.choice(len(ks), len(ks)) for x in gs_[ks[i]]]
            b_ = [x for i in rng.choice(len(ku), len(ku)) for x in gu[ku[i]]]
            dd.append(np.median([x - y for x, y in a_]) - np.median([x - y for x, y in b_]))
            dp.append(np.median([y for _, y in a_]) - np.median([y for _, y in b_]))
        out["unselected"]["theses"] = len(gu)
        out["unselected"]["ci_gap"] = cluster_boot(gu, lambda rs: float(np.median([x - y for x, y in rs])))
        out["unselected"]["ci_selection_difference"] = [round(float(v), 2) for v in np.percentile(dd, [2.5, 97.5])]
        out["unselected"]["ci_random_name_difference"] = [round(float(v), 2) for v in np.percentile(dp, [2.5, 97.5])]
        out["unselected"]["status"] = {}
        print(json.dumps({k: v for k, v in out["unselected"].items() if k != "by_own"}, default=_j))
    save("controls", out)
    return out


# ---------------------------------------------------------------- factors ---

def _nw_ols(y: np.ndarray, X: np.ndarray, lags: int = 5):
    """OLS with Newey-West standard errors. X includes the constant."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    xe = X * e[:, None]
    S = xe.T @ xe
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = xe[L:].T @ xe[:-L]
        S += w * (G + G.T)
    XXi = np.linalg.inv(X.T @ X)
    V = XXi @ S @ XXi * n / (n - k)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), float(r2)


def factors() -> dict:
    import pandas as pd
    ownc = load("control_own.jsonl")
    uni = load("placebo_v2_uniform.jsonl")
    ok = [i for i, r in ownc.items() if r.get("equity") and i in uni and measured(uni[i])]
    ff = pd.read_csv(DATA / "ff_daily.csv", index_col=0) / 100.0
    cols = {}
    for i in ok:
        r = ownc[i]
        eq = pd.Series(r["equity"], index=r["dates"], dtype=float)
        cols[i] = eq.pct_change().iloc[1:]
    S = pd.DataFrame(cols)
    rf = ff["rf"].reindex(S.index).ffill().fillna(ff["rf"].iloc[-1])
    out = {"strategies": len(ok), "sessions": len(S), "first": S.index[0], "last": S.index[-1],
           "rf_pct_a_year": round(float(rf.mean() * 252 * 100), 2)}

    def sharpe(x):
        return float(x.mean() / x.std() * math.sqrt(252)) if x.std() > 0 else float("nan")

    raw = S.apply(sharpe)
    exc = S.sub(rf, axis=0).apply(sharpe)
    vol = S.std() * math.sqrt(252)
    # the kindest treatment of cash: a day with no change in equity earns the bill rate
    idle = S.where(S != 0, rf.to_numpy()[:, None] * np.ones((1, S.shape[1])))
    exc_idle = idle.sub(rf, axis=0).apply(sharpe)
    out["sharpe_excess_idle_q"] = q(exc_idle.tolist())
    out["excess_idle_below_gate"] = int((exc_idle < GATE).sum())
    out["sharpe_raw_q"] = q(raw.tolist())
    out["sharpe_excess_q"] = q(exc.tolist())
    out["excess_below_gate"] = int((exc < GATE).sum())
    out["raw_below_gate"] = int((raw < GATE).sum())
    out["vol_q_pct"] = q((vol * 100).tolist())
    out["flat_day_share_median"] = round(float(np.median((S == 0).mean())), 3)

    # held baskets, with costs and on excess returns
    R = _returns_frame()
    R.index = R.index.strftime("%Y-%m-%d")
    R = R.reindex(S.index)

    def held_series(u, cost_bps=10.0):
        u = [t for t in u if t in R]
        x = R[u]
        gross = x.mean(axis=1, skipna=True)
        # equal weight rebalanced daily: turnover is the drift undone each day
        w = (1 + x).div((1 + x).mean(axis=1), axis=0) / len(u)
        turn = (w - 1 / len(u)).abs().sum(axis=1)
        net = gross - turn * cost_bps / 1e4
        net.iloc[0] -= cost_bps / 1e4        # the first purchase
        return gross, net

    hg, hn = {}, {}
    for i in ok:
        g, n = held_series(uni[i]["universe"])
        hg[i], hn[i] = g, n
    HG, HN = pd.DataFrame(hg), pd.DataFrame(hn)
    h_raw = HG.apply(sharpe)
    h_exc_net = HN.sub(rf, axis=0).apply(sharpe)
    out["held_raw_q"] = q(h_raw.tolist())
    out["held_excess_net_q"] = q(h_exc_net.tolist())
    out["rule_minus_hold_raw"] = med((raw - h_raw).tolist())
    out["rule_minus_hold_excess_net"] = med((exc - h_exc_net).tolist())
    out["rule_beats_hold_raw"] = round(float((raw > h_raw).mean()), 3)
    out["rule_beats_hold_excess_net"] = round(float((exc > h_exc_net).mean()), 3)
    out["rule_minus_hold_excess_idle"] = med((exc_idle - h_exc_net).tolist())
    out["rule_beats_hold_excess_idle"] = round(float((exc_idle > h_exc_net).mean()), 3)

    # the placebo leg, from the runs that kept daily moments
    cur = load("control_curves.jsonl")
    if cur:
        rfm = float(rf.mean())
        ps_raw, ps_exc, ph_raw, ph_exc = [], [], [], []
        for i in ok:
            r = cur.get(i)
            if not r:
                continue
            a, b_, c, d = [], [], [], []
            for dr in r["placebo"]:
                if dr.get("ret_std"):
                    a.append(dr["ret_mean"] / dr["ret_std"] * math.sqrt(252))
                    b_.append((dr["ret_mean"] - rfm) / dr["ret_std"] * math.sqrt(252))
                    g, n = held_series(dr["universe"])
                    c.append(sharpe(g)); d.append(sharpe(n - rf))
            if len(a) >= 1:
                ps_raw.append(np.median(a)); ps_exc.append(np.median(b_))
                ph_raw.append(np.median(c)); ph_exc.append(np.median(d))
        ps_raw, ps_exc, ph_raw, ph_exc = map(np.array, (ps_raw, ps_exc, ph_raw, ph_exc))
        out["placebo5"] = {"strategies": len(ps_raw), "strategy_raw": med(ps_raw.tolist()),
                           "strategy_excess": med(ps_exc.tolist()), "held_raw": med(ph_raw.tolist()),
                           "held_excess_net": med(ph_exc.tolist()),
                           "rule_minus_hold_raw": med((ps_raw - ph_raw).tolist()),
                           "rule_minus_hold_excess_net": med((ps_exc - ph_exc).tolist())}

    # factor regressions: FF five factors and momentum, to the last day the factor file covers
    idx = [d for d in S.index if d in ff.index]
    F = ff.loc[idx, ["mktrf", "smb", "hml", "rmw", "cma", "mom"]].to_numpy()
    X = np.column_stack([np.ones(len(idx)), F])
    names = ["alpha", "mktrf", "smb", "hml", "rmw", "cma", "mom"]

    def run(frame):
        res = []
        for i in frame.columns:
            y = (frame.loc[idx, i] - ff.loc[idx, "rf"]).to_numpy()
            if not np.isfinite(y).all():
                continue
            b, se, r2 = _nw_ols(y, X)
            res.append((b, b / se, r2))
        B = np.array([r[0] for r in res]); T = np.array([r[1] for r in res])
        return {"n": len(res), "alpha_pct_a_year_q": q((B[:, 0] * 252 * 100).tolist()),
                "alpha_t_q": q(T[:, 0].tolist()), "alpha_t_above_2": int((T[:, 0] > 2).sum()),
                "alpha_t_above_3": int((T[:, 0] > 3).sum()),
                "loadings_median": {n_: round(float(np.median(B[:, j])), 3) for j, n_ in enumerate(names) if j},
                "r2_median": round(float(np.median([r[2] for r in res])), 3)}
    out["ff_sessions"] = len(idx)
    out["ff_strategies"] = run(S)
    out["ff_held"] = run(HN)
    # the strategy against its own basket held
    ab = []
    for i in ok:
        y = (S[i] - rf).to_numpy(); x = (HN[i] - rf).to_numpy()
        k = np.isfinite(y) & np.isfinite(x)
        b, se, r2 = _nw_ols(y[k], np.column_stack([np.ones(k.sum()), x[k]]))
        ab.append((b[0] * 252 * 100, b[0] / se[0], b[1], r2))
    ab = np.array(ab)
    out["vs_own_basket"] = {"alpha_pct_q": q(ab[:, 0].tolist()), "alpha_t_q": q(ab[:, 1].tolist()),
                            "alpha_t_above_2": int((ab[:, 1] > 2).sum()), "beta_median": med(ab[:, 2].tolist()),
                            "r2_median": med(ab[:, 3].tolist())}

    # dependence: how many strategies is 180?
    C = S.corr().to_numpy()
    iu = np.triu_indices_from(C, 1)
    ev = np.linalg.eigvalsh(C)[::-1]
    out["dependence"] = {"pairwise_corr_q": q(C[iu].tolist()), "pairs_above_0.8": round(float((C[iu] > 0.8).mean()), 3),
                         "first_pc_share": round(float(ev[0] / ev.sum()), 3),
                         "pcs_for_90pct": int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1),
                         "effective_n": round(float(ev.sum() ** 2 / (ev ** 2).sum()), 1)}

    # multiple-testing haircuts on the passers' own Sharpe ratios
    yrs = len(S) / 252
    tstat = exc * math.sqrt(yrs)
    se_lo = np.sqrt((1 + 0.5 * exc ** 2) / yrs)
    hair = {"years": round(yrs, 2), "sharpe_se_median": med(se_lo.tolist()),
            "t_q": q(tstat.tolist()), "t_above_3": int((tstat > 3).sum())}
    for n in (8000, 35315, 44648):
        z = float(ss.norm.isf(0.05 / (2 * n)))
        hair[f"bonferroni_{n}"] = {"t_needed": round(z, 2), "sharpe_needed": round(z / math.sqrt(yrs), 2),
                                   "pass_raw": int((raw * math.sqrt(yrs) > z).sum()),
                                   "pass_excess": int((tstat > z).sum())}
    dsr = [ownc[i].get("deflated_sharpe") for i in ok if ownc[i].get("deflated_sharpe") is not None]
    hair["dsr_engine_q"] = q(dsr)
    hair["dsr_at_0.95"] = sum(d >= 0.95 for d in dsr)
    hair["dsr_at_0.5"] = sum(d >= 0.5 for d in dsr)
    out["haircut"] = hair

    # one market path: a block bootstrap over days (blocks of 21 sessions)
    rng = np.random.default_rng(SEED)
    A = S.sub(rf, axis=0).to_numpy(); Hh = HN.sub(rf, axis=0).to_numpy()
    n = len(A); blk = 21
    starts = np.arange(n)
    med_own, med_held, med_diff, share_gate = [], [], [], []
    for _ in range(2000):
        st = rng.choice(starts, int(math.ceil(n / blk)))
        ix = np.concatenate([(s0 + np.arange(blk)) % n for s0 in st])[:n]
        a, h = A[ix], Hh[ix]
        sa = a.mean(0) / a.std(0) * math.sqrt(252); shh = h.mean(0) / h.std(0) * math.sqrt(252)
        med_own.append(np.median(sa)); med_held.append(np.median(shh)); med_diff.append(np.median(sa - shh))
        share_gate.append((sa >= GATE).mean())
    pc = lambda v: [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])]     # noqa: E731
    out["time_bootstrap"] = {"block": blk, "reps": 2000, "median_own_excess": pc(med_own),
                             "median_held_excess": pc(med_held), "median_rule_minus_hold": pc(med_diff),
                             "share_at_gate": pc(share_gate)}
    print(json.dumps(out, indent=1, default=_j))
    save("factors", out)
    return out


# ----------------------------------------------------------------- figure ---

def figure() -> dict:
    """Figure 2: the same code on five kinds of list, one row each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED = "#1a1a1a", "#8a8a8a"
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
        "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
    })
    uni, mat = load("placebo_v2_uniform.jsonl"), load("placebo_v2_matched.jsonl")
    size, donor = load("control_size.jsonl"), load("control_donor.jsonl")
    pm = lambda arm: [float(np.median(sharpes(r))) for r in arm.values() if measured(r)]   # noqa: E731
    rows = [("Random index members", pm(uni)),
            ("Drawn in proportion to size", pm(size)),
            ("Matched peers", pm(mat)),
            ("Another passing strategy's list", pm(donor)),
            ("The strategy's own list", [own(r) for r in uni.values() if measured(r)])]
    rows = [r for r in rows if r[1]]
    fig, axes = plt.subplots(len(rows), 1, figsize=(6.4, 1.05 * len(rows) + 0.5), sharex=True)
    bins = np.linspace(-0.8, 1.9, 55)
    for ax, (label, vals) in zip(axes, rows):
        ax.hist(vals, bins=bins, color="#4a4a4a", edgecolor="white", linewidth=0.3)
        m = float(np.median(vals))
        ax.axvline(m, color=INK, linewidth=0.9, linestyle=":")
        ax.axvline(GATE, color=MUTED, linewidth=0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{label} (n = {len(vals)}): median {m:.2f}", loc="left", fontsize=8.5, pad=2)
    axes[0].text(GATE + 0.03, axes[0].get_ylim()[1] * 0.9, "gate 1.2", ha="left", va="top", fontsize=7.5, color=INK)
    axes[-1].set_xlabel("Sharpe ratio per strategy (median over its draws)")
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(HERE / "figures" / "fig_lists.png")
    plt.close(fig)
    return {}


SECTIONS = {"placebo": placebo, "thesis": thesis, "corpus": corpus, "experiment": experiment,
            "controls": controls, "factors": factors, "figure": figure}

if __name__ == "__main__":
    want = sys.argv[1:] or list(SECTIONS)
    for s in want:
        print(f"\n# {s}\n")
        SECTIONS[s]()
