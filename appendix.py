"""appendix.py: the robustness tables of the paper's appendices B to G.

Reads only files already in data/ (and the 50-draw run when it exists), so
every number in the appendices is recomputed by:

    ./bin/python docs/paper/hindsight/appendix.py > docs/paper/hindsight/appendix_tables.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import cutoff_test as ct                                     # noqa: E402

ARMS = {"first": "placebo_screen_2026-10-19.jsonl",
        "uniform": "placebo_v2_uniform.jsonl",
        "matched": "placebo_v2_matched.jsonl"}
FIFTY = DATA / "placebo_v3_uniform50.jsonl"
LABEL = {"first": "First screen (6 draws, pool 157)", "uniform": "Uniform (20 draws, pool 468)",
         "matched": "Matched (20 draws, pool 468)"}
MODEL = {"haiku": "Claude Haiku 4.5", "deepseek": "DeepSeek v4", "muse": "Muse Spark 1.3", None: "Unattributed"}


def load(name: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (DATA / name).open())}


def sharpes(r: dict) -> list[float]:
    return [d["sharpe_ratio"] for d in r.get("placebo") or [] if d.get("sharpe_ratio") is not None]


def own(r: dict):
    return (r.get("own") or {}).get("sharpe_ratio")


def measured(r: dict) -> bool:
    return r.get("verdict") in ("HOLDS", "FAILS")


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def f(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def replaced(r: dict) -> int | None:
    draws = r.get("placebo") or []
    if not draws:
        return None
    mine = set(r["universe"])
    return max(len(mine - set(d["universe"])) for d in draws)


def main() -> None:
    arms = {k: load(v) for k, v in ARMS.items()}
    ids = sorted(arms["uniform"])
    corpus = {c["id"]: c for c in ct.load_corpus()}
    model = {i: (corpus.get(i[:8]) or {}).get("model") for i in ids}

    # B.1 threshold
    print("## B.1 threshold\n")
    rows = []
    for k, rs in arms.items():
        m = [r for r in rs.values() if measured(r)]
        rows.append([LABEL[k], len(m)] + [sum(r["kept"] >= t for r in m) for t in (0.5, 0.65, 0.8)]
                    + [sum(r["kept"] >= 1.0 for r in m)])
    print(table(["Screen", "Measured", "Hold at 50%", "Hold at 65%", "Hold at 80%", "Keep all of it"], rows))

    # B.2 by model
    print("\n## B.2 by model\n")
    rows = []
    for mk in ("haiku", "deepseek", "muse", None):
        sel = [i for i in ids if model[i] == mk and measured(arms["uniform"][i])]
        if not sel:
            continue
        u, m = arms["uniform"], arms["matched"]
        rows.append([MODEL[mk], len(sel), f(med(own(u[i]) for i in sel)),
                     f(med(u[i]["placebo_median"] for i in sel)),
                     f(med(m[i]["placebo_median"] for i in sel if measured(m[i]))),
                     pct(med(u[i]["kept"] for i in sel)), pct(med(m[i]["kept"] for i in sel if measured(m[i]))),
                     sum(u[i]["verdict"] == "FAILS" for i in sel)])
    print(table(["Model", "Strategies", "Own Sharpe", "Uniform placebo", "Matched placebo",
                 "Kept, uniform", "Kept, matched", "Fail, uniform"], rows))

    # B.3 by thesis
    print("\n## B.3 by thesis\n")
    by = {}
    for i in ids:
        if measured(arms["uniform"][i]):
            by.setdefault(arms["uniform"][i]["thesis_id"], []).append(i)
    rows = []
    for t, sel in sorted(by.items(), key=lambda kv: -len(kv[1])):
        u, m = arms["uniform"], arms["matched"]
        rows.append([t, len(sel), f(med(own(u[i]) for i in sel)), pct(med(u[i]["kept"] for i in sel)),
                     pct(med(m[i]["kept"] for i in sel if measured(m[i]))),
                     sum(u[i]["verdict"] == "HOLDS" for i in sel)])
    print(table(["Thesis", "Strategies", "Own Sharpe", "Kept, uniform", "Kept, matched", "Hold, uniform"], rows))

    # B.4 basket size
    print("\n## B.4 basket size\n")
    rows, xs, ys = [], [], []
    bins = ((1, 3), (4, 6), (7, 10), (11, 99))
    for lo, hi in bins:
        sel = [i for i in ids if measured(arms["uniform"][i]) and lo <= (replaced(arms["uniform"][i]) or 0) <= hi]
        if not sel:
            continue
        u, m = arms["uniform"], arms["matched"]
        rows.append([f"{lo} to {hi}" if hi < 99 else f"{lo} or more", len(sel),
                     f(med(own(u[i]) for i in sel)), pct(med(u[i]["kept"] for i in sel)),
                     pct(med(m[i]["kept"] for i in sel if measured(m[i]))),
                     sum(u[i]["verdict"] == "HOLDS" for i in sel)])
    for i in ids:
        r = arms["uniform"][i]
        if measured(r) and replaced(r):
            xs.append(replaced(r)); ys.append(r["kept"])
    print(table(["Stocks replaced", "Strategies", "Own Sharpe", "Kept, uniform", "Kept, matched", "Hold, uniform"], rows))
    print(f"\nSpearman, stocks replaced vs share kept (uniform): {spearman(xs, ys):.2f} over {len(xs)} strategies")

    buy_and_hold(arms)

    # B.6 draws
    print("\n## B.6 draws\n")
    if FIFTY.exists():
        r50 = load(FIFTY.name)
        rows = []
        verdicts = {}
        for n in (6, 10, 20, 50):
            v = {}
            for i, r in r50.items():
                o, s = own(r), sharpes(r)[:n]
                if o is None or o <= 0 or len(s) < n / 2:
                    continue
                v[i] = (np.median(s) / o) >= 0.65
            verdicts[n] = v
            ks = [np.median(sharpes(r)[:n]) / own(r) for i, r in r50.items() if i in v]
            rows.append([n, len(v), sum(v.values()), pct(med(ks))])
        print(table(["Draws", "Measured", "Hold", "Median share kept"], rows))
        base = verdicts[50]
        for n in (6, 10, 20):
            common = [i for i in base if i in verdicts[n]]
            print(f"\nverdict agreement {n} vs 50 draws: {sum(verdicts[n][i] == base[i] for i in common)} of {len(common)}")
    else:
        print("(the 50-draw run has not finished)")

    experiment()
    data_appendix()

    # D power is printed by scripts/hindsight_paper_power.py


def buy_and_hold(arms) -> None:
    """B.5: each basket held equal-weight with no rule, against the strategy on it.
    Same Sharpe definition as engine/metrics.py (daily, no risk-free, price only)."""
    import ast
    import pandas as pd
    import os
    panel = Path(os.environ.get("HINDSIGHT_PANEL", HERE.parents[2] / "logs/paper_hindsight/panel"))
    cl = {}
    for fp in panel.glob("*.parquet"):
        if "_" in fp.stem:
            continue
        c = pd.read_parquet(fp)["Close"]
        cl[fp.stem] = c[(c.index >= "2021-04-12") & (c.index <= "2026-10-15")]
    R = pd.DataFrame(cl).sort_index().pct_change(fill_method=None).iloc[1:]

    def sh(u):
        u = [t for t in u if t in R]
        r = R[u].mean(axis=1, skipna=True).dropna()
        return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 100 else None

    print("\n## B.5 buy and hold\n")
    out = []
    for k in ("uniform", "matched"):
        rows = []
        for r in arms[k].values():
            if not measured(r):
                continue
            ps = [d for d in r["placebo"] if d.get("sharpe_ratio") is not None]
            bp = [x for x in (sh(d["universe"] if isinstance(d["universe"], list) else ast.literal_eval(d["universe"]))
                              for d in ps) if x is not None]
            rows.append((own(r), sh(r["universe"]), r["placebo_median"], float(np.median(bp))))
        a = np.array(rows, dtype=float)
        out.append([LABEL[k], len(a), f(np.median(a[:, 0])), f(np.median(a[:, 1])), f(np.median(a[:, 0] - a[:, 1])),
                    pct((a[:, 0] > a[:, 1]).mean()), f(np.median(a[:, 2])), f(np.median(a[:, 3])),
                    f(np.median(a[:, 2] - a[:, 3]))])
    print(table(["Screen", "Strategies", "Strategy, own names", "Held, own names", "Rule adds (median)",
                 "Rule beats holding", "Strategy, placebo", "Held, placebo", "Rule adds, placebo"], out))


def data_appendix() -> None:
    """Appendix D: the membership table, the pools and the experiment's candidates."""
    import csv
    root = HERE.parents[2]
    src = json.loads((root / "data/universe_pit/SOURCE.json").read_text())
    print("\n## D.1 membership table\n")
    print(f"built {src['built_on']}; current members {src['current_members']}; dated changes {src['changes']}; "
          f"anomalies {src['anomalies']}")
    years = sorted(y for y in src["members_at_year_end"] if y >= "2015")
    print(table(["Year end", "Members"], [[y, src["members_at_year_end"][y]] for y in years]))

    print("\n## D.2 placebo pools\n")
    pools = list(csv.DictReader((DATA / "pools.csv").open()))
    def summ(sel):
        c = [float(r["cagr_pct"]) for r in sel if r["cagr_pct"]]
        dv = [float(r["dollar_volume_2021"]) for r in sel if r["dollar_volume_2021"]]
        return [len(sel), f"{np.median(c):.1f}%", f"${np.median(dv) / 1e6:,.0f}m"]
    print(table(["Pool", "Stocks", "Median CAGR", "Median daily dollar volume, 2021"],
                [["First screen", *summ([r for r in pools if r["first_pool"] == "1"])],
                 ["Added by the wider pool", *summ([r for r in pools if r["first_pool"] != "1"])],
                 ["Wider pool, all", *summ(pools)]]))

    print("\n## D.3 the experiment's candidate stocks\n")
    sys.path.insert(0, str(root)); sys.path.insert(0, str(HERE / "experiment"))
    import name_masking as nm                                # noqa: E402
    cands = nm.load_candidates()          # the experiment's own filter (no one-letter tickers)
    print(f"{len(cands)} candidates")
    by = {}
    for r in cands:
        by.setdefault(r["sector"], []).append(r)
    print(table(["Sector", "Stocks", "Median size decile", "Median return, year before 12 Apr 2021"],
                [[k, len(v), f"{np.median([int(r['size_decile']) for r in v]):.0f}",
                  f"{100 * np.median([float(r['ret252']) for r in v]):.0f}%"]
                 for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))]))
    print("\nTickers: " + ", ".join(r["ticker"] for r in cands))


def experiment() -> None:
    """Appendix C: the name-masking experiment (C.1, the prompts, is prose in the paper)."""
    import sqlite3
    root = HERE.parents[2]
    sys.path.insert(0, str(root)); sys.path.insert(0, str(HERE / "experiment"))
    import name_masking as nm                                # noqa: E402
    rows = nm.load_candidates()
    codes = nm.codes_for([r["ticker"] for r in rows])
    cand, decode = {r["ticker"] for r in rows}, {v: k for k, v in codes.items()}
    summ = json.loads((nm.RUN_DIR / "nm-1_summary.json").read_text())
    conn = sqlite3.connect(f"file:{nm.RUN_DIR / 'nm-1.db'}?mode=ro", uri=True)
    models = list(summ["models"])

    print("\n## C.2 arms per model\n")
    out = []
    for m in models:
        rec = summ["models"][m]
        for arm in nm.ARMS:
            a = rec["arms"].get(arm)
            if a:
                out.append([rec["label"], arm, a["calls"], rec["calls_dropped"][arm], a["strategies"],
                            a["distinct_named"], a["most_named"], pct(a["share_naming_it"]), f(a["e1_mean"])])
    print(table(["Model", "Arm", "Calls used", "Calls dropped", "Strategies", "Distinct names",
                 "Most named", "Share naming it", "E1 (pts/yr)"], out))

    print("\n## C.3 described minus masked, E1, by theme\n")
    per = {}
    for m in models:
        pre, post = nm.returns(nm.MODELS[m][1])
        for arm, unit, text in conn.execute("SELECT arm, unit, text FROM calls WHERE model=?", (m,)):
            ep = nm.call_endpoints(nm.universes(text, decode if arm == "masked" else {}), cand, pre, post)
            if ep is not None:
                per.setdefault((m, unit), {})[arm] = ep["e1"]
    out = []
    for k, theme in enumerate(nm.THEMES):
        row = [theme]
        for m in models:
            d = [v["described"] - v["masked"] for (mm, u), v in per.items()
                 if mm == m and u % len(nm.THEMES) == k and "described" in v and "masked" in v]
            row.append(f"{np.mean(d):+.1f} ({len(d)})" if d else "n/a")
        out.append(row)
    print(table(["Theme"] + [summ["models"][m]["label"] for m in models], out))
    print("\nCells: mean of described minus masked E1 over the theme's paired units (pairs in brackets).")

    print("\n## C.4 corrections and clustering\n")
    rng = np.random.default_rng(nm.SEED)
    out, ps = [], []
    for m in models:
        rec = summ["models"][m]
        dm = rec["contrasts"].get("described_minus_masked", {}).get("e1")
        vm = rec["contrasts"].get("visible_minus_masked", {})
        th = {}
        for (mm, u), v in per.items():
            if mm == m and "described" in v and "masked" in v:
                th.setdefault(u % len(nm.THEMES), []).append(v["described"] - v["masked"])
        tm = np.array([np.mean(x) for x in th.values()])
        boot = [rng.choice(tm, len(tm)).mean() for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ps.append(dm["perm_p"] if dm else None)
        out.append([rec["label"], f"{dm['mean_diff']:+.1f}" if dm else "n/a", dm["perm_p"] if dm else "n/a", None,
                    f"{len(tm)}", f"({lo:+.1f}, {hi:+.1f})",
                    f"{vm['e1']['mean_diff']:+.1f} ({vm['e1']['ci95'][0]:+.1f}, {vm['e1']['ci95'][1]:+.1f})" if vm.get("e1") else "n/a",
                    f"{vm['e2']['mean_diff']:+.1f} ({vm['e2']['ci95'][0]:+.1f}, {vm['e2']['ci95'][1]:+.1f})" if vm.get("e2") else "not measured"])
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i][3] = f"{run:.3f}"
    print(table(["Model", "Described − masked, E1", "Perm. p", "Holm p", "Themes",
                 "95% interval, themes resampled", "Visible − masked, E1", "Visible − masked, E2"], out))

    print("\n## C.5 the visible arm's five most-named stocks, share of strategies naming each\n")
    for m in models:
        top = summ["models"][m].get("visible_top5") or {}
        print(f"\n{summ['models'][m]['label']}\n")
        print(table(["Stock", "Visible", "Described", "Masked"],
                    [[t, pct(v.get("visible")), pct(v.get("described")), pct(v.get("masked"))] for t, v in top.items()]))


if __name__ == "__main__":
    main()
