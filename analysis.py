"""
analysis.py — every number and figure in paper.md, from the files in data/.

    ./bin/python docs/paper/hindsight/analysis.py            # stats.json + figures/
    ./bin/python docs/paper/hindsight/analysis.py --names DIR  # also rebuild data/names.csv

Read-only against the fund: it opens nothing but this directory (and, with
--names, a directory of per-ticker parquet bars and the committed membership
table). It runs no backtest.

Inputs, all committed beside this file:

  data/placebo_screen_2026-10-19.jsonl   the placebo screen's own output
      (scripts/placebo_screen.py, 193 waiting strategies, six draws each,
      seed 20261019, panel to 2026-10-16), copied unchanged.
  data/names.csv   one row per name the screen touched: how many of the 193
      strategies named it, its annualised price return over the panel and its
      median daily dollar volume over the first 60 sessions. Built by --names
      from the panel copy the screen ran on.
  data/paper_outcomes.csv   each finished paper run's verdict, transcribed
      from the decision log's strategy.demote / strategy.validate rows
      (seq given), with the placebo verdict recorded before the run ended.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figures"
SCREEN = DATA / "placebo_screen_2026-10-19.jsonl"
NAMES = DATA / "names.csv"
OUTCOMES = DATA / "paper_outcomes.csv"
V2 = {arm: DATA / f"placebo_v2_{arm}.jsonl" for arm in ("uniform", "matched")}
POOLS = DATA / "pools.csv"
WINDOW_START = "2021-04-12"

BLUE, ORANGE, INK, MUTED = "#1f5fa8", "#c8641e", "#1a1a1a", "#8a8a8a"


def load_screen() -> list[dict]:
    return [json.loads(line) for line in SCREEN.read_text().splitlines() if line.strip()]


def members_on(day: str, membership_csv: Path) -> set[str]:
    out = set()
    with membership_csv.open() as fh:
        for row in csv.DictReader(fh):
            start, end = row["start"], row["end"]
            if (not start or start <= day) and (not end or end > day):
                out.add(row["ticker"])
    return out


def rebuild_names(market_dir: Path, membership_csv: Path) -> None:
    import pandas as pd

    rows = load_screen()
    named, drawn = Counter(), Counter()
    for r in rows:
        named.update(set(r["universe"]))
        for p in r.get("placebo", []):
            drawn.update(set(p["universe"]))
    members = members_on(WINDOW_START, membership_csv)
    out = []
    for t in sorted(set(named) | set(drawn)):
        f = market_dir / f"{t}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        full = str(d.index[0].date()) == WINDOW_START
        c = d["Close"]
        years = (c.index[-1] - c.index[0]).days / 365.25
        cagr = ((c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1) * 100
        dv0 = float((d["Close"] * d["Volume"]).iloc[:60].median())
        out.append({
            "ticker": t, "named_by": named.get(t, 0), "drawn_in": drawn.get(t, 0),
            "member_2021": int(t in members), "full_history": int(full),
            "cagr_pct": round(float(cagr), 3), "dollar_volume_2021": round(dv0, 0),
            "first_bar": str(d.index[0].date()), "last_bar": str(d.index[-1].date()),
        })
    with NAMES.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def binom_tail(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p), in log space so a tiny tail is not 0.0."""
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log(1 - p) for i in range(k, n + 1)]
    m = max(logs)
    return math.exp(m + math.log(sum(math.exp(x - m) for x in logs)))


def screen_stats(rows: list[dict]) -> dict:
    verdicts = Counter(r["verdict"] for r in rows)
    measured = [r for r in rows if r["verdict"] in ("HOLDS", "FAILS")]
    own = [r["own"]["sharpe_ratio"] for r in measured]
    med = [r["placebo_median"] for r in measured]
    kept = [r["kept"] for r in measured]
    draws = [p["sharpe_ratio"] for r in measured for p in r["placebo"]
             if p.get("sharpe_ratio") is not None]
    six = [r for r in measured if r["placebo_ran"] == 6]
    beat_six = sum(1 for r in six if r["beats_all"])
    with_n = [p["sharpe_ratio"] for r in measured for p in r["placebo"]
              if p.get("sharpe_ratio") is not None and "NVDA" in p["universe"]]
    without_n = [p["sharpe_ratio"] for r in measured for p in r["placebo"]
                 if p.get("sharpe_ratio") is not None and "NVDA" not in p["universe"]]
    from scipy import stats as ss
    q = st.quantiles(kept, n=4)
    return {
        "screened": len(rows),
        "verdicts": dict(verdicts),
        "measured": len(measured),
        "names_nvda": sum(1 for r in rows if "NVDA" in r["universe"]),
        "median_own_sharpe": round(st.median(own), 3),
        "median_placebo_median_sharpe": round(st.median(med), 3),
        "kept_quartiles": [round(x, 3) for x in q],
        "placebo_draws": len(draws),
        "placebo_draws_median_sharpe": round(st.median(draws), 3),
        "placebo_draws_ge_1.2": sum(1 for d in draws if d >= 1.2),
        "beats_all_draws": sum(1 for r in measured if r["beats_all"]),
        "six_draw_strategies": len(six),
        "six_draw_beats_all": beat_six,
        "six_draw_sign_p": binom_tail(beat_six, len(six), 1 / 7),
        "draws_with_nvda": {"n": len(with_n), "median_sharpe": round(st.median(with_n), 3)},
        "draws_without_nvda": {"n": len(without_n), "median_sharpe": round(st.median(without_n), 3)},
        "nvda_draw_mannwhitney_p": float(ss.mannwhitneyu(with_n, without_n).pvalue),
        "key": rows[0]["key"],
    }


def load_names() -> list[dict]:
    with NAMES.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("named_by", "drawn_in", "member_2021", "full_history"):
            r[k] = int(r[k])
        for k in ("cagr_pct", "dollar_volume_2021"):
            r[k] = float(r[k])
    return rows


def _rank(xs):
    from scipy import stats as ss
    return ss.rankdata(xs)


def _resid(y, x):
    import numpy as np
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


def names_stats(names: list[dict], n_strategies: int) -> dict:
    import numpy as np
    from scipy import stats as ss

    # The pool the screen drew from: index members on the window's first day
    # that it actually drew (the 157 with full history on disk).
    pool = [r for r in names if r["member_2021"] and 0 < r["drawn_in"]]
    late = sorted((r for r in names if r["named_by"] and not r["member_2021"]
                   and r["drawn_in"] == 0), key=lambda r: -r["named_by"])
    nb = np.array([r["named_by"] for r in pool], float)
    cg = np.array([r["cagr_pct"] for r in pool])
    dv = np.array([r["dollar_volume_2021"] for r in pool])
    named = cg[nb > 0]
    unnamed = cg[nb == 0]
    rho_c = ss.spearmanr(nb, cg)
    rho_d = ss.spearmanr(nb, dv)
    partial = ss.pearsonr(_resid(_rank(nb), _rank(dv)), _resid(_rank(cg), _rank(dv)))

    def top(k, key):
        idx = np.argsort(-key, kind="stable")[:k]
        return float(cg[idx].mean()), {pool[i]["ticker"] for i in idx}

    out = {
        "pool_names": len(pool),
        "pool_mean_cagr": round(float(cg.mean()), 2),
        "pool_median_cagr": round(float(np.median(cg)), 2),
        "pool_named": int((nb > 0).sum()),
        "named_mean_cagr": round(float(named.mean()), 2),
        "unnamed_mean_cagr": round(float(unnamed.mean()), 2),
        "named_vs_unnamed_mannwhitney_p": float(ss.mannwhitneyu(named, unnamed).pvalue),
        "mention_weighted_cagr": round(float(np.average(cg, weights=nb)), 2),
        "dollar_volume_weighted_cagr": round(float(np.average(cg, weights=dv)), 2),
        "spearman_named_vs_cagr": [round(float(rho_c.statistic), 3), float(rho_c.pvalue)],
        "spearman_named_vs_dollar_volume": [round(float(rho_d.statistic), 3), float(rho_d.pvalue)],
        "partial_rank_named_vs_cagr_given_dollar_volume": [round(float(partial.statistic), 3),
                                                           float(partial.pvalue)],
        "late_joiners_named": [{"ticker": r["ticker"], "named_by": r["named_by"],
                                "cagr_pct": round(r["cagr_pct"], 1)} for r in late],
        "most_named": [{"ticker": r["ticker"], "named_by": r["named_by"],
                        "share": round(r["named_by"] / n_strategies, 3),
                        "cagr_pct": round(r["cagr_pct"], 1)}
                       for r in sorted(names, key=lambda r: -r["named_by"])[:12]],
    }
    for k in (10, 20):
        a, sa = top(k, nb)
        b, sb = top(k, dv)
        out[f"top{k}"] = {"most_named_mean_cagr": round(a, 1),
                          "most_liquid_mean_cagr": round(b, 1), "overlap": len(sa & sb)}
    return out


def load_v2() -> dict[str, list[dict]]:
    return {arm: [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]
            for arm, fp in V2.items()}


def rebuild_pools(panel_dir: Path, membership_csv: Path, v2: dict, names: list[dict]) -> None:
    """data/pools.csv: every stock either screen could draw, with its return
    over the window and its dollar volume in the window's first 60 sessions."""
    import pandas as pd
    members = members_on(WINDOW_START, membership_csv)
    first = {n["ticker"] for n in names if int(n["drawn_in"]) > 0} & members
    second = {t for r in v2["uniform"] for p in r.get("placebo", []) for t in p["universe"]} & members
    out = []
    for t in sorted(first | second):
        df = pd.read_parquet(panel_dir / f"{t}.parquet")
        df = df.loc[df.index >= pd.Timestamp(WINDOW_START)]
        close = df["Close"].dropna()
        years = (close.index[-1] - close.index[0]).days / 365.25
        cagr = 100 * ((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1)
        dv = float((df["Close"] * df["Volume"]).head(60).median())
        out.append({"ticker": t, "first_pool": int(t in first), "second_pool": int(t in second),
                    "cagr_pct": round(float(cagr), 3), "dollar_volume_2021": round(dv, 0)})
    with POOLS.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def _arm_stats(rows: list[dict]) -> dict:
    measured = [r for r in rows if r["verdict"] in ("HOLDS", "FAILS")]
    kept = [r["kept"] for r in measured]
    draws = [p for r in measured for p in r["placebo"] if p.get("sharpe_ratio") is not None]
    with_n = [p["sharpe_ratio"] for p in draws if "NVDA" in p["universe"]]
    without_n = [p["sharpe_ratio"] for p in draws if "NVDA" not in p["universe"]]
    full = [r for r in measured if r["placebo_ran"] == rows[0]["key"]["draws"]]
    out = {
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "measured": len(measured),
        "holds": sorted(r["id"][:8] for r in measured if r["verdict"] == "HOLDS"),
        "median_own_sharpe": round(st.median(r["own"]["sharpe_ratio"] for r in measured), 3),
        "median_placebo_median_sharpe": round(st.median(r["placebo_median"] for r in measured), 3),
        "kept_quartiles": [round(x, 3) for x in st.quantiles(kept, n=4)],
        "placebo_draws": len(draws),
        "placebo_draws_median_sharpe": round(st.median(p["sharpe_ratio"] for p in draws), 3),
        "placebo_draws_ge_1.2": sum(1 for p in draws if p["sharpe_ratio"] >= 1.2),
        "all_draw_strategies": len(full),
        "beats_all_draws": sum(1 for r in full if r["beats_all"]),
        "draws_with_nvda": {"n": len(with_n), "median_sharpe": round(st.median(with_n), 3)},
        "draws_without_nvda": {"n": len(without_n), "median_sharpe": round(st.median(without_n), 3)},
        "key": rows[0]["key"],
    }
    if "matched" in rows[0]["key"]["arm"]:
        out["slots_matched"] = sum(p.get("matched", 0) for p in draws)
        out["slots_fallback"] = sum(p.get("fallback", 0) for p in draws)
    return out


def v2_stats(v2: dict, first: list[dict]) -> dict:
    """The second screen: 20 draws, a wider pool, uniform and style-matched."""
    from scipy import stats as ss
    by = {arm: {r["id"]: r for r in rows} for arm, rows in v2.items()}
    both = [i for i, r in by["uniform"].items()
            if r["verdict"] in ("HOLDS", "FAILS") and by["matched"][i]["verdict"] in ("HOLDS", "FAILS")]
    u = [by["uniform"][i]["placebo_median"] for i in both]
    m = [by["matched"][i]["placebo_median"] for i in both]
    own = [by["uniform"][i]["own"]["sharpe_ratio"] for i in both]
    closed = [(b - a) / (o - a) for a, b, o in zip(u, m, own) if o - a > 0]
    old = {r["id"]: r["verdict"] for r in first}
    out = {arm: _arm_stats(rows) for arm, rows in v2.items()}
    out["paired"] = {
        "n": len(both),
        "matched_above_uniform": sum(1 for a, b in zip(u, m) if b > a),
        "median_difference": round(st.median(b - a for a, b in zip(u, m)), 3),
        "wilcoxon_p": float(ss.wilcoxon(m, u).pvalue),
        "median_share_of_gap_closed": round(st.median(closed), 3),
    }
    out["against_first_screen"] = {
        arm: {f"{a}->{b}": n for (a, b), n in
              sorted(Counter((old[i], r["verdict"]) for i, r in by[arm].items()).items())}
        for arm in by}
    if POOLS.exists():
        with POOLS.open() as fh:
            pools = list(csv.DictReader(fh))
        def desc(rows):
            return {"n": len(rows),
                    "median_cagr_pct": round(st.median(float(r["cagr_pct"]) for r in rows), 1),
                    "median_dollar_volume_2021_musd": round(
                        st.median(float(r["dollar_volume_2021"]) for r in rows) / 1e6)}
        out["pools"] = {
            "first": desc([r for r in pools if r["first_pool"] == "1"]),
            "second": desc([r for r in pools if r["second_pool"] == "1"]),
            "second_not_first": desc([r for r in pools if r["second_pool"] == "1" and r["first_pool"] == "0"]),
        }
    return out


def load_outcomes() -> list[dict]:
    with OUTCOMES.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["backtest_sharpe"] = float(r["backtest_sharpe"])
        r["paper_sharpe"] = float(r["paper_sharpe"]) if r["paper_sharpe"] else None
    return rows


def outcome_stats(rows: list[dict]) -> dict:
    out = {}
    for wave in ("1", "2"):
        w = [r for r in rows if r["wave"] == wave]
        ps = [r["paper_sharpe"] for r in w if r["paper_sharpe"] is not None]
        out[f"wave{wave}"] = {
            "finished": len(w),
            "placebo": dict(Counter(r["placebo"] for r in w)),
            "paper": dict(Counter(r["paper"] for r in w)),
            "paper_sharpe_measured": len(ps),
            "median_paper_sharpe": round(st.median(ps), 2) if ps else None,
        }
    fails = [r for r in rows if r["placebo"] == "FAILS"]
    out["placebo_fails_finished"] = len(fails)
    out["placebo_fails_demoted"] = sum(1 for r in fails if r["paper"] == "demoted")
    out["placebo_fails_validated"] = sum(1 for r in fails if r["paper"] == "validated")
    return out


def figures(rows, names, outcomes) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
        "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
    })
    FIGS.mkdir(exist_ok=True)
    measured = [r for r in rows if r["verdict"] in ("HOLDS", "FAILS")]

    # Figure 1: own names against random names.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fx = [r["own"]["sharpe_ratio"] for r in measured if r["verdict"] == "FAILS"]
    fy = [r["placebo_median"] for r in measured if r["verdict"] == "FAILS"]
    hx = [r["own"]["sharpe_ratio"] for r in measured if r["verdict"] == "HOLDS"]
    hy = [r["placebo_median"] for r in measured if r["verdict"] == "HOLDS"]
    a.scatter(fx, fy, s=14, marker="o", facecolor="none", edgecolor=BLUE, linewidth=0.8,
              label=f"fails (n={len(fx)})")
    a.scatter(hx, hy, s=46, marker="D", color=ORANGE, edgecolor="white", linewidth=0.8,
              label=f"holds (n={len(hx)})", zorder=3)
    lo, hi = 0.9, max(fx + hx) + 0.1
    xs = np.linspace(lo, hi, 2)
    a.plot(xs, xs, color=MUTED, linewidth=0.8)
    a.plot(xs, 0.65 * xs, color=MUTED, linewidth=0.8, linestyle="--")
    a.text(hi, hi, " equal", color=MUTED, fontsize=7.5, va="center")
    a.text(hi, 0.65 * hi, " 65% kept", color=MUTED, fontsize=7.5, va="center")
    a.axhline(0, color=MUTED, linewidth=0.4)
    a.set_xlabel("Sharpe on the names the model chose")
    a.set_ylabel("Median Sharpe on six random draws")
    a.set_xlim(lo, hi + 0.18)
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("(a) each screened strategy", fontsize=9, loc="left")

    own = [r["own"]["sharpe_ratio"] for r in measured]
    draws = [p["sharpe_ratio"] for r in measured for p in r["placebo"]
             if p.get("sharpe_ratio") is not None]
    bins = np.arange(-1.6, 2.41, 0.1)
    b.hist(draws, bins=bins, weights=np.full(len(draws), 1 / len(draws)), color=BLUE,
           alpha=0.55, edgecolor="white", linewidth=0.3, label="random names")
    b.hist(own, bins=bins, weights=np.full(len(own), 1 / len(own)), histtype="step",
           color=ORANGE, linewidth=1.4, hatch="///", label="chosen names")
    b.axvline(1.2, color=INK, linewidth=0.7, linestyle=":")
    b.text(1.12, b.get_ylim()[1] * 0.72, "gate 1.2", fontsize=7.5, va="center", ha="right")
    b.set_xlabel("Backtest Sharpe")
    b.set_ylabel("Share of runs")
    b.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.62))
    b.set_title("(b) the same code, two sets of names", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_placebo.png")
    plt.close(fig)

    # Figure 2: which names the model chose, against what they went on to return.
    pool = [r for r in names if r["member_2021"] and r["drawn_in"] > 0]
    late = [r for r in names if r["named_by"] and not r["member_2021"] and r["drawn_in"] == 0]
    fig, a = plt.subplots(figsize=(6.4, 3.6))
    n_strat = len(rows)
    a.scatter([r["cagr_pct"] for r in pool], [100 * r["named_by"] / n_strat for r in pool],
              s=[6 + 28 * math.log10(max(r["dollar_volume_2021"], 1e7) / 1e7) for r in pool],
              facecolor="none", edgecolor=BLUE, linewidth=0.8,
              label="index member on the first backtest day")
    a.scatter([r["cagr_pct"] for r in late], [100 * r["named_by"] / n_strat for r in late],
              s=44, marker="^", color=ORANGE, edgecolor="white", linewidth=0.8,
              label="joined the index later", zorder=3)
    # label only the names that stand apart: the most named, and the fastest risers
    # that were named at all; the crowd near the pool median is left to the text
    named = [r for r in pool + late if r["named_by"]]
    picks = sorted(named, key=lambda r: -r["named_by"])[:4]
    picks += [r for r in sorted(named, key=lambda r: -r["cagr_pct"])[:3] if r not in picks]
    picks += [r for r in late if r not in picks]
    for r in picks:
        # a triangle, or a point with another label just to its right, is labelled on the left
        left = r in late or any(0 < q["cagr_pct"] - r["cagr_pct"] < 8 and
                                abs(q["named_by"] - r["named_by"]) / n_strat < 0.06 for q in picks)
        a.annotate(r["ticker"], (r["cagr_pct"], 100 * r["named_by"] / n_strat),
                   textcoords="offset points", xytext=(-6, 3) if left else (5, 3),
                   ha="right" if left else "left", fontsize=8, color=INK)
    med = float(np.median([r["cagr_pct"] for r in pool]))
    a.axvline(med, color=MUTED, linewidth=0.7, linestyle="--")
    a.text(med, 70, " pool median", color=MUTED, fontsize=7.5)
    a.set_xlabel("Annualised price return over the backtest window, %")
    a.set_ylabel("Named by, % of 193 strategies")
    a.set_ylim(-3, 92)
    a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_names.png")
    plt.close(fig)

    # Figure 3: backtest Sharpe against paper Sharpe for every finished run.
    fig, a = plt.subplots(figsize=(6.4, 3.4))
    got = [r for r in outcomes if r["paper_sharpe"] is not None]
    for verdict, marker, colour, label in (("demoted", "x", BLUE, "failed paper"),
                                           ("validated", "D", ORANGE, "passed paper")):
        sel = [r for r in got if r["paper"] == verdict]
        a.scatter([r["backtest_sharpe"] for r in sel], [r["paper_sharpe"] for r in sel],
                  marker=marker, color=colour, s=34, linewidth=1.2,
                  label=f"{label} (n={len(sel)})", zorder=3)
    xs = np.linspace(1.15, 1.62, 2)
    a.plot(xs, 0.65 * xs, color=MUTED, linewidth=0.8, linestyle="--")
    a.text(1.62, 0.65 * 1.62, " 65% of backtest", color=MUTED, fontsize=7.5, va="center")
    a.axhline(0, color=MUTED, linewidth=0.4)
    a.set_ylim(-13, 15.5)
    a.set_xlim(1.1, 1.72)
    a.set_xlabel("Backtest Sharpe (five years)")
    a.set_ylabel("Paper Sharpe (21 days, annualised)")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_paper.png")
    plt.close(fig)


def figure_v2(v2: dict) -> None:
    """Figure 5: the same code on chosen names, style-matched names, random names."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    by = {arm: {r["id"]: r for r in rows if r["verdict"] in ("HOLDS", "FAILS")} for arm, rows in v2.items()}
    ids = [i for i in by["uniform"] if i in by["matched"]]
    own = [by["uniform"][i]["own"]["sharpe_ratio"] for i in ids]
    series = [("random index members", [by["uniform"][i]["placebo_median"] for i in ids], MUTED, "-"),
              ("style-matched peers", [by["matched"][i]["placebo_median"] for i in ids], ORANGE, "--"),
              ("names the model chose", own, BLUE, "-")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.linspace(-0.6, 1.8, 49)
    for label, vals, colour, style in series:
        ax.hist(vals, bins=bins, histtype="step", color=colour, linewidth=1.4, linestyle=style)
        med = st.median(vals)
        ax.axvline(med, color=colour, linewidth=0.7, linestyle=":")
    top = ax.get_ylim()[1]
    places = {"random": (-0.03, "right", 0.97), "style": (0.03, "left", 0.80), "names": (0.17, "left", 0.72)}
    for label, vals, colour, _ in series:
        med = st.median(vals)
        dx, ha, dy = places[label.split()[0].split("-")[0]]
        ax.text(med + dx, top * dy, f"{label}\nmedian {med:.2f}", color=INK, ha=ha, va="top", fontsize=8)
    ax.axvline(1.2, color=INK, linewidth=0.6)
    ax.text(1.2, top * 1.01, "Sharpe gate 1.2", fontsize=7.5, color=INK, ha="center", va="bottom")
    ax.set_xlabel("Sharpe ratio (per strategy; placebo arms are the median of 20 draws)")
    ax.set_ylabel(f"strategies (n = {len(ids)})")
    fig.savefig(FIGS / "fig5_matched.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", metavar="MARKET_DIR",
                    help="rebuild data/names.csv from a directory of <TICKER>.parquet bars")
    ap.add_argument("--pools", metavar="PANEL_DIR",
                    help="rebuild data/pools.csv from the panel the second screen ran on")
    ap.add_argument("--membership", default=str(HERE.parents[2] / "data/universe_pit/sp500_membership.csv"))
    args = ap.parse_args()
    if args.names:
        rebuild_names(Path(args.names), Path(args.membership))
    rows, names, outcomes, v2 = load_screen(), load_names(), load_outcomes(), load_v2()
    if args.pools:
        rebuild_pools(Path(args.pools), Path(args.membership), v2, names)
    stats = {
        "screen": screen_stats(rows),
        "screen_v2": v2_stats(v2, rows),
        "names": names_stats(names, len(rows)),
        "paper": outcome_stats(outcomes),
    }
    (HERE / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    figures(rows, names, outcomes)
    figure_v2(v2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
