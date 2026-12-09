"""
cutoff_test.py — what the models chose, before any gate, and whether their
choices stop paying after the model's knowledge bound.

    ./bin/python docs/paper/hindsight/cutoff_test.py     # cutoff_stats.json + figures/fig4_*.png

The question (paper.md, section 5): the passing strategies name the window's
winners. Is that because the model REMEMBERED which names won, or because it
names the largest and best-known companies, or because the gates picked, out
of 44,648 strategies, the ones whose names happened to rise? Three readings,
each from the whole corpus rather than from the survivors:

  what was generated   how often each model named each candidate stock, over
                       every strategy it wrote with a UNIVERSE (no gate
                       applied), against the stock's size when the backtest
                       window opened, its size at the model's cutoff, and its
                       return before and after that cutoff.
  what the gates kept  the same frequencies among the strategies that passed.
  before and after     the return of each model's mention-weighted basket less
                       the equal-weight candidate average, before its
                       knowledge bound and after it. A model cannot remember
                       the second.

Inputs, committed in data/:

  corpus_universes_2026-11-16.tsv.gz   one row per equity strategy on the live
      database on 2026-11-16: id prefix, gen_model, created date, status,
      thesis id, universe mode, the tickers of its UNIVERSE literal.
  candidate_prices.csv   the 174 index stocks of the fund's universe with a
      full history: closes on the window's first day, each knowledge bound and
      the panel's last day, and median daily dollar volume over the 60 sessions
      before the window and before the first model's cutoff.

Attribution: gen_model where recorded. Rows with none written 2026-06-16 to
2026-08-30 are the first model's by the configuration history
(docs/records/hindsight_paper_power_2026-10-22.md); rows before 06-16 have no
UNIVERSE literal and are not used.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as ss

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figures"
CORPUS = DATA / "corpus_universes_2026-11-16.tsv.gz"
PRICES = DATA / "candidate_prices.csv"

START, END = "2021-04-12", "2026-10-15"
#: model -> (label, knowledge bound, how firm)
MODELS = {
    "haiku": ("Claude Haiku 4.5", "2025-07-31", "vendor-stated"),
    "deepseek": ("DeepSeek v4", "2025-05-30", "third-party listings"),
    "muse": ("Muse Spark 1.3", "2026-09-02", "release date: an upper bound only"),
}
PASSED = {"promising", "paper_trading", "validated", "demoted"}
#: An annualised return over a few weeks is not a measurement. A model with
#: less than this after its bound gets no "after" reading (None, never 0).
MIN_POST_YEARS = 0.5
BOOT = 2000
SEED = 20261117
BLUE, ORANGE, INK, MUTED = "#1f5fa8", "#c8641e", "#1a1a1a", "#8a8a8a"


def model_of(gen_model: str, created: str) -> str | None:
    if gen_model.startswith("claude-haiku"):
        return "haiku"
    if gen_model.startswith("deepseek"):
        return "deepseek"
    if gen_model.startswith("muse"):
        return "muse"
    if not gen_model and "2026-06-16" <= created <= "2026-08-30":
        return "haiku"
    return None


def load_corpus() -> list[dict]:
    out = []
    with gzip.open(CORPUS, "rt") as fh:
        for line in fh:
            sid, gm, created, status, thesis, mode, names = line.rstrip("\n").split("\t")
            out.append({"id": sid, "model": model_of(gm, created), "created": created,
                        "status": status, "thesis": thesis,
                        "names": set(names.split(",")) if names else set()})
    return out


def load_prices() -> dict:
    with PRICES.open() as fh:
        rows = list(csv.DictReader(fh))
    tick = [r["ticker"] for r in rows]
    col = lambda k: np.array([float(r[k]) for r in rows])           # noqa: E731
    return {"tickers": tick, "close": {k[6:]: col(k) for k in rows[0] if k.startswith("close_")},
            "dv21": col("dollar_volume_2021"), "dv25": col("dollar_volume_2025")}


def years(a: str, b: str) -> float:
    from datetime import date
    return (date.fromisoformat(b) - date.fromisoformat(a)).days / 365.25


def ann_return(px: dict, a: str, b: str) -> np.ndarray:
    return ((px["close"][b] / px["close"][a]) ** (1 / years(a, b)) - 1) * 100


def zrank(x: np.ndarray) -> np.ndarray:
    r = ss.rankdata(x)
    return (r - r.mean()) / r.std()


def rank_ols(y: np.ndarray, xs: list[np.ndarray]) -> tuple[list[float], list[float]]:
    """OLS on standardised ranks, HC1 t-statistics. Returns (betas, ts) without the constant."""
    X = np.column_stack([np.ones(len(y))] + [zrank(x) for x in xs])
    yz = zrank(y)
    b = np.linalg.lstsq(X, yz, rcond=None)[0]
    e = yz - X @ b
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    V = bread @ (X.T * e ** 2) @ X @ bread * n / (n - k)
    return [round(float(v), 3) for v in b[1:]], [round(float(v), 2) for v in b[1:] / np.sqrt(np.diag(V))[1:]]


def counts_by_thesis(rows: list[dict], index: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Per thesis: how many strategies, and how many of them named each candidate."""
    n = defaultdict(int)
    c = defaultdict(lambda: np.zeros(len(index)))
    for r in rows:
        n[r["thesis"]] += 1
        for t in r["names"]:
            j = index.get(t)
            if j is not None:
                c[r["thesis"]][j] += 1
    keys = sorted(n)
    return np.array([n[k] for k in keys], float), np.array([c[k] for k in keys])


def excess(freq: np.ndarray, ret: np.ndarray) -> float:
    """Mention-weighted basket return less the equal-weight candidate average."""
    return float(np.average(ret, weights=freq) - ret.mean())


def boot_excess(n_t: np.ndarray, c_t: np.ndarray, rets: dict[str, np.ndarray],
                rng: np.random.Generator) -> dict[str, list[float]]:
    """Percentile intervals, resampling THESES (strategies under one thesis share a prompt)."""
    draws = {k: [] for k in rets}
    draws["post_minus_pre"] = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(n_t), len(n_t))
        f = c_t[pick].sum(axis=0) / n_t[pick].sum()
        if f.sum() == 0:
            continue
        for k, r in rets.items():
            draws[k].append(excess(f, r))
        if "pre" in rets and "post" in rets:
            draws["post_minus_pre"].append(draws["post"][-1] - draws["pre"][-1])
    return {k: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
            for k, v in draws.items() if v}


def analyse() -> dict:
    corpus = load_corpus()
    px = load_prices()
    tick = px["tickers"]
    index = {t: j for j, t in enumerate(tick)}
    rng = np.random.default_rng(SEED)
    ldv21, ldv25 = np.log(px["dv21"]), np.log(px["dv25"])
    out = {"candidates": len(tick), "window": [START, END],
           "corpus_rows": len(corpus),
           "with_universe": sum(1 for r in corpus if r["names"]),
           "unattributed_or_no_universe": sum(1 for r in corpus if not r["model"] or not r["names"]),
           "models": {}}
    full = ann_return(px, START, END)
    out["equal_weight_full"] = round(float(full.mean()), 2)
    out["size_2021_top10_full"] = round(float(full[np.argsort(-ldv21)[:10]].mean()), 2)
    for m, (label, bound, firm) in MODELS.items():
        rows = [r for r in corpus if r["model"] == m and r["names"]]
        kept = [r for r in rows if r["status"] in PASSED]
        pre, post = ann_return(px, START, bound), ann_return(px, bound, END)
        post_ok = years(bound, END) >= MIN_POST_YEARS
        rets = {"pre": pre, "post": post, "full": full} if post_ok else {"pre": pre, "full": full}
        rec = {"label": label, "knowledge_bound": bound, "bound_is": firm,
               "post_years": round(years(bound, END), 2),
               "post_measured": post_ok,
               "strategies": len(rows), "passed": len(kept),
               "equal_weight": {k: round(float(v.mean()), 2) for k, v in rets.items()},
               "pre_post_return_rank_corr": round(float(ss.spearmanr(pre, post).statistic), 3)
               if post_ok else None}
        # Does naming the single most-named stock change the chance of passing?
        top_name = Counter(t for r in rows for t in r["names"] if t in index).most_common(1)[0][0]
        with_top = [r for r in rows if top_name in r["names"]]
        without = [r for r in rows if top_name not in r["names"]]
        p_with = sum(r["status"] in PASSED for r in with_top)
        p_without = sum(r["status"] in PASSED for r in without)
        rec["pass_rate_by_top_stock"] = {
            "stock": top_name,
            "naming_it": {"n": len(with_top), "passed": p_with,
                          "per_10k": round(1e4 * p_with / len(with_top), 1)},
            "not_naming_it": {"n": len(without), "passed": p_without,
                              "per_10k": round(1e4 * p_without / len(without), 1)},
            "fisher_p": float(ss.fisher_exact([[p_with, len(with_top) - p_with],
                                               [p_without, len(without) - p_without]])[1])}
        for name, sub in (("generated", rows), ("passed", kept)):
            if len(sub) < 20:
                rec[name] = {"n": len(sub), "note": "too few to analyse"}
                continue
            n_t, c_t = counts_by_thesis(sub, index)
            f = c_t.sum(axis=0) / n_t.sum()
            top = np.argsort(-f)[:8]
            b1, t1 = rank_ols(f, [ldv21, ldv25 - ldv21, pre])
            b2, t2 = rank_ols(f, [ldv25, pre, post]) if post_ok else (None, None)
            rec[name] = {
                "n": len(sub), "theses": len(n_t),
                "most_named": [[tick[j], round(float(f[j]), 3)] for j in top],
                "share_naming_top_stock": round(float(f.max()), 3),
                "names_per_strategy": round(float(np.mean([len(r["names"]) for r in sub])), 1),
                "rank_corr_with_size_2021": round(float(ss.spearmanr(f, ldv21).statistic), 3),
                "rank_corr_with_size_at_cutoff": round(float(ss.spearmanr(f, ldv25).statistic), 3),
                "rank_corr_with_return": {k: [round(float(ss.spearmanr(f, v).statistic), 3),
                                              float(ss.spearmanr(f, v).pvalue)] for k, v in rets.items()},
                "rank_ols_size2021_sizegrowth_prereturn": {"beta": b1, "t": t1},
                "rank_ols_sizeatcutoff_prereturn_postreturn": {"beta": b2, "t": t2},
                "mention_weighted_excess": {k: round(excess(f, v), 2) for k, v in rets.items()},
                "mention_weighted_excess_ci95": boot_excess(n_t, c_t, rets, rng),
            }
        # Size alone, as of the window's first day: what a chooser with no
        # knowledge of the window but a taste for large names would have earned.
        w21 = px["dv21"]
        rec["size_2021_weighted_excess"] = {k: round(excess(w21, v), 2) for k, v in rets.items()}
        out["models"][m] = rec
    return out


def figures(st: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
    })
    FIGS.mkdir(exist_ok=True)
    ms = [m for m in MODELS if "mention_weighted_excess" in st["models"][m]["generated"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(ms))
    for off, key, colour, hatch, label in ((-0.2, "pre", BLUE, None, "before the bound"),
                                           (0.2, "post", ORANGE, "///", "after the bound")):
        got = [(xi, st["models"][m]["generated"]["mention_weighted_excess"].get(key),
                st["models"][m]["generated"]["mention_weighted_excess_ci95"].get(key))
               for xi, m in zip(x + off, ms)]
        have = [g for g in got if g[1] is not None]
        a.bar([g[0] for g in have], [g[1] for g in have], 0.36,
              color=colour if hatch is None else "white", edgecolor=colour,
              hatch=hatch, linewidth=1.0, label=label)
        a.errorbar([g[0] for g in have], [g[1] for g in have],
                   yerr=[[g[1] - g[2][0] for g in have], [g[2][1] - g[1] for g in have]],
                   fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5)
        for xi, v, c in have:
            a.text(xi, c[1] + 1.0, f"{v + 1e-9:+.1f}", ha="center", fontsize=8, color=INK)
        for xi, v, c in got:
            if v is None:
                a.text(xi, 1.0, "too short\nto measure", ha="center", fontsize=8, color=MUTED)
    a.axhline(0, color=MUTED, linewidth=0.5)
    a.set_xlim(-0.6, len(ms) - 0.25)
    a.set_xticks(x)
    a.set_xticklabels([st["models"][m]["label"].split()[0] + "\n" + " ".join(st["models"][m]["label"].split()[1:])
                       + f"\n({st['models'][m]['post_years']:.1f} y after)" for m in ms], fontsize=8)
    a.set_ylabel("Named basket less equal weight, % a year")
    a.set_ylim(0, 36)
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title("(a) what each model named, before any gate", fontsize=9, loc="left")

    gen = [100 * st["models"][m]["generated"]["share_naming_top_stock"] for m in ms]
    kept = [100 * st["models"][m]["passed"]["share_naming_top_stock"]
            if "share_naming_top_stock" in st["models"][m]["passed"] else np.nan for m in ms]
    b.bar(x - 0.2, gen, 0.36, color=BLUE, label="generated")
    b.bar(x + 0.2, kept, 0.36, color="white", edgecolor=ORANGE, hatch="///", linewidth=1.0,
          label="passed the gates")
    for xi, v in zip(x - 0.2, gen):
        b.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    for xi, v, m in zip(x + 0.2, kept, ms):
        if np.isfinite(v):
            b.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
        else:
            b.text(xi, 2, f"n={st['models'][m]['passed']['n']}", ha="center", fontsize=8, color=MUTED)
    b.set_xticks(x)
    b.set_xticklabels([st["models"][m]["label"].split()[0] + "\n" + " ".join(st["models"][m]["label"].split()[1:])
                       for m in ms], fontsize=8)
    b.set_ylabel("Strategies naming the top stock, %")
    b.set_ylim(0, 138)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.legend(frameon=False, fontsize=8, loc="upper left")
    b.set_title("(b) what the gates kept", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_cutoff.png")
    plt.close(fig)


def main() -> None:
    st = analyse()
    (HERE / "cutoff_stats.json").write_text(json.dumps(st, indent=2) + "\n")
    figures(st)
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
