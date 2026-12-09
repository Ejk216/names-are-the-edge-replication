# The Names Are the Edge: replication files

Files for the working paper (version 1.1, December 2026).

## Prices are not included

Daily prices came from Yahoo Finance and are not redistributed here. Three files are left out:
`data/panel_close.csv.gz` (daily closes of 683 tickers), `data/candidate_prices.csv` and
`experiment/prices.csv` (closes on a handful of dates). The tickers are listed in
`data/panel_tickers.txt` and `experiment/price_tickers.txt`.

**What runs without them:** `python3 revision.py placebo thesis`, which recomputes section 4.1 and
the thesis-level results from the recorded outputs in `data/`. Every placebo and control run's raw
output, each strategy's daily equity curve, and all 900 model responses are here to read.

**What needs them:** the `corpus`, `experiment`, `controls` and `factors` sections of `revision.py`,
and `cutoff_test.py`.

A fresh download will not rebuild the panel: on 8 December 2026 Yahoo returned no data for 49 of
the 683 tickers, most of them companies that have since been acquired or delisted, and it revises
adjusted prices over time. The panel used in the paper is available from the author on request,
for replication.

## What runs

`revision.py` recomputes sections 4.1 to 4.3, Table 6, section 5.5 and Appendices B.1, B.6 and C
from the files in `data/` and `experiment/`, with numpy, pandas, scipy (and matplotlib for the
figure):

    python3 revision.py                 # every section
    python3 revision.py controls        # one of: placebo thesis corpus experiment controls factors figure

`analysis.py` and `cutoff_test.py` produce the first screen's statistics, sections 5.1 to 5.3 and
figures 1, 3 and 4 from the same files.

## What documents a run and does not run here

`placebo_v2.py`, `controls.py`, `experiment/name_masking.py` and `appendix.py` call the fund's
backtest harness, which is not released. They are included to show exactly what was run. The
harness's fill, cost and metric rules are in section 2.1 of the paper.

## Data

- `data/placebo_*.jsonl`, `data/control_*.jsonl`: one record per strategy with each draw's list of
  stocks and metrics. Error text from failed runs has been shortened to its last line.
- `data/control_own.jsonl`: each screened strategy's daily equity curve on its own names.
- `data/corpus_universes_2026-11-16.tsv.gz`: every strategy's id prefix, model, date, status,
  thesis number and declared tickers.
- `data/panel_close.csv.gz`: daily closes, 4 January 2021 to 15 October 2026.
- `data/ff_daily.csv`: daily Fama-French five factors, momentum and the bill rate, from Kenneth
  French's data library.
- `data/nm1_calls.db.gz`: the experiment's 900 raw model responses (SQLite).
  `data/nm1_universes.jsonl.gz`: the name lists parsed from them.
- `experiment/prompts/`: see the README there.

Not included: the source code of the strategies, the texts of the theses, the fund's decision log
and the full production prompt.
