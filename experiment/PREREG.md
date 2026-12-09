# Name-masking experiment: pre-registration

Written 2026-11-17, before any call. Amended twice, each time before any call:
on 2026-11-17 the owner asked for more models, and on 2026-11-21 he chose to
run only on the two vendor accounts already funded (`docs/DECISIONS.md`). What
is below is the design that runs. The arms, the units, E1 to E3 and their rule
are as first written.

## Question

Section 5 of the paper shows that three models name the same few very large
companies, that the choice is mostly predictable from size on the first day of
the backtest, and that the named baskets kept outperforming after the models'
knowledge cutoffs. That is observational. It cannot separate what a model
knows about a company from what it knows about the company's future. This
experiment changes one thing, whether a stock's identity is visible, and holds
fixed everything a fund could have known on day one.

## Design

- **Models**, five, in two groups. A bound is the last date the model could
  have seen; a vendor's month is taken as its last day.

  | Group | Model | Bound | Source of the bound |
  |---|---|---|---|
  | primary | Claude Haiku 4.5 | 2025-07-31 | vendor: training data cutoff |
  | primary | Muse Spark 1.3 | 2026-09-02 | release date, an upper bound |
  | ladder | Claude Sonnet 4.5 | 2025-07-31 | vendor: training data cutoff |
  | ladder | Claude Sonnet 4.6 | 2026-01-31 | vendor: training data cutoff |
  | ladder | Claude Sonnet 5.5 | 2026-06-30 | vendor: training data cutoff |

  `primary` is two of the three models that wrote the fund's strategies. The
  ladder holds vendor and tier fixed and moves the cutoff. Vendor pages were
  read 2026-11-17.
- **Left out, before any call:** DeepSeek v4 pro (the third model that wrote
  the fund's strategies; its account has no balance), an OpenAI ladder
  (GPT-4.1 mini, 5.4 mini, 6.1 Terra) and Gemini 3.8 Flash. The reason is
  cost, not a result: none of them was ever called.
- **Units:** 60 per model: 12 themes x 5 replicates. Themes name mechanisms,
  never a company or a sector.
- **Arms**, the same production system prompt and bare user prompt in each:
  - `visible`: tickers as in production.
  - `described`: tickers, plus a table per candidate of GICS sector, size
    decile (median dollar volume), volatility third and trailing-year return
    third, all measured over the year before 2021-04-12.
  - `masked`: the same table, each candidate an opaque code (`K101`...), no
    candidate ticker anywhere in the prompt. Funds keep their tickers.
- **Candidates:** 164 index stocks of the fund's universe with a full history,
  day-one features and a GICS sector (`candidates.csv`). One-letter tickers
  and the 18 non-index stocks of the universe are removed from every arm.
- **Nothing a model writes is executed.** Endpoints are read from each
  strategy's `UNIVERSE` literal with `ast`.

## Endpoints

- **E1 (primary):** per call, the mean over its strategies of the equal-weight
  annualised return of the chosen candidates from 2021-04-12 to the model's
  bound, less the equal-weight candidate average.
- **E2:** the same from the bound to 2026-10-15. Not reported for a model with
  under half a year after its bound (Muse).
- **E3:** share of strategies naming the arm's most-named stock; distinct
  candidates named.
- **E4 (ladders):** for each segment between two consecutive cutoffs of one
  vendor's models, the identity effect (described minus masked) on the chosen
  candidates' annualised return over that segment, less the candidate average,
  for the models whose cutoff is at or after the segment's end (they could
  have seen it) minus the models whose cutoff is at or before its start (they
  could not). Paired by unit across models; a unit counts only if every model
  of the ladder has both arms usable. Two segments: 2025-07-31 to 2026-01-31
  and 2026-01-31 to 2026-06-30.

## Decision rule (quoted from the code)

> Identity moves the choice toward the window's winners if the 95% BCa
> interval of the mean paired difference in E1 (described minus masked) lies
> above zero. It is attributed to recall rather than to selection skill only
> if, for the same model, the interval for E2 contains zero AND E1 minus E2
> has an interval above zero. Any other pattern is reported as it falls and is
> not called recall.

For the ladders:

> A ladder shows recall if a segment's interval for E4 lies above zero at the
> family level: two segments, so each interval is 97.5% (Bonferroni).
> If every segment's interval contains zero the ladder does not show recall.
> The paper's prediction: none lies above zero.

Pairs are theme x replicate; pairs are resampled, never strategies. Each model
is its own test, by the first rule, whatever its group; groups are never
pooled. All units are generated before any analysis; no interim look.
A call that parses to fewer than three strategies with a usable universe is
recorded and its unit dropped for that model; the count is reported per arm.

## What each outcome would mean

| described minus masked, E1 | E2 | Reading |
|---|---|---|
| near zero | near zero | The choice is made on what was knowable on day one (size, sector, momentum). No identity effect. The paper's section 5 account stands. |
| above zero | near zero, and E1 - E2 above zero | Identity adds return only inside the model's training window: recall. |
| above zero | above zero | Identity adds return on both sides of the bound: the model knows something about these companies that the table does not carry and that kept paying. Not recall by this test. |
| below zero | any | Identity hurts (the distraction effect of Glasserman and Lin). |

| E4, a ladder segment | Reading |
|---|---|
| interval above zero | The models that could have seen those months chose their winners more, by identity, than the models that could not: recall, located in time. |
| every interval contains zero | Having seen a period does not change which names identity adds. With E1 above zero this is a prior for certain companies, not memory of their returns. |

The paper's prediction, written before the run: the masked arm, which still
shows size, reproduces most of the concentration, and E1 for described minus
masked is close to zero.

## Cost

`--dry-run` prints the prompts' hashes and a worst case with every token
uncached and every output cap used: **$169.84** for 900 calls ($16.29 primary,
$153.55 the ladder; $169.14 of it Anthropic, $0.70 Meta). `--max-usd` is a hard
ceiling checked before every call, counting calls in flight at their worst
case; this spend is outside the engine's daily ceiling, so nothing else stops
it. The owner approved a $175 ceiling on 2026-11-21.

```
./bin/python docs/paper/hindsight/experiment/build_prices.py
./bin/python docs/paper/hindsight/experiment/name_masking.py --dry-run
./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --max-usd 1 --probe
./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --max-usd 175
./bin/python docs/paper/hindsight/experiment/name_masking.py --stamp nm-1 --analyze
```

`--probe` makes one short call per model (cents in all) and says which ids
and request settings the vendors accept.

## Known limits

- The descriptor table can narrow a code to a few companies (largest size
  decile, technology, high volatility, high return). That is information a
  fund had on day one, so it belongs in the masked arm; but a model may guess
  identities from it. The share of masked-arm strategies naming the codes of
  the visible arm's top five is reported as a check.
- Sector is today's GICS sector. Size is dollar volume, not market value.
- Prompts are the production prompt of 2026-11-17 with no thesis, memory or
  digest, so this measures the model's own choice, not the pipeline's.
- **The recall test is one vendor's.** The ladder is Claude Sonnet only, and
  Muse has no stated cutoff, so E2 and E4 speak for Claude models. A claim
  about language models in general needs another vendor's ladder.
- **DeepSeek v4 pro is missing**, though the observational sections of the
  paper cover it.
- A ladder's rungs differ in more than their cutoff: a newer model is also a
  more capable one. E4 compares the same model's described and masked arms
  before it compares models, so ability that does not depend on identity
  cancels; ability that does is what "could have seen" cannot be told from.
- The segments are short (0.5 and 0.4 years), so E4 is noisy; an interval that
  contains zero is weak evidence of no recall, not proof.
- Reasoning is not held fixed. Sonnet 5.5 and Muse reason before answering;
  the others do not. The settings are in `name_masking.py` (`CALL`) and frozen
  with the run.
- No fallback model is requested anywhere. A refusal is a dropped unit, since
  an answer from another model would sit in the wrong arm.
- Units are paired across the ladder's models by theme and replicate number,
  which matches the task, not a random seed.
- Muse and Sonnet 5.5 have under half a year after their bound: E1 and E3
  only, no E2.
- A second phase, backtesting the generated code per arm on the server's
  sandbox (promising rate, placebo share kept), is not built.
