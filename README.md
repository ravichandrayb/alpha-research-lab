# Alpha Research Lab

Searches NIFTY, BANKNIFTY and FINNIFTY history for tradable patterns, tries hard to prove each one false, and paper trades the few that survive.

**Paper trading only.** Kite and FYERS are reached through wrappers that allow market-data calls and refuse everything else. There is no order code in this repository, and a test checks that.

## Quick start

Needs Python 3.11+, Node 18+ and Docker (for PostgreSQL).

```bash
docker compose up -d db
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On a Mac, XGBoost also needs `brew install libomp`.

Try it on a simulated market first (about 5 minutes):

```bash
python -m alpha_lab.cli demo            # one hidden effect: should be found
python -m alpha_lab.cli serve           # API on http://127.0.0.1:5002
```

In a second terminal:

```bash
cd frontend && npm install && npm run dev      # http://127.0.0.1:3001
```

Before loading real data, run `python -m alpha_lab.cli purge-synthetic`. For a market with nothing to find, use `demo --edge 0`; it should accept nothing.

## Real data

A job needs at least 250 sessions of 5-minute futures bars for the index, plus its related index (NIFTY with BANKNIFTY). Two sources, used together:

- **FYERS for history.** Its expired F&O API returns 5-minute candles with open interest for contracts that have already expired. Kite does not: it serves intraday candles only for contracts still trading.
- **Kite for the present.** `collect` and `live` keep the current contract and option chain up to date, and paper trading runs on Kite data.

### History from FYERS

Create an app at myapi.fyers.in, put its ID and secret in `backend/.env` (see `.env.example`), then:

```bash
python -m alpha_lab.cli fyers-login                  # once a day; opens the browser
python -m alpha_lab.cli fyers-history                # NIFTY and BANKNIFTY, last two years
python -m alpha_lab.cli fyers-history --symbols FINNIFTY --from 2023-01-01
python -m alpha_lab.cli collect --days 60            # Kite: the contract still trading
python -m alpha_lab.cli status
```

What you can get depends on your FYERS plan:

| | Standard (free) | Prime |
|---|---|---|
| Index 5-minute bars | from 2025 | from 2017 |
| Expired futures and options | last 2 years, **10 requests a day** | from October 2018, no daily cap |

On **Prime**, set `FYERS_PLAN=prime` in `backend/.env` so requests go out at Prime's speed, and reach further back:

```bash
python -m alpha_lab.cli fyers-history --from 2019-01-01                        # index and futures, a few minutes
python -m alpha_lab.cli fyers-history --from 2024-12-01 --options --strikes 6  # recent option candles with IV
```

Keep option history to the last couple of years: a job loads every stored option quote into memory, and eight years of weekly NIFTY options would be tens of millions of rows.

On **Standard**, each expired futures contract takes two requests, so two years of NIFTY and BANKNIFTY futures (about 100 requests) take around ten days. The command stops cleanly at the daily limit and carries on from where it stopped when run again.

`--options` also fetches near-the-money option candles with FYERS' IV for each expiry, which feeds the options features. That is thousands of requests, so it needs Prime. FYERS candles carry no bid or ask, so the option-spread check still needs quotes recorded by `live`.

### From files

```bash
# CSV, Parquet, a zip of CSVs, or a folder of any of these. Ticks or bars.
python -m alpha_lab.cli import-bars    ~/data/nifty_fut.zip --symbol NIFTY
python -m alpha_lab.cli import-bars    ~/data/nifty_spot.csv --symbol NIFTY --kind SPOT
python -m alpha_lab.cli import-options ~/data/nifty_options.zip --symbol NIFTY
```

If column names are not recognised, map them: `--col ts=Timestamp --col ltp=LastPrice`. Add `--dayfirst` for DD-MM-YYYY dates and `--cumulative-volume` if volume is the day's running total. Futures files should include an expiry column, so rolls are not mistaken for price moves.

### Keeping it current

Kite needs a new access token each morning. Put `KITE_API_KEY` and `KITE_API_SECRET` in `backend/.env` once, then run `python -m alpha_lab.cli kite-login` daily.

```bash
python -m alpha_lab.cli live            # leave running in market hours: collects from Kite, then paper trades
```

## How a job works

1. **Characteristics.** 144 measures of price, volume, positioning, options, volatility, index relationships and timing. Each is recomputed with later data deleted; any that changes was using the future and is dropped.
2. **Split.** By session, in time order: 50% discovery, 30% validation, 20% holdout.
3. **Search.** Six engines propose conditions using discovery data only: conditional statistics, stepwise refinement, conditions within each market regime (volatility band and trend), market states (K-means, Gaussian mixture, hidden Markov), tree models (random forest, XGBoost) and time-series tests. Your own questions in `backend/config/questions.yaml` are tested alongside.
4. **Shortlist.** Each direction (long, short) and holding period gets an equal share of the 40 places for its own best candidates, so a rising market cannot fill the list with long trades. The rest go to the best overall.
5. **Families.** Candidates that share conditions, enter on the same bars or move together on the discovery period are grouped. The strongest on discovery data leads each family, chosen before validation, and only leads are tested for significance on fresh data.
6. **Validation.** Every candidate faces twelve gates.
7. **Paper trading.** You choose which accepted strategies to start.

| Gate | What it requires |
|---|---|
| No look-ahead | No input changes when later data is deleted |
| No leakage | Training and test sessions separated by an embargo |
| Survives the count of everything tried | Beats simply holding in the same direction, before costs, at a false-discovery rate of 10% or less over every hypothesis in the run |
| Purged cross-validation | Profitable after costs in at least 60% of held-out blocks |
| Enough trades | 40 or more in validation |
| Walk-forward | Profitable overall and in at least 60% of steps, re-learning cut-offs each time |
| Significant on fresh data | False-discovery rate of 10% or less over the independent families (only each family's lead is tested) |
| Survives higher costs | Still profitable with slippage 1.5 times higher |
| Survives a late entry | Still profitable when entered one bar late |
| Stable across regimes | Profitable in at least 60% of volatility and trend regimes |
| Not one lucky month | No month supplies over half the profit |
| Final holdout | Significant on data nothing else has touched |

At most three candidates per run may open the holdout. Every look is recorded permanently and makes the limit stricter. An idea already judged on a holdout, or a close variant of it (same direction, mostly the same conditions), cannot pass on that holdout again in a later job: it needs new data. Each job also lists earlier jobs that searched the same data and which settings changed since, so re-running until something passes is visible and does not work.

### Choices worth knowing

- **All history is priced at today's costs.** Futures STT went from 0.02% to 0.05% in April 2026. A pattern that only paid under the old rate is not useful now. Set `cost_mode` to `historical` to use each date's rates. A BANKNIFTY futures round trip costs about 8 bps, including 1 bp of assumed slippage per side.
- **Edges are measured on futures.** An accepted strategy is then replayed through recorded option quotes as a credit spread and a debit spread, buying at the ask and selling at the bid. A spread can only be paper traded if it passes that replay. Every short option must be covered by a long one.
- **Trades last 15, 30 or 60 minutes** and always close the same day.
- **HOLD is the default.** Stale data, a missing bar, a missing input or an error all mean HOLD.
- **Decay monitor.** Suspends a strategy once its paper results are far likelier under "no edge" than under the validated edge.

## How well does it work?

Tested on simulated markets of 600 sessions, with no hint from `questions.yaml`:

| Market | Result |
|---|---|
| Pure noise | Nothing accepted in 8 markets, about 1 million hypotheses |
| Hidden effect of 22 bps before costs | Found in 5 of 10 markets |
| Hidden effect of 35 bps before costs | Found in 6 of 6 markets |

So it is built to miss a modest real edge sooner than report a false one. **It has not been run on real market data, and nothing here shows that a tradable edge exists.** Expect most runs to accept nothing. This is research software, not investment advice.

## Costs

```bash
python -m alpha_lab.cli costs --symbol BANKNIFTY
```

Prints each part of a futures round trip, in basis points of the contract's notional (futures price × lot size, entry side), the same unit as a trade's percentage move. At today's rates for BANKNIFTY that is about 7.9 bps: 5.0 STT (0.05% on the sell side since April 2026), 0.9 other charges and brokerage, and 2.0 **assumed** slippage.

The assumed slippage (`slippage_bps`, 1 bp each side) has always meant half the bid-ask spread **plus** market impact. So a measured spread replaces it rather than being added to it:

- `live` records the near future's bid and ask twice per 5-minute bar, including the moment trades enter.
- Once there are 1,000 quotes over 10 sessions (`spread_source: auto`), every job prices each trade's entry and exit separately: fixed charges, plus the median half-spread for that time of day and volatility regime at entry, plus the same at exit, plus `impact_bps` (0.25) each side.
- Paper trades use the quote actually recorded at entry and exit when one is within 3 minutes, and store the spread they paid.
- `costs` shows the median, 90th and 95th percentile spread, by time of day, around the open and close, by volatility regime, at paper-trade entries, and (with `--hypothesis N`) at a hypothesis's trade times.

Two quotes per bar is a proxy: brief widening between samples is missed. With recorded option quotes, `costs` also estimates what the same exposure costs through an at-the-money option, before time decay.

## Failure analysis

Most runs accept nothing, so the useful question is why. For any finished job:

```bash
python -m alpha_lab.cli failures            # latest job; add --job 2 for another, --all to list every hypothesis
```

The **Failure analysis** tab shows the same, and each evidence report has a section on it. For each rejected hypothesis it gives:

- the gate it failed first, and the most specific cause: likely luck, too few trades, real before costs but not after, unstable expectancy, no edge on fresh data, fragile to execution, one regime, one lucky month, or the final holdout;
- whether the sample was too small, and how many trades the same average would need to become significant;
- whether results swung between profit and loss across test periods;
- whether the before-cost profit came mostly from one market regime;
- the result before and after costs, and whether the before-cost move was itself significant;
- whether the failure is conclusive (the 90% range of its after-cost result is below zero) or only inconclusive.

It also judges gross and net separately, on fresh data: **no underlying edge shown** (not even the before-cost result is distinguishable from zero), **only market drift** (positive before costs, but no better than holding), **real edge, uneconomic after costs** (beats holding before costs, significantly, but does not pay), or **economic edge**. Each inconclusive result says why: insufficient trades, weak statistical power (the sample cannot detect an edge as large as the cost), unstable across periods, or an effect smaller than the sample can detect. Families are reported family by family: the lead, its variants, how many entries they share, and the lead's before- and after-cost results.

It also shows what was searched for every direction and holding period, what simply holding made in each, the cost breakdown, and the families of related candidates.

Jobs run before the families and coverage were added show the per-hypothesis analysis only.

### Research diagnosis

When a run accepts nothing, investigate before searching again:

```bash
python -m alpha_lab.cli diagnose            # latest job; --job 5 for another
```

It rebuilds every candidate's trades from the job's discovery and validation periods only (the holdout stays sealed) and reports:

1. **Families, recorded and rebuilt.** Consistency checks on the families as the job recorded them, then the families rebuilt with the current rule on discovery data only: every member directly similar to its lead, never joined through a chain of look-alikes. Candidates similar only through a variant are listed and kept apart. The family-level false-discovery test is recomputed over the rebuilt leads, and every later section uses the rebuilt families.
2. **Family periods.** Each family lead's before-cost result month by month: repeatable, episodic (most profit from two months), or not repeatable.
3. **Regime attribution.** Each month's index return, realised volatility and kind (trending or range), how many families made money in it, and how strongly families' monthly results move together before and after removing the market's return and volatility. Each lead's expectancy is also measured against two simple benchmarks: the average same-direction return of every bar that month (drift) and of every bar in the same half hour (time of day).
4. **Cost audit.** Per family lead: fixed charges, entry and exit spread, the share of trades flipped from profit to loss by costs, and entries in the first 30 minutes. A sensitivity table shows the average net result and leads in profit with statutory and brokerage charges only, with the current assumption, and with the measured spread once there is one. The lowest case is a sensitivity check, not evidence of viability.
5. **Statistical power.** For each lead, from its own variability: the smallest edge its validation trades could show, and how many more trades and sessions it would need to show a break-even edge with 80% power under the validation design. Further trades must come from data no research has used, never from the holdout.
6. **Stability.** Validation in five blocks; Cochran's Q separates changing expectancy from too few observations and from results too imprecise to judge.
7. **Variants.** Four separate answers per variant: its result alone, on trades its lead does not take, beyond what its lead's daily result explains, and whether that survives the false-discovery correction across all variants.
8. **Data coverage.** Complete and short sessions, gaps inside sessions, missing spot or related-index data, contract rolls, outsized price jumps checked against the index, and signals lost to missing bars.

Special sessions shorter than 30 bars, such as Muhurat trading, are set aside in new jobs (`min_session_bars`). Diagnosing an older job reproduces the data it used.

The Failure analysis tab has the same, with a button to run it.

### Registered hypotheses

Discovery searches thousands of rules, so any one of them needs overwhelming evidence. The other way in is to write a few ideas down first, each with an economic reason why someone would keep paying for it, and test each once:

```bash
python -m alpha_lab.cli registered list                         # what can be registered, with reasons and settings
python -m alpha_lab.cli registered register all --symbol NIFTY  # fixes settings and periods from today
python -m alpha_lab.cli registered run --symbol NIFTY
```

The first three:

| Key | Idea | Data | Results in |
|---|---|---|---|
| `daily_trend` | Long after a 20-session rise, short after a fall, held close to close | futures | bps of notional per session |
| `gap_fade` | Trade against an unusually large opening gap until late morning | futures | bps of notional per trade |
| `premium_sell` | Iron condor two sessions before expiry, short strikes one expected move out, held to expiry | options | bps of the most the trade can lose |

The rules:

- Settings are frozen at registration. Different settings are a new registration, and every registration ever made for a symbol counts in the false-discovery correction for good, including ones with too little data.
- Development (discovery plus validation sessions) and holdout dates are fixed at registration. Nothing is fitted on development, only judged.
- An idea must pass on development: enough trades, profitable after costs once corrected for every registration, positive in at least three of five periods without significant instability, and no month carrying most of the profit.
- Only then is the holdout opened, once. The look is recorded with discovery jobs' looks and raises the bar for all of them.
- Forward results, from after registration, are reported separately. No research of any kind could have seen that data.
- Each idea states in advance the smallest edge worth having; the report says how many trades it would take to show it.
- Option entries need a bid and an ask for every leg near the entry time; otherwise there is no trade, and the report counts the reasons.

Option files that name each contract in one ticker, as GFDL's daily `GFDLNFO_OPTIONS_DDMMYYYY.zip` files do (`NIFTY03JUL2522800PE.NFO`), are split into expiry, strike and type automatically, with day-first dates; a folder is read with its subfolders, and other underlyings in the same file are skipped. Without bid and ask, `premium_sell` fills at the last trade less or plus an assumed half-spread (₹0.10 or 0.5% of the price, whichever is larger) and the report counts those trades.

`premium_sell_high_iv` is the same condor entered only when at-the-money implied volatility is 18% or more, with the volatility calculation frozen in its settings. The idea came from the April 2025 – March 2026 condors, so its dates are fixed to exclude that sample: development 2022 to September 2024, holdout October 2024 to March 2025, then forward data. Trades less than 22 days apart form one volatility episode; significance counts each episode once, and at least four episodes are needed with none supplying more than half the profit. Where index prices are missing, expiry settlement comes from put-call parity on the expiring options. Import GFDL files for 2022 to March 2025 to test it.

`premium_sell_high_iv_close` tests the same idea entered at the close, so that NSE's free end-of-day F&O bhavcopies can test it on 2016–2023 (holdout January 2024 – March 2025, the 2025-26 sample excluded). Import them with:

```bash
python -m alpha_lab.cli import-bhavcopy ~/Projects/nse-bhavcopy/data --symbol NIFTY --until 2025-03-31
```

Both the old (`fo02JAN2023bhav.csv.zip`) and UDiFF (`BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip`) formats are read. Only contracts that traded that day are kept, for the two nearest expiries and strikes within 12% of the forward, stamped 15:30; days already holding intraday quotes are left alone.

`put_spread_weekly` and `put_spread_monthly` sell a put credit spread at the close on the first session after an expiry of their cycle and hold it to the next one: short put one at-the-money straddle below the forward, long put one more below. Weekly is judged on March 2019 – 2023 (NIFTY weeklies), monthly on 2016–2023; both keep the January 2024 – March 2025 holdout sealed and exclude April 2025 onward. The bhavcopy import keeps the two nearest monthly expiries as well as the two nearest expiries, with strikes within 20% of the forward.

The benchmark separates a put spread's result into market exposure and the rest. At entry the spread behaves like a small long futures position (its delta, from each leg's implied volatility); that position held unchanged to expiry is the benchmark, and what remains is what the puts' price earned. It also reports a regression of each trade's result on the index's move, and results by size of move and by year. Development and forward data only; nothing is tuned.

`angle_momentum` follows steep moves on 3-minute candles built from 1-minute bars. A swing high or low (highest or lowest of the 3 candles either side) is known 3 candles after it forms; the move from the latest swing in the same session is measured in points per candle divided by ATR(14), so its angle does not depend on how a chart is stretched (1 ATR per candle is 45 degrees). A move of 5 to 30 candles at 30 degrees or steeper is followed with futures from the next candle's open, for 10 candles, with a stop 1.5 ATRs away and nothing held past 15:15. One-minute bars come from `fyers-history --minute` (FUT1, SPT1) or `import-bars --kind FUT1` / `--kind SPT1`; where only the index's minute bars exist they stand in for the futures price path, with futures costs charged.

`angle_option` trades the 45-degree angle rule by buying the at-the-money option of the nearest expiry (a call on an upward angle, a put on a downward one; the strike where call and put cost the same), and exits at +20 or -20 premium points, checked minute by minute on 1-minute option bars (both in one minute counts as the stop), or before 15:15. Load the bars from GFDL files with `import-option-bars <folder> --symbol NIFTY` (nearest expiry, strikes within 3% of the forward). Results are in rupees per lot after charges and an assumed spread.

`gap_option`, `trend_option`, `podcast_put_option` and `podcast_call_option` trade the gap-fade, daily-trend and podcast signals the same way as `angle_option` (at-the-money option, nearest expiry, minute-by-minute exits, flat by 15:15), with a -15 / +30 premium-point stop and target. Signals come from 3-minute futures candles; the podcast setups include their pivot (R1/S1) conditions from the previous session.

A catalogue idea can be registered with changed settings, for example `registered register angle_momentum --symbol NIFTY --set angle=45 --note "..."`. That is a new registration, with the change and its reason recorded, and it counts in the false-discovery correction for good.

`registered benchmark put_spread_weekly --symbol NIFTY` compares a put spread with its market exposure (the hypothesis name comes straight after `benchmark`).

Option charges are itemised per condor in the report: brokerage (₹20 per order, 4 orders), GST, STT on the sold legs and on exercised wings (0.125% of intrinsic value), exchange and SEBI fees, stamp duty, and the spread. Lot sizes follow each contract's expiry (NIFTY 75 until July 2021, then 50, 25 from May 2024, 75 from January 2025, 65 from January 2026). The headline assumes one lot per order, the most cautious case for fixed brokerage; the report also shows 5 and 10 lots per order.

`registered diagnose --symbol NIFTY` explains the premium-selling result without changing it, on development and forward data only: implied move (the at-the-money straddle) against realised move per trade, premium collected against payout, entry theta, vega and the cost of a 1% move, the change in implied volatility to the next session, results by regime during and before the trade, and results with spreads two and three times the assumption.

Option history comes from such files, the live collector (or Fyers Prime), so `premium_sell` will mostly show forward results at first. Daily trend holds positions overnight; paper trading does not take overnight positions yet.

### Research observations

A failed hypothesis can still point at something worth watching. Keep it from its evidence report, or:

```bash
python -m alpha_lab.cli observe add 40 --note "strong before costs"
python -m alpha_lab.cli observe list
```

Its rule is frozen when kept and is only ever checked on data it has not seen: sessions after the job's last date, and the other indices (with cut-offs learned on each index's own discovery period). It cannot be re-tuned. A variation of it is a new hypothesis and belongs in a new job.

## Settings

Defaults are in `backend/alpha_lab/config.py`. Override them for one run:

```bash
python -m alpha_lab.cli discover --symbol NIFTY --options '{"slippage_bps": 1.5, "horizons": [6, 12]}'
```

Choose settings before looking at results. Charges and lot sizes are dated tables in `backend/alpha_lab/costs.py`; update them when NSE or the Budget changes a rate.

## Tests

```bash
cd backend && python -m pytest          # about 5 minutes
```

They include a planted look-ahead leak that must be caught, noise that must yield nothing, and a check that paper trading reproduces the backtest trade for trade.

## More

- [Adding this to the options dashboard](docs/INTEGRATION.md)
- The API has no login. It listens on 127.0.0.1 and refuses posts from other websites. Put it behind authentication before exposing it.
