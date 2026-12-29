# Alpha Decay

[![Weekly refresh](https://github.com/PriyankaCreates/alpha-decay/actions/workflows/refresh.yml/badge.svg)](https://github.com/PriyankaCreates/alpha-decay/actions/workflows/refresh.yml) ![Last refreshed](https://img.shields.io/badge/last%20refreshed-2026--12--28-blue) ![Tests](https://img.shields.io/badge/tests-32%20passing-brightgreen)

**How fast does a famous edge fade? Does stock momentum still pay once you count real trading costs, check what happened after the paper came out, and stop fooling yourself with overfitting? And can machine learning beat it? A head-to-head of India and the US.**

![After real trading costs, plain momentum beats ML in India. In US large caps, little works.](figures/headline.png)

<!-- latest:start -->
**Last refreshed 2026-12-28** (prices through 2026-12-28). The chart and this table update via a weekly GitHub Action; the strategy itself still rebalances monthly, so numbers move when a month completes.

| Out of sample, after costs: net Sharpe | India (NIFTY 500) | US (large caps) |
|---|---:|---:|
| Momentum 12-1 | 0.33 | -0.06 |
| Ridge | -0.09 | -0.25 |
| Gradient boosting | -0.24 | 0.03 |
| Gradient boosting, 3m smoothed | 0.10 | 0.19 |
| Months out of sample | 2005-11 to 2026-11 | 2005-05 to 2026-11 |
<!-- latest:end -->

## Headline findings

1. **Momentum is alive in India and close to dead in US large caps.** On 499 NIFTY 500 stocks (2003 to 2026) a decile long-short momentum portfolio earns a Sharpe ratio of 0.61 before costs and 0.35 after Indian costs (STT, stamp duty, exchange fees, GST and liquidity-tiered impact). On 345 US large caps over the same years it earns 0.12 before costs and 0.01 after.
2. **Momentum's US premium roughly halved after it was published.** On Ken French's UMD factor, the average return fell from 0.85% a month before Jegadeesh and Titman (1993) to 0.41% after, and to 0.14% a month since 2000 (t = 0.4). The Sharpe ratio went from 0.95 to 0.29.
3. **ML does not beat plain momentum in India after costs.** Ridge and gradient boosting, trained walk-forward with purged and embargoed cross-validation, find some signal (rank IC about 0.04), but they trade about twice as much. After costs ridge earns a Sharpe ratio of about -0.1 and boosting about -0.2 to -0.4, against 0.33 for plain momentum. Smoothing the ML signal to cut turnover helps (0.05 to 0.10) but does not close the gap. In US large caps the smoothed model reaches about 0.2, but its deflated Sharpe ratio stays below 0.45, so it is not distinguishable from luck.
4. **Crashes are partly predictable, and simple rules beat ML at managing them.** Momentum loses 3.3% a month on average when a bear market rebounds (vs +0.9% in normal times). Out of sample since 1961, a crash classifier reaches an AUC of only 0.58 to 0.59, while plain volatility scaling lifts UMD's Sharpe from 0.55 to 0.73 and halves the worst drawdown (from -58% to -29%). In India, the same rule cuts the worst drawdown from -81% to -61%.
5. **Searching over parameters inflates results.** Across 16 industry-momentum variants, the best one has a probabilistic Sharpe ratio of 0.996, but a deflated Sharpe ratio of 0.74 once you account for the 16 tries. The probability of backtest overfitting is 0.15.
6. **Momentum crashes are a rebound problem, and it is sharper in India.** After a bear market (market down over the past 24 months), Indian momentum earns +5.6% a month if the market keeps falling and loses 8.5% a month if it rebounds. Those rebound months are 9% of the sample but 62% of its worst months. Measured as a market beta in rebounds after bear markets, Indian momentum sits at -1.8 (t = -9) against -1.1 for US large caps over the same 2003-2026 window. In both markets it is the losers rallying, not the winners falling, that does the damage. India's 2008-09 crash (-79%) took 8.4 years to recover; the US one never has.
7. **A simple, no-fit rule turns the crash finding into a better strategy in India.** Cutting momentum to zero when the market is in a bear state and volatile (and to half in a calmer bear state) raises India's net Sharpe ratio from 0.33 to 0.73 over 2006-2026 and shrinks the worst drawdown from -81% to -33%, using only information known at the time. Most of that gain is sidestepping the 2009 rebound: outside 2008-09 the improvement is 0.68 to 0.76. Hedging the loser leg with a short index position in bear markets does better outside the crisis (0.89). The same rule lifts the US factor from 0.62 to 0.85 over 1951-2017.

Every number above comes from code in this repo, run on real data. Stock-level results use completed months only (through November 2026 at the first run). The findings and tables below describe that run; the headline chart and the table at the top refresh weekly. See [What ran on what data](#what-ran-on-what-data).

## Why this project

Quant researchers publish papers saying "this pattern predicts returns". Most portfolio repos stop at reproducing the backtest. This one asks the questions a quant desk would ask next:

- Does it survive **realistic, market-specific costs**? India's STT alone is 10 bp on each side of a delivery trade.
- Does it survive **publication**? (McLean and Pontiff, 2016, find anomaly returns fall by about a third after publication.)
- Does **ML** add anything once you evaluate it strictly out of sample and pay for its turnover?
- Can you **see crashes coming**, and does acting on that help after costs?
- How much of a "good" result is **selection from many tries**?

## What ran on what data

| Part | Data | Ran here? |
|---|---|---|
| US momentum factor, publication decay, crash model, industry momentum, overfitting tests | Ken French Data Library, Jan 1949 to Mar 2017 (snapshot bundled with `linearmodels`) | Yes, real data |
| India stock-level momentum, costs, ML vs momentum, crash management | Yahoo Finance daily prices for today's NIFTY 500 members (list from NSE), 2000 to the latest completed month | Yes, real data |
| US stock-level momentum and ML | Yahoo Finance daily prices for 345 of today's US large caps | Yes, real data |

`make us` downloads the latest French files when the Dartmouth site is reachable and falls back to the 1949-2017 snapshot otherwise. The committed US factor results use the snapshot.

## Method

**Signal.** 12-1 momentum: the cumulative return over months t-11 to t-1, skipping the most recent month because of short-term reversal (Jegadeesh 1990). Stocks are sorted into deciles each month: long the top decile, short the bottom, equal weighted. Jegadeesh-Titman overlapping holdings (K = 3, 6, 12) are supported. Industry momentum uses the 12 Fama-French industries, long the top 3 and short the bottom 3.

**Costs.** Charged on traded notional, split into buys and sells:

| | US large caps | India (NSE delivery) |
|---|---|---|
| Statutory | ~0.3 bp sell-side (SEC + FINRA fees) | STT 10 bp each side, stamp duty 1.5 bp buy-side, NSE 0.3 bp, SEBI 0.01 bp, GST on fees |
| Spread and impact (one-way, by trailing traded value) | 5 / 15 / 40 bp | 10 / 30 / 75 bp |
| Average cost drag of decile long-short | 22 bp a month | 56 bp a month |

India-specific frictions are also modelled: stocks that closed locked at a 5/10/20% circuit band at a rebalance are frozen at their old weight (0.7% of stock-months), and a long-only version is reported because retail investors cannot easily short Indian stocks overnight.

**ML.** Seven cross-sectionally ranked price features (12-1, 6-1 and 3-1 momentum, last month's return, 36-13 month reversal, 12-month volatility, distance from the 12-month high) predict next month's cross-sectional return rank. Models are re-fit every 12 months on an expanding window. Training samples whose labels overlap the test period are purged, a one-month embargo follows, and hyper-parameters are chosen by purged K-fold CV inside each training window (López de Prado, 2018). Predictions are traded with exactly the same portfolio rules and costs as plain momentum.

**Crash model.** Ex-ante state variables (24-month market return, bear-market flag, market and momentum volatility, momentum drawdown) feed a logistic regression and a gradient-boosted classifier that predict whether next month is in momentum's worst decile. These are compared with volatility scaling (Barroso and Santa-Clara, 2015) and the Daniel and Moskowitz (2016) dynamic rule, all estimated on expanding windows only, with a 10 bp cost on every change of exposure.

**Honest evaluation.** Newey-West t-statistics, probabilistic and deflated Sharpe ratios (Bailey and López de Prado, 2012, 2014) using the number of configurations actually tried, the probability of backtest overfitting via combinatorially symmetric cross-validation (Bailey et al., 2017), break-even costs, sub-period and regime splits.

## Results

### 1. US momentum before and after publication (Ken French UMD)

| Period | Mean % / month | Sharpe | NW t | FF3 alpha % / yr | Max drawdown % |
|---|---:|---:|---:|---:|---:|
| 1949-2017 | 0.70 | 0.62 | 5.1 | 10.9 | -58 |
| JT sample 1965-89 | 0.83 | 0.81 | 4.3 | 12.1 | -20 |
| Before publication (to Mar 1993) | 0.85 | 0.95 | 6.8 | 11.6 | -20 |
| After publication (Apr 1993 on) | 0.41 | 0.29 | 1.3 | 8.6 | -58 |
| Since 2000 | 0.14 | 0.09 | 0.4 | 3.9 | -58 |

A from-scratch rebuild of UMD from the size-by-momentum portfolios correlates 0.97 with the official factor. For context, Jegadeesh and Titman (1993) report about 1% a month for their 6-month/6-month strategy over 1965-89, on decile portfolios that are more extreme than UMD.

![UMD vs market](figures/us_umd_cumulative.png)

### 2. India vs US at the stock level (decile long-short, after costs)

| | India gross | India net | US gross | US net |
|---|---:|---:|---:|---:|
| Sharpe ratio | 0.61 | 0.35 | 0.12 | 0.01 |
| Annual return % | 16.0 | 9.3 | 3.0 | 0.3 |
| Break-even one-way cost (bp) | 119 | | 21 | |
| Sharpe to 2015 / since 2016 (net) | | 0.04 / 0.90 | | 0.05 / -0.03 |
| Long-only top decile minus equal-weight universe, Sharpe (net) | | 0.54 | | 0.26 |
| Worst month % | -60 (May 2009) | | -44 (Apr 2009) | |

Two things stand out. India's momentum premium is large enough to survive costs roughly three times higher than the US (break-even 119 bp vs 21 bp), but nearly all of it came after 2015. And both markets share the same crash: the 2009 rebound, when beaten-down stocks rallied hardest.

### 3. ML vs momentum, out of sample, after costs

| India (Nov 2005 to Nov 2026) | Net Sharpe | Gross Sharpe | Rank IC | Turnover / month | Deflated SR |
|---|---:|---:|---:|---:|---:|
| Momentum 12-1 | **0.33** | 0.58 | 0.05 | 1.1 | 0.45 |
| Ridge | -0.09 | 0.40 | 0.04 | 2.1 | 0.02 |
| Gradient boosting | -0.24 | 0.47 | 0.04 | 2.3 | 0.00 |
| Gradient boosting, 3-month smoothed | 0.10 | 0.45 | 0.04 | 1.3 | 0.12 |

| US large caps (May 2005 to Nov 2026) | Net Sharpe | Gross Sharpe | Rank IC | Turnover / month | Deflated SR |
|---|---:|---:|---:|---:|---:|
| Momentum 12-1 | -0.06 | 0.06 | 0.00 | 1.1 | 0.07 |
| Ridge | -0.25 | 0.09 | 0.01 | 2.6 | 0.01 |
| Gradient boosting | 0.03 | 0.44 | 0.01 | 2.7 | 0.14 |
| Gradient boosting, 3-month smoothed | **0.19** | 0.41 | 0.01 | 1.6 | 0.36 |

The ML rows are fragile in a telling way. Yahoo's adjusted prices differ in the seventh digit between downloads, and that alone is enough to flip which stocks sit at a decile edge and which settings CV picks: across repeat runs the boosted model's India net Sharpe ranged from -0.38 to -0.23 while plain momentum stayed at 0.33. ML stays below momentum in every run. The weekly Action pins library versions and only commits when a new month completes.

On the 12 US industries over 1959-2017 the picture is kinder to ML: gradient boosting reaches a net Sharpe of 0.43 against 0.26 for industry momentum (deflated SR 0.99). ML helps most where the cross-section is small, the signal is slow and turnover is cheap, and least where costs are high.

### 4. Momentum crashes

| Market state (US, 1949-2017) | UMD mean % next month | Worst month % |
|---|---:|---:|
| Normal (market up over past 24 months) | +0.89 | -25 |
| Bear market (down over 24 months) | -0.74 | -35 |
| Bear market and the market rises next month | **-3.32** | -35 |

| Exposure rule (out of sample, 1961-2017) | Sharpe | Max drawdown % | Worst month % | Sharpe after 1993 | Alpha vs UMD % / yr (t) |
|---|---:|---:|---:|---:|---:|
| Plain UMD | 0.55 | -58 | -35 | 0.29 | |
| Volatility scaled | 0.73 | **-29** | **-17** | 0.54 | 3.1 (3.1) |
| Daniel-Moskowitz dynamic | **0.78** | -35 | -24 | **0.67** | 6.5 (3.4) |
| Crash classifier, logistic | 0.67 | -44 | -25 | 0.39 | 1.8 (3.0) |
| Crash classifier, gradient boosting | 0.61 | -42 | -19 | 0.37 | 1.1 (2.0) |

![Crash management](figures/us_crash_managed.png)

### 5. How much is luck? Overfitting diagnostics

Sixteen industry-momentum variants (formation 3/6/9/12 months by holding 1/3/6/12 months):

- Best variant: 12-month formation, 3-month holding, net Sharpe 0.33.
- Probabilistic Sharpe ratio 0.996 taken alone, but **deflated Sharpe ratio 0.74** after 16 tries.
- Probability of backtest overfitting (CSCV, 12,870 splits): **0.15**. The in-sample winner's average out-of-sample Sharpe is 0.26.

![Parameter grid](figures/us_industry_grid.png)

### 6. Momentum crashes: India vs US

Same data, a sharper question: how deep and how long do momentum crashes run in each market, and what sets them off? Gross decile long-short returns, 2003-2026 for both markets, with the 1949-2017 US factor for a long-run view (`make crashes`, results in `results/crashes/`).

![Momentum by market state, India vs US](figures/crashes_india_vs_us.png)

| Mean momentum return, % a month | India 2003-26 | US large caps 2003-26 | US factor 1949-2017 |
|---|---:|---:|---:|
| Normal times (market up over past 24 months) | +1.9 | +0.5 | +0.9 |
| After a bear market, market keeps falling | **+5.6** | +1.2 | +3.1 |
| After a bear market, market rebounds | **-8.5** | -4.7 | -3.4 |
| Share of the worst 5% of months that are rebounds after a bear market | 62% | 46% | 40% |

The Daniel and Moskowitz (2016) regression puts a number on this. After bear markets, momentum behaves like a short call on the market: its market beta in rebound months is -1.8 in India (t = -9.1 on the extra rebound term) against -1.1 in US large caps (t = -0.9) and -0.7 for the US factor since 1949. The legs show where the damage comes from: in the worst months, Indian losers gain 25% on average while winners gain 4%, so the short leg explains more than all of the loss (122%; US 111%).

![Drawdowns](figures/crashes_drawdowns.png)

| Crash (peak to trough) | Depth | Months to trough | Months to recover |
|---|---:|---:|---:|
| India, Jan 2008 to Aug 2009 | -79% | 19 | 101 (Jan 2018) |
| India, Mar 2020 to Feb 2021 | -35% | 11 | 10 |
| US large caps, Jun 2008 on | -75% | | not yet recovered |
| US factor, Nov 2008 to Sep 2009 | -58% | 10 | not recovered by Mar 2017 |

**What the sample can and cannot support.** India has 43 bear-market months in about four independent episodes (2008-10, 2011-13, 2020, a shallow one in 2026), so this is a small sample:

- The India result holds with 12- or 36-month bear definitions (rebound term -1.6 and -2.2, both t below -3.7) and survives dropping the 2008-09 spell entirely (-1.35, t = -3.3). It is not just May 2009, when the market rose 34% and momentum lost 60%.
- The US large-cap estimate is imprecise (t = -0.9) because the US has had only one deep bear market since 2003, so "sharper in India" rests on India's estimate being large and well measured, not on a precise US one.
- Survivorship matters most here. Today's index members include losers that later recovered, which inflates the loser rallies that drive crashes. True crashes in a point-in-time universe may be milder, in both markets.
- "Rebound" is defined after the fact (the market rose that month). What is knowable in advance is the bear-market state, and in that state India's momentum return is a near coin-flip between +5.6% and -8.5%, which is why volatility scaling helps (section 4).

### 7. Rebound-aware momentum: turning the crash finding into a strategy

If crashes come from rebounds after bear markets, cut momentum when one is likely. Every rule below sets next month's exposure from data known at the end of this month, is net of trading costs, and pays for each change in exposure (about 50 bp one-way per unit in India, 19 bp in US large caps, 10 bp for the US factor). `make rebound`, results in `results/rebound/`.

- **Volatility scaled:** scale to a constant volatility (Barroso and Santa-Clara, 2015).
- **Half exposure in bear markets:** hold half the book while the market is down over the past 24 months.
- **Bear market + high volatility cut:** hold nothing when the market is in a bear state *and* its 6-month volatility is above its long-run median, half in a calmer bear state, full otherwise. No parameters are fitted.
- **Hedge losers with index in bear markets:** keep the winners but short the market index (e.g. NIFTY futures) instead of the losers whose rallies cause the crashes.
- **Dynamic (walk-forward fit):** Daniel and Moskowitz (2016), re-estimated each month on past data only. It needs five years of history to fit, so in India it can only start in 2010.

![Rebound-aware momentum](figures/rebound_strategies.png)

| India, Feb 2006 to Nov 2026 (net) | Sharpe | Max drawdown | Worst month | Sharpe outside 2008-09 | Sharpe since 2010 | Alpha vs plain (t) |
|---|---:|---:|---:|---:|---:|---:|
| Plain momentum | 0.33 | -81% | -60% | 0.68 | 0.76 | |
| Volatility scaled | 0.61 | -55% | -39% | 0.75 | 0.81 | 9.6% (2.1) |
| Half exposure in bear markets | 0.54 | -55% | -30% | 0.77 | 0.88 | 4.7% (2.5) |
| **Bear market + high volatility cut** | **0.73** | **-33%** | **-21%** | 0.76 | 0.88 | 8.8% (2.2) |
| Hedge losers with index in bear markets | 0.72 | -46% | -25% | **0.89** | **1.03** | 8.4% (3.1) |

| Sharpe ratio (net) | Plain | Vol scaled | Bear + high vol cut | Hedge losers | Dynamic |
|---|---:|---:|---:|---:|---:|
| India, Sep 2010 to Nov 2026 (dynamic can run) | 0.75 | 0.79 | 0.86 | **1.00** | 0.77 |
| US large caps, Jul 2003 to Nov 2026 | -0.04 | 0.12 | 0.17 | **0.22** | |
| US factor, Jun 1951 to Mar 2017 | 0.62 | 0.80 | **0.85** | | 0.84 (from 1956) |

What holds up and what doesn't:

- **The drawdown cut is mostly 2009.** In India the bear-and-volatile rule avoids almost all of the May 2009 crash; outside 2008-09 the maximum drawdowns of all rules are similar (about -33% to -40%) and the Sharpe gains are modest (0.68 to 0.76). The loser hedge keeps its edge outside the crisis (0.89) and since 2010 (1.03 vs 0.76).
- **The US factor is the best out-of-sample check.** Over 1951-2017, with crashes in several decades, the same rule raises the Sharpe ratio from 0.62 to 0.85 and halves the maximum drawdown (-58% to -27%), and it still helps outside 2008-09 (0.76 to 0.87).
- **US large caps stay weak.** Every rule improves on plain momentum, but none earns a Sharpe ratio above 0.22, and none has a deflated Sharpe ratio above 0.7.
- **Few Indian bear markets.** India's window has 43 bear-market months in about four episodes, so each rule's record rests on a handful of events.
- **Design look-ahead.** The rules use no fitted parameters, but the idea that crashes follow bear markets was published after 2009 (Daniel and Moskowitz, 2016). A rule inspired by 2009 that avoids 2009 is not a fully independent test; the pre-2008 US factor history is the cleaner evidence.
- **The hedge assumes index futures**, which are liquid in India (NIFTY) and the US; their basis and roll costs are approximated by a 2 bp a year charge.

## Limitations and where it breaks

- **Survivorship bias.** Stock-level universes are *today's* NIFTY 500 and US large caps. The equal-weight India universe returns 26% a year against 13.5% for the NIFTY 500 index over the same months, which shows how much survivors flatter long-only numbers. Long-short results are less affected, but the direction of the bias is not certain: missing delisted losers can flatter or hurt the short leg. A point-in-time membership file plugs straight into the code (`membership` mask, delisting returns default to -30%).
- **Costs are assumptions.** Statutory Indian charges are as of late 2024. Impact tiers are reasonable defaults, not estimates from order-book data. Cost sensitivity tables are in `results/*/cost_sensitivity.md`.
- **Shorting in India.** The long-short version needs stock futures or securities lending, which only cover a few hundred stocks. The long-only excess return is the more realistic number.
- **Circuit limits** are inferred from closing prices only. With daily high and low data the flag can be made exact.
- **US factor data ends in March 2017** in the bundled snapshot; `make us` uses the live files when the site is reachable.
- **ML is deliberately simple:** price features only, no fundamentals, no transaction-cost-aware objective. A turnover penalty in the loss is the obvious next step.

## Reproduce

```bash
pip install -r requirements.txt
make test        # 32 unit tests, including a synthetic market with planted momentum
make us          # US factor-level study (Ken French data)
make data        # download NIFTY 500 + US large-cap daily prices (Yahoo Finance)
make india       # India stock-level study
make us-stocks   # US stock-level study
make headline    # figures/headline.png
make crashes     # India vs US crash anatomy (results/crashes/)
make rebound     # rebound-aware momentum strategies (results/rebound/)
make paper       # paper/research_note.pdf (needs pandoc and LibreOffice)
make refresh     # what the weekly GitHub Action runs (pinned: requirements-lock.txt): data, India, US stocks, chart, README
```

Raw price data is not committed (Yahoo Finance terms); `make data` rebuilds it. Set `ALPHADECAY_DATA_DIR` to keep it elsewhere.

## Repo layout

```
src/alphadecay/
  signals.py      momentum and ML features (no look-ahead: a signal dated t trades t+1)
  backtest.py     decile sorts, JT overlapping holdings, circuit freezes, delistings
  costs.py        US and India cost models, break-even costs
  ml.py           walk-forward training, purged and embargoed K-fold CV
  crash.py        crash state variables, crash classifiers, exposure rules
  episodes.py     drawdown episodes, market states, rebound-beta regression
  rebound.py      exposure rules that cut momentum before rebounds (no look-ahead)
  evaluation.py   Sharpe, NW t-stats, alphas, PSR, deflated Sharpe, PBO (CSCV)
  data.py         Ken French, NSE and Yahoo loaders, liquidity buckets, circuit flags
  synthetic.py    simulated markets with known momentum, for tests
scripts/          one script per study, the headline chart and the README updater
.github/workflows weekly refresh (Sundays 02:00 UTC, or run it by hand from the Actions tab)
results/          every table as .md and .csv, plus key_numbers.json per study
figures/          charts used here and in the research note
paper/            four-page research note (markdown source and PDF)
tests/            pytest suite
```

## References

- Jegadeesh, N. and Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance* 48(1).
- Carhart, M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1).
- Moskowitz, T. and Grinblatt, M. (1999). Do industries explain momentum? *Journal of Finance* 54(4).
- Barroso, P. and Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1).
- Daniel, K. and Moskowitz, T. (2016). Momentum crashes. *Journal of Financial Economics* 122(2).
- McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1).
- Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).
- Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). The probability of backtest overfitting. *Journal of Computational Finance* 20(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Gu, S., Kelly, B. and Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies* 33(5).

## License

MIT. Data belongs to its providers (Kenneth R. French Data Library, NSE Indices, Yahoo Finance).
