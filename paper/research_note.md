---
title: "Alpha Decay: Costs, Publication, Crashes and Machine Learning in Indian and US Momentum"
subtitle: "Research note"
author:
  - |
    Priyanka Banik\
    Birla Institute of Technology and Science, Pilani\
    <https://github.com/PriyankaCreates/alpha-decay>
date: "29 December 2026"
abstract: |
  I rebuild cross-sectional momentum from scratch and ask whether it survives the tests a trading desk would apply: realistic market-specific trading costs, post-publication decay, crash risk, competition from machine-learning models trained strictly out of sample, and correction for the number of strategies tried. On 499 NIFTY 500 stocks (2003 to 2026), decile momentum earns a Sharpe ratio of 0.61 before and 0.35 after Indian costs, with a break-even one-way cost of 119 bp; on 345 US large caps it earns 0.12 before and 0.01 after costs. On Ken French's US momentum factor the average return falls from 0.85% to 0.41% a month after publication in 1993. Ridge and gradient-boosted models find a similar rank IC to momentum but trade twice as much, and lose to plain momentum in India after costs. Momentum crashes are only weakly predictable (AUC 0.58 to 0.59), and simple volatility scaling manages them better than an ML crash classifier, halving the US factor's maximum drawdown out of sample. Crashes are a rebound problem in both markets, but sharper in India: after bear markets, Indian momentum's market beta in rebound months is −1.8 (t = −9) against −1.1 in US large caps, and rebounds after bear markets account for 62% of its worst months. A no-fit rule that cuts momentum in volatile bear markets raises India's net Sharpe ratio from 0.33 to 0.73 and cuts its worst drawdown from −81% to −33%, mostly by sidestepping 2009.
---

# 1. Question

Momentum, buying recent winners and selling recent losers, is the most studied anomaly in empirical finance (Jegadeesh and Titman, 1993; Carhart, 1997). Replicating a published backtest is only a first step. This note also asks whether the premium survives trading costs in a given market, whether it survived its own publication, how badly it crashes, whether a flexible model can do better, and how much of any good result is the best of many tries. This note answers those questions for India, where costs and market structure differ sharply from the US, using only free public data and a fully reproducible codebase.

# 2. Data

**US factors (1949 to 2017).** Ken French Data Library: market, size, value, the momentum factor UMD, size-by-momentum portfolios and 12 value-weighted industry portfolios, from the snapshot distributed with the `linearmodels` package (January 1949 to March 2017).

**Stocks (2000 to November 2026).** Daily adjusted prices and volumes from Yahoo Finance for today's NIFTY 500 constituents (list from NSE, 499 with data) and 345 of today's US large caps. Monthly returns are month-end to month-end, months with fewer than 15 trading days are dropped, and 21 impossible prints (returns above 300% or below −95%) are removed. Stocks below Rs 10 or $5 are excluded at formation.

**The universe is survivor-biased.** The equal-weighted India universe returns 26% a year against 13.5% for the NIFTY 500 index over the same months. Long-only numbers are inflated by this; long-short numbers less so, though the sign of the bias is ambiguous.

# 3. Method

**Signal and portfolios.** The signal at month-end *t* is the cumulative return over months *t*-11 to *t*-1, skipping month *t* to avoid short-term reversal. Stocks are sorted into deciles; the strategy is long the top decile and short the bottom, equal weighted, rebalanced monthly. Weights formed at *t* earn returns in *t*+1. A held stock that disappears is assigned a −30% delisting return rather than zero.

**Costs.** Costs are charged on traded notional, separately for buys and sells. For India: STT of 0.1% on each side of a delivery trade, stamp duty of 0.015% on buys, NSE and SEBI charges with GST, plus a half-spread and impact of 10, 30 or 75 bp depending on the stock's trailing traded value (terciles, past data only). For US large caps: 5, 15 or 40 bp by liquidity plus regulatory fees on sales. Stocks that closed at a 5, 10 or 20% circuit band at a rebalance cannot be traded and keep their previous weight.

**Machine learning.** Seven ranked price features (12-1, 6-1 and 3-1 momentum, last month's return, 36-13 month reversal, 12-month volatility and distance from the 12-month high) predict the next month's cross-sectional return rank. Ridge regression and gradient-boosted trees are re-fit annually on an expanding window. Samples whose labels overlap the test period are purged and a one-month embargo is applied; hyper-parameters are chosen by purged K-fold CV inside each training window. Forecasts are traded with the same rules and costs as momentum. A fourth variant averages the boosted model's ranks over three months to reduce turnover.

**Crash management.** State variables known at *t* (24-month market return and a bear-market flag, market and momentum volatility, momentum drawdown) feed a logistic and a gradient-boosted classifier predicting whether *t*+1 is in momentum's worst decile. Exposure is cut in proportion when predicted risk exceeds its base rate. These are compared with volatility scaling (Barroso and Santa-Clara, 2015) and the Daniel and Moskowitz (2016) mean-variance rule. Everything is estimated on expanding windows, and every change of exposure costs 10 bp.

**Inference.** Newey-West t-statistics (6 lags), Fama-French three-factor alphas, the probabilistic Sharpe ratio and the deflated Sharpe ratio using the number of configurations actually tried (Bailey and López de Prado, 2014), and the probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al., 2017).

# 4. Results

![Out-of-sample cumulative returns after trading costs of decile long-short momentum and the three ML models, for NIFTY 500 stocks (left) and US large caps (right). Portfolios are rebalanced monthly and the models are re-fit annually with purged and embargoed cross-validation. Indian costs include STT, stamp duty and liquidity-tiered impact. Legend values are net Sharpe ratios.](../figures/headline.png)

**4.1 Publication decay (US).** UMD earns 0.85% a month (Sharpe 0.95, t = 6.8) before March 1993 and 0.41% (Sharpe 0.29, t = 1.3) after. Since 2000 the mean is 0.14% (t = 0.4). A rebuild of UMD from size-by-momentum portfolios correlates 0.97 with the official series, confirming the construction.

**4.2 India vs US, stock level.**

| | India | US large caps |
|---|---:|---:|
| Sharpe, gross / net | 0.61 / 0.35 | 0.12 / 0.01 |
| Average cost drag (bp a month) | 56 | 22 |
| Break-even one-way cost (bp) | 119 | 21 |
| Net Sharpe, 2003-2015 / 2016-2026 | 0.04 / 0.90 | 0.05 / −0.03 |
| Long-only top decile minus universe, net Sharpe | 0.54 | 0.26 |
| Worst month | −60% (May 2009) | −44% (April 2009) |

Indian costs absorb about 40% of the gross premium, yet the premium is large enough to clear them. However, almost all of it arrived after 2015.

**4.3 ML vs momentum.** In India (out of sample, November 2005 to November 2026) the models reach a rank IC of about 0.04, close to momentum's 0.05, and gross Sharpe ratios of 0.40 to 0.47 against 0.58. They turn over twice as much, and after costs ridge returns a Sharpe ratio of about −0.1 and boosting −0.2 to −0.4 against 0.33 for momentum. The boosted range comes from re-running on fresh downloads: tiny differences in adjusted prices flip decile edges and CV choices, while momentum does not move. The smoothed variant reaches 0.05 to 0.10. In US large caps, where momentum itself has failed, the smoothed model earns about 0.2 net, but its deflated Sharpe ratio stays below 0.45 (8 configurations tried), far from significant. On the 12 US industries over 1959-2017, where turnover is cheap, boosting beats industry momentum (net Sharpe 0.43 vs 0.26; deflated SR 0.99).

**4.4 Crashes.** Momentum's losses concentrate in rebounds after bear markets: when the market has fallen over 24 months and then rises, UMD averages −3.3% a month, against +0.9% in normal times. Out of sample (1961-2017) the crash classifiers have AUCs of 0.58 and 0.59.

| Exposure rule | Sharpe | Max drawdown | Sharpe after 1993 | Alpha vs UMD (t) |
|---|---:|---:|---:|---:|
| Plain UMD | 0.55 | −58% | 0.29 | |
| Volatility scaled | 0.73 | −29% | 0.54 | 3.1% (3.1) |
| Daniel-Moskowitz | 0.78 | −35% | 0.67 | 6.5% (3.4) |
| Logistic crash model | 0.67 | −44% | 0.39 | 1.8% (3.0) |
| Boosted crash model | 0.61 | −42% | 0.37 | 1.1% (2.0) |

In India, volatility scaling of the stock-level strategy lifts the net Sharpe ratio from 0.34 to 0.57 and the maximum drawdown improves from −81% to −61%.

**4.5 Overfitting.** Across 16 industry-momentum variants, the best (12-month formation, 3-month holding) has a probabilistic Sharpe ratio of 0.996 but a deflated Sharpe ratio of 0.74, and the probability of backtest overfitting is 0.15. The in-sample winner's average out-of-sample Sharpe ratio is 0.26 against 0.33 in sample.

**4.6 Crash anatomy, India vs US.** Splitting months by the prior 24-month market return and the current market move (Daniel and Moskowitz, 2016) shows that crashes are a rebound problem in both markets. After a bear market, Indian momentum earns +5.6% a month (t = 3.9) when the market keeps falling and −8.5% when it rebounds; the US figures over the same 2003-2026 window are +1.2% and −4.7%, and +3.1% and −3.4% for the US factor since 1949. Rebound months after bear markets are 9% of the Indian sample but 62% of its worst 5% of months (US 46%). In the regression $\mathit{WML} = a + (b_0 + b_B B + b_{BU} B U)\,\mathit{Mkt}$, the rebound term $b_{BU}$ is −1.88 for India (t = −9.1) and −0.88 for US large caps (t = −0.9); the implied beta in rebound months is −1.8 against −1.1. The loss comes from the short leg: in the worst months Indian losers gain 25% while winners gain 4%. India's 2008-09 crash (−79%) took 101 months to recover; the 2020 crash (−35%) took 10. US large-cap momentum has not recovered from 2009.

These estimates rest on about four Indian bear-market episodes. The India rebound term holds with 12- and 36-month bear definitions (−1.6 and −2.2) and after dropping the 2008-09 spell (−1.35, t = −3.3), but the US estimate is imprecise, and survivorship inflates loser rallies, so the crashes of a point-in-time universe are likely milder.

![Left: mean monthly return of gross decile long-short momentum in normal times and, after a bear market (market down over the previous 24 months), in months when the market keeps falling or rebounds. Right: momentum against the market return in bear-market months, with separate linear fits for falling and rising markets.](../figures/crashes_india_vs_us.png)

**4.7 Rebound-aware momentum.** Turning the crash anatomy into a trading rule, exposure for month *t* is set from data known at *t*-1: zero when the market is in a bear state and its 6-month volatility is above its expanding median, one half in a calmer bear state, one otherwise. No parameters are fitted, and each change of exposure pays the strategy's own trading cost (about 50 bp one-way per unit in India). Over February 2006 to November 2026 in India the rule raises the net Sharpe ratio from 0.33 to 0.73, the maximum drawdown improves from −81% to −33% and the worst month from −60% to −21% (alpha over plain momentum 8.8% a year, t = 2.2). Hedging the loser leg with a short index position in bear markets reaches 0.72, and does best outside 2008-09 (0.89 against 0.68) and since 2010 (1.03 against 0.76). Volatility scaling reaches 0.61 and the walk-forward Daniel-Moskowitz rule, which can only be fitted from 2010 in India, 0.77 against 0.75 for plain momentum over its window. On the US factor over 1951-2017 the bear-and-volatile rule raises the Sharpe ratio from 0.62 to 0.85 and halves the maximum drawdown; in US large caps every rule improves on plain momentum but none exceeds 0.22.

Two caveats limit these numbers. Most of the Indian drawdown improvement is the May 2009 crash: outside 2008-09 the rule's Sharpe gain is 0.68 to 0.76 and the drawdowns are similar. And the rule's premise was published after 2009, so the cleaner evidence is the pre-2008 US factor history, where it also helps.

![Cumulative returns of the rebound-aware rules for India (left) and US large caps (right), net of trading costs and of the cost of changing exposure. Every rule uses only data known at the time. Legend values are Sharpe ratios.](../figures/rebound_strategies.png)

# 5. Where it breaks

1. **Survivorship.** Today's index members are used throughout the stock-level tests. This matters most for crashes, because survivors include losers that later recovered, which inflates the loser rallies behind them. A point-in-time membership file would remove this; the code accepts one.
2. **Costs are modelled, not measured.** Impact tiers are defaults. India's result survives doubling costs (net Sharpe 0.10) but not tripling them (−0.15).
3. **Shorting.** Indian long-short momentum needs stock futures or securities lending, available for a few hundred names. The long-only excess return (net Sharpe 0.54) is the more realistic figure, but it is also the one most flattered by survivorship.
4. **Short Indian history.** About 21 years out of sample, with the premium concentrated in one decade. The momentum strategy's own deflated Sharpe ratio is 0.45, so even the winner is not conclusive.
5. **Simple ML.** Price features only and a squared-error objective that ignores costs. A cost-aware loss or a turnover penalty is the obvious next step, and the smoothed variant suggests it would help.

# 6. Conclusion

The evidence on momentum differs by market and by period. In the US its premium decayed after publication and has been close to zero in large caps since 2000. In India it remains strong enough to survive the STT and impact costs that make Indian trading expensive, though mostly since 2015 and with severe crash risk. A flexible ML model does not beat it after costs, because the extra signal it finds is worth less than the extra trading it needs. Its crashes have the same anatomy in both markets, a short call on the market after bear markets, but the exposure is larger and better measured in India, and a simple rule that steps aside in volatile bear markets more than doubles Indian momentum's net Sharpe ratio, mostly by avoiding 2009. Of the crash-management methods tested, simply scaling exposure by recent volatility did better out of sample than an ML crash classifier. More generally, these results suggest judging a signal by its net, out-of-sample and deflated performance rather than by its gross backtest.

# References

Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).

Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). The probability of backtest overfitting. *Journal of Computational Finance* 20(4).

Barroso, P. and Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics* 116(1).

Carhart, M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1).

Daniel, K. and Moskowitz, T. (2016). Momentum crashes. *Journal of Financial Economics* 122(2).

Gu, S., Kelly, B. and Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies* 33(5).

Jegadeesh, N. and Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance* 48(1).

López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1).
