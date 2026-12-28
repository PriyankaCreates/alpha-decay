"""The one chart: ML vs plain momentum, India vs US, out of sample, after costs."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from _common import FIGS, RESULTS
from alphadecay import evaluation as ev
from alphadecay.plots import SERIES, TEXT, TEXT2, _save

PANELS = [("india", "India: NIFTY 500 stocks"), ("us_stocks", "US: large-cap stocks")]
ORDER = ["Momentum 12-1", "Ridge", "Gradient boosting", "Gradient boosting, 3m smoothed"]
SHORT = {"Momentum 12-1": "Momentum 12-1", "Ridge": "Ridge", "Gradient boosting": "Boosting",
         "Gradient boosting, 3m smoothed": "Boosting, smoothed"}


def main():
    avail = [(m, t) for m, t in PANELS if (RESULTS / m / "oos_net_returns.csv").exists()]
    if not avail:
        raise SystemExit("run scripts/run_stocks.py first")
    fig, axes = plt.subplots(1, len(avail), figsize=(6.4 * len(avail), 5.0), sharey=True, squeeze=False)
    for ax, (m, title) in zip(axes[0], avail):
        nets = pd.read_csv(RESULTS / m / "oos_net_returns.csv", index_col=0, parse_dates=True)
        meta = json.loads((RESULTS / m / "key_numbers.json").read_text())
        for i, col in enumerate(ORDER):
            if col not in nets:
                continue
            w = (1 + nets[col]).cumprod()
            ax.plot(w.index, w.values, color=SERIES[i], lw=1.8,
                    label=f"{SHORT[col]}: {ev.sharpe(nets[col]):.2f}")
        ax.axhline(1, color=TEXT2, lw=0.8)
        ax.set_yscale("log")
        ticks = [0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(title, loc="left", color=TEXT)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, fontsize=8.5,
                  title="Net Sharpe ratio", title_fontsize=8.5, alignment="left")
        ax.text(0.99, 0.02, f"{meta['stocks']} stocks, out of sample {meta['oos_start']} to {meta['end']}",
                transform=ax.transAxes, ha="right", fontsize=8, color=TEXT2)
    axes[0][0].set_ylabel("Growth of 1 (log scale), after costs")
    fig.suptitle("After real trading costs, plain momentum beats ML in India. In US large caps, little works.",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.905, "Decile long-short, monthly rebalance, walk-forward with purged and embargoed CV. "
             "India costs include STT, stamp duty and liquidity-tiered impact.", fontsize=9, color=TEXT2)
    fig.subplots_adjust(top=0.82, wspace=0.08, bottom=0.22)
    _save(fig, FIGS / "headline.png")
    print("saved figures/headline.png")


if __name__ == "__main__":
    main()
