"""Static charts (PNG) with one consistent, colour-blind-checked palette."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed categorical order (validated palette, light mode). Never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.6,
})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def cumulative(series: dict, path, title, subtitle=None, log=True, shade=None, events=None):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (name, r) in enumerate(series.items()):
        w = (1 + r.dropna()).cumprod()
        ax.plot(w.index, w.values, color=SERIES[i], label=name)
    if log:
        ax.set_yscale("log")
    if shade is not None:
        ax.axvspan(*shade[:2], color="#f2f2f2", zorder=0)
        ax.text(shade[0], ax.get_ylim()[1], " " + shade[2], va="top", fontsize=8, color=TEXT2)
    for d, label in (events or []):
        ax.axvline(d, color=TEXT2, lw=0.8, ls=":")
        ax.text(d, ax.get_ylim()[0], " " + label, rotation=90, va="bottom", fontsize=8, color=TEXT2)
    ax.set_ylabel("Growth of $1" + (" (log scale)" if log else ""))
    ax.set_title(title, loc="left", color=TEXT, pad=22 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    if len(series) > 1:
        ax.legend(loc="upper left", fontsize=8.5)
    _save(fig, path)


def drawdowns(series: dict, path, title):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (name, r) in enumerate(series.items()):
        w = (1 + r.dropna()).cumprod()
        dd = w / w.cummax() - 1
        ax.plot(dd.index, dd.values * 100, color=SERIES[i], label=name, lw=1.2)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title(title, loc="left", color=TEXT)
    if len(series) > 1:
        ax.legend(loc="lower left")
    _save(fig, path)


def bars(values: pd.Series, path, title, ylabel, fmt="{:.2f}", color_idx=0, hline=None):
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(values) + 2), 3.8))
    x = np.arange(len(values))
    b = ax.bar(x, values.values, color=SERIES[color_idx], width=0.6)
    for xi, v in zip(x, values.values):
        ax.annotate(fmt.format(v), (xi, v), xytext=(0, 3 if v >= 0 else -11),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, values.index, rotation=0)
    ax.axhline(0, color=TEXT2, lw=0.8)
    if hline is not None:
        ax.axhline(hline[0], color=TEXT2, lw=0.8, ls="--")
        ax.text(len(values) - 0.5, hline[0], hline[1], ha="right", va="bottom", fontsize=8, color=TEXT2)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT)
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def grouped_bars(df: pd.DataFrame, path, title, ylabel, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(df) + 2), 4))
    n = df.shape[1]
    width = 0.8 / n
    x = np.arange(len(df))
    for j, col in enumerate(df.columns):
        xs = x - 0.4 + width * (j + 0.5)
        ax.bar(xs, df[col].values, width=width * 0.92, color=SERIES[j], label=col)
        for xi, v in zip(xs, df[col].values):
            ax.annotate(fmt.format(v), (xi, v), xytext=(0, 3 if v >= 0 else -11),
                        textcoords="offset points", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(x, df.index)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=min(n, 4))
    _save(fig, path)


def heatmap(df: pd.DataFrame, path, title, fmt="{:.2f}", xlabel="", ylabel="", cbar_label=""):
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 2.5, 0.7 * df.shape[0] + 1.6))
    im = ax.imshow(df.values, cmap=SEQ, aspect="auto")
    vmax = np.nanmax(df.values)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 * vmax else TEXT)
    ax.set_xticks(range(df.shape[1]), df.columns)
    ax.set_yticks(range(df.shape[0]), df.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    ax.set_title(title, loc="left", color=TEXT)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(cbar_label, color=TEXT2)
    cb.outline.set_visible(False)
    _save(fig, path)


def lines(df: pd.DataFrame, path, title, xlabel, ylabel, hline=0.0, fmt_x=None):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, col in enumerate(df.columns):
        ax.plot(df.index, df[col].values, color=SERIES[i], marker="o", ms=4, label=col)
    if hline is not None:
        ax.axhline(hline, color=TEXT2, lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT)
    if df.shape[1] > 1:
        ax.legend()
    _save(fig, path)
