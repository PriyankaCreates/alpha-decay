"""Download daily prices for the stock-level runs (US and India).

    python scripts/download_data.py --market india
    python scripts/download_data.py --market us
    python scripts/download_data.py --market both

Saves to $ALPHADECAY_DATA_DIR/raw/<market>_daily.parquet (default ./data). Raw
prices are not committed: Yahoo Finance data is for personal use.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from alphadecay import data as D

BENCHMARKS = {"us": ["^GSPC"], "india": ["^NSEI", "^CRSLDX"]}


def universe_tickers(market: str) -> tuple[list[str], str]:
    if market == "india":
        local = D.DATA_DIR / "universes" / "ind_nifty500list.csv"
        if local.exists():
            df = pd.read_csv(local)
            return (df["Symbol"].str.strip() + ".NS").tolist(), "NIFTY 500 (NSE list, local copy)"
        return D.load_universe("nifty500")["ticker"].tolist(), "NIFTY 500 (NSE list)"
    try:
        return D.load_universe("sp500")["ticker"].tolist(), "S&P 500 (Wikipedia list)"
    except Exception as exc:
        print(f"[us] S&P 500 list unavailable ({exc!r}); using the curated large-cap fallback")
        txt = (D.ROOT / "data" / "universes" / "us_largecap.txt").read_text()
        tickers = [t for ln in txt.splitlines() if not ln.startswith("#") for t in ln.split()]
        return sorted(set(tickers)), "US large caps (curated fallback list)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["us", "india", "both"], default="both")
    ap.add_argument("--start", default="2000-01-01")
    a = ap.parse_args()
    for m in (["us", "india"] if a.market == "both" else [a.market]):
        tickers, label = universe_tickers(m)
        print(f"[{m}] {label}: {len(tickers)} tickers, from {a.start}")
        px = D.download_prices(tickers + BENCHMARKS[m], start=a.start)
        long = (pd.concat({"close": px["close"], "volume": px["volume"]}, axis=1)
                .stack(level=1, future_stack=True).rename_axis(["date", "ticker"]).reset_index()
                .dropna(subset=["close"]))
        out = D.prices_path(m)
        out.parent.mkdir(parents=True, exist_ok=True)
        long.to_parquet(out)
        got = long["ticker"].nunique()
        print(f"[{m}] saved {len(long):,} rows, {got} tickers -> {out}")
        (out.parent / f"{m}_universe_label.txt").write_text(label + "\n")


if __name__ == "__main__":
    main()
