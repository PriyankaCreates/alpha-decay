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


def universe_tickers(market: str, us_universe: str = "curated") -> tuple[list[str], str]:
    if market == "india":
        df = D.fetch_universe("nifty500")
        path = D.universe_file("nifty500")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df["ticker"].tolist(), "NIFTY 500 (NSE list)"
    if us_universe == "sp500":
        try:
            return D.load_universe("sp500", refresh=True)["ticker"].tolist(), "S&P 500 (Wikipedia list)"
        except Exception as exc:
            print(f"[us] S&P 500 list unavailable ({exc!r}); using the curated large-cap list")
    txt = (D.ROOT / "data" / "universes" / "us_largecap.txt").read_text()
    tickers = [t for ln in txt.splitlines() if not ln.startswith("#") for t in ln.split()]
    return sorted(set(tickers)), "US large caps (curated list)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["us", "india", "both"], default="both")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--us-universe", choices=["curated", "sp500"], default="curated",
                    help="curated keeps results comparable with the write-up")
    ap.add_argument("--min-coverage", type=float, default=0.8,
                    help="fail (and write nothing) if fewer than this share of tickers download")
    a = ap.parse_args()
    for m in (["us", "india"] if a.market == "both" else [a.market]):
        tickers, label = universe_tickers(m, a.us_universe)
        print(f"[{m}] {label}: {len(tickers)} tickers, from {a.start}")
        px = D.download_prices(tickers + BENCHMARKS[m], start=a.start)
        long = (pd.concat({"close": px["close"], "volume": px["volume"]}, axis=1)
                .stack(level=1, future_stack=True).rename_axis(["date", "ticker"]).reset_index()
                .dropna(subset=["close"]))
        got = long["ticker"].nunique()
        if got < a.min_coverage * len(tickers):
            raise SystemExit(f"[{m}] only {got} of {len(tickers)} tickers downloaded; not saving")
        last = pd.to_datetime(long["date"]).max()
        if (pd.Timestamp.today() - last).days > 10:
            raise SystemExit(f"[{m}] newest price is {last:%Y-%m-%d}; data looks stale, not saving")
        out = D.prices_path(m)
        out.parent.mkdir(parents=True, exist_ok=True)
        long.to_parquet(out)
        got = long["ticker"].nunique()
        print(f"[{m}] saved {len(long):,} rows, {got} tickers -> {out}")
        (out.parent / f"{m}_universe_label.txt").write_text(label + "\n")


if __name__ == "__main__":
    main()
