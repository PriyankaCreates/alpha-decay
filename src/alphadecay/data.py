"""Data loading.

Sources (all free and public, no sign-in):

* Ken French Data Library: US factors (Mkt-RF, SMB, HML, RF), the momentum
  factor UMD, 12 industry portfolios. ``load_french()`` downloads the current
  files; if that fails it falls back to the snapshot (Jan 1949 - Mar 2017) that
  ships with the ``linearmodels`` package, which is what the committed results use.
* Yahoo Finance (via ``yfinance``): daily adjusted prices for a stock universe.
* Universes: S&P 500 (Wikipedia list) and NIFTY 500 (official NSE Indices CSV).
  Both are *today's* constituents, so stock-level backtests are survivorship
  biased. Supply a point-in-time membership file to remove that bias.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ALPHADECAY_DATA_DIR", ROOT / "data"))

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "factors": "F-F_Research_Data_Factors_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
    "industries12": "12_Industry_Portfolios_CSV.zip",
}
INDUSTRIES_12 = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
                 "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]
NIFTY500_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
]
UNIVERSE_URLS = {
    "nifty500": NIFTY500_URLS[0],
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
}


# --- Ken French -------------------------------------------------------------

def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse the *first* monthly block of a French data-library CSV.

    The files have free-text headers, then a header row starting with a comma,
    then rows ``YYYYMM, v1, v2, ...`` in percent, then a blank line before the
    annual block. Returns decimals indexed by month end.
    """
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith(",") and i + 1 < len(lines) and lines[i + 1].strip()[:6].isdigit():
            start = i
            break
    if start is None:
        raise ValueError("no monthly block found")
    header = [c.strip() for c in lines[start].split(",")]
    rows = []
    for ln in lines[start + 1:]:
        cells = [c.strip() for c in ln.split(",")]
        if not cells[0] or not cells[0].isdigit() or len(cells[0]) != 6:
            break
        rows.append(cells)
    df = pd.DataFrame(rows, columns=["yyyymm"] + header[1:])
    idx = pd.to_datetime(df.pop("yyyymm"), format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = idx
    df = df.mask(df <= -99.99)  # French's missing-value codes
    return df / 100.0


def _download_french(name: str, timeout: int = 30) -> pd.DataFrame:
    import urllib.request
    url = FRENCH_BASE + FRENCH_FILES[name]
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    text = z.read(z.namelist()[0]).decode("latin-1")
    return parse_french_csv(text)


def load_french_snapshot() -> pd.DataFrame:
    """Bundled snapshot from ``linearmodels`` (Jan 1949 - Mar 2017)."""
    from linearmodels.datasets import french
    df = french.load()
    idx = pd.to_datetime(df.pop("dates")) + pd.offsets.MonthEnd(0)
    df.index = pd.DatetimeIndex(idx, name="date")
    df = df.rename(columns={"MktRF": "Mkt-RF", "Mom": "UMD"})
    return df.astype(float)


def load_french(source: str = "auto") -> tuple[pd.DataFrame, str]:
    """US factors + UMD + 12 industries as one monthly frame.

    ``source``: "live" (download), "snapshot" (bundled) or "auto" (try live,
    fall back to the snapshot). Returns (frame, source_used).
    """
    if source in ("live", "auto"):
        try:
            f = _download_french("factors")
            m = _download_french("momentum")
            m.columns = ["UMD"]
            ind = _download_french("industries12")  # first block = value weighted
            df = pd.concat([f, m, ind[INDUSTRIES_12]], axis=1, join="inner")
            return df, "live"
        except Exception as exc:  # network blocked, format change, ...
            if source == "live":
                raise
            print(f"[data] live French download failed ({exc!r}); using bundled snapshot")
    return load_french_snapshot(), "snapshot"


# --- Stock universes and prices ----------------------------------------------

def fetch_universe(name: str) -> pd.DataFrame:
    """Download today's constituents. Returns columns: ticker (Yahoo format), name."""
    if name == "nifty500":
        import urllib.request
        df, last_exc = None, None
        for url in NIFTY500_URLS:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                raw = urllib.request.urlopen(req, timeout=30).read().decode()
                df = pd.read_csv(io.StringIO(raw))
                if len(df) >= 400 and "Symbol" in df:
                    break
                df = None
            except Exception as exc:  # try the next mirror
                last_exc = exc
        if df is None:
            snap = ROOT / "data" / "universes" / "snapshots" / "ind_nifty500list.csv"
            print(f"[data] NIFTY 500 list not reachable ({last_exc!r}); using committed snapshot")
            df = pd.read_csv(snap)
        return pd.DataFrame({"ticker": df["Symbol"].str.strip() + ".NS",
                             "name": df["Company Name"], "industry": df.get("Industry")})
    if name == "sp500":
        tables = pd.read_html(UNIVERSE_URLS[name], storage_options={"User-Agent": "Mozilla/5.0"})
        df = tables[0]
        return pd.DataFrame({"ticker": df["Symbol"].str.replace(".", "-", regex=False),
                             "name": df["Security"], "industry": df["GICS Sector"]})
    raise ValueError(name)


def universe_file(name: str) -> Path:
    return DATA_DIR / "universes" / f"{name}.csv"


def load_universe(name: str, refresh: bool = False) -> pd.DataFrame:
    path = universe_file(name)
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = fetch_universe(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def download_prices(tickers: list[str], start: str = "2000-01-01", batch: int = 100) -> dict:
    """Daily adjusted close and volume from Yahoo Finance. Returns {"close", "volume"}."""
    import yfinance as yf
    closes, vols = [], []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        d = yf.download(chunk, start=start, auto_adjust=True, progress=False, threads=True)
        if d.empty:
            continue
        c, v = d["Close"], d["Volume"]
        if isinstance(c, pd.Series):
            c, v = c.to_frame(chunk[0]), v.to_frame(chunk[0])
        closes.append(c)
        vols.append(v)
    if not closes:
        raise RuntimeError("no prices downloaded (is Yahoo Finance reachable?)")
    return {"close": pd.concat(closes, axis=1), "volume": pd.concat(vols, axis=1)}


def prices_path(market: str) -> Path:
    return DATA_DIR / "raw" / f"{market}_daily.parquet"


def load_prices(market: str, refresh: bool = False, start: str = "2000-01-01") -> dict:
    """Cached daily prices for ``market`` in {"us", "india"}.

    Looks for ``data/raw/<market>_daily.parquet`` (or ``.csv.gz``) first; otherwise
    downloads the universe and prices and caches them.
    """
    universe = {"us": "sp500", "india": "nifty500"}[market]
    pq = prices_path(market)
    csv = pq.with_suffix(".csv.gz")
    if not refresh:
        for p in (pq, csv):
            if p.exists():
                long = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, parse_dates=["date"])
                return _wide(long)
    tickers = load_universe(universe, refresh)["ticker"].tolist()
    data = download_prices(tickers, start=start)
    long = (pd.concat({"close": data["close"], "volume": data["volume"]}, axis=1)
            .stack(level=1, future_stack=True).rename_axis(["date", "ticker"]).reset_index())
    pq.parent.mkdir(parents=True, exist_ok=True)
    try:
        long.to_parquet(pq)
    except Exception:  # pyarrow not installed
        long.to_csv(csv, index=False)
    return data


def _wide(long: pd.DataFrame) -> dict:
    long = long.copy()
    long["date"] = pd.to_datetime(long["date"])
    close = long.pivot(index="date", columns="ticker", values="close").sort_index()
    vol = long.pivot(index="date", columns="ticker", values="volume").sort_index()
    return {"close": close, "volume": vol}


# --- Daily -> monthly, liquidity, circuits -----------------------------------

def monthly_returns(close: pd.DataFrame, min_days: int = 15) -> pd.DataFrame:
    """Month-end to month-end simple returns. A month needs ``min_days`` prices,
    otherwise it is NaN (stale or newly listed)."""
    close = close.sort_index()
    m_close = close.resample("ME").last()
    counts = close.resample("ME").count()
    r = m_close.pct_change(fill_method=None)
    return r.where(counts >= min_days)


def traded_value(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    return (close * volume).resample("ME").median()


def liquidity_buckets(close: pd.DataFrame, volume: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """Per month, terciles of trailing median daily traded value -> large/mid/small.
    Uses only past data (no look-ahead)."""
    tv = traded_value(close, volume).rolling(window, min_periods=3).median()
    pct = tv.rank(axis=1, pct=True)
    out = pd.DataFrame(np.where(pct > 2 / 3, "large", np.where(pct > 1 / 3, "mid", "small")),
                       index=tv.index, columns=tv.columns)
    return out.where(tv.notna())


def circuit_locked(close: pd.DataFrame, bands=(0.05, 0.10, 0.20), tol: float = 0.0005) -> pd.DataFrame:
    """Flag month-ends where a stock's last daily move sits exactly at an NSE price
    band (5/10/20%, within ``tol``), i.e. it probably closed locked at a circuit
    and could not be traded in size. Approximate: the true band is stock-specific
    and set by NSE, and adjusted closes blur the exact move. With daily high/low
    data, also require close == high (upper circuit) or close == low (lower)."""
    d = close.sort_index().pct_change(fill_method=None)
    last = d.resample("ME").last().abs()
    locked = np.zeros(last.shape, bool)
    for b in bands:
        locked |= (last.values >= b - tol) & (last.values <= b + tol)
    return pd.DataFrame(locked, index=last.index, columns=last.columns)
