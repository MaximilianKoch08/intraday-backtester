"""Download 15-minute bars from the Alpaca market-data API.

    python -m backtester.download --tickers SPY AAPL MSFT --years 5 --feed sip

`--feed iex` uses only the IEX exchange (a small share of US volume).
`--feed sip` uses the consolidated tape from all US exchanges. Alpaca allows SIP
history without a paid plan as long as the requested end time is at least
15 minutes in the past, which is always true here.

Keys are read from the environment variables ALPACA_KEY_ID and ALPACA_SECRET_KEY.
Files are written as  TICKER_15m_START_END.csv  with columns t, Open, High, Low, Close, Volume,
which is the format `backtester.data` reads.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"


def fetch_bars(
    symbol: str,
    start: datetime,
    end: datetime,
    feed: str = "sip",
    adjustment: str = "split",
    session: requests.Session | None = None,
    key_id: str | None = None,
    secret: str | None = None,
    pause: float = 0.35,
) -> pd.DataFrame:
    """All 15-minute bars for one symbol between start and end, following pagination."""
    session = session or requests.Session()
    headers = {
        "APCA-API-KEY-ID": key_id or os.environ.get("ALPACA_KEY_ID", ""),
        "APCA-API-SECRET-KEY": secret or os.environ.get("ALPACA_SECRET_KEY", ""),
    }
    params = {
        "timeframe": "15Min",
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": feed,
        "adjustment": adjustment,
        "limit": 10000,
        "sort": "asc",
    }
    rows, token = [], None
    while True:
        if token:
            params["page_token"] = token
        resp = session.get(BASE_URL.format(symbol=symbol), headers=headers, params=params, timeout=30)
        if resp.status_code == 429:  # rate limited: wait and retry the same page
            time.sleep(5)
            continue
        resp.raise_for_status()
        payload = resp.json()
        rows.extend(payload.get("bars") or [])
        token = payload.get("next_page_token")
        if not token:
            break
        time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=["t", "Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows).rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df["t"] = pd.to_datetime(df["t"], utc=True)
    return df[["t", "Open", "High", "Low", "Close", "Volume"]].drop_duplicates("t").sort_values("t")


def save_bars(df: pd.DataFrame, symbol: str, folder: str | Path) -> Path:
    """Write bars in the TICKER_15m_START_END.csv format."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start, end = df["t"].min(), df["t"].max()
    path = folder / f"{symbol}_15m_{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv"
    out = df.copy()
    out["t"] = out["t"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    out.to_csv(path, index=False)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--years", type=float, default=5.0)
    ap.add_argument("--feed", choices=["iex", "sip"], default="sip")
    ap.add_argument("--out", default="stock_data")
    args = ap.parse_args(argv)

    if not os.environ.get("ALPACA_KEY_ID") or not os.environ.get("ALPACA_SECRET_KEY"):
        raise SystemExit("Set ALPACA_KEY_ID and ALPACA_SECRET_KEY first (see .env.example).")
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    start = end - timedelta(days=round(365.25 * args.years))
    for symbol in args.tickers:
        df = fetch_bars(symbol.upper(), start, end, feed=args.feed)
        if df.empty:
            print(f"{symbol}: no bars returned")
            continue
        print(f"{symbol}: {len(df):,} bars -> {save_bars(df, symbol.upper(), args.out)}")


if __name__ == "__main__":
    main()
