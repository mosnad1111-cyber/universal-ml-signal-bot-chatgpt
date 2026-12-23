"""Research-only market data adapters. Never imported by production runtime."""
from __future__ import annotations
import pandas as pd
import numpy as np
import market


def _normalise_duka_side(raw: pd.DataFrame, side_name: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise RuntimeError(f"Dukascopy returned empty {side_name} data")
    x = raw.copy()
    x.columns = [str(c).strip().lower() for c in x.columns]
    if "timestamp" in x.columns:
        x.index = pd.to_datetime(x.pop("timestamp"), utc=True, errors="coerce")
    elif "time" in x.columns:
        x.index = pd.to_datetime(x.pop("time"), utc=True, errors="coerce")
    else:
        x.index = pd.to_datetime(x.index, utc=True, errors="coerce")
    rename = {k: v for k, v in {
        "open":"Open", "high":"High", "low":"Low", "close":"Close",
        "volume":"Volume", "vol":"Volume"
    }.items() if k in x.columns}
    x = x.rename(columns=rename)
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(x.columns):
        raise RuntimeError(f"Dukascopy {side_name} missing OHLC fields: {list(x.columns)}")
    keep = required + (["Volume"] if "Volume" in x.columns else [])
    x = x[keep].apply(pd.to_numeric, errors="coerce")
    x = x[~x.index.isna()].dropna(subset=required)
    x = x[~x.index.duplicated(keep="last")].sort_index()
    return x.add_prefix(side_name + "_")


def fetch_gold_bid_ask(timeframe: str, bars: int) -> pd.DataFrame:
    """Fetch aligned Dukascopy BID and ASK OHLC; never synthesize missing ASK."""
    if market._duka is None:
        raise RuntimeError(f"Dukascopy unavailable: {market._DUKA_IMPORT_ERROR}")
    instrument, interval, bid_side = market._dukascopy_interval(timeframe)
    ask_side = getattr(market._duka, "OFFER_SIDE_ASK", None)
    if ask_side is None:
        raise RuntimeError("Dukascopy ASK side is unavailable; refusing BID-only execution labels")
    seconds = {"5m":300, "15m":900, "1h":3600}[timeframe]
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(seconds=seconds * int(bars) * 1.15) - pd.Timedelta(days=2)
    cursor = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    bid_parts, ask_parts = [], []
    while cursor < end:
        next_month = cursor + pd.DateOffset(months=1)
        left, right = max(start, cursor), min(end, next_month)
        if right > left:
            bid = market._duka.fetch(instrument, interval, bid_side, left.to_pydatetime(), right.to_pydatetime())
            ask = market._duka.fetch(instrument, interval, ask_side, left.to_pydatetime(), right.to_pydatetime())
            if bid is not None and not bid.empty: bid_parts.append(_normalise_duka_side(bid, "bid"))
            if ask is not None and not ask.empty: ask_parts.append(_normalise_duka_side(ask, "ask"))
        cursor = next_month
    if not bid_parts or not ask_parts:
        raise RuntimeError("Dukascopy did not return both BID and ASK histories")
    bid = pd.concat(bid_parts).loc[lambda z: ~z.index.duplicated(keep="last")].sort_index()
    ask = pd.concat(ask_parts).loc[lambda z: ~z.index.duplicated(keep="last")].sort_index()
    x = bid.join(ask, how="inner").dropna(subset=["bid_Open","bid_High","bid_Low","bid_Close","ask_Open","ask_High","ask_Low","ask_Close"])
    x = x.tail(int(bars))
    if len(x) < min(1000, int(bars) // 2):
        raise RuntimeError(f"Too few aligned BID/ASK bars: {len(x)}")
    # Mid-price bars are used only for signal features; execution labels use the
    # correct side: BUY entry on ASK, BUY exits on BID; SELL entry on BID, exits on ASK.
    for field in ("Open","High","Low","Close"):
        x[field] = (x["bid_"+field] + x["ask_"+field]) / 2.0
    if "bid_Volume" in x:
        x["Volume"] = x["bid_Volume"]
        x.attrs["volume_semantics"] = "Dukascopy BID-side reported volume; verify provider definition"
    else:
        x["Volume"] = np.nan
        x.attrs["volume_semantics"] = "unavailable; vol_ratio excluded from model features"
    x["spread_close"] = x["ask_Close"] - x["bid_Close"]
    x["spread_open"] = x["ask_Open"] - x["bid_Open"]
    x["market_data_source"] = "Dukascopy aligned BID+ASK XAU/USD"
    return x


def fetch_research_data(asset: str, timeframe: str, bars: int) -> pd.DataFrame:
    if asset == "GOLD":
        return fetch_gold_bid_ask(timeframe, bars)
    if asset == "BTC":
        x = market.fetch("BINANCE:BTCUSDT", timeframe, period=bars).copy()
        # Binance klines volume is real base-asset volume. Historical OHLC klines
        # do not provide historical best bid/ask; do not pretend spread is known.
        x["bid_Open"] = x["Open"]; x["bid_High"] = x["High"]
        x["bid_Low"] = x["Low"]; x["bid_Close"] = x["Close"]
        x["ask_Open"] = np.nan; x["ask_High"] = np.nan
        x["ask_Low"] = np.nan; x["ask_Close"] = np.nan
        x["spread_close"] = np.nan
        x.attrs["market_data_source"] = x.attrs.get("market_data_source", "Binance Spot klines")
        x.attrs["volume_semantics"] = "Binance base-asset traded volume"
        x.attrs["spread_semantics"] = "historical best bid/ask unavailable from klines"
        return x
    raise ValueError(f"Unsupported asset: {asset}")
