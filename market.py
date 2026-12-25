import os
import time
import warnings
import threading
import numpy as np
import pandas as pd
try:
    import requests
except ImportError:  # Keep feature/backtest tests importable in minimal test environments.
    requests = None

warnings.filterwarnings('ignore')

# Instruments are selected by their TradingView symbol (e.g. TVC:GOLD, BINANCE:BTCUSDT).
from config import ASSETS
try:
    import dukascopy_python as _duka
    from dukascopy_python import instruments as _duka_instruments
    _DUKA_IMPORT_ERROR = None
except Exception as exc:
    _duka = None
    _duka_instruments = None
    _DUKA_IMPORT_ERROR = exc
try:
    from tvDatafeed import TvDatafeed, Interval
except Exception as exc:
    TvDatafeed = None
    Interval = None
    _TV_IMPORT_ERROR = exc
else:
    _TV_IMPORT_ERROR = None

PERIODS = {'5m': 5000, '15m': 5000, '1h': 5000}
FALLBACK_BARS = (5000, 2500, 1200, 600)
INTERVALS = {'5m': 'in_5_minute', '15m': 'in_15_minute', '1h': 'in_1_hour'}

_tv = None
_tv_lock = threading.RLock()
_cache = {}
_gold_cache = {}
_cache_lock = threading.RLock()
CACHE_SECONDS = 30


def _get_tv():
    global _tv
    if TvDatafeed is None:
        raise RuntimeError(f'مكتبة TradingView غير متاحة: {_TV_IMPORT_ERROR}. تحقق من requirements.txt ثم أعد النشر.')
    with _tv_lock:
        if _tv is None:
            username = os.getenv('TV_USERNAME', '').strip()
            password = os.getenv('TV_PASSWORD', '').strip()
            if username and password:
                _tv = TvDatafeed(username=username, password=password)
                print('[market] TradingView client initialized with configured credentials', flush=True)
            else:
                _tv = TvDatafeed()
                print('[market] WARNING: TV_USERNAME/TV_PASSWORD are not configured; using anonymous TradingView access', flush=True)
        return _tv


def _normalize_tv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise RuntimeError('TradingView أعاد بيانات فارغة للرمز المطلوب.')
    x = df.copy().rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})
    required = ['Open','High','Low','Close']
    missing = [c for c in required if c not in x.columns]
    if missing:
        raise RuntimeError(f'بيانات TradingView ناقصة: {", ".join(missing)}')
    if 'Volume' not in x.columns:
        x['Volume'] = 0.0
    x = x[required + ['Volume']].copy()
    for c in x.columns:
        x[c] = pd.to_numeric(x[c], errors='coerce')
    x = x.dropna(subset=required)
    x = x[~x.index.duplicated(keep='last')].sort_index()
    x.index = pd.to_datetime(x.index, utc=True)
    if len(x) < 250:
        raise RuntimeError(f'TradingView أعاد {len(x)} شمعة فقط؛ يلزم 250 على الأقل.')
    return x


def _is_connection_error(exc: Exception) -> bool:
    text = f'{type(exc).__name__}: {exc}'.lower()
    return any(m in text for m in ('websocket','connection to remote host was lost','connection closed','connection reset','broken pipe','timed out','timeout','remote host'))


def _bar_sizes(preferred: int):
    sizes = [preferred]
    for n in FALLBACK_BARS:
        if n < preferred and n not in sizes:
            sizes.append(n)
    return sizes



def _fetch_binance_rest(timeframe: str, requested_bars: int) -> pd.DataFrame:
    """Fetch BTC/USDT klines from Binance public market-data endpoints with pagination."""
    if requests is None:
        raise RuntimeError("The requests package is required for Binance REST data.")
    asset = next((a for a in ASSETS.values() if a['symbol'] == 'BINANCE:BTCUSDT'), None)
    if asset is None:
        raise RuntimeError('إعداد BTC/USDT غير موجود.')
    interval = {'5m': '5m', '15m': '15m', '1h': '1h'}[timeframe]
    remaining = max(250, int(requested_bars))
    end_time = None
    pages = []
    endpoints = (
        'https://data-api.binance.vision/api/v3/klines',
        'https://api.binance.com/api/v3/klines',
        'https://api1.binance.com/api/v3/klines',
    )
    page_count = 0
    while remaining > 0:
        limit = min(1000, remaining)
        params = {'symbol': asset['ticker'], 'interval': interval, 'limit': limit}
        if end_time is not None:
            params['endTime'] = end_time
        batch = None
        endpoint_errors = []
        for endpoint in endpoints:
            try:
                response = requests.get(
                    endpoint, params=params, timeout=(5, 15),
                    headers={'User-Agent': 'universal-ml-signal-bot/1.1'},
                )
                response.raise_for_status()
                candidate = response.json()
                if not isinstance(candidate, list):
                    raise RuntimeError(f'استجابة Binance غير متوقعة من {endpoint}')
                if candidate:
                    batch = candidate
                    break
            except Exception as exc:
                endpoint_errors.append(f'{endpoint}: {type(exc).__name__}: {exc}')
        if batch is None:
            raise RuntimeError('تعذر جلب صفحة تاريخية من جميع واجهات Binance: ' + ' | '.join(endpoint_errors))
        pages.extend(batch)
        page_count += 1
        remaining -= len(batch)
        oldest_open = int(batch[0][0])
        if len(batch) < limit or oldest_open <= 0:
            break
        end_time = oldest_open - 1
    if len(pages) < 250:
        raise RuntimeError(f'Binance REST أعاد {len(pages)} شمعة فقط عبر {page_count} صفحات.')
    frame = pd.DataFrame(pages, columns=[
        'open_time','Open','High','Low','Close','Volume','close_time',
        'quote_volume','trades','taker_buy_base','taker_buy_quote','ignore'
    ])
    frame = frame.drop_duplicates(subset=['open_time'], keep='last').sort_values('open_time')
    frame.index = pd.to_datetime(frame.pop('open_time'), unit='ms', utc=True)
    frame = frame.rename(columns={
        'quote_volume': 'quote_volume',
        'trades': 'trade_count',
        'taker_buy_base': 'taker_buy_base_volume',
        'taker_buy_quote': 'taker_buy_quote_volume',
    })
    numeric = [
        'Open', 'High', 'Low', 'Close', 'Volume', 'quote_volume',
        'trade_count', 'taker_buy_base_volume', 'taker_buy_quote_volume'
    ]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors='coerce')
    frame = frame.dropna(subset=numeric)
    frame = frame[frame['Volume'] > 0].copy()
    frame['taker_buy_ratio'] = (
        frame['taker_buy_base_volume'] / frame['Volume']
    ).clip(lower=0.0, upper=1.0)
    frame = frame.tail(requested_bars)
    if len(frame) < 250:
        raise RuntimeError(f'Binance REST: عدد الشموع الصالحة {len(frame)} أقل من 250.')
    print(f'[market] Binance REST BTC {timeframe}: requested={requested_bars}, received={len(frame)}, pages={page_count}, first={frame.index[0].isoformat()}, last={frame.index[-1].isoformat()}')
    if len(frame) < requested_bars:
        print(f'[market] WARNING BTC history partial on Binance REST: requested={requested_bars}, received={len(frame)}')
    return frame



def _normalize_dukascopy_gold(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize Dukascopy BID candles while preserving the model's neutral volume proxy."""
    if raw is None or raw.empty:
        raise RuntimeError('Dukascopy أعاد بيانات ذهب فارغة.')

    frame = raw.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if 'timestamp' in frame.columns:
        frame['timestamp'] = pd.to_datetime(frame['timestamp'], utc=True, errors='coerce')
        frame = frame.set_index('timestamp')
    elif 'time' in frame.columns:
        frame['time'] = pd.to_datetime(frame['time'], utc=True, errors='coerce')
        frame = frame.set_index('time')
    else:
        frame.index = pd.to_datetime(frame.index, utc=True, errors='coerce')

    required = ['open', 'high', 'low', 'close']
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise RuntimeError('Dukascopy response is missing OHLC columns: ' + ', '.join(missing))

    frame = frame.rename(columns={
        'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'
    })
    for column in ['Open', 'High', 'Low', 'Close']:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame = frame.dropna(subset=['Open', 'High', 'Low', 'Close'])
    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep='last')].sort_index()

    # Keep the established feature semantics unchanged. Dukascopy tick volume is
    # intentionally NOT substituted for the previous neutral constant proxy.
    frame['Volume'] = 1.0
    frame = frame[['Open', 'High', 'Low', 'Close', 'Volume']]
    # Monthly chunks can legitimately contain fewer than 250 bars (especially 1h).
    # Validate the combined history after all chunks have been merged instead.
    return frame


def _dukascopy_interval(timeframe: str, offer_side: str = 'BID'):
    if _duka is None or _duka_instruments is None:
        raise RuntimeError(
            f'مكتبة Dukascopy غير متاحة: {_DUKA_IMPORT_ERROR}. '
            'تحقق من تثبيت dukascopy-python==4.0.1.'
        )
    instrument = getattr(_duka_instruments, 'INSTRUMENT_FX_METALS_XAU_USD', None)
    if instrument is None:
        raise RuntimeError('مكتبة Dukascopy لا تحتوي على رمز XAU/USD المطلوب.')
    interval_name = {'5m': 'INTERVAL_MIN_5', '15m': 'INTERVAL_MIN_15', '1h': 'INTERVAL_HOUR_1'}[timeframe]
    interval = getattr(_duka, interval_name, None)
    if interval is None:
        raise RuntimeError(f'فريم Dukascopy غير متاح في المكتبة: {timeframe}')
    side_name = 'OFFER_SIDE_' + str(offer_side).upper()
    side = getattr(_duka, side_name, None)
    if side is None:
        raise RuntimeError(f'مكتبة Dukascopy لا توفر تسعير {offer_side} المطلوب.')
    return instrument, interval, side


def _fetch_dukascopy_range(
    timeframe: str, start: pd.Timestamp, end: pd.Timestamp, offer_side: str = 'BID'
) -> pd.DataFrame:
    """Fetch a UTC range in monthly chunks for one explicit Dukascopy quote side."""
    instrument, interval, side = _dukascopy_interval(timeframe, offer_side)
    chunks = []
    cursor = pd.Timestamp(start).tz_convert('UTC').replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = pd.Timestamp(end).tz_convert('UTC')

    while cursor < end:
        next_month = cursor + pd.DateOffset(months=1)
        chunk_start = max(pd.Timestamp(start), cursor)
        chunk_end = min(end, next_month)
        if chunk_end <= chunk_start:
            cursor = next_month
            continue

        last_error = None
        for attempt in range(3):
            try:
                raw = _duka.fetch(
                    instrument, interval, side,
                    chunk_start.to_pydatetime(), chunk_end.to_pydatetime()
                )
                if raw is not None and not raw.empty:
                    chunks.append(_normalize_dukascopy_gold(raw))
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (2 ** attempt))
        if last_error is not None:
            raise RuntimeError(
                f'Dukascopy XAU/USD {timeframe} failed for '
                f'{chunk_start.isoformat()}..{chunk_end.isoformat()}: '
                f'{type(last_error).__name__}: {last_error}'
            ) from last_error
        cursor = next_month
        if cursor < end:
            time.sleep(0.25)

    if not chunks:
        raise RuntimeError(f'Dukascopy لم يُرجع شموع XAU/USD للفريم {timeframe}.')
    merged = pd.concat(chunks)
    merged = merged[~merged.index.duplicated(keep='last')].sort_index()
    # This helper is also used for short rolling refresh windows. The caller
    # validates the full merged history, not this small incremental slice.
    return merged


def _fetch_dukascopy_gold_sides(timeframe: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Return BID OHLC plus a timestamp-aligned historical ASK-BID close-spread proxy.

    BID remains the strategy price series for exact signal-price parity. The
    spread field is added only when ASK candles are available for every BID
    timestamp; no current spread or synthetic fill is substituted.
    """
    bid = _fetch_dukascopy_range(timeframe, start, end, offer_side='BID')
    try:
        ask = _fetch_dukascopy_range(timeframe, start, end, offer_side='ASK')
        ask_close = ask['Close'].reindex(bid.index)
        spread = (ask_close - bid['Close']).where(ask_close > bid['Close'])
        if spread.isna().any() or not np.isfinite(spread.to_numpy(dtype=float)).all():
            raise RuntimeError('ASK history does not fully align with BID candle timestamps')
        bid['SpreadClose'] = spread.astype(float)
        bid.attrs['bid_ask_history'] = 'Dukascopy historical BID+ASK candles'
        bid.attrs['spread_semantics'] = 'same-candle close ASK minus BID; OHLC proxy, not tick-synchronous spread'
    except Exception as exc:
        # Keep valid BID data available to the original strategy, but do not
        # fabricate an ASK or spread value for the candidate model.
        bid.attrs['bid_ask_history'] = 'unavailable'
        bid.attrs['spread_error'] = f'{type(exc).__name__}: {exc}'
        print(f'[market] WARNING Dukascopy ASK history unavailable for {timeframe}: {type(exc).__name__}: {exc}', flush=True)
    return bid


def _fetch_dukascopy_gold(timeframe: str, requested_bars: int) -> pd.DataFrame:
    """Load historical XAU/USD BID candles and aligned ASK spread history when available."""
    now = pd.Timestamp.now(tz='UTC')
    key = (timeframe, int(requested_bars))
    with _cache_lock:
        cached = _gold_cache.get(key)

    if cached is None:
        seconds_per_bar = {'5m': 300, '15m': 900, '1h': 3600}[timeframe]
        history_start = now - pd.Timedelta(seconds=seconds_per_bar * max(250, requested_bars) * 1.08)
        history_start -= pd.Timedelta(days=2)
        frame = _fetch_dukascopy_gold_sides(timeframe, history_start, now)
        frame = frame.tail(requested_bars)
        if len(frame) < 250:
            raise RuntimeError(f'Dukascopy XAU/USD {timeframe}: التاريخ المتاح {len(frame)} شمعة فقط.')
        with _cache_lock:
            _gold_cache[key] = (time.time(), frame.copy())
        print(
            f'[market] Dukascopy Gold XAU/USD {timeframe}: initial_history={len(frame)}, '
            f'first={frame.index[0].isoformat()}, last={frame.index[-1].isoformat()}',
            flush=True,
        )
        return frame

    refreshed_at, old_frame = cached
    if time.time() - refreshed_at < 45:
        return old_frame.copy()

    # Only re-download the recent window; keep the large historical training set in memory.
    recent_start = now - pd.Timedelta(days=3)
    recent = _fetch_dukascopy_gold_sides(timeframe, recent_start, now)
    frame = pd.concat([old_frame, recent])
    frame = frame[~frame.index.duplicated(keep='last')].sort_index().tail(requested_bars)
    # If ASK was missing on the refresh, drop the optional spread series rather
    # than leaving NaNs that could either break feature assembly or look like
    # zero spread after a later fill.
    if 'SpreadClose' in frame.columns and frame['SpreadClose'].isna().any():
        frame = frame.drop(columns=['SpreadClose'])
    if len(frame) < 250:
        raise RuntimeError(f'Dukascopy XAU/USD {timeframe}: بعد التحديث بقيت {len(frame)} شمعة فقط.')
    with _cache_lock:
        _gold_cache[key] = (time.time(), frame.copy())
    print(
        f'[market] Dukascopy Gold XAU/USD {timeframe}: refreshed={len(recent)}, '
        f'total={len(frame)}, latest={frame.index[-1].isoformat()}',
        flush=True,
    )
    return frame


def fetch(symbol: str, timeframe: str, period=None) -> pd.DataFrame:
    if timeframe not in INTERVALS:
        raise RuntimeError(f'فريم غير مدعوم: {timeframe}')
    requested_bars = int(period or PERIODS[timeframe])
    # The requested history is part of the cache key. Previously, a cached 5000-bar
    # live result could silently satisfy a 15000-bar backtest request.
    cache_key = (symbol, timeframe, requested_bars)
    now = time.time()
    with _cache_lock:
        item = _cache.get(cache_key)
        if item and now - item[0] < CACHE_SECONDS:
            return item[1].copy()

    # Gold uses Dukascopy XAU/USD BID candles only; failures never fall back to another venue.
    if symbol == 'TVC:GOLD':
        df = _fetch_dukascopy_gold(timeframe, requested_bars)
        df.attrs['market_data_source'] = 'Dukascopy XAU/USD BID historical OHLC'
        if 'SpreadClose' in df.columns:
            df.attrs['market_data_source'] = 'Dukascopy XAU/USD BID+ASK historical OHLC'
            df.attrs['market_data_warning'] = (
                'SpreadClose is matched-timeframe ASK close minus BID close; '
                'it is an OHLC proxy, not tick-synchronous spread. Volume remains a neutral proxy.'
            )
        else:
            df.attrs['market_data_warning'] = (
                'Historical ASK candles unavailable/alignment incomplete; spread fields omitted. '
                'Volume is a neutral proxy, not traded volume.'
            )
        with _cache_lock:
            _cache[cache_key] = (time.time(), df.copy())
        return df

    # BTC's Binance REST endpoint is the primary source: unlike the anonymous
    # TradingView WebSocket it does not depend on a long-lived socket, and keeps
    # market scans from blocking for repeated WebSocket reconnect delays.
    if symbol == 'BINANCE:BTCUSDT':
        try:
            df = _fetch_binance_rest(timeframe, requested_bars)
            df.attrs['market_data_source'] = 'Binance Spot REST BTC/USDT historical klines'
            df.attrs['market_data_warning'] = (
                'Includes quote volume, trade count, taker-buy base/quote volume and taker-buy ratio.'
            )
            with _cache_lock:
                _cache[cache_key] = (time.time(), df.copy())
            return df
        except Exception as exc:
            rest_error = f'Binance REST primary: {type(exc).__name__}: {exc}'
    else:
        rest_error = None

    errors = []
    with _tv_lock:
        for size_index, n_bars in enumerate(_bar_sizes(requested_bars)):
            connection_failure = False
            for attempt in range(3):
                try:
                    tv = _get_tv()
                    interval = getattr(Interval, INTERVALS[timeframe])
                    asset = next((a for a in ASSETS.values() if a['symbol'] == symbol), None)
                    if asset is None:
                        raise RuntimeError(f'رمز سوق غير مدعوم: {symbol}')
                    raw = tv.get_hist(symbol=asset['ticker'], exchange=asset['exchange'], interval=interval, n_bars=n_bars, extended_session=True)
                    df = _normalize_tv(raw)
                    if symbol == 'BINANCE:BTCUSDT' and rest_error:
                        df.attrs['market_data_source'] = 'TradingView historical BTC/USDT OHLC (Binance REST fallback)'
                        df.attrs['market_data_warning'] = 'Volume semantics follow TradingView response; source fallback recorded.'
                    else:
                        df.attrs['market_data_source'] = f'TradingView historical OHLC: {symbol}'
                        df.attrs['market_data_warning'] = 'Provider-reported volume; verify venue semantics before using volume metrics.'
                    with _cache_lock:
                        _cache[cache_key] = (time.time(), df.copy())
                    return df
                except Exception as exc:
                    errors.append(f'{timeframe}/{n_bars} محاولة {attempt + 1}: {type(exc).__name__}: {exc}')
                    is_connection_error = _is_connection_error(exc)
                    connection_failure = connection_failure or is_connection_error
                    global _tv
                    _tv = None
                    if attempt < 2:
                        delay = min(12.0, 2.5 * (2 ** attempt))
                        if not is_connection_error:
                            delay = min(delay, 4.0)
                        time.sleep(delay)
            # Smaller history windows can help with TradingView's bar limits,
            # but cannot repair a broken socket. Stop instead of repeating the
            # same failed connection across every fallback size.
            if connection_failure:
                break
            if size_index < len(_bar_sizes(requested_bars)) - 1:
                time.sleep(2.0)
    if rest_error:
        errors.append(rest_error)
    raise RuntimeError(f'تعذر جلب بيانات السوق {symbol} بعد إعادة المحاولة. ' + ' | '.join(errors))


def _rsi(close, n=14):
    delta = close.diff(); up = delta.clip(lower=0); down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1/n, adjust=False).mean(); avg_down = down.ewm(alpha=1/n, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df, n=14):
    prev = df['Close'].shift(1)
    tr = pd.concat([df['High']-df['Low'], (df['High']-prev).abs(), (df['Low']-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    x=df.copy(); c,h,l=x['Close'],x['High'],x['Low']
    for n in (9,20,50,200): x[f'ema{n}']=c.ewm(span=n,adjust=False).mean()
    x['atr']=_atr(x); x['atr_pct']=x['atr']/c; x['rsi']=_rsi(c)
    ema12=c.ewm(span=12,adjust=False).mean(); ema26=c.ewm(span=26,adjust=False).mean()
    x['macd']=ema12-ema26; x['macd_signal']=x['macd'].ewm(span=9,adjust=False).mean(); x['macd_hist']=x['macd']-x['macd_signal']
    x['ret1']=c.pct_change(1); x['ret3']=c.pct_change(3); x['ret6']=c.pct_change(6); x['range']=(h-l)/c; x['body']=(c-x['Open'])/x['Open']
    x['upper_wick']=(h-pd.concat([x['Open'],c],axis=1).max(axis=1))/c; x['lower_wick']=(pd.concat([x['Open'],c],axis=1).min(axis=1)-l)/c
    x['vol_ma20']=x['Volume'].rolling(20).mean(); x['vol_ratio']=x['Volume']/x['vol_ma20'].replace(0,np.nan)
    # Optional market-microstructure features are created only from actual
    # provider fields. Missing sources stay absent rather than being zero-filled.
    if 'taker_buy_ratio' in x.columns:
        x['taker_buy_imbalance'] = 2.0 * pd.to_numeric(x['taker_buy_ratio'], errors='coerce') - 1.0
    if 'trade_count' in x.columns:
        x['trade_count_log'] = np.log1p(pd.to_numeric(x['trade_count'], errors='coerce').clip(lower=0))
    if 'quote_volume' in x.columns:
        x['quote_volume_log'] = np.log1p(pd.to_numeric(x['quote_volume'], errors='coerce').clip(lower=0))
    if 'SpreadClose' in x.columns:
        x['spread_atr'] = pd.to_numeric(x['SpreadClose'], errors='coerce') / x['atr'].replace(0, np.nan)
    x['high20']=h.rolling(20).max().shift(1); x['low20']=l.rolling(20).min().shift(1); x['high50']=h.rolling(50).max().shift(1); x['low50']=l.rolling(50).min().shift(1)
    x['dist_ema20']=(c-x['ema20'])/x['atr'].replace(0,np.nan); x['dist_ema50']=(c-x['ema50'])/x['atr'].replace(0,np.nan); x['dist_ema200']=(c-x['ema200'])/x['atr'].replace(0,np.nan)
    x['atr_rank']=x['atr_pct'].rolling(100).rank(pct=True); x['trend_strength']=(x['ema20']-x['ema50'])/x['atr'].replace(0,np.nan)
    x['breakout_up']=(c>x['high20']).astype(float); x['breakout_dn']=(c<x['low20']).astype(float); x['dist_high20_atr']=(x['high20']-c)/x['atr'].replace(0,np.nan); x['dist_low20_atr']=(c-x['low20'])/x['atr'].replace(0,np.nan)
    return x.replace([np.inf,-np.inf],np.nan)


def confirmed_pivots(df: pd.DataFrame, length=5):
    highs=[]; lows=[]; h,l=df['High'].values,df['Low'].values
    for i in range(length,len(df)-length):
        if h[i]>=np.max(h[i-length:i+length+1]) and h[i]>h[i-1] and h[i]>=h[i+1]: highs.append((i,float(h[i]),df.index[i]))
        if l[i]<=np.min(l[i-length:i+length+1]) and l[i]<l[i-1] and l[i]<=l[i+1]: lows.append((i,float(l[i]),df.index[i]))
    return highs,lows


def make_feature_frame(df):
    return add_features(df).dropna().copy()
