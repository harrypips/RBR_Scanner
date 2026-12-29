from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api-gcp.binance.com",
    "https://api.binance.us",
]

BYBIT_ENDPOINTS = [
    "https://api.bybit.com",
    "https://api.bytick.com",
]

INTERVAL_MS = {
    "4h": 4 * 60 * 60 * 1000,
    "8h": 8 * 60 * 60 * 1000,
}

# Bybit v5 interval mapping: 4h -> "240", 8h has no native Bybit interval so we resample 4h -> 8h
BYBIT_FETCH_INTERVAL = "240"

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]


@dataclass
class ConsolidationMatch:
    symbol: str
    exchange: str
    timeframe: str
    bullish_idx: int
    bullish_time: pd.Timestamp
    bullish_open: float
    bullish_high: float
    bullish_low: float
    bullish_close: float
    body_pct: float
    move_pct: float
    candles_inside: int
    end_idx: int
    last_time: pd.Timestamp


def _request_json(urls: List[str], path: str, params: Optional[dict] = None, timeout: int = 20):
    last_err: Optional[Exception] = None
    for base_url in urls:
        url = f"{base_url}{path}"
        for _ in range(2):
            try:
                resp = requests.get(url, params=params, timeout=timeout)
                if resp.status_code == 429:
                    time.sleep(1.5)
                    continue
                if resp.status_code in (403, 451):
                    last_err = requests.HTTPError(f"{resp.status_code} from {base_url}", response=resp)
                    break
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(0.4)
    if last_err:
        raise last_err
    raise RuntimeError(f"All endpoints failed for {path}")


@st.cache_data(ttl=3600, show_spinner=False)
def get_binance_spot_usdt_symbols() -> List[str]:
    info_json = _request_json(BINANCE_ENDPOINTS, "/api/v3/exchangeInfo")
    symbols_info = info_json.get("symbols", [])
    spot_usdt = {
        s["symbol"]
        for s in symbols_info
        if s.get("status") == "TRADING"
        and s.get("isSpotTradingAllowed", True)
        and s.get("quoteAsset") == "USDT"
        and not any(s["symbol"].endswith(suffix) for suffix in ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
    }
    return sorted(spot_usdt)


@st.cache_data(ttl=3600, show_spinner=False)
def get_bybit_spot_usdt_symbols() -> List[str]:
    info_json = _request_json(
        BYBIT_ENDPOINTS,
        "/v5/market/instruments-info",
        params={"category": "spot"},
    )
    items = info_json.get("result", {}).get("list", [])
    spot_usdt = {
        s["symbol"]
        for s in items
        if s.get("status") == "Trading"
        and s.get("quoteCoin") == "USDT"
        and not any(s["symbol"].endswith(suffix) for suffix in ("3LUSDT", "3SUSDT", "2LUSDT", "2SUSDT"))
    }
    return sorted(spot_usdt)


@st.cache_data(ttl=3600, show_spinner=False)
def get_deduplicated_pairs() -> List[Tuple[str, str]]:
    """
    Returns deduplicated (symbol, exchange) list.
    Pairs available on BOTH Binance and Bybit are read from Binance only.
    """
    binance_syms: List[str] = []
    bybit_syms: List[str] = []

    try:
        binance_syms = get_binance_spot_usdt_symbols()
    except Exception:
        binance_syms = []

    try:
        bybit_syms = get_bybit_spot_usdt_symbols()
    except Exception:
        bybit_syms = []

    seen = set()
    pairs: List[Tuple[str, str]] = []

    # Priority 1: Binance
    for sym in binance_syms:
        if sym not in seen:
            seen.add(sym)
            pairs.append((sym, "Binance"))

    # Priority 2: Bybit-only pairs
    for sym in bybit_syms:
        if sym not in seen:
            seen.add(sym)
            pairs.append((sym, "Bybit"))

    if not pairs:
        return [(sym, "Binance") for sym in FALLBACK_USDT_SYMBOLS]

    pairs.sort(key=lambda x: x[0])
    return pairs


def fetch_binance_klines(symbol: str, interval: str, days: int = 180) -> pd.DataFrame:
    interval_ms = INTERVAL_MS[interval]
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    rows: List[list] = []
    cursor = start_ms

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1000,
        }
        batch = _request_json(BINANCE_ENDPOINTS, "/api/v3/klines", params=params)
        if not batch:
            break
        rows.extend(batch)
        last_open_time = int(batch[-1][0])
        next_cursor = last_open_time + interval_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < 1000:
            break

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    return df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)


def _resample_4h_to_8h(df_4h: pd.DataFrame) -> pd.DataFrame:
    if df_4h.empty:
        return df_4h
    tmp = df_4h.set_index("open_time").sort_index()
    agg = tmp.resample("8h", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"]).reset_index()
    return agg


def fetch_bybit_klines(symbol: str, interval: str, days: int = 180) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    # Bybit returns klines in reverse chronological order (newest first)
    all_rows: List[list] = []
    cursor_end = end_ms
    step_ms = 4 * 60 * 60 * 1000  # 4h

    while cursor_end > start_ms:
        params = {
            "category": "spot",
            "symbol": symbol,
            "interval": BYBIT_FETCH_INTERVAL,
            "start": start_ms,
            "end": cursor_end,
            "limit": 1000,
        }
        data = _request_json(BYBIT_ENDPOINTS, "/v5/market/kline", params=params)
        batch = data.get("result", {}).get("list", [])
        if not batch:
            break
        all_rows.extend(batch)
        oldest_ts = int(batch[-1][0])
        if oldest_ts >= cursor_end:
            break
        cursor_end = oldest_ts - step_ms
        if len(batch) < 1000:
            break

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        all_rows,
        columns=["open_time", "open", "high", "low", "close", "volume", "turnover"],
    )
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    if interval == "8h":
        return _resample_4h_to_8h(df)
    return df


def fetch_klines(symbol: str, exchange: str, interval: str, days: int = 180) -> pd.DataFrame:
    if exchange == "Bybit":
        return fetch_bybit_klines(symbol, interval, days=days)
    return fetch_binance_klines(symbol, interval, days=days)


def detect_inside_range_consolidation(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    timeframe: str,
    min_body_pct: float = 60.0,
    min_move_pct: float = 7.0,
    max_move_pct: float = 40.0,
    min_inside_candles: int = 8,
) -> List[ConsolidationMatch]:
    """
    Rules:
    1. Strong bullish candle (close > open).
    2. Body >= 60% of (high - low).
    3. Bullish candle % change between 7% and 40%.
    4. At least 8 subsequent candles close within [low, high] of the bullish candle.
    5. If any candle closes strictly above high or below low of the bullish candle
       (discarding that pair if violated), return no match for that pair.
    """
    n = len(df)
    if n < min_inside_candles + 2:
        return []

    matches: List[ConsolidationMatch] = []

    for i in range(n - min_inside_candles):
        row = df.iloc[i]
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]

        if c <= o or h <= l or o <= 0:
            continue

        total_range = h - l
        body = c - o
        body_ratio_pct = (body / total_range) * 100.0
        move_pct = ((c - o) / o) * 100.0

        if body_ratio_pct < min_body_pct:
            continue
        if not (min_move_pct <= move_pct <= max_move_pct):
            continue

        after = df.iloc[i + 1 :]
        if len(after) < min_inside_candles:
            continue

        closes = after["close"]
        # Strict check: if ANY subsequent candle closes above high or below low, discard
        broke_above = (closes > h).any()
        broke_below = (closes < l).any()
        if broke_above or broke_below:
            continue

        inside_count = int(len(after))
        if inside_count >= min_inside_candles:
            matches.append(
                ConsolidationMatch(
                    symbol=symbol,
                    exchange=exchange,
                    timeframe=timeframe,
                    bullish_idx=i,
                    bullish_time=row["open_time"],
                    bullish_open=float(o),
                    bullish_high=float(h),
                    bullish_low=float(l),
                    bullish_close=float(c),
                    body_pct=float(body_ratio_pct),
                    move_pct=float(move_pct),
                    candles_inside=inside_count,
                    end_idx=n - 1,
                    last_time=df.iloc[-1]["open_time"],
                )
            )

    # Keep the most recent qualifying bullish candle per symbol/timeframe
    if matches:
        matches.sort(key=lambda m: m.bullish_time, reverse=True)
        return [matches[0]]
    return []


def plot_match_chart(df: pd.DataFrame, match: ConsolidationMatch) -> go.Figure:
    start_idx = max(0, match.bullish_idx - 10)
    sub = df.iloc[start_idx:].copy()

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=sub["open_time"],
                open=sub["open"],
                high=sub["high"],
                low=sub["low"],
                close=sub["close"],
                name=f"{match.symbol} ({match.timeframe})",
            )
        ]
    )

    fig.add_shape(
        type="rect",
        x0=match.bullish_time,
        x1=match.last_time,
        y0=match.bullish_low,
        y1=match.bullish_high,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="rgba(16, 185, 129, 0.85)", width=1.5),
    )

    fig.update_layout(
        title=(
            f"{match.symbol} ({match.exchange}) — {match.timeframe} | "
            f"Move: +{match.move_pct:.2f}% | Body: {match.body_pct:.1f}% | "
            f"Inside Candles: {match.candles_inside}"
        ),
        xaxis_rangeslider_visible=False,
        height=520,
        template="plotly_dark",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance & Bybit Spot USDT — H4/H8 Range Screener",
        layout="wide",
    )
    st.title("Binance & Bybit Spot USDT — H4 / H8 Strong Bullish Consolidation Screener")
    st.caption(
        "Scans all Spot USDT pairs on Binance and Bybit (deduplicated: shared pairs read from Binance only) "
        "on 4h and 8h timeframes. Requires ≥60% body ratio, 7%–40% bullish move, and ≥8 candles closing "
        "strictly inside the bullish candle's high-low range with no close outside."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = st.multiselect("Timeframes", ["4h", "8h"], default=["4h", "8h"])
        lookback_days = st.slider("Lookback (Days)", min_value=14, max_value=180, value=60, step=7)
        max_symbols = st.slider("Max Pairs to Scan (0 = All)", min_value=0, max_value=1000, value=200, step=25)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("Filter Rules (Fixed Defaults)")
        min_body_pct = st.number_input("Min Body % of (High-Low)", value=60.0, min_value=10.0, max_value=100.0, step=5.0)
        min_move_pct = st.number_input("Min Bullish Move %", value=7.0, min_value=1.0, max_value=100.0, step=1.0)
        max_move_pct = st.number_input("Max Bullish Move %", value=40.0, min_value=1.0, max_value=200.0, step=1.0)
        min_inside = st.number_input("Min Candles Closing Inside Range", value=8, min_value=1, max_value=100, step=1)

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if not timeframes:
        st.warning("Please select at least one timeframe (4h or 8h).")
        return

    if "scan_results" not in st.session_state:
        st.session_state["scan_results"] = []
        st.session_state["klines_cache"] = {}

    if run_scan:
        with st.spinner("Loading deduplicated Spot USDT pairs from Binance & Bybit..."):
            all_pairs = get_deduplicated_pairs()
            if max_symbols > 0:
                all_pairs = all_pairs[:max_symbols]

        tasks = [(sym, exch, tf) for sym, exch in all_pairs for tf in timeframes]
        total_tasks = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total_tasks} tasks...")

        all_matches: List[ConsolidationMatch] = []
        klines_cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        completed = 0

        def _worker(sym: str, exch: str, tf: str):
            df = fetch_klines(sym, exch, tf, days=lookback_days)
            if df.empty:
                return sym, exch, tf, df, []
            found = detect_inside_range_consolidation(
                df=df,
                symbol=sym,
                exchange=exch,
                timeframe=tf,
                min_body_pct=float(min_body_pct),
                min_move_pct=float(min_move_pct),
                max_move_pct=float(max_move_pct),
                min_inside_candles=int(min_inside),
            )
            return sym, exch, tf, df, found

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, sym, exch, tf) for sym, exch, tf in tasks]
            for fut in as_completed(futures):
                completed += 1
                try:
                    sym, exch, tf, df, found = fut.result()
                    if found:
                        klines_cache[(sym, exch, tf)] = df
                        all_matches.extend(found)
                except Exception:
                    pass
                progress.progress(
                    completed / max(total_tasks, 1),
                    text=f"Scanning {completed}/{total_tasks} | Matches: {len(all_matches)}",
                )

        all_matches.sort(key=lambda m: (m.timeframe, -m.candles_inside, m.symbol))
        st.session_state["scan_results"] = all_matches
        st.session_state["klines_cache"] = klines_cache

    matches: List[ConsolidationMatch] = st.session_state["scan_results"]
    klines_cache: Dict[Tuple[str, str, str], pd.DataFrame] = st.session_state["klines_cache"]

    if not matches:
        st.info("No matching pairs yet. Click **Run Screener** to scan Binance and Bybit.")
        return

    # Requested table columns exactly:
    # 1. Sr. No.  2. Pairs  3. Number of candles inside bullish candle
    rows = [
        {
            "Sr. No.": idx + 1,
            "Pairs": f"{m.symbol} ({m.timeframe} | {m.exchange})",
            "Number of candles inside bullish candle": m.candles_inside,
        }
        for idx, m in enumerate(matches)
    ]
    results_df = pd.DataFrame(rows)

    c1, c2 = st.columns(2)
    c1.metric("Qualifying Pairs Found", len(results_df))
    c2.metric("Unique Symbols", len({m.symbol for m in matches}))

    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Screener CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="binance_bybit_h4_h8_screener.csv",
        mime="text/csv",
    )

    st.subheader("Pattern Chart Inspector")
    options = [
        f"{m.symbol} | {m.timeframe} | {m.exchange} | Inside: {m.candles_inside}"
        for m in matches
    ]
    selected_idx = st.selectbox("Select a pair to inspect", range(len(options)), format_func=lambda i: options[i])
    selected = matches[selected_idx]
    df_sel = klines_cache.get((selected.symbol, selected.exchange, selected.timeframe))
    if df_sel is not None and not df_sel.empty:
        st.plotly_chart(plot_match_chart(df_sel, selected), use_container_width=True)


if __name__ == "__main__":
    main()
