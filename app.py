from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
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

FALLBACK_USDT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
]

INTERVAL_MS = {
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "8h": 8 * 60 * 60 * 1000,
}

# Internal auto-detection bounds (no user candle-count input required)
AUTO_CONS_1_MIN = 1
AUTO_CONS_1_MAX = 20
AUTO_CONS_2_MIN = 1
AUTO_CONS_2_MAX = 15


@dataclass
class PatternMatch:
    symbol: str
    timeframe: str
    c1_idx: int
    c2_idx: int
    c3_idx: int
    c1_time: pd.Timestamp
    c2_time: pd.Timestamp
    breakout_time: pd.Timestamp
    c1_body_low: float
    c1_body_high: float
    c2_close: float
    c3_close: float
    cons1_len: int
    cons2_len: int
    closes_above_c1_before_c3: int
    dipped_below_c1: bool
    breakout_pct: float


def _request_binance_json(path: str, params: Optional[dict] = None, timeout: int = 20):
    last_err: Optional[Exception] = None
    for base_url in BINANCE_ENDPOINTS:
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
                time.sleep(0.5)
    if last_err:
        raise last_err
    raise RuntimeError("All Binance endpoints failed.")


@st.cache_data(ttl=3600, show_spinner=False)
def get_binance_usdt_spot_symbols(quote_volume_floor: float = 0.0) -> List[str]:
    """Fetch active Binance Spot USDT trading pairs, optionally sorted/filtered by 24h volume."""
    info_json = _request_binance_json("/api/v3/exchangeInfo")
    symbols_info = info_json.get("symbols", [])

    spot_usdt = {
        s["symbol"]
        for s in symbols_info
        if s.get("status") == "TRADING"
        and s.get("isSpotTradingAllowed", True)
        and s.get("quoteAsset") == "USDT"
        and not any(s["symbol"].endswith(suffix) for suffix in ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
    }

    if quote_volume_floor <= 0:
        return sorted(spot_usdt)

    try:
        tickers = _request_binance_json("/api/v3/ticker/24hr")
        ranked: List[Tuple[str, float]] = []
        for t in tickers:
            sym = t.get("symbol")
            if sym in spot_usdt:
                qv = float(t.get("quoteVolume", 0.0))
                if qv >= quote_volume_floor:
                    ranked.append((sym, qv))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return [sym for sym, _ in ranked] if ranked else sorted(spot_usdt)
    except Exception:
        return sorted(spot_usdt)


def fetch_klines_180d(
    symbol: str,
    interval: str,
    days: int = 180,
) -> pd.DataFrame:
    """Fetch paginated Binance Spot klines for the past `days` days."""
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
        batch = _request_binance_json("/api/v3/klines", params=params)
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
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[col] = df[col].astype(float)

    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df


def _is_strong_bullish(
    row: pd.Series,
    median_body: float,
    body_mult: float,
    max_wick_to_body: float,
) -> bool:
    open_p, high_p, low_p, close_p = row["open"], row["high"], row["low"], row["close"]
    if close_p <= open_p:
        return False
    body = close_p - open_p
    if body <= 0 or body < median_body * body_mult:
        return False
    upper_wick = high_p - close_p
    lower_wick = open_p - low_p
    return (upper_wick + lower_wick) <= body * max_wick_to_body


def detect_three_impulse_boxes(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    c1_body_mult: float = 2.0,
    c2_body_mult: float = 1.5,
    c3_body_mult: float = 1.8,
    max_wick_to_body: float = 0.45,
    allow_dip_below_c1: bool = True,
) -> List[PatternMatch]:
    """
    Detect all occurrences of the Three Bullish Impulse Boxes pattern without
    requiring manual user inputs for consolidation candle counts.

    Strict Invalidation Rule:
    - Strictly fewer than 2 candles (i.e. 0 or 1 candle) between C1 and C3
      may close above C1's close. If 2 or more candles close above C1's close,
      the pattern is invalidated.
    """
    n = len(df)
    if n < 30:
        return []

    bodies = (df["close"] - df["open"]).abs()
    rolling_median_body = bodies.rolling(window=20, min_periods=10).median().shift(1)

    matches: List[PatternMatch] = []
    min_gap_after_c3 = 0

    for i in range(15, n - 4):
        if i < min_gap_after_c3:
            continue

        med_1 = rolling_median_body.iloc[i]
        if pd.isna(med_1) or med_1 <= 0:
            continue

        c1 = df.iloc[i]
        if not _is_strong_bullish(c1, med_1, c1_body_mult, max_wick_to_body):
            continue

        c1_low_body = c1["open"]
        c1_high_body = c1["close"]  # Close of first bullish candle
        c1_range_low = c1["low"]

        found_for_c1 = False

        # Auto-detect Consolidation 1 length (variable candles)
        for gap1 in range(AUTO_CONS_1_MIN, AUTO_CONS_1_MAX + 1):
            j = i + 1 + gap1
            if j >= n - 2:
                break

            med_2 = rolling_median_body.iloc[j]
            if pd.isna(med_2) or med_2 <= 0:
                continue

            c2 = df.iloc[j]
            if not _is_strong_bullish(c2, med_2, c2_body_mult, max_wick_to_body * 1.35):
                continue

            # C2 must close inside C1's body and strictly below C1's upper body
            if not (c1_low_body <= c2["close"] < c1_high_body):
                continue

            cons1_slice = df.iloc[i + 1 : j]
            min_cons1_low = float(cons1_slice["low"].min()) if not cons1_slice.empty else c2["low"]
            dipped_below_c1 = min(min_cons1_low, float(c2["low"])) < c1_range_low

            if not allow_dip_below_c1 and dipped_below_c1:
                continue

            # Early check: candles between C1 and C2 (inclusive of C2 check) closing above C1 close
            closes_above_c1_in_cons1 = int((cons1_slice["close"] > c1_high_body).sum()) if not cons1_slice.empty else 0
            if closes_above_c1_in_cons1 >= 2:
                continue

            # Auto-detect Consolidation 2 length (variable candles)
            for gap2 in range(AUTO_CONS_2_MIN, AUTO_CONS_2_MAX + 1):
                k = j + 1 + gap2
                if k >= n:
                    break

                # Total candles between C1 and C3 (excluding C1 and C3) closing above C1's close
                between_slice = df.iloc[i + 1 : k]
                closes_above_c1 = int((between_slice["close"] > c1_high_body).sum()) if not between_slice.empty else 0
                if closes_above_c1 >= 2:
                    break  # Any further k will only have >= 2 closes above C1 close

                med_3 = rolling_median_body.iloc[k]
                if pd.isna(med_3) or med_3 <= 0:
                    continue

                c3 = df.iloc[k]
                if not _is_strong_bullish(c3, med_3, c3_body_mult, max_wick_to_body * 1.35):
                    continue

                # Breakout: C3 closes above C1's upper body (close)
                if c3["close"] > c1_high_body:
                    breakout_pct = ((c3["close"] - c1_high_body) / c1_high_body) * 100.0
                    matches.append(
                        PatternMatch(
                            symbol=symbol,
                            timeframe=timeframe,
                            c1_idx=i,
                            c2_idx=j,
                            c3_idx=k,
                            c1_time=c1["open_time"],
                            c2_time=c2["open_time"],
                            breakout_time=c3["open_time"],
                            c1_body_low=float(c1_low_body),
                            c1_body_high=float(c1_high_body),
                            c2_close=float(c2["close"]),
                            c3_close=float(c3["close"]),
                            cons1_len=gap1,
                            cons2_len=gap2,
                            closes_above_c1_before_c3=closes_above_c1,
                            dipped_below_c1=bool(dipped_below_c1),
                            breakout_pct=float(breakout_pct),
                        )
                    )
                    min_gap_after_c3 = k + 1
                    found_for_c1 = True
                    break

            if found_for_c1:
                break

    return matches


def plot_pattern_chart(df: pd.DataFrame, match: PatternMatch) -> go.Figure:
    start_idx = max(0, match.c1_idx - 15)
    end_idx = min(len(df), match.c3_idx + 16)
    sub = df.iloc[start_idx:end_idx].copy()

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

    # Box 1: C1 body range through C2
    fig.add_shape(
        type="rect",
        x0=df.iloc[match.c1_idx]["open_time"],
        x1=df.iloc[match.c2_idx]["open_time"],
        y0=match.c1_body_low,
        y1=match.c1_body_high,
        fillcolor="rgba(16, 185, 129, 0.16)",
        line=dict(color="rgba(16, 185, 129, 0.85)", width=1.5),
    )

    # Box 2: Retest / C2 to C3 breakout zone
    c2_low = float(df.iloc[match.c1_idx : match.c3_idx + 1]["low"].min())
    fig.add_shape(
        type="rect",
        x0=df.iloc[match.c2_idx]["open_time"],
        x1=df.iloc[match.c3_idx]["open_time"],
        y0=c2_low,
        y1=match.c3_close,
        fillcolor="rgba(59, 130, 246, 0.12)",
        line=dict(color="rgba(59, 130, 246, 0.80)", width=1.5),
    )

    fig.add_hline(
        y=match.c1_body_high,
        line_dash="dash",
        line_color="#10b981",
        annotation_text="C1 Close (Breakout Level)",
        annotation_position="top left",
    )

    fig.update_layout(
        title=f"{match.symbol} — {match.timeframe} | Breakout +{match.breakout_pct:.2f}% | Closes Above C1 Before C3: {match.closes_above_c1_before_c3}",
        xaxis_rangeslider_visible=False,
        height=520,
        template="plotly_dark",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Binance Spot USDT — 3 Bullish Impulse Boxes Screener",
        layout="wide",
    )
    st.title("Binance Spot USDT — Three Bullish Impulse Boxes Screener")
    st.caption(
        "Scans 1h, 4h, and 8h candles over the past 180 days with auto-detected consolidation lengths. "
        "Invalidates any setup where 2 or more candles close above C1's close before C3 breaks out."
    )

    with st.sidebar:
        st.header("Scan Settings")
        timeframes = st.multiselect("Timeframes", ["1h", "4h", "8h"], default=["4h", "8h", "1h"])
        lookback_days = st.slider("Lookback (Days)", min_value=30, max_value=180, value=180, step=15)
        min_quote_vol = st.number_input("Min 24h Quote Volume (USDT)", min_value=0.0, value=5_000_000.0, step=1_000_000.0)
        max_symbols = st.slider("Max Pairs to Scan (Speed Control)", min_value=10, max_value=400, value=80, step=10)
        workers = st.slider("Concurrent Workers", min_value=2, max_value=16, value=8)

        st.divider()
        st.header("Pattern Thresholds")
        allow_dip_below_c1 = st.checkbox("Allow C2/Consolidation Dip Below C1 Range", value=True)
        c1_body_mult = st.slider("C1 Body vs Median Mult", 1.2, 4.0, 2.0, 0.1)
        c2_body_mult = st.slider("C2 Body vs Median Mult", 1.0, 3.5, 1.5, 0.1)
        c3_body_mult = st.slider("C3 Body vs Median Mult", 1.2, 4.0, 1.8, 0.1)
        max_wick_to_body = st.slider("C1 Max (Upper+Lower Wick) / Body", 0.1, 1.2, 0.45, 0.05)

        run_scan = st.button("Run Screener", type="primary", use_container_width=True)

    if not timeframes:
        st.warning("Select at least one timeframe (1h, 4h, or 8h).")
        return

    if "scan_results" not in st.session_state:
        st.session_state["scan_results"] = []
        st.session_state["klines_cache"] = {}

    if run_scan:
        with st.spinner("Loading Binance Spot USDT pairs..."):
            try:
                symbols = get_binance_usdt_spot_symbols(quote_volume_floor=min_quote_vol)[:max_symbols]
            except Exception as exc:
                st.error(
                    f"Unable to fetch the full symbol list from Binance ({exc}). "
                    "Falling back to top liquid USDT pairs."
                )
                symbols = FALLBACK_USDT_SYMBOLS[:max_symbols]

        tasks = [(sym, tf) for sym in symbols for tf in timeframes]
        total_tasks = len(tasks)
        progress = st.progress(0.0, text=f"Scanning 0/{total_tasks} symbol-timeframe pairs...")

        all_matches: List[PatternMatch] = []
        klines_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
        completed = 0

        def _worker(sym: str, tf: str) -> Tuple[str, str, pd.DataFrame, List[PatternMatch]]:
            df = fetch_klines_180d(sym, tf, days=lookback_days)
            if df.empty:
                return sym, tf, df, []
            found = detect_three_impulse_boxes(
                df=df,
                symbol=sym,
                timeframe=tf,
                c1_body_mult=c1_body_mult,
                c2_body_mult=c2_body_mult,
                c3_body_mult=c3_body_mult,
                max_wick_to_body=max_wick_to_body,
                allow_dip_below_c1=allow_dip_below_c1,
            )
            return sym, tf, df, found

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, sym, tf) for sym, tf in tasks]
            for fut in as_completed(futures):
                completed += 1
                try:
                    sym, tf, df, found = fut.result()
                    if found:
                        klines_cache[(sym, tf)] = df
                        all_matches.extend(found)
                except Exception:
                    pass
                progress.progress(
                    completed / max(total_tasks, 1),
                    text=f"Scanning {completed}/{total_tasks} pairs | Matches: {len(all_matches)}",
                )

        all_matches.sort(key=lambda m: m.breakout_time, reverse=True)
        st.session_state["scan_results"] = all_matches
        st.session_state["klines_cache"] = klines_cache

    matches: List[PatternMatch] = st.session_state["scan_results"]
    klines_cache: Dict[Tuple[str, str], pd.DataFrame] = st.session_state["klines_cache"]

    if not matches:
        st.info("No matches yet. Adjust thresholds or click **Run Screener**.")
        return

    rows = [
        {
            "Symbol": m.symbol,
            "TF": m.timeframe,
            "Breakout Time (UTC)": m.breakout_time.strftime("%Y-%m-%d %H:%M"),
            "C1 Close": round(m.c1_body_high, 6),
            "C2 Close": round(m.c2_close, 6),
            "C3 Close": round(m.c3_close, 6),
            "Breakout %": round(m.breakout_pct, 2),
            "Cons-1 Candles": m.cons1_len,
            "Cons-2 Candles": m.cons2_len,
            "Closes > C1 (Before C3)": m.closes_above_c1_before_c3,
            "Dipped Below C1": m.dipped_below_c1,
        }
        for m in matches
    ]
    results_df = pd.DataFrame(rows)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Patterns Found", len(results_df))
    c2.metric("Unique Pairs", results_df["Symbol"].nunique())
    c3.metric("Avg Breakout %", f"{results_df['Breakout %'].mean():.2f}%")

    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Screener CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="binance_usdt_3_impulse_boxes_180d.csv",
        mime="text/csv",
    )

    st.subheader("Pattern Chart Inspector")
    options = [f"{m.symbol} | {m.timeframe} | {m.breakout_time.strftime('%Y-%m-%d %H:%M')}" for m in matches]
    selected_idx = st.selectbox("Select a detected pattern", range(len(options)), format_func=lambda i: options[i])
    selected_match = matches[selected_idx]
    df_selected = klines_cache.get((selected_match.symbol, selected_match.timeframe))
    if df_selected is not None and not df_selected.empty:
        st.plotly_chart(plot_pattern_chart(df_selected, selected_match), use_container_width=True)


if __name__ == "__main__":
    main()
