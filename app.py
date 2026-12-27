"""
Binance USDT Crypto Bullish RBR +3 Scanner (4H Only • 1 Box Candle • BUY Only)
Fetches ALL active Spot USDT pairs directly from Binance's public market-data API
(zero API key needed) and scans 4H candles over the last 90 days.

Uses Binance's official public endpoint (`data-api.binance.vision`) with automatic
fallback to `api.binance.com` for maximum reliability on Streamlit Cloud.

Strict Bullish (BUY) Rules:
  1. Timeframe: 4H ONLY (native Binance 4h klines).
  2. Pre-Setup Base: Prior downward leg into a swing low + higher-low base
     + local resistance ceiling.
  3. Only 1 Bullish Candle Before Box: C-2 MUST be bearish or doji (NOT bullish).
     If 2+ consecutive bullish candles precede C0, the pattern is discarded.
  4. C-1 (Ignition Candle): Strong bullish candle closing near its high.
  5. Exactly 1 Boxed Candle (C0): Single small-body pause candle formed strictly
     BEFORE the breakout (at or below the resistance ceiling) and holding above
     C-1's body midpoint.
  6. C+1 (Breakout Confirmation): Strong bullish candle closing cleanly ABOVE
     both C0's high and the resistance ceiling.
  7. 20% Body Symmetry Rule: C-1 and C+1 body sizes must match within max 20%
     tolerance (adjustable in sidebar).
  8. C+3 Confirmation Rule: Evaluated strictly at the 3rd closed candle after C0
     — zero body closes below C-1's low on C+2 or C+3.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# ---------------------------------------------------------------------------
# Binance Public Market-Data Endpoints (No API Key Required)
# ---------------------------------------------------------------------------
BINANCE_BASE_URLS = [
    "https://data-api.binance.vision/api/v3",
    "https://api.binance.com/api/v3",
]

EXCLUDED_SUFFIXES = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")
STABLE_BASES = {
    "USDC", "BUSD", "TUSD", "USDP", "DAI", "FDUSD", "EUR", "GBP",
    "AEUR", "UST", "USTC", "PAX", "SUSD", "XUSD", "USD1", "RLUSD",
}

TIMEFRAME_LABEL = "4H"
BINANCE_INTERVAL = "4h"
CONFIRM_CANDLES = 3  # Fixed: 3 closed candles after the single boxed candle C0


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class ScanConfig:
    lookback_days: int = 90
    pre_window: int = 25                    # Candles inspected before C-1 for base/sweep
    avg_window: int = 10                    # Window for average candle body/range baseline
    impulse_mult: float = 1.25              # Min body multiple vs avg for C-1 and C+1
    max_body_diff_ratio: float = 0.20       # Max 20% body difference between C-1 and C+1
    max_upper_wick_ratio: float = 0.30      # Max upper wick share of C-1 range
    c0_max_body_ratio: float = 0.55         # Max C0 body vs avg(C-1, C+1)
    min_peak_box_mult: float = 1.2          # Min peak above C0 high (in box heights)
    grade_a_dist_mult: float = 2.0          # Max distance above C0 high at C+3 for Grade A
    strict_wick_pre_break: bool = False     # If True, C0 high wick must also stay <= ceiling
    require_single_bull_before: bool = True # Discard if C-2 is also bullish
    require_higher_low: bool = True         # Require higher-low base before C-1
    include_extended: bool = True           # Include Grade C (strong follow-through)


# ---------------------------------------------------------------------------
# Binance API Helpers
# ---------------------------------------------------------------------------
def _binance_get(path: str, params: Optional[dict] = None, timeout: int = 12) -> Optional[object]:
    for base in BINANCE_BASE_URLS:
        try:
            resp = requests.get(f"{base}{path}", params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            continue
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_all_binance_usdt_pairs(
    exclude_stables: bool = True,
    exclude_leveraged: bool = True,
) -> pd.DataFrame:
    """
    Fetch all active Spot USDT trading pairs on Binance sorted by 24h USDT quote volume.
    Returns DataFrame with columns: ['symbol', 'base', 'quote_volume_usdt'].
    """
    info = _binance_get("/exchangeInfo", timeout=15)
    if not isinstance(info, dict) or "symbols" not in info:
        return pd.DataFrame(columns=["symbol", "base", "quote_volume_usdt"])

    tickers = _binance_get("/ticker/24hr", timeout=15)
    vol_map: Dict[str, float] = {}
    if isinstance(tickers, list):
        for t in tickers:
            sym = t.get("symbol", "")
            try:
                vol_map[sym] = float(t.get("quoteVolume", 0.0))
            except Exception:
                vol_map[sym] = 0.0

    rows = []
    for s in info.get("symbols", []):
        if s.get("status") != "TRADING":
            continue
        if s.get("quoteAsset") != "USDT":
            continue
        if not s.get("isSpotTradingAllowed", True):
            continue

        symbol = s.get("symbol", "")
        base = s.get("baseAsset", "")

        if exclude_leveraged and symbol.endswith(EXCLUDED_SUFFIXES):
            continue
        if exclude_stables and base in STABLE_BASES:
            continue

        rows.append(
            {
                "symbol": symbol,
                "base": base,
                "quote_volume_usdt": vol_map.get(symbol, 0.0),
            }
        )

    df_pairs = pd.DataFrame(rows)
    if not df_pairs.empty:
        df_pairs = df_pairs.sort_values("quote_volume_usdt", ascending=False).reset_index(drop=True)
    return df_pairs


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_binance_4h_klines(symbol: str, lookback_days: int) -> pd.DataFrame:
    """
    Fetch native 4H klines from Binance for the given symbol.
    Adds a ~35-day buffer so pre-setup lookback works for the earliest 90-day bars.
    """
    needed_bars = int(((lookback_days + 35) * 24) / 4)
    limit = min(max(needed_bars, 150), 1000)

    data = _binance_get(
        "/klines",
        params={"symbol": symbol, "interval": BINANCE_INTERVAL, "limit": limit},
        timeout=10,
    )
    if not isinstance(data, list) or len(data) < 60:
        return pd.DataFrame()

    records = [
        (
            int(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
            int(row[6]),
        )
        for row in data
    ]
    df = pd.DataFrame(
        records,
        columns=["open_time", "Open", "High", "Low", "Close", "Volume", "close_time"],
    )

    # Drop the currently forming (unclosed) live 4H candle
    now_ms = int(dt.datetime.utcnow().timestamp() * 1000)
    df = df[df["close_time"] < now_ms].copy()
    if df.empty:
        return df

    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    return df


# ---------------------------------------------------------------------------
# Pattern Detection Engine (BUY Only • 1 Box Candle • 4H • C+3 • 20% Sym)
# ---------------------------------------------------------------------------
def detect_patterns(
    df: pd.DataFrame,
    symbol: str,
    cfg: ScanConfig,
) -> Tuple[List[dict], pd.DataFrame]:
    min_needed = cfg.pre_window + cfg.avg_window + CONFIRM_CANDLES + 4
    if df is None or len(df) < min_needed:
        return [], df

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    times = df.index.to_pydatetime()

    bodies = np.abs(closes - opens)
    ranges = np.maximum(highs - lows, 1e-12)
    bullish = closes > opens

    cutoff_dt = dt.datetime.utcnow() - dt.timedelta(days=cfg.lookback_days)
    signals: List[dict] = []

    start_idx = max(cfg.pre_window, cfg.avg_window + 2)
    end_idx = len(df) - CONFIRM_CANDLES - 1  # Need C+1, C+2, C+3 closed after C0

    for i in range(start_idx, end_idx + 1):
        c0_time = times[i]
        if c0_time < cutoff_dt:
            continue

        i_prev = i - 1                  # C-1: single bullish candle before box
        i_next = i + 1                  # C+1: bullish breakout candle after box
        i_confirm = i + CONFIRM_CANDLES # C+3: 3rd candle after box

        # Both C-1 and C+1 must be bullish
        if not (bullish[i_prev] and bullish[i_next]):
            continue

        # ONLY ONE bullish candle immediately before C0 (discard if C-2 is bullish)
        if cfg.require_single_bull_before and bullish[i - 2]:
            continue

        # Baseline candle averages before C-1
        base_start = max(0, i_prev - cfg.avg_window)
        avg_body = float(np.mean(bodies[base_start:i_prev]))
        avg_range = float(np.mean(ranges[base_start:i_prev]))
        if avg_body <= 0 or avg_range <= 0:
            continue

        # C-1: Strong bullish ignition candle closing near its high
        if bodies[i_prev] < cfg.impulse_mult * avg_body:
            continue
        if ((highs[i_prev] - closes[i_prev]) / ranges[i_prev]) > cfg.max_upper_wick_ratio:
            continue

        # C+1: Strong bullish breakout confirmation candle
        box_low = float(lows[i])
        box_high = float(highs[i])
        box_height = max(box_high - box_low, avg_range * 0.25)

        if bodies[i_next] < cfg.impulse_mult * avg_body:
            continue
        if closes[i_next] <= box_high:
            continue

        # 20% body symmetry rule between C-1 and C+1
        max_imp_body = max(bodies[i_prev], bodies[i_next])
        body_diff_ratio = abs(bodies[i_prev] - bodies[i_next]) / max(max_imp_body, 1e-12)
        if body_diff_ratio > cfg.max_body_diff_ratio:
            continue

        # C0 (SINGLE boxed candle): small body & holds above C-1 body midpoint
        avg_imp_body = 0.5 * (bodies[i_prev] + bodies[i_next])
        c_prev_mid = opens[i_prev] + 0.5 * (closes[i_prev] - opens[i_prev])
        if bodies[i] > cfg.c0_max_body_ratio * avg_imp_body:
            continue
        if box_low < c_prev_mid:
            continue

        # Pre-setup base checks (prior sweep low, higher-low base, resistance ceiling)
        pre_slice_start = max(0, i_prev - cfg.pre_window)
        pre_lows = lows[pre_slice_start:i_prev]
        pre_highs = highs[pre_slice_start:i_prev]
        if len(pre_lows) < 8:
            continue

        sweep_rel_idx = int(np.argmin(pre_lows))
        sweep_low = float(pre_lows[sweep_rel_idx])
        pre_peak = float(np.max(pre_highs[: max(1, sweep_rel_idx + 1)]))
        level_window = min(len(pre_highs), 12)
        local_ceiling = float(np.percentile(pre_highs[-level_window:], 85))

        if pre_peak - sweep_low < 1.5 * avg_range:
            continue

        if cfg.require_higher_low:
            if sweep_rel_idx >= len(pre_lows) - 2:
                continue
            recent_low = float(np.min(pre_lows[max(sweep_rel_idx + 1, len(pre_lows) - 8) :]))
            if recent_low <= sweep_low:
                continue

        # STRICT PRE-BREAKOUT CONDITION:
        # C0 (single boxed candle) MUST form BEFORE breakout (at/below ceiling),
        # and C+1 MUST confirm breakout (closes cleanly ABOVE ceiling).
        if cfg.strict_wick_pre_break:
            c0_before_breakout = box_high <= local_ceiling
        else:
            c0_before_breakout = max(opens[i], closes[i]) <= local_ceiling

        if not (c0_before_breakout and closes[i_next] > local_ceiling):
            continue

        # C+3 CONFIRMATION RULE (check C+2 and C+3 hold above C-1 low)
        floor_inval = float(lows[i_prev])
        after_low_bodies = np.minimum(
            opens[i_next + 1 : i_confirm + 1], closes[i_next + 1 : i_confirm + 1]
        )
        after_closes = closes[i_next + 1 : i_confirm + 1]

        if float(np.min(after_closes)) < floor_inval or float(np.min(after_low_bodies)) < floor_inval:
            continue

        # Expansion peak across C+1..C+3
        peak_window = highs[i_next : i_confirm + 1]
        peak_rel = int(np.argmax(peak_window))
        peak_high = float(peak_window[peak_rel])
        peak_idx = i_next + peak_rel
        peak_mult = (peak_high - box_high) / box_height
        if peak_mult < cfg.min_peak_box_mult:
            continue

        c3_close = float(closes[i_confirm])
        c3_time = times[i_confirm]
        dist_mult = (c3_close - box_high) / box_height

        if c3_close >= box_low and dist_mult <= cfg.grade_a_dist_mult:
            grade = "A - Prime Watchlist"
        elif c3_close >= floor_inval and dist_mult <= 3.5:
            grade = "B - Valid Holding"
        elif cfg.include_extended:
            grade = "C - Extended / Watch"
        else:
            continue

        def _fmt(val: float) -> float:
            if val >= 100:
                return round(val, 2)
            if val >= 1:
                return round(val, 4)
            return round(val, 6)

        signals.append(
            {
                "Pair": symbol,
                "Timeframe": TIMEFRAME_LABEL,
                "Grade": grade,
                "C0 Time (UTC)": pd.Timestamp(c0_time).strftime("%Y-%m-%d %H:%M"),
                "C+3 Time (UTC)": pd.Timestamp(c3_time).strftime("%Y-%m-%d %H:%M"),
                "Body Diff %": round(body_diff_ratio * 100.0, 1),
                "Box Low": _fmt(box_low),
                "Box High": _fmt(box_high),
                "Ceiling": _fmt(local_ceiling),
                "C-1 Floor": _fmt(floor_inval),
                "Peak High": _fmt(peak_high),
                "C+3 Close": _fmt(c3_close),
                "Peak (x Box)": round(peak_mult, 2),
                "Dist to Box (x)": round(dist_mult, 2),
                "_idx_c_prev": i_prev,
                "_idx_c0": i,
                "_idx_peak": peak_idx,
                "_idx_c3": i_confirm,
            }
        )

    return signals, df


# ---------------------------------------------------------------------------
# Interactive Chart Builder (Plotly)
# ---------------------------------------------------------------------------
def build_signal_chart(df: pd.DataFrame, sig: dict) -> go.Figure:
    i_prev = sig["_idx_c_prev"]
    i0 = sig["_idx_c0"]
    i3 = sig["_idx_c3"]

    plot_start = max(0, i_prev - 25)
    plot_end = min(len(df), i3 + 16)
    sub = df.iloc[plot_start:plot_end]

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=sub.index,
                open=sub["Open"],
                high=sub["High"],
                low=sub["Low"],
                close=sub["Close"],
                name=sig["Pair"],
                increasing_line_color="#00897B",
                decreasing_line_color="#E53935",
            )
        ]
    )

    x_c0 = df.index[i0]
    x_c3 = df.index[i3]
    x_end = df.index[min(len(df) - 1, i3 + 5)]

    # Shaded Single Boxed Candle Zone (C0)
    fig.add_shape(
        type="rect",
        x0=x_c0,
        x1=x_end,
        y0=sig["Box Low"],
        y1=sig["Box High"],
        fillcolor="rgba(107, 158, 92, 0.28)",
        line=dict(color="#4E7A42", width=1.5),
        layer="below",
    )

    # C-1 Floor (invalidation line)
    fig.add_shape(
        type="line",
        x0=df.index[i_prev],
        x1=x_end,
        y0=sig["C-1 Floor"],
        y1=sig["C-1 Floor"],
        line=dict(color="#D32F2F", width=1.2, dash="dash"),
    )

    # Local Resistance Ceiling
    fig.add_shape(
        type="line",
        x0=df.index[max(0, i_prev - 12)],
        x1=df.index[min(len(df) - 1, i0 + 3)],
        y0=sig["Ceiling"],
        y1=sig["Ceiling"],
        line=dict(color="#1E88E5", width=1.4, dash="dot"),
    )

    # Vertical marker at exact C+3 confirmation candle
    fig.add_vline(x=x_c3, line_width=1.4, line_dash="dashdot", line_color="#FF8F00")

    fig.add_annotation(
        x=x_c0,
        y=sig["Box High"],
        text="C0 (1 Box Candle)",
        showarrow=True,
        arrowhead=2,
        yshift=16,
        bgcolor="#4E7A42",
        font=dict(color="white", size=11),
    )

    fig.add_annotation(
        x=x_c3,
        y=float(df.iloc[i3]["High"]),
        text="C+3 (Confirm)",
        showarrow=True,
        arrowhead=2,
        yshift=22,
        bgcolor="#FF8F00",
        font=dict(color="white", size=11),
    )

    fig.add_annotation(
        x=df.index[max(0, i_prev - 10)],
        y=sig["Ceiling"],
        text="Resistance Ceiling",
        showarrow=False,
        yshift=10,
        font=dict(color="#1E88E5", size=10),
    )

    fig.update_layout(
        title=(
            f"🟢 BUY | {sig['Pair']} • 4H | Body Diff: {sig['Body Diff %']}% | "
            f"{sig['Grade']} | C0: {sig['C0 Time (UTC)']}"
        ),
        xaxis_title="Time (UTC)",
        yaxis_title="Price (USDT)",
        xaxis_rangeslider_visible=False,
        height=540,
        margin=dict(l=40, r=30, t=55, b=40),
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Binance USDT 4H BUY Scanner",
        page_icon="🪙",
        layout="wide",
    )

    st.title("🪙 Binance USDT 4H Bullish RBR +3 Scanner")
    st.caption(
        "Scans **all active Binance Spot USDT pairs** on the **4H** timeframe only: "
        "**C-2** (bearish/doji) → **C-1** (1 bullish candle) → **C0** (**exactly 1 boxed candle before breakout**) → "
        "**C+1** (breakout confirmation, **≤20%** body diff vs C-1) → **BUY confirmed at C+3**."
    )

    with st.sidebar:
        st.header("Binance Scanner Settings")

        exclude_stables = st.checkbox("Exclude Stablecoin Pairs (USDC, FDUSD, etc.)", value=True)
        exclude_leveraged = st.checkbox("Exclude Leveraged Tokens (UP/DOWN/BULL/BEAR)", value=True)

        df_universe = get_all_binance_usdt_pairs(
            exclude_stables=exclude_stables,
            exclude_leveraged=exclude_leveraged,
        )
        total_available = len(df_universe)
        if total_available > 0:
            st.success(f"Loaded **{total_available}** active Binance USDT pairs (sorted by 24h volume).")
        else:
            st.error("Could not load Binance USDT pair list. Please try again.")

        scan_mode = st.radio(
            "Pairs to Scan",
            options=["ALL USDT Pairs", "Top N by 24h Volume", "Custom Selection"],
            index=1,
        )

        selected_symbols: List[str] = []
        if total_available > 0:
            if scan_mode == "ALL USDT Pairs":
                selected_symbols = df_universe["symbol"].tolist()
                st.caption(f"Will scan all {len(selected_symbols)} pairs (~1–3 min first run, then cached).")
            elif scan_mode == "Top N by 24h Volume":
                top_n = st.slider("Top N Pairs by Volume", 20, total_available, min(150, total_available), step=10)
                selected_symbols = df_universe["symbol"].head(top_n).tolist()
            else:
                default_custom = [s for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"] if s in set(df_universe["symbol"])]
                selected_symbols = st.multiselect(
                    "Choose USDT Pairs",
                    options=df_universe["symbol"].tolist(),
                    default=default_custom,
                )

        lookback_days = st.slider("Lookback Window (Days)", min_value=14, max_value=120, value=90, step=1)

        with st.expander("Strict Pattern Rules", expanded=False):
            max_body_diff_pct = st.slider(
                "C-1 vs C+1 Max Body Difference (%)",
                min_value=5,
                max_value=50,
                value=20,
                step=1,
            )
            require_single_bull = st.checkbox(
                "Only 1 Bullish Candle Before Box (Discard if C-2 is Bullish)",
                value=True,
            )
            strict_wick_pre_break = st.checkbox(
                "Strict Wick Pre-Breakout (C0 high wick <= ceiling)",
                value=False,
            )
            pre_window = st.slider("Pre-Setup Lookback (4H candles)", 12, 50, 25)
            impulse_mult = st.slider("C-1 & C+1 Min Body (× avg)", 1.0, 2.5, 1.25, 0.05)
            max_upper_wick = st.slider("C-1 Max Upper Wick (% range)", 0.10, 0.50, 0.30, 0.05)
            c0_max_body = st.slider("C0 Max Body (× avg impulse body)", 0.20, 0.80, 0.55, 0.05)
            min_peak_box = st.slider("Min Peak Above C0 (× box height)", 0.8, 4.0, 1.2, 0.1)
            grade_a_dist = st.slider("Grade A Max Dist at C+3 (× box)", 0.5, 4.0, 2.0, 0.1)
            require_hl = st.checkbox("Require Higher-Low Base Before C-1", value=True)
            include_c = st.checkbox("Show Grade C (Extended)", value=True)

        run_scan = st.button("🚀 Run 4H BUY Scan", type="primary", use_container_width=True)

    cfg = ScanConfig(
        lookback_days=lookback_days,
        pre_window=pre_window,
        impulse_mult=impulse_mult,
        max_body_diff_ratio=max_body_diff_pct / 100.0,
        max_upper_wick_ratio=max_upper_wick,
        c0_max_body_ratio=c0_max_body,
        min_peak_box_mult=min_peak_box,
        grade_a_dist_mult=grade_a_dist,
        strict_wick_pre_break=strict_wick_pre_break,
        require_single_bull_before=require_single_bull,
        require_higher_low=require_hl,
        include_extended=include_c,
    )

    if run_scan:
        if not selected_symbols:
            st.warning("No USDT pairs selected.")
            return

        all_signals: List[dict] = []
        cached_dfs: Dict[str, pd.DataFrame] = {}
        failed_symbols: List[str] = []

        progress_bar = st.progress(0, text="Fetching Binance 4H candles & scanning...")
        total = len(selected_symbols)

        for idx, sym in enumerate(selected_symbols, start=1):
            progress_bar.progress(
                idx / total,
                text=f"Scanning {sym} ({idx}/{total}) • Found {len(all_signals)} BUY signals...",
            )
            df_4h = fetch_binance_4h_klines(sym, lookback_days=lookback_days)
            if df_4h.empty:
                failed_symbols.append(sym)
                continue

            sigs, used_df = detect_patterns(df_4h, sym, cfg)
            if sigs:
                all_signals.extend(sigs)
                cached_dfs[sym] = used_df

        progress_bar.empty()

        st.session_state["binance_results"] = all_signals
        st.session_state["binance_dfs"] = cached_dfs
        st.session_state["binance_scanned_count"] = total
        st.session_state["binance_failed_count"] = len(failed_symbols)

    if "binance_results" not in st.session_state:
        st.info(
            "Choose **ALL USDT Pairs** or **Top N by 24h Volume** in the sidebar, "
            "then click **Run 4H BUY Scan**."
        )
        return

    signals: List[dict] = st.session_state["binance_results"]
    cached_dfs: Dict[str, pd.DataFrame] = st.session_state["binance_dfs"]
    failed_count: int = st.session_state.get("binance_failed_count", 0)

    if failed_count > 0:
        st.caption(f"Note: {failed_count} newly listed or inactive pairs had fewer than 60 closed 4H candles and were skipped.")

    if not signals:
        st.warning(
            "No Binance USDT pairs matched your strict 4H criteria in this window. "
            "Try loosening **C-1 vs C+1 Max Body Difference %** or **Min Body (× avg)**."
        )
        return

    display_cols = [
        "Pair",
        "Timeframe",
        "Grade",
        "C0 Time (UTC)",
        "C+3 Time (UTC)",
        "Body Diff %",
        "Box Low",
        "Box High",
        "Ceiling",
        "C-1 Floor",
        "Peak High",
        "C+3 Close",
        "Peak (x Box)",
        "Dist to Box (x)",
    ]
    df_all = (
        pd.DataFrame(signals)[display_cols]
        .sort_values(by=["C+3 Time (UTC)", "Pair"], ascending=[False, True])
        .reset_index(drop=True)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("USDT Pairs Scanned", st.session_state.get("binance_scanned_count", 0))
    c2.metric("Total 4H BUY Signals", len(df_all))
    c3.metric("Grade A (Prime)", int((df_all["Grade"] == "A - Prime Watchlist").sum()))
    c4.metric("Unique Pairs Found", int(df_all["Pair"].nunique()))

    grade_filter = st.multiselect(
        "Filter by Grade",
        options=sorted(df_all["Grade"].unique().tolist()),
        default=sorted(df_all["Grade"].unique().tolist()),
    )
    filtered_df = df_all[df_all["Grade"].isin(grade_filter)].reset_index(drop=True)

    st.subheader(f"🟢 Binance USDT 4H BUY Shortlist ({len(filtered_df)})")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download BUY Shortlist (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name=f"binance_usdt_4h_buy_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    st.subheader("Interactive Chart Verification")
    sig_lookup = {
        f"🟢 {s['Pair']} | 4H | Diff {s['Body Diff %']}% | C0: {s['C0 Time (UTC)']} | {s['Grade']}": s
        for s in signals
        if s["Grade"] in grade_filter
    }
    if sig_lookup:
        selected_label = st.selectbox("Select a signal to inspect:", options=list(sig_lookup.keys()))
        chosen_sig = sig_lookup[selected_label]
        chosen_df = cached_dfs.get(chosen_sig["Pair"])
        if chosen_df is not None and not chosen_df.empty:
            st.plotly_chart(build_signal_chart(chosen_df, chosen_sig), use_container_width=True)
        else:
            st.info("Chart data unavailable for this selection.")


if __name__ == "__main__":
    main()
