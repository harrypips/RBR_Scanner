"""
Forex RBR +10 Candle Pattern Scanner (Streamlit App)
Scans major and cross Forex pairs across H1, H2, H3, H4, H6, and H8 timeframes
over the last 90 days using Yahoo Finance 1H data (resampled cleanly).

Pattern Detected:
  1. Pre-Setup Base: Prior downward leg / swing low, followed by a higher-low
     accumulation base and a defined local ceiling.
  2. 3-Candle Bullish Displacement (C-1, C0, C+1):
       - C-1: Strong bullish ignition candle.
       - C0 : Small-body / pause "boxed" candle tucked inside the move.
       - C+1: Strong bullish confirmation candle breaking above C0 high & ceiling.
  3. +10 Candle Qualification (evaluated strictly at close of C+10):
       - No body close below C-1 low between C+2 and C+10.
       - Clear expansion peak printed after C+1.
       - Controlled pullback / valid demand zone remaining at C+10.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ---------------------------------------------------------------------------
# Default Forex Universe (Yahoo Finance ticker format)
# ---------------------------------------------------------------------------
DEFAULT_FOREX_PAIRS: Dict[str, str] = {
    # Majors
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "NZDUSD": "NZDUSD=X",
    # JPY Crosses (includes CHFJPY from reference charts)
    "CHFJPY": "CHFJPY=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDJPY": "AUDJPY=X",
    "CADJPY": "CADJPY=X",
    "NZDJPY": "NZDJPY=X",
    # EUR / GBP / Other Crosses
    "EURGBP": "EURGBP=X",
    "EURCHF": "EURCHF=X",
    "EURCAD": "EURCAD=X",
    "EURAUD": "EURAUD=X",
    "EURNZD": "EURNZD=X",
    "GBPCHF": "GBPCHF=X",
    "GBPAUD": "GBPAUD=X",
    "GBPCAD": "GBPCAD=X",
    "GBPNZD": "GBPNZD=X",
    "AUDCHF": "AUDCHF=X",
    "AUDCAD": "AUDCAD=X",
    "AUDNZD": "AUDNZD=X",
    "CADCHF": "CADCHF=X",
    "NZDCHF": "NZDCHF=X",
    "NZDCAD": "NZDCAD=X",
}

TIMEFRAMES: Dict[str, str] = {
    "H1": "1h",
    "H2": "2h",
    "H3": "3h",
    "H4": "4h",
    "H6": "6h",
    "H8": "8h",
}


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class ScanConfig:
    lookback_days: int = 90
    pre_window: int = 25          # Candles inspected before C-1 for base/sweep
    avg_window: int = 10          # Window for average candle body/range baseline
    impulse_mult: float = 1.25    # Min body multiple vs avg for C-1 and C+1
    max_upper_wick_ratio: float = 0.30  # Max upper wick share of range for C-1
    c0_max_body_ratio: float = 0.55     # Max C0 body vs avg body of (C-1, C+1)
    min_3c_range_mult: float = 2.2      # Combined C-1..C+1 range vs avg range
    min_peak_box_mult: float = 1.5      # Min peak above C0 high (in box heights)
    grade_a_dist_mult: float = 1.5      # Max distance above C0 high at C+10 for Grade A
    require_ceiling_break: bool = True
    require_higher_low: bool = True
    include_non_pullback: bool = False  # Include Grade B/C or only Grade A+B


# ---------------------------------------------------------------------------
# Data Loading & Resampling
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_hourly_data(ticker: str, days: int) -> pd.DataFrame:
    """
    Download 1-hour OHLC data from Yahoo Finance.
    Requests extra buffer bars so pre-setup lookback works at the start of the
    requested window.
    """
    fetch_days = min(int(days) + 35, 720)
    try:
        df = yf.download(
            tickers=ticker,
            period=f"{fetch_days}d",
            interval="1h",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    # Flatten MultiIndex columns returned by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in required_cols):
        return pd.DataFrame()

    df = df[required_cols].copy()
    df.dropna(how="any", inplace=True)

    # Normalize index to timezone-naive UTC timestamps for clean display/resampling
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
    else:
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Filter out flat zero-range weekend/placeholder ticks
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    return df


def resample_ohlc(df_1h: pd.DataFrame, tf_rule: str) -> pd.DataFrame:
    """Resample 1H OHLC dataframe into H1/H2/H3/H4/H6/H8 candles."""
    if df_1h.empty:
        return df_1h
    if tf_rule == "1h":
        return df_1h.copy()

    resampled = (
        df_1h.resample(tf_rule, origin="start_day", label="left", closed="left")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
            }
        )
        .dropna(how="any")
    )
    return resampled


# ---------------------------------------------------------------------------
# Pattern Detection Engine
# ---------------------------------------------------------------------------
def detect_patterns(
    df: pd.DataFrame,
    pair: str,
    timeframe: str,
    cfg: ScanConfig,
) -> Tuple[List[dict], pd.DataFrame]:
    """
    Scan a resampled OHLC DataFrame for the RBR +10 Candle Pattern.
    Returns (list_of_signal_dicts, dataframe_used).
    """
    min_needed = cfg.pre_window + cfg.avg_window + 15
    if df is None or len(df) < min_needed:
        return [], df

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    times = df.index.to_pydatetime()

    bodies = np.abs(closes - opens)
    ranges = np.maximum(highs - lows, 1e-10)
    bullish = closes > opens

    cutoff_dt = dt.datetime.utcnow() - dt.timedelta(days=cfg.lookback_days)
    signals: List[dict] = []

    start_idx = max(cfg.pre_window, cfg.avg_window + 2)
    end_idx = len(df) - 10  # Must have at least 10 closed candles after C0

    for i in range(start_idx, end_idx):
        # C0 must fall within the requested lookback window
        c0_time = times[i]
        if c0_time < cutoff_dt:
            continue

        # Indices: C-1 = i-1, C0 = i, C+1 = i+1, C+10 = i+10
        i_prev = i - 1
        i_next = i + 1
        i_plus10 = i + 10

        # -------------------------------------------------------------------
        # STEP 2 (fast filter first): 3-Candle Bullish Displacement Sequence
        # -------------------------------------------------------------------
        if not (bullish[i_prev] and bullish[i_next]):
            continue

        base_start = max(0, i_prev - cfg.avg_window)
        avg_body = float(np.mean(bodies[base_start:i_prev]))
        avg_range = float(np.mean(ranges[base_start:i_prev]))
        if avg_body <= 0 or avg_range <= 0:
            continue

        # C-1: Strong bullish ignition candle closing near its high
        if bodies[i_prev] < cfg.impulse_mult * avg_body:
            continue
        c_prev_upper_wick = highs[i_prev] - closes[i_prev]
        if (c_prev_upper_wick / ranges[i_prev]) > cfg.max_upper_wick_ratio:
            continue

        # C+1: Strong bullish confirmation candle closing above C0 high
        if bodies[i_next] < cfg.impulse_mult * avg_body:
            continue
        if closes[i_next] <= highs[i]:
            continue

        # C0: Small-body "boxed" pause candle between C-1 and C+1
        avg_imp_body = 0.5 * (bodies[i_prev] + bodies[i_next])
        if bodies[i] > cfg.c0_max_body_ratio * avg_imp_body:
            continue

        # C0 must hold above midpoint of C-1's body (no deep breakdown)
        c_prev_mid = opens[i_prev] + 0.5 * (closes[i_prev] - opens[i_prev])
        if lows[i] < c_prev_mid:
            continue

        # Combined 3-candle displacement size
        total_3c_range = max(highs[i_prev], highs[i], highs[i_next]) - min(
            lows[i_prev], lows[i], lows[i_next]
        )
        if total_3c_range < cfg.min_3c_range_mult * avg_range:
            continue

        # -------------------------------------------------------------------
        # STEP 1: Pre-Setup Structure (before C-1)
        # -------------------------------------------------------------------
        pre_slice_start = max(0, i_prev - cfg.pre_window)
        pre_lows = lows[pre_slice_start:i_prev]
        pre_highs = highs[pre_slice_start:i_prev]
        pre_closes = closes[pre_slice_start:i_prev]

        if len(pre_lows) < 8:
            continue

        # Absolute swing low in the pre-setup window
        sweep_rel_idx = int(np.argmin(pre_lows))
        sweep_low = float(pre_lows[sweep_rel_idx])

        # Local ceiling: high cluster before C-1 (exclude the very first 20% of window)
        ceil_start = max(0, len(pre_highs) - min(len(pre_highs), 12))
        local_ceiling = float(np.percentile(pre_highs[ceil_start:], 85))

        # Higher-low / base confirmation: after the sweep low, at least one candle
        # in the second half stays above the sweep low before C-1 launches
        if cfg.require_higher_low:
            if sweep_rel_idx >= len(pre_lows) - 2:
                # Sweep low happened right at C-2 -> no base formed
                continue
            recent_low = float(np.min(pre_lows[max(sweep_rel_idx + 1, len(pre_lows) - 8) :]))
            if recent_low <= sweep_low:
                continue

        # Prior bearish displacement check: price must have fallen into the sweep low
        pre_peak_before_sweep = float(np.max(pre_highs[: max(1, sweep_rel_idx + 1)]))
        if pre_peak_before_sweep - sweep_low < 1.5 * avg_range:
            continue

        # C+1 must break cleanly above local ceiling
        if cfg.require_ceiling_break and closes[i_next] <= local_ceiling:
            continue

        # -------------------------------------------------------------------
        # STEP 3: Exact +10 Candle Screening Rule (evaluated at close of C+10)
        # -------------------------------------------------------------------
        box_low = float(lows[i])
        box_high = float(highs[i])
        box_height = max(box_high - box_low, avg_range * 0.25)
        floor_c_prev = float(lows[i_prev])

        # Check candles C+2 through C+10
        after_low_bodies = np.minimum(opens[i + 2 : i_plus10 + 1], closes[i + 2 : i_plus10 + 1])
        after_closes = closes[i + 2 : i_plus10 + 1]
        after_highs = highs[i + 2 : i_plus10 + 1]
        after_lows = lows[i + 2 : i_plus10 + 1]

        # Rule 3.1: No candle close below C-1 low between C+2 and C+10
        if float(np.min(after_closes)) < floor_c_prev:
            continue
        if float(np.min(after_low_bodies)) < floor_c_prev:
            continue

        # Rule 3.2: Clear swing peak already printed between C+2 and C+10
        peak_rel = int(np.argmax(after_highs))
        peak_high = float(after_highs[peak_rel])
        peak_idx = i + 2 + peak_rel
        peak_mult = (peak_high - box_high) / box_height
        if peak_mult < cfg.min_peak_box_mult:
            continue

        # Rule 3.3: Controlled pullback / state at C+10 close
        c10_close = float(closes[i_plus10])
        c10_time = times[i_plus10]
        dist_above_box_mult = (c10_close - box_high) / box_height

        # Ensure peak occurred before C+10 or price is cooling off from peak
        retrace_from_peak = (peak_high - c10_close) / max(peak_high - box_low, 1e-10)

        # Grading at C+10
        if c10_close >= floor_c_prev and -1.0 <= dist_above_box_mult <= cfg.grade_a_dist_mult and retrace_from_peak >= 0.25:
            grade = "A - Prime Watchlist"
        elif c10_close >= box_low and dist_above_box_mult <= 3.0 and retrace_from_peak >= 0.10:
            grade = "B - Valid Holding"
        else:
            if not cfg.include_non_pullback:
                continue
            grade = "C - Extended / Watch"

        signals.append(
            {
                "Pair": pair,
                "Timeframe": timeframe,
                "Grade": grade,
                "C0 Time (UTC)": pd.Timestamp(c0_time).strftime("%Y-%m-%d %H:%M"),
                "C+10 Time (UTC)": pd.Timestamp(c10_time).strftime("%Y-%m-%d %H:%M"),
                "Box Low": round(box_low, 5),
                "Box High": round(box_high, 5),
                "C-1 Floor": round(floor_c_prev, 5),
                "Ceiling": round(local_ceiling, 5),
                "Peak High": round(peak_high, 5),
                "C+10 Close": round(c10_close, 5),
                "Peak (x Box)": round(peak_mult, 2),
                "Retrace %": round(retrace_from_peak * 100.0, 1),
                "Dist to Box (x)": round(dist_above_box_mult, 2),
                # Internal indices for plotting
                "_idx_c0": i,
                "_idx_peak": peak_idx,
                "_idx_c10": i_plus10,
                "_idx_pre_start": pre_slice_start,
            }
        )

    return signals, df


# ---------------------------------------------------------------------------
# Interactive Chart Builder (Plotly)
# ---------------------------------------------------------------------------
def build_signal_chart(df: pd.DataFrame, sig: dict) -> go.Figure:
    i0 = sig["_idx_c0"]
    i10 = sig["_idx_c10"]

    plot_start = max(0, i0 - 28)
    plot_end = min(len(df), i10 + 18)  # Show post-C+10 follow-through if available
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

    # Highlighted C0 Box extending horizontally to C+10
    x_c0 = df.index[i0]
    x_c10 = df.index[i10]
    x_end = df.index[min(len(df) - 1, i10 + 5)]

    fig.add_shape(
        type="rect",
        x0=df.index[max(0, i0 - 1)],
        x1=x_end,
        y0=sig["Box Low"],
        y1=sig["Box High"],
        fillcolor="rgba(165, 179, 134, 0.30)",
        line=dict(color="#6B7E4E", width=1.5, dash="solid"),
        layer="below",
    )

    # C-1 Floor (invalidation line)
    fig.add_shape(
        type="line",
        x0=df.index[max(0, i0 - 1)],
        x1=x_end,
        y0=sig["C-1 Floor"],
        y1=sig["C-1 Floor"],
        line=dict(color="#E53935", width=1.2, dash="dash"),
    )

    # Local ceiling line
    fig.add_shape(
        type="line",
        x0=df.index[max(0, i0 - 12)],
        x1=df.index[min(len(df) - 1, i0 + 2)],
        y0=sig["Ceiling"],
        y1=sig["Ceiling"],
        line=dict(color="#1E88E5", width=1.1, dash="dot"),
    )

    # Vertical marker at exact C+10 candle
    fig.add_vline(
        x=x_c10,
        line_width=1.4,
        line_dash="dashdot",
        line_color="#FF8F00",
    )

    fig.add_annotation(
        x=x_c0,
        y=sig["Box High"],
        text="C0 (Box)",
        showarrow=True,
        arrowhead=2,
        yshift=14,
        bgcolor="#6B7E4E",
        font=dict(color="white", size=11),
    )

    fig.add_annotation(
        x=x_c10,
        y=float(df.iloc[i10]["High"]),
        text="C+10 (Screen)",
        showarrow=True,
        arrowhead=2,
        yshift=22,
        bgcolor="#FF8F00",
        font=dict(color="white", size=11),
    )

    fig.update_layout(
        title=(
            f"{sig['Pair']} • {sig['Timeframe']} | {sig['Grade']} | "
            f"C0: {sig['C0 Time (UTC)']} → C+10: {sig['C+10 Time (UTC)']}"
        ),
        xaxis_title="Time (UTC)",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        height=520,
        margin=dict(l=40, r=30, t=55, b=40),
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Forex RBR +10 Pattern Scanner",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Forex RBR +10 Candle Pattern Scanner")
    st.caption(
        "Scans Forex pairs across H1, H2, H3, H4, H6, and H8 over the last 90 days "
        "for the 3-candle Rally-Base-Rally displacement (C-1, C0 boxed pause, C+1) "
        "qualified strictly at candle C+10."
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("Scanner Settings")

        selected_pairs = st.multiselect(
            "Forex Pairs",
            options=list(DEFAULT_FOREX_PAIRS.keys()),
            default=["CHFJPY", "EURUSD", "GBPUSD", "USDJPY", "EURJPY", "GBPJPY", "AUDUSD", "USDCAD"],
        )

        custom_pairs_raw = st.text_input(
            "Extra Yahoo Tickers (comma-separated, optional)",
            placeholder="e.g. BTC-USD, ETH-USD, XAUUSD=X",
        )

        selected_tfs = st.multiselect(
            "Timeframes",
            options=list(TIMEFRAMES.keys()),
            default=list(TIMEFRAMES.keys()),
        )

        lookback_days = st.slider("Lookback Window (Days)", min_value=14, max_value=180, value=90, step=1)

        with st.expander("Strict Pattern Rules", expanded=False):
            pre_window = st.slider("Pre-Setup Lookback (candles)", 12, 50, 25)
            impulse_mult = st.slider("C-1 & C+1 Min Body (× avg)", 1.0, 2.5, 1.25, 0.05)
            max_upper_wick = st.slider("C-1 Max Upper Wick (% range)", 0.10, 0.50, 0.30, 0.05)
            c0_max_body = st.slider("C0 Max Body (× avg impulse body)", 0.20, 0.80, 0.55, 0.05)
            min_3c_range = st.slider("Min 3-Candle Range (× avg)", 1.5, 4.0, 2.2, 0.1)
            min_peak_box = st.slider("Min Peak Above C0 (× box height)", 1.0, 4.0, 1.5, 0.1)
            grade_a_dist = st.slider("Grade A Max Dist at C+10 (× box)", 0.5, 3.0, 1.5, 0.1)
            require_ceiling = st.checkbox("Require C+1 Close Above Local Ceiling", value=True)
            require_hl = st.checkbox("Require Higher-Low Base Before C-1", value=True)
            include_c = st.checkbox("Also Show Grade C (Extended)", value=False)

        select_all_btn = st.checkbox("Scan All 28 Forex Pairs", value=False)
        run_scan = st.button("🚀 Run Scan", type="primary", use_container_width=True)

    # Assemble pair dict
    pairs_to_scan: Dict[str, str] = {}
    if select_all_btn:
        pairs_to_scan.update(DEFAULT_FOREX_PAIRS)
    else:
        for p in selected_pairs:
            pairs_to_scan[p] = DEFAULT_FOREX_PAIRS[p]

    if custom_pairs_raw.strip():
        for raw in custom_pairs_raw.split(","):
            t = raw.strip().upper()
            if t:
                label = t.replace("=X", "")
                pairs_to_scan[label] = t

    cfg = ScanConfig(
        lookback_days=lookback_days,
        pre_window=pre_window,
        impulse_mult=impulse_mult,
        max_upper_wick_ratio=max_upper_wick,
        c0_max_body_ratio=c0_max_body,
        min_3c_range_mult=min_3c_range,
        min_peak_box_mult=min_peak_box,
        grade_a_dist_mult=grade_a_dist,
        require_ceiling_break=require_ceiling,
        require_higher_low=require_hl,
        include_non_pullback=include_c,
    )

    if run_scan:
        if not pairs_to_scan:
            st.warning("Please select at least one Forex pair.")
            return
        if not selected_tfs:
            st.warning("Please select at least one timeframe.")
            return

        all_signals: List[dict] = []
        cached_dfs: Dict[Tuple[str, str], pd.DataFrame] = {}

        progress_bar = st.progress(0, text="Downloading 1H Forex data & scanning...")
        total_pairs = len(pairs_to_scan)
        missing_pairs: List[str] = []

        for idx, (pair_name, ticker) in enumerate(pairs_to_scan.items(), start=1):
            progress_bar.progress(
                idx / total_pairs,
                text=f"Scanning {pair_name} ({idx}/{total_pairs})...",
            )
            df_1h = fetch_hourly_data(ticker, days=lookback_days)
            if df_1h.empty:
                missing_pairs.append(pair_name)
                continue

            for tf_label in selected_tfs:
                df_tf = resample_ohlc(df_1h, TIMEFRAMES[tf_label])
                sigs, used_df = detect_patterns(df_tf, pair_name, tf_label, cfg)
                if sigs:
                    all_signals.extend(sigs)
                    cached_dfs[(pair_name, tf_label)] = used_df

        progress_bar.empty()

        st.session_state["scan_results"] = all_signals
        st.session_state["scan_dfs"] = cached_dfs
        st.session_state["scan_pairs_count"] = total_pairs
        st.session_state["scan_missing"] = missing_pairs

    # Display Results
    if "scan_results" not in st.session_state:
        st.info(
            "Configure your pairs and strictness settings in the sidebar, then click **Run Scan** "
            "to detect patterns across H1–H8 over the last 90 days."
        )
        return

    signals: List[dict] = st.session_state["scan_results"]
    cached_dfs: Dict[Tuple[str, str], pd.DataFrame] = st.session_state["scan_dfs"]
    missing_pairs: List[str] = st.session_state.get("scan_missing", [])

    if missing_pairs:
        st.warning(f"No data returned by Yahoo Finance for: {', '.join(missing_pairs)}")

    if not signals:
        st.warning(
            "No patterns matched your current strict criteria in this window. "
            "Try loosening **Min Body**, **C0 Max Body**, or unchecking **Require Ceiling Break**."
        )
        return

    df_res = pd.DataFrame(signals)
    display_cols = [
        "Pair",
        "Timeframe",
        "Grade",
        "C0 Time (UTC)",
        "C+10 Time (UTC)",
        "Box Low",
        "Box High",
        "C-1 Floor",
        "Ceiling",
        "Peak High",
        "C+10 Close",
        "Peak (x Box)",
        "Retrace %",
        "Dist to Box (x)",
    ]
    df_display = df_res[display_cols].sort_values(
        by=["C+10 Time (UTC)", "Pair", "Timeframe"], ascending=[False, True, True]
    ).reset_index(drop=True)

    # KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pairs Scanned", st.session_state.get("scan_pairs_count", 0))
    c2.metric("Total Signals", len(df_display))
    c3.metric("Grade A (Prime)", int((df_display["Grade"] == "A - Prime Watchlist").sum()))
    c4.metric("Unique Pairs Found", int(df_display["Pair"].nunique()))

    # Filter controls on results
    f1, f2 = st.columns(2)
    grade_filter = f1.multiselect(
        "Filter by Grade",
        options=sorted(df_display["Grade"].unique().tolist()),
        default=sorted(df_display["Grade"].unique().tolist()),
    )
    tf_filter = f2.multiselect(
        "Filter by Timeframe",
        options=sorted(df_display["Timeframe"].unique().tolist()),
        default=sorted(df_display["Timeframe"].unique().tolist()),
    )

    filtered_df = df_display[
        df_display["Grade"].isin(grade_filter) & df_display["Timeframe"].isin(tf_filter)
    ].reset_index(drop=True)

    st.subheader(f"Detected Signals ({len(filtered_df)})")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Results as CSV",
        data=csv_bytes,
        file_name=f"forex_rbr_plus10_scan_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    # Interactive Chart Inspector
    st.subheader("Interactive Chart Verification")
    if not filtered_df.empty:
        # Match back to raw signal dicts by key
        sig_lookup = {
            f"{s['Pair']} | {s['Timeframe']} | C0: {s['C0 Time (UTC)']} | {s['Grade']}": s
            for s in signals
            if s["Grade"] in grade_filter and s["Timeframe"] in tf_filter
        }
        selected_label = st.selectbox("Select a signal to inspect:", options=list(sig_lookup.keys()))
        chosen_sig = sig_lookup[selected_label]
        chosen_df = cached_dfs.get((chosen_sig["Pair"], chosen_sig["Timeframe"]))
        if chosen_df is not None and not chosen_df.empty:
            fig = build_signal_chart(chosen_df, chosen_sig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Chart data unavailable for this selection.")


if __name__ == "__main__":
    main()
