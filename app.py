"""
Forex RBR (BUY) & DBD (SELL) +10 Candle Pattern Scanner (Streamlit App)
Scans major and cross Forex pairs across H1, H2, H3, H4, H6, and H8 timeframes
over the last 90 days using Yahoo Finance 1H data (resampled cleanly).

Key Strict Pre-Breakout Condition:
  - BULLISH (BUY / Rally-Base-Rally):
      1. Prior sweep low + higher-low accumulation base + local resistance ceiling.
      2. C-1: Strong bullish candle pushing into the ceiling.
      3. C0 : Small-body "boxed" candle formed BEFORE the breakout (at/below ceiling).
      4. C+1: Strong bullish candle confirming the breakout (closes ABOVE C0 high & ceiling).
      5. C+10: Floor (C-1 low) unbroken, expansion peak printed, controlled pullback valid.

  - BEARISH (SELL / Drop-Base-Drop):
      1. Prior sweep high + lower-high distribution base + local support floor.
      2. C-1: Strong bearish candle pushing into the floor.
      3. C0 : Small-body "boxed" candle formed BEFORE the breakdown (at/above floor).
      4. C+1: Strong bearish candle confirming the breakdown (closes BELOW C0 low & floor).
      5. C+10: Ceiling (C-1 high) unbroken, expansion trough printed, controlled pullback valid.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Tuple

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
    scan_buy: bool = True
    scan_sell: bool = True
    pre_window: int = 25                # Candles inspected before C-1 for base/sweep
    avg_window: int = 10                # Window for average candle body/range baseline
    impulse_mult: float = 1.25          # Min body multiple vs avg for C-1 and C+1
    max_close_wick_ratio: float = 0.30  # Max upper wick (BUY) or lower wick (SELL) share of C-1 range
    c0_max_body_ratio: float = 0.55     # Max C0 body vs avg body of (C-1, C+1)
    min_3c_range_mult: float = 2.2      # Combined C-1..C+1 range vs avg range
    min_peak_box_mult: float = 1.5      # Min peak/trough beyond C0 (in box heights)
    grade_a_dist_mult: float = 1.5      # Max distance beyond C0 at C+10 for Grade A
    strict_wick_pre_break: bool = False # If True, entire C0 wick must also stay before breakout level
    require_hl_lh: bool = True          # Require higher-low (BUY) or lower-high (SELL) base
    include_non_pullback: bool = False  # Include Grade C (extended)


# ---------------------------------------------------------------------------
# Data Loading & Resampling
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_hourly_data(ticker: str, days: int) -> pd.DataFrame:
    """Download 1-hour OHLC data from Yahoo Finance with buffer for lookback."""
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

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in required_cols):
        return pd.DataFrame()

    df = df[required_cols].copy()
    df.dropna(how="any", inplace=True)

    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
    else:
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    return df


def resample_ohlc(df_1h: pd.DataFrame, tf_rule: str) -> pd.DataFrame:
    """Resample 1H OHLC dataframe into H1/H2/H3/H4/H6/H8 candles."""
    if df_1h.empty or tf_rule == "1h":
        return df_1h.copy()

    return (
        df_1h.resample(tf_rule, origin="start_day", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna(how="any")
    )


# ---------------------------------------------------------------------------
# Pattern Detection Engine (BUY + SELL with Strict Pre-Breakout C0)
# ---------------------------------------------------------------------------
def detect_patterns(
    df: pd.DataFrame,
    pair: str,
    timeframe: str,
    cfg: ScanConfig,
) -> Tuple[List[dict], pd.DataFrame]:
    """
    Scan a resampled OHLC DataFrame for:
      - BUY  (Bullish RBR with C0 strictly BEFORE breakout, C+1 confirming breakout)
      - SELL (Bearish DBD with C0 strictly BEFORE breakdown, C+1 confirming breakdown)
    Evaluated strictly at candle C+10.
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
    bearish = closes < opens

    cutoff_dt = dt.datetime.utcnow() - dt.timedelta(days=cfg.lookback_days)
    signals: List[dict] = []

    start_idx = max(cfg.pre_window, cfg.avg_window + 2)
    end_idx = len(df) - 10  # Must have at least 10 closed candles after C0

    for i in range(start_idx, end_idx):
        c0_time = times[i]
        if c0_time < cutoff_dt:
            continue

        i_prev = i - 1
        i_next = i + 1
        i_plus10 = i + 10

        base_start = max(0, i_prev - cfg.avg_window)
        avg_body = float(np.mean(bodies[base_start:i_prev]))
        avg_range = float(np.mean(ranges[base_start:i_prev]))
        if avg_body <= 0 or avg_range <= 0:
            continue

        total_3c_range = max(highs[i_prev], highs[i], highs[i_next]) - min(
            lows[i_prev], lows[i], lows[i_next]
        )
        if total_3c_range < cfg.min_3c_range_mult * avg_range:
            continue

        pre_slice_start = max(0, i_prev - cfg.pre_window)
        pre_lows = lows[pre_slice_start:i_prev]
        pre_highs = highs[pre_slice_start:i_prev]
        if len(pre_lows) < 8:
            continue

        # Exclude very recent 2 candles when estimating base level cluster?
        # Use the last 12 candles before C-1 to capture the immediate breakout boundary.
        level_window = min(len(pre_highs), 12)
        box_low = float(lows[i])
        box_high = float(highs[i])
        box_height = max(box_high - box_low, avg_range * 0.25)

        # ===================================================================
        # 1) BULLISH (BUY) PATTERN
        # ===================================================================
        if cfg.scan_buy and bullish[i_prev] and bullish[i_next]:
            passed = True

            # C-1 strong bullish ignition candle closing near its high
            if bodies[i_prev] < cfg.impulse_mult * avg_body:
                passed = False
            elif ((highs[i_prev] - closes[i_prev]) / ranges[i_prev]) > cfg.max_close_wick_ratio:
                passed = False

            # C+1 strong bullish breakout candle closing above C0 high
            if passed and (bodies[i_next] < cfg.impulse_mult * avg_body or closes[i_next] <= box_high):
                passed = False

            # C0 small-body pause candle tucked above C-1 midpoint
            if passed:
                avg_imp_body = 0.5 * (bodies[i_prev] + bodies[i_next])
                c_prev_mid = opens[i_prev] + 0.5 * (closes[i_prev] - opens[i_prev])
                if bodies[i] > cfg.c0_max_body_ratio * avg_imp_body or box_low < c_prev_mid:
                    passed = False

            # Pre-setup base: sweep low, prior drop, higher-low base, resistance ceiling
            if passed:
                sweep_rel_idx = int(np.argmin(pre_lows))
                sweep_low = float(pre_lows[sweep_rel_idx])
                pre_peak = float(np.max(pre_highs[: max(1, sweep_rel_idx + 1)]))
                local_ceiling = float(np.percentile(pre_highs[-level_window:], 85))

                if pre_peak - sweep_low < 1.5 * avg_range:
                    passed = False

                if passed and cfg.require_hl_lh:
                    if sweep_rel_idx >= len(pre_lows) - 2:
                        passed = False
                    else:
                        recent_low = float(np.min(pre_lows[max(sweep_rel_idx + 1, len(pre_lows) - 8) :]))
                        if recent_low <= sweep_low:
                            passed = False

                # -----------------------------------------------------------
                # STRICT NEW CONDITION:
                # C0 (boxed candle) MUST form BEFORE the breakout (at/below ceiling),
                # and C+1 MUST confirm the breakout (close cleanly ABOVE ceiling)!
                # -----------------------------------------------------------
                if passed:
                    if cfg.strict_wick_pre_break:
                        c0_before_breakout = box_high <= local_ceiling
                    else:
                        c0_before_breakout = max(opens[i], closes[i]) <= local_ceiling

                    c_next_confirms_breakout = closes[i_next] > local_ceiling

                    if not (c0_before_breakout and c_next_confirms_breakout):
                        passed = False

                # +10 Candle Screening Rule
                if passed:
                    floor_inval = float(lows[i_prev])
                    after_low_bodies = np.minimum(
                        opens[i + 2 : i_plus10 + 1], closes[i + 2 : i_plus10 + 1]
                    )
                    after_closes = closes[i + 2 : i_plus10 + 1]
                    after_highs = highs[i + 2 : i_plus10 + 1]

                    if float(np.min(after_closes)) < floor_inval or float(np.min(after_low_bodies)) < floor_inval:
                        passed = False

                if passed:
                    peak_rel = int(np.argmax(after_highs))
                    peak_high = float(after_highs[peak_rel])
                    peak_idx = i + 2 + peak_rel
                    peak_mult = (peak_high - box_high) / box_height
                    if peak_mult >= cfg.min_peak_box_mult:
                        c10_close = float(closes[i_plus10])
                        c10_time = times[i_plus10]
                        dist_mult = (c10_close - box_high) / box_height
                        retrace_pct = (peak_high - c10_close) / max(peak_high - box_low, 1e-10)

                        if c10_close >= floor_inval and -1.0 <= dist_mult <= cfg.grade_a_dist_mult and retrace_pct >= 0.25:
                            grade = "A - Prime Watchlist"
                        elif c10_close >= box_low and dist_mult <= 3.0 and retrace_pct >= 0.10:
                            grade = "B - Valid Holding"
                        elif cfg.include_non_pullback:
                            grade = "C - Extended / Watch"
                        else:
                            grade = None

                        if grade is not None:
                            signals.append(
                                {
                                    "Direction": "BUY",
                                    "Pair": pair,
                                    "Timeframe": timeframe,
                                    "Grade": grade,
                                    "C0 Time (UTC)": pd.Timestamp(c0_time).strftime("%Y-%m-%d %H:%M"),
                                    "C+10 Time (UTC)": pd.Timestamp(c10_time).strftime("%Y-%m-%d %H:%M"),
                                    "Box Low": round(box_low, 5),
                                    "Box High": round(box_high, 5),
                                    "Breakout Level": round(local_ceiling, 5),
                                    "Invalidation": round(floor_inval, 5),
                                    "Peak/Trough": round(peak_high, 5),
                                    "C+10 Close": round(c10_close, 5),
                                    "Move (x Box)": round(peak_mult, 2),
                                    "Retrace %": round(retrace_pct * 100.0, 1),
                                    "Dist to Box (x)": round(dist_mult, 2),
                                    "_idx_c0": i,
                                    "_idx_extreme": peak_idx,
                                    "_idx_c10": i_plus10,
                                    "_idx_pre_start": pre_slice_start,
                                }
                            )

        # ===================================================================
        # 2) BEARISH (SELL) PATTERN — EXACT MIRROR
        # ===================================================================
        if cfg.scan_sell and bearish[i_prev] and bearish[i_next]:
            passed = True

            # C-1 strong bearish ignition candle closing near its low
            if bodies[i_prev] < cfg.impulse_mult * avg_body:
                passed = False
            elif ((closes[i_prev] - lows[i_prev]) / ranges[i_prev]) > cfg.max_close_wick_ratio:
                passed = False

            # C+1 strong bearish breakdown candle closing below C0 low
            if passed and (bodies[i_next] < cfg.impulse_mult * avg_body or closes[i_next] >= box_low):
                passed = False

            # C0 small-body pause candle tucked below C-1 midpoint
            if passed:
                avg_imp_body = 0.5 * (bodies[i_prev] + bodies[i_next])
                c_prev_mid = opens[i_prev] - 0.5 * (opens[i_prev] - closes[i_prev])
                if bodies[i] > cfg.c0_max_body_ratio * avg_imp_body or box_high > c_prev_mid:
                    passed = False

            # Pre-setup distribution: sweep high, prior rally, lower-high base, support floor
            if passed:
                sweep_rel_idx = int(np.argmax(pre_highs))
                sweep_high = float(pre_highs[sweep_rel_idx])
                pre_trough = float(np.min(pre_lows[: max(1, sweep_rel_idx + 1)]))
                local_floor = float(np.percentile(pre_lows[-level_window:], 15))

                if sweep_high - pre_trough < 1.5 * avg_range:
                    passed = False

                if passed and cfg.require_hl_lh:
                    if sweep_rel_idx >= len(pre_highs) - 2:
                        passed = False
                    else:
                        recent_high = float(np.max(pre_highs[max(sweep_rel_idx + 1, len(pre_highs) - 8) :]))
                        if recent_high >= sweep_high:
                            passed = False

                # -----------------------------------------------------------
                # STRICT NEW CONDITION (BEARISH MIRROR):
                # C0 (boxed candle) MUST form BEFORE the breakdown (at/above floor),
                # and C+1 MUST confirm the breakdown (close cleanly BELOW floor)!
                # -----------------------------------------------------------
                if passed:
                    if cfg.strict_wick_pre_break:
                        c0_before_breakdown = box_low >= local_floor
                    else:
                        c0_before_breakdown = min(opens[i], closes[i]) >= local_floor

                    c_next_confirms_breakdown = closes[i_next] < local_floor

                    if not (c0_before_breakdown and c_next_confirms_breakdown):
                        passed = False

                # +10 Candle Screening Rule (Bearish Mirror)
                if passed:
                    ceil_inval = float(highs[i_prev])
                    after_high_bodies = np.maximum(
                        opens[i + 2 : i_plus10 + 1], closes[i + 2 : i_plus10 + 1]
                    )
                    after_closes = closes[i + 2 : i_plus10 + 1]
                    after_lows = lows[i + 2 : i_plus10 + 1]

                    if float(np.max(after_closes)) > ceil_inval or float(np.max(after_high_bodies)) > ceil_inval:
                        passed = False

                if passed:
                    trough_rel = int(np.argmin(after_lows))
                    trough_low = float(after_lows[trough_rel])
                    trough_idx = i + 2 + trough_rel
                    trough_mult = (box_low - trough_low) / box_height
                    if trough_mult >= cfg.min_peak_box_mult:
                        c10_close = float(closes[i_plus10])
                        c10_time = times[i_plus10]
                        dist_mult = (box_low - c10_close) / box_height
                        retrace_pct = (c10_close - trough_low) / max(box_high - trough_low, 1e-10)

                        if c10_close <= ceil_inval and -1.0 <= dist_mult <= cfg.grade_a_dist_mult and retrace_pct >= 0.25:
                            grade = "A - Prime Watchlist"
                        elif c10_close <= box_high and dist_mult <= 3.0 and retrace_pct >= 0.10:
                            grade = "B - Valid Holding"
                        elif cfg.include_non_pullback:
                            grade = "C - Extended / Watch"
                        else:
                            grade = None

                        if grade is not None:
                            signals.append(
                                {
                                    "Direction": "SELL",
                                    "Pair": pair,
                                    "Timeframe": timeframe,
                                    "Grade": grade,
                                    "C0 Time (UTC)": pd.Timestamp(c0_time).strftime("%Y-%m-%d %H:%M"),
                                    "C+10 Time (UTC)": pd.Timestamp(c10_time).strftime("%Y-%m-%d %H:%M"),
                                    "Box Low": round(box_low, 5),
                                    "Box High": round(box_high, 5),
                                    "Breakout Level": round(local_floor, 5),
                                    "Invalidation": round(ceil_inval, 5),
                                    "Peak/Trough": round(trough_low, 5),
                                    "C+10 Close": round(c10_close, 5),
                                    "Move (x Box)": round(trough_mult, 2),
                                    "Retrace %": round(retrace_pct * 100.0, 1),
                                    "Dist to Box (x)": round(dist_mult, 2),
                                    "_idx_c0": i,
                                    "_idx_extreme": trough_idx,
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
    is_buy = sig["Direction"] == "BUY"

    plot_start = max(0, i0 - 28)
    plot_end = min(len(df), i10 + 18)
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
    x_c10 = df.index[i10]
    x_end = df.index[min(len(df) - 1, i10 + 5)]

    # Shaded C0 Box (before breakout/breakdown)
    box_fill = "rgba(107, 158, 92, 0.28)" if is_buy else "rgba(229, 83, 83, 0.22)"
    box_border = "#4E7A42" if is_buy else "#C62828"
    fig.add_shape(
        type="rect",
        x0=df.index[max(0, i0 - 1)],
        x1=x_end,
        y0=sig["Box Low"],
        y1=sig["Box High"],
        fillcolor=box_fill,
        line=dict(color=box_border, width=1.5),
        layer="below",
    )

    # Invalidation line (C-1 low for BUY, C-1 high for SELL)
    fig.add_shape(
        type="line",
        x0=df.index[max(0, i0 - 1)],
        x1=x_end,
        y0=sig["Invalidation"],
        y1=sig["Invalidation"],
        line=dict(color="#D32F2F", width=1.2, dash="dash"),
    )

    # Breakout / Breakdown boundary (resistance ceiling for BUY, support floor for SELL)
    lvl_color = "#1E88E5" if is_buy else "#8E24AA"
    lvl_label = "Resistance Ceiling" if is_buy else "Support Floor"
    fig.add_shape(
        type="line",
        x0=df.index[max(0, i0 - 12)],
        x1=df.index[min(len(df) - 1, i0 + 3)],
        y0=sig["Breakout Level"],
        y1=sig["Breakout Level"],
        line=dict(color=lvl_color, width=1.4, dash="dot"),
    )

    # Vertical marker at exact C+10
    fig.add_vline(x=x_c10, line_width=1.4, line_dash="dashdot", line_color="#FF8F00")

    fig.add_annotation(
        x=x_c0,
        y=sig["Box High"] if is_buy else sig["Box Low"],
        text="C0 Box (Pre-Break)",
        showarrow=True,
        arrowhead=2,
        yshift=16 if is_buy else -16,
        bgcolor=box_border,
        font=dict(color="white", size=11),
    )

    fig.add_annotation(
        x=x_c10,
        y=float(df.iloc[i10]["High"]) if is_buy else float(df.iloc[i10]["Low"]),
        text="C+10 (Screen)",
        showarrow=True,
        arrowhead=2,
        yshift=22 if is_buy else -22,
        bgcolor="#FF8F00",
        font=dict(color="white", size=11),
    )

    fig.add_annotation(
        x=df.index[max(0, i0 - 10)],
        y=sig["Breakout Level"],
        text=lvl_label,
        showarrow=False,
        yshift=10 if is_buy else -10,
        font=dict(color=lvl_color, size=10),
    )

    icon = "🟢 BUY" if is_buy else "🔴 SELL"
    fig.update_layout(
        title=(
            f"{icon} | {sig['Pair']} • {sig['Timeframe']} | {sig['Grade']} | "
            f"C0: {sig['C0 Time (UTC)']} → C+10: {sig['C+10 Time (UTC)']}"
        ),
        xaxis_title="Time (UTC)",
        yaxis_title="Price",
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
        page_title="Forex BUY & SELL RBR/DBD +10 Scanner",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Forex BUY (RBR) & SELL (DBD) +10 Pattern Scanner")
    st.caption(
        "Strict pre-breakout logic: **C-1** pushes into the level → **C0 (boxed)** forms "
        "**before** the breakout/breakdown → **C+1** confirms the breakout/breakdown → "
        "pair is shortlisted strictly at candle **C+10**."
    )

    with st.sidebar:
        st.header("Scanner Settings")

        direction_choice = st.radio(
            "Pattern Direction",
            options=["Both (BUY & SELL)", "BUY Only (Bullish)", "SELL Only (Bearish)"],
            index=0,
        )

        selected_pairs = st.multiselect(
            "Forex Pairs",
            options=list(DEFAULT_FOREX_PAIRS.keys()),
            default=["CHFJPY", "EURUSD", "GBPUSD", "USDJPY", "EURJPY", "GBPJPY", "AUDUSD", "USDCAD"],
        )

        custom_pairs_raw = st.text_input(
            "Extra Yahoo Tickers (comma-separated, optional)",
            placeholder="e.g. BTC-USD, ETH-USD, GC=F",
        )

        selected_tfs = st.multiselect(
            "Timeframes",
            options=list(TIMEFRAMES.keys()),
            default=list(TIMEFRAMES.keys()),
        )

        lookback_days = st.slider("Lookback Window (Days)", min_value=14, max_value=180, value=90, step=1)

        with st.expander("Strict Pattern Rules", expanded=False):
            strict_wick_pre_break = st.checkbox(
                "Strict Wick Pre-Breakout (entire C0 wick inside level)",
                value=False,
                help="Unchecked = C0 body stays before breakout level. Checked = even C0's wick cannot pierce the level.",
            )
            pre_window = st.slider("Pre-Setup Lookback (candles)", 12, 50, 25)
            impulse_mult = st.slider("C-1 & C+1 Min Body (× avg)", 1.0, 2.5, 1.25, 0.05)
            max_close_wick = st.slider("C-1 Max Counter-Wick (% range)", 0.10, 0.50, 0.30, 0.05)
            c0_max_body = st.slider("C0 Max Body (× avg impulse body)", 0.20, 0.80, 0.55, 0.05)
            min_3c_range = st.slider("Min 3-Candle Range (× avg)", 1.5, 4.0, 2.2, 0.1)
            min_peak_box = st.slider("Min Move Beyond C0 (× box height)", 1.0, 4.0, 1.5, 0.1)
            grade_a_dist = st.slider("Grade A Max Dist at C+10 (× box)", 0.5, 3.0, 1.5, 0.1)
            require_hl_lh = st.checkbox("Require Higher-Low (BUY) / Lower-High (SELL) Base", value=True)
            include_c = st.checkbox("Also Show Grade C (Extended)", value=False)

        select_all_btn = st.checkbox("Scan All 28 Forex Pairs", value=False)
        run_scan = st.button("🚀 Run Scan", type="primary", use_container_width=True)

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
                pairs_to_scan[t.replace("=X", "")] = t

    cfg = ScanConfig(
        lookback_days=lookback_days,
        scan_buy=direction_choice in ("Both (BUY & SELL)", "BUY Only (Bullish)"),
        scan_sell=direction_choice in ("Both (BUY & SELL)", "SELL Only (Bearish)"),
        pre_window=pre_window,
        impulse_mult=impulse_mult,
        max_close_wick_ratio=max_close_wick,
        c0_max_body_ratio=c0_max_body,
        min_3c_range_mult=min_3c_range,
        min_peak_box_mult=min_peak_box,
        grade_a_dist_mult=grade_a_dist,
        strict_wick_pre_break=strict_wick_pre_break,
        require_hl_lh=require_hl_lh,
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
        missing_pairs: List[str] = []

        progress_bar = st.progress(0, text="Downloading 1H Forex data & scanning...")
        total_pairs = len(pairs_to_scan)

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

    if "scan_results" not in st.session_state:
        st.info(
            "Choose your direction (**BUY**, **SELL**, or **Both**), Forex pairs, and timeframes "
            "in the sidebar, then click **Run Scan**."
        )
        return

    signals: List[dict] = st.session_state["scan_results"]
    cached_dfs: Dict[Tuple[str, str], pd.DataFrame] = st.session_state["scan_dfs"]
    missing_pairs: List[str] = st.session_state.get("scan_missing", [])

    if missing_pairs:
        st.warning(f"No data returned by Yahoo Finance for: {', '.join(missing_pairs)}")

    if not signals:
        st.warning(
            "No patterns matched your current strict pre-breakout criteria in this window. "
            "Try loosening **Min Body**, **C0 Max Body**, or leaving **Strict Wick Pre-Breakout** unchecked."
        )
        return

    display_cols = [
        "Direction",
        "Pair",
        "Timeframe",
        "Grade",
        "C0 Time (UTC)",
        "C+10 Time (UTC)",
        "Box Low",
        "Box High",
        "Breakout Level",
        "Invalidation",
        "Peak/Trough",
        "C+10 Close",
        "Move (x Box)",
        "Retrace %",
        "Dist to Box (x)",
    ]
    df_all = (
        pd.DataFrame(signals)[display_cols]
        .sort_values(by=["C+10 Time (UTC)", "Direction", "Pair", "Timeframe"], ascending=[False, True, True, True])
        .reset_index(drop=True)
    )

    df_buy = df_all[df_all["Direction"] == "BUY"].reset_index(drop=True)
    df_sell = df_all[df_all["Direction"] == "SELL"].reset_index(drop=True)

    # KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pairs Scanned", st.session_state.get("scan_pairs_count", 0))
    c2.metric("Total Signals", len(df_all))
    c3.metric("🟢 BUY Shortlist", f"{len(df_buy)} ({int((df_buy['Grade'] == 'A - Prime Watchlist').sum())} Grade A)")
    c4.metric("🔴 SELL Shortlist", f"{len(df_sell)} ({int((df_sell['Grade'] == 'A - Prime Watchlist').sum())} Grade A)")

    # Shared filters
    f1, f2 = st.columns(2)
    grade_filter = f1.multiselect(
        "Filter by Grade",
        options=sorted(df_all["Grade"].unique().tolist()),
        default=sorted(df_all["Grade"].unique().tolist()),
    )
    tf_filter = f2.multiselect(
        "Filter by Timeframe",
        options=sorted(df_all["Timeframe"].unique().tolist()),
        default=sorted(df_all["Timeframe"].unique().tolist()),
    )

    filtered_all = df_all[df_all["Grade"].isin(grade_filter) & df_all["Timeframe"].isin(tf_filter)].reset_index(drop=True)
    filtered_buy = filtered_all[filtered_all["Direction"] == "BUY"].reset_index(drop=True)
    filtered_sell = filtered_all[filtered_all["Direction"] == "SELL"].reset_index(drop=True)

    # Separate tabs for All / BUY Shortlist / SELL Shortlist
    tab_all, tab_buy, tab_sell = st.tabs(
        [
            f"All Signals ({len(filtered_all)})",
            f"🟢 BUY Shortlist ({len(filtered_buy)})",
            f"🔴 SELL Shortlist ({len(filtered_sell)})",
        ]
    )

    with tab_all:
        st.dataframe(filtered_all, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download All Signals (CSV)",
            data=filtered_all.to_csv(index=False).encode("utf-8"),
            file_name=f"forex_all_signals_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

    with tab_buy:
        if filtered_buy.empty:
            st.info("No BUY signals match the active filters.")
        else:
            st.dataframe(filtered_buy, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download BUY Shortlist (CSV)",
                data=filtered_buy.to_csv(index=False).encode("utf-8"),
                file_name=f"forex_buy_shortlist_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

    with tab_sell:
        if filtered_sell.empty:
            st.info("No SELL signals match the active filters.")
        else:
            st.dataframe(filtered_sell, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download SELL Shortlist (CSV)",
                data=filtered_sell.to_csv(index=False).encode("utf-8"),
                file_name=f"forex_sell_shortlist_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

    # Interactive Chart Verification
    st.subheader("Interactive Chart Verification")
    sig_lookup = {
        f"{'🟢' if s['Direction']=='BUY' else '🔴'} {s['Direction']} | {s['Pair']} | {s['Timeframe']} | C0: {s['C0 Time (UTC)']} | {s['Grade']}": s
        for s in signals
        if s["Grade"] in grade_filter and s["Timeframe"] in tf_filter
    }
    if sig_lookup:
        selected_label = st.selectbox("Select a signal to inspect:", options=list(sig_lookup.keys()))
        chosen_sig = sig_lookup[selected_label]
        chosen_df = cached_dfs.get((chosen_sig["Pair"], chosen_sig["Timeframe"]))
        if chosen_df is not None and not chosen_df.empty:
            st.plotly_chart(build_signal_chart(chosen_df, chosen_sig), use_container_width=True)
        else:
            st.info("Chart data unavailable for this selection.")


if __name__ == "__main__":
    main()
