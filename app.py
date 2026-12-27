"""
Forex Bullish RBR +3 Candle Pattern Scanner (1–5 Box Candles)
Scans major and cross Forex pairs across H1, H2, and H4 timeframes
over the last 90 days using Yahoo Finance 1H data (resampled cleanly).

Strict Bullish (BUY) Rules:
  1. Pre-Setup Base: Prior downward leg into a swing low + higher-low base
     + local resistance ceiling.
  2. Single Bullish Candle Before Box: C-2 MUST be bearish or doji (NOT bullish).
     If 2+ consecutive bullish candles precede the box, the pattern is discarded.
  3. C-1 (1st Bullish Candle): Strong bullish ignition candle closing near its high.
  4. Box Zone (1 to 5 Pause Candles): 1, 2, 3, 4, or 5 small-body candles formed
     strictly BEFORE the breakout (at or below local resistance ceiling) and
     holding above C-1's body midpoint.
  5. C+1 (Breakout Confirmation Candle): Strong bullish candle immediately after
     the box, closing cleanly ABOVE both the box high and the local resistance ceiling.
  6. Symmetry Rule: C-1 and C+1 body sizes must match within max 20% tolerance.
  7. +3 Confirmation Rule: Evaluated strictly at the 3rd candle after the box ends
     (C+3) — zero body closes below C-1's low on C+2 or C+3.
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

# Only H1, H2, and H4 timeframes
TIMEFRAMES: Dict[str, str] = {
    "H1": "1h",
    "H2": "2h",
    "H4": "4h",
}

MIN_BOX_CANDLES = 1
MAX_BOX_CANDLES = 5
CONFIRM_CANDLES = 3  # Fixed confirmation window: 3 candles after the box ends


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class ScanConfig:
    lookback_days: int = 90
    pre_window: int = 25                  # Candles inspected before C-1 for base/sweep
    avg_window: int = 10                  # Window for average candle body/range baseline
    impulse_mult: float = 1.25            # Min body multiple vs avg for C-1 and C+1
    max_body_diff_ratio: float = 0.20     # Max 20% body difference between C-1 and C+1
    max_upper_wick_ratio: float = 0.30    # Max upper wick share of C-1 range
    box_max_body_ratio: float = 0.55      # Max body of each box candle vs avg(C-1, C+1)
    min_peak_box_mult: float = 1.2        # Min peak above box high (in box heights)
    grade_a_dist_mult: float = 2.0        # Max distance above box high at C+3 for Grade A
    strict_wick_pre_break: bool = False   # If True, entire box wicks must stay <= ceiling
    require_single_bull_before: bool = True  # Discard if C-2 is also bullish
    require_higher_low: bool = True       # Require higher-low base before C-1
    include_extended: bool = True         # Include Grade C (strong follow-through)
    min_box_candles: int = MIN_BOX_CANDLES
    max_box_candles: int = MAX_BOX_CANDLES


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
    """Resample 1H OHLC dataframe into H1, H2, or H4 candles."""
    if df_1h.empty or tf_rule == "1h":
        return df_1h.copy()

    return (
        df_1h.resample(tf_rule, origin="start_day", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna(how="any")
    )


# ---------------------------------------------------------------------------
# Pattern Detection Engine (1–5 Box Candles • Single Bull Before • 20% Sym)
# ---------------------------------------------------------------------------
def detect_patterns(
    df: pd.DataFrame,
    pair: str,
    timeframe: str,
    cfg: ScanConfig,
) -> Tuple[List[dict], pd.DataFrame]:
    min_needed = cfg.pre_window + cfg.avg_window + cfg.max_box_candles + CONFIRM_CANDLES + 3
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
    end_idx = len(df) - (cfg.min_box_candles + CONFIRM_CANDLES + 1)

    for i_prev in range(start_idx, end_idx):
        # 1. C-1 MUST be bullish
        if not bullish[i_prev]:
            continue

        # 2. ONLY ONE bullish candle immediately before the box (discard if C-2 is bullish)
        if cfg.require_single_bull_before and bullish[i_prev - 1]:
            continue

        # Check lookback date cutoff on the first box candle
        i_box_start = i_prev + 1
        if times[i_box_start] < cutoff_dt:
            continue

        # Baseline body/range averages before C-1
        base_start = max(0, i_prev - cfg.avg_window)
        avg_body = float(np.mean(bodies[base_start:i_prev]))
        avg_range = float(np.mean(ranges[base_start:i_prev]))
        if avg_body <= 0 or avg_range <= 0:
            continue

        # C-1 must be a strong bullish ignition candle closing near its high
        if bodies[i_prev] < cfg.impulse_mult * avg_body:
            continue
        if ((highs[i_prev] - closes[i_prev]) / ranges[i_prev]) > cfg.max_upper_wick_ratio:
            continue

        # Pre-setup base checks (shared across all candidate box lengths k=1..5)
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

        c_prev_mid = opens[i_prev] + 0.5 * (closes[i_prev] - opens[i_prev])
        floor_inval = float(lows[i_prev])

        # Try box sizes k = 1, 2, 3, 4, 5 candles
        for k in range(cfg.min_box_candles, cfg.max_box_candles + 1):
            i_box_end = i_box_start + k - 1
            i_next = i_box_end + 1            # C+1 breakout candle right after box
            i_confirm = i_box_end + CONFIRM_CANDLES  # C+3 (3rd candle after box ends)

            if i_confirm >= len(df):
                break

            # C+1 must be a strong bullish candle confirming breakout
            if not bullish[i_next]:
                continue
            if bodies[i_next] < cfg.impulse_mult * avg_body:
                continue

            # 20% body symmetry rule between C-1 and C+1
            max_imp_body = max(bodies[i_prev], bodies[i_next])
            body_diff_ratio = abs(bodies[i_prev] - bodies[i_next]) / max(max_imp_body, 1e-10)
            if body_diff_ratio > cfg.max_body_diff_ratio:
                continue

            # Validate ALL k candles inside the box zone
            box_slice = slice(i_box_start, i_box_end + 1)
            box_opens = opens[box_slice]
            box_highs = highs[box_slice]
            box_lows = lows[box_slice]
            box_closes = closes[box_slice]
            box_bodies = bodies[box_slice]

            avg_imp_body = 0.5 * (bodies[i_prev] + bodies[i_next])

            # Each box candle must be small-bodied and hold above C-1's body midpoint
            if float(np.max(box_bodies)) > cfg.box_max_body_ratio * avg_imp_body:
                continue
            if float(np.min(box_lows)) < c_prev_mid:
                continue

            box_low = float(np.min(box_lows))
            box_high = float(np.max(box_highs))
            box_height = max(box_high - box_low, avg_range * 0.25)

            # STRICT PRE-BREAKOUT CONDITION:
            # EVERY boxed candle must form BEFORE breakout (at/below resistance ceiling)
            if cfg.strict_wick_pre_break:
                box_before_breakout = float(np.max(box_highs)) <= local_ceiling
            else:
                box_before_breakout = float(np.max(np.maximum(box_opens, box_closes))) <= local_ceiling

            if not box_before_breakout:
                continue

            # C+1 must close cleanly ABOVE both the box high AND resistance ceiling
            if closes[i_next] <= box_high or closes[i_next] <= local_ceiling:
                continue

            # +3 CONFIRMATION RULE (check candles C+2 and C+3 after box ends)
            after_low_bodies = np.minimum(
                opens[i_next + 1 : i_confirm + 1], closes[i_next + 1 : i_confirm + 1]
            )
            after_closes = closes[i_next + 1 : i_confirm + 1]

            if float(np.min(after_closes)) < floor_inval or float(np.min(after_low_bodies)) < floor_inval:
                continue

            # Peak across C+1..C+3 after box ends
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

            signals.append(
                {
                    "Pair": pair,
                    "Timeframe": timeframe,
                    "Box Candles": k,
                    "Grade": grade,
                    "Box Start (UTC)": pd.Timestamp(times[i_box_start]).strftime("%Y-%m-%d %H:%M"),
                    "C+3 Time (UTC)": pd.Timestamp(c3_time).strftime("%Y-%m-%d %H:%M"),
                    "Body Diff %": round(body_diff_ratio * 100.0, 1),
                    "Box Low": round(box_low, 5),
                    "Box High": round(box_high, 5),
                    "Ceiling": round(local_ceiling, 5),
                    "C-1 Floor": round(floor_inval, 5),
                    "Peak High": round(peak_high, 5),
                    "C+3 Close": round(c3_close, 5),
                    "Peak (x Box)": round(peak_mult, 2),
                    "Dist to Box (x)": round(dist_mult, 2),
                    "_idx_c_prev": i_prev,
                    "_idx_box_start": i_box_start,
                    "_idx_box_end": i_box_end,
                    "_idx_peak": peak_idx,
                    "_idx_c3": i_confirm,
                }
            )
            # Found the valid box length for this C-1 candle; move to next C-1
            break

    return signals, df


# ---------------------------------------------------------------------------
# Interactive Chart Builder (Plotly)
# ---------------------------------------------------------------------------
def build_signal_chart(df: pd.DataFrame, sig: dict) -> go.Figure:
    i_prev = sig["_idx_c_prev"]
    i_bs = sig["_idx_box_start"]
    i_be = sig["_idx_box_end"]
    i3 = sig["_idx_c3"]
    k = sig["Box Candles"]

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

    x_bs = df.index[i_bs]
    x_be = df.index[i_be]
    x_c3 = df.index[i3]
    x_end = df.index[min(len(df) - 1, i3 + 5)]

    # Shaded Box Zone spanning all k box candles and extending past C+3
    fig.add_shape(
        type="rect",
        x0=x_bs,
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
        x1=df.index[min(len(df) - 1, i_be + 3)],
        y0=sig["Ceiling"],
        y1=sig["Ceiling"],
        line=dict(color="#1E88E5", width=1.4, dash="dot"),
    )

    # Vertical marker at C+3
    fig.add_vline(x=x_c3, line_width=1.4, line_dash="dashdot", line_color="#FF8F00")

    box_label = f"Box ({k} candle)" if k == 1 else f"Box ({k} candles)"
    fig.add_annotation(
        x=x_be,
        y=sig["Box High"],
        text=box_label,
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
            f"🟢 BUY | {sig['Pair']} • {sig['Timeframe']} | {box_label} | "
            f"Body Diff: {sig['Body Diff %']}% | {sig['Grade']}"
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
        page_title="Forex Bullish RBR +3 Pattern Scanner",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Forex Bullish RBR +3 Pattern Scanner (1–5 Box Candles)")
    st.caption(
        "Scans **H1, H2, and H4** for the **BUY** setup: **C-2** (bearish/doji) → "
        "**C-1** (ONLY bullish candle) → **Box (1–5 candles before breakout)** → "
        "**C+1** (breakout confirmation, **≤20%** body diff vs C-1) → confirmed at **C+3**."
    )

    with st.sidebar:
        st.header("Scanner Settings")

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
            "Timeframes (H1, H2, H4)",
            options=list(TIMEFRAMES.keys()),
            default=list(TIMEFRAMES.keys()),
        )

        lookback_days = st.slider("Lookback Window (Days)", min_value=14, max_value=180, value=90, step=1)

        with st.expander("Strict Pattern Rules", expanded=False):
            box_range = st.slider(
                "Allowed Box Candle Count",
                min_value=1,
                max_value=5,
                value=(1, 5),
                step=1,
                help="Allows 1, 2, 3, 4, or 5 small-body pause candles inside the box before breakout.",
            )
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
                "Strict Wick Pre-Breakout (entire box wicks below ceiling)",
                value=False,
            )
            pre_window = st.slider("Pre-Setup Lookback (candles)", 12, 50, 25)
            impulse_mult = st.slider("C-1 & C+1 Min Body (× avg)", 1.0, 2.5, 1.25, 0.05)
            max_upper_wick = st.slider("C-1 Max Upper Wick (% range)", 0.10, 0.50, 0.30, 0.05)
            box_max_body = st.slider("Box Candle Max Body (× avg impulse body)", 0.20, 0.80, 0.55, 0.05)
            min_peak_box = st.slider("Min Peak Above Box (× box height)", 0.8, 4.0, 1.2, 0.1)
            grade_a_dist = st.slider("Grade A Max Dist at C+3 (× box)", 0.5, 4.0, 2.0, 0.1)
            require_hl = st.checkbox("Require Higher-Low Base Before C-1", value=True)
            include_c = st.checkbox("Show Grade C (Extended)", value=True)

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
        pre_window=pre_window,
        impulse_mult=impulse_mult,
        max_body_diff_ratio=max_body_diff_pct / 100.0,
        max_upper_wick_ratio=max_upper_wick,
        box_max_body_ratio=box_max_body,
        min_peak_box_mult=min_peak_box,
        grade_a_dist_mult=grade_a_dist,
        strict_wick_pre_break=strict_wick_pre_break,
        require_single_bull_before=require_single_bull,
        require_higher_low=require_hl,
        include_extended=include_c,
        min_box_candles=box_range[0],
        max_box_candles=box_range[1],
    )

    if run_scan:
        if not pairs_to_scan:
            st.warning("Please select at least one Forex pair.")
            return
        if not selected_tfs:
            st.warning("Please select at least one timeframe (H1, H2, or H4).")
            return

        all_signals: List[dict] = []
        cached_dfs: Dict[Tuple[str, str], pd.DataFrame] = {}
        missing_pairs: List[str] = []

        progress_bar = st.progress(0, text="Downloading 1H Forex data & scanning H1/H2/H4...")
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
            "Select your Forex pairs and timeframes (**H1, H2, H4**) in the sidebar, "
            "then click **Run Scan**."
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
            "Try loosening **C-1 vs C+1 Max Body Difference %** or **Min Body (× avg)**."
        )
        return

    display_cols = [
        "Pair",
        "Timeframe",
        "Box Candles",
        "Grade",
        "Box Start (UTC)",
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
        .sort_values(by=["C+3 Time (UTC)", "Pair", "Timeframe"], ascending=[False, True, True])
        .reset_index(drop=True)
    )

    # KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pairs Scanned", st.session_state.get("scan_pairs_count", 0))
    c2.metric("Total BUY Signals", len(df_all))
    c3.metric("Grade A (Prime)", int((df_all["Grade"] == "A - Prime Watchlist").sum()))
    c4.metric("Unique Pairs Found", int(df_all["Pair"].nunique()))

    # Filters
    f1, f2, f3 = st.columns(3)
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
    box_filter = f3.multiselect(
        "Filter by Box Candles",
        options=sorted(df_all["Box Candles"].unique().tolist()),
        default=sorted(df_all["Box Candles"].unique().tolist()),
    )

    filtered_df = df_all[
        df_all["Grade"].isin(grade_filter)
        & df_all["Timeframe"].isin(tf_filter)
        & df_all["Box Candles"].isin(box_filter)
    ].reset_index(drop=True)

    st.subheader(f"🟢 BUY Shortlist ({len(filtered_df)})")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download BUY Shortlist (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name=f"forex_buy_rbr_1to5box_c3_{dt.datetime.utcnow().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    # Interactive Chart Verification
    st.subheader("Interactive Chart Verification")
    sig_lookup = {
        f"🟢 {s['Pair']} | {s['Timeframe']} | Box={s['Box Candles']} | Diff {s['Body Diff %']}% | {s['Box Start (UTC)']} | {s['Grade']}": s
        for s in signals
        if s["Grade"] in grade_filter and s["Timeframe"] in tf_filter and s["Box Candles"] in box_filter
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
