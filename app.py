from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

TIMEOUT = 15

SPOT_BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
    "https://api4.binance.com",
]

FUTURES_BASE_URLS = [
    "https://fapi.binance.com",
]

st.set_page_config(
    page_title="Binance 6-Candle Pattern Scanner",
    page_icon="📊",
    layout="wide",
)


@dataclass
class MatchResult:
    symbol: str
    timeframe: str
    candles_ago: int
    window_start: str
    window_end: str
    c4_close: float
    c5_shape: str
    score: float


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "binance-streamlit-scanner/2.0"})
    return session


def candidate_base_urls(market: str, custom_url: str = "") -> List[str]:
    urls: List[str] = []
    if custom_url.strip():
        urls.append(custom_url.strip().rstrip("/"))
    defaults = FUTURES_BASE_URLS if market == "futures" else SPOT_BASE_URLS
    for u in defaults:
        if u not in urls:
            urls.append(u)
    return urls


def get_binance_pairs(
    session: requests.Session,
    market: str = "spot",
    quote_asset: str = "USDT",
    custom_url: str = "",
) -> Tuple[List[str], Optional[str], List[str]]:
    errors: List[str] = []
    for base_url in candidate_base_urls(market, custom_url):
        endpoint = "/fapi/v1/exchangeInfo" if market == "futures" else "/api/v3/exchangeInfo"
        url = f"{base_url}{endpoint}"
        try:
            resp = session.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            data = resp.json()

            symbols: List[str] = []
            for item in data.get("symbols", []):
                status_ok = item.get("status") == "TRADING"
                quote_ok = item.get("quoteAsset") == quote_asset
                sym = item.get("symbol", "")
                if market == "futures":
                    if status_ok and quote_ok and item.get("contractType") == "PERPETUAL":
                        symbols.append(sym)
                else:
                    if status_ok and quote_ok and item.get("isSpotTradingAllowed", True):
                        if not sym.endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")):
                            symbols.append(sym)
            if symbols:
                return sorted(symbols), base_url, errors
        except Exception as exc:
            errors.append(f"{base_url}: {exc}")
    return [], None, errors


def fetch_klines(
    session: requests.Session,
    base_url: str,
    symbol: str,
    interval: str,
    market: str = "spot",
    limit: int = 220,
    retries: int = 2,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    endpoint = "/fapi/v1/klines" if market == "futures" else "/api/v3/klines"
    url = f"{base_url}{endpoint}"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    last_err: Optional[str] = None

    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=TIMEOUT)
            if resp.status_code == 429:
                last_err = "HTTP 429 (rate limited)"
                time.sleep(1.0 * (attempt + 1))
                continue
            if resp.status_code in (403, 451):
                return None, f"HTTP {resp.status_code}"
            resp.raise_for_status()
            raw = resp.json()
            if not isinstance(raw, list) or len(raw) < 20:
                return None, "insufficient klines"

            df = pd.DataFrame(
                raw,
                columns=[
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_volume", "trades", "taker_base",
                    "taker_quote", "ignore",
                ],
            )
            df = df.iloc[:-1].copy()
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = df[col].astype(float)
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            return df.reset_index(drop=True), None
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.3 * (attempt + 1))
    return None, last_err


def candle_metrics(row: pd.Series) -> Dict[str, float]:
    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    rng = max(h - l, 1e-12)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "range": rng,
        "body": body,
        "body_ratio": body / rng,
        "upper_ratio": upper_wick / rng,
        "lower_ratio": lower_wick / rng,
        "bull": 1.0 if c > o else 0.0,
        "bear": 1.0 if c < o else 0.0,
    }


def classify_small_candle(m: Dict[str, float]) -> Optional[str]:
    if m["body_ratio"] > 0.45:
        return None
    if m["lower_ratio"] >= 0.45 and m["upper_ratio"] <= 0.25:
        return "hammer"
    if m["upper_ratio"] >= 0.45 and m["lower_ratio"] <= 0.25:
        return "inverted_hammer_or_star"
    if m["body_ratio"] <= 0.35:
        return "spinning_top"
    return "small_candle"


def check_six_candle_window(
    window: pd.DataFrame,
    mode: str = "balanced",
) -> Tuple[bool, str, float]:
    m = [candle_metrics(window.iloc[i]) for i in range(6)]
    c0, c1, c2, c3, c4, c5 = m

    shapes_0_2 = [classify_small_candle(x) for x in (c0, c1, c2)]
    if mode == "balanced":
        if any(s is None for s in shapes_0_2):
            return False, "", 0.0
    else:
        if sum(s is not None for s in shapes_0_2) < 2:
            return False, "", 0.0

    if c3["bear"] == 0:
        return False, "", 0.0
    prev_body_low = min(min(x["open"], x["close"]) for x in (c0, c1, c2))
    prev_body_high = max(max(x["open"], x["close"]) for x in (c0, c1, c2))
    cover_tol = 0.02 * c3["range"] if mode == "balanced" else 0.12 * c3["range"]
    covers_prev = (c3["close"] <= prev_body_low + cover_tol) and (
        c3["open"] >= prev_body_high - cover_tol
    )
    if not covers_prev:
        return False, "", 0.0

    if c4["bull"] == 0 or c4["body_ratio"] < (0.55 if mode == "balanced" else 0.40):
        return False, "", 0.0
    prev4_high = max(x["high"] for x in (c0, c1, c2, c3))
    prev4_body_high = max(max(x["open"], x["close"]) for x in (c0, c1, c2, c3))
    close_threshold = prev4_high if mode == "balanced" else prev4_body_high
    if c4["close"] <= close_threshold:
        return False, "", 0.0

    c5_shape = classify_small_candle(c5)
    if c5_shape is None:
        return False, "", 0.0

    score = round(
        c4["body_ratio"] * 2.0
        + c3["body_ratio"] * 1.5
        + (1.0 - c5["body_ratio"]),
        3,
    )
    return True, c5_shape, score


# ── UI Layout ────────────────────────────────────────────────────────────────
st.title("📊 Binance 6-Candle Pattern Scanner")
st.caption(
    "Scans Binance pairs sequentially for: 3 small/indecision candles → bearish engulfing candle → "
    "strong bullish breakout closing above prior 4 candles → small continuation/rejection candle."
)

with st.sidebar:
    st.header("Scanner Settings")
    market = st.selectbox("Market", ["spot", "futures"], index=0)
    timeframes = st.multiselect("Timeframes", ["1d", "4h"], default=["1d", "4h"])
    lookback = st.slider(
        "Candles back to search (0–150)",
        min_value=0,
        max_value=150,
        value=50,
        help="0 checks only the most recently closed 6-candle window.",
    )
    quote = st.text_input("Quote Asset", value="USDT").strip().upper() or "USDT"
    mode = st.selectbox("Strictness", ["balanced", "loose"], index=1)
    max_pairs = st.number_input("Max pairs to scan (0 = all)", min_value=0, max_value=2000, value=0, step=50)
    delay_ms = st.slider("Delay between requests (ms)", min_value=0, max_value=500, value=40, step=10)
    custom_url = st.text_input("Custom Base URL (optional)", value="")
    run_btn = st.button("🚀 Run Scan", type="primary", use_container_width=True)

if run_btn:
    if not timeframes:
        st.warning("Select at least one timeframe (1d or 4h).")
        st.stop()

    session = create_session()
    with st.spinner(f"Connecting to Binance {market} endpoints..."):
        symbols, active_url, endpoint_errors = get_binance_pairs(
            session, market=market, quote_asset=quote, custom_url=custom_url
        )

    if not symbols or not active_url:
        st.error("Could not load Binance pairs from any endpoint.")
        if endpoint_errors:
            with st.expander("Endpoint errors"):
                for err in endpoint_errors:
                    st.write(f"- {err}")
        st.stop()

    if max_pairs > 0:
        symbols = symbols[: int(max_pairs)]

    st.info(
        f"Connected via `{active_url}` • Scanning **{len(symbols)}** {market} {quote} pairs "
        f"across **{', '.join(timeframes)}** (lookback `0–{lookback}` candles)..."
    )

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    all_matches: List[MatchResult] = []
    skipped_errors: Dict[str, int] = {}
    total_checks = len(symbols) * len(timeframes)
    done = 0
    limit = min(500, lookback + 30)

    for tf in timeframes:
        for sym in symbols:
            done += 1
            df, err = fetch_klines(session, active_url, sym, tf, market=market, limit=limit)
            if err:
                skipped_errors[err] = skipped_errors.get(err, 0) + 1
            elif df is not None and len(df) >= 6:
                n = len(df)
                max_offset = min(lookback, n - 6)
                for offset in range(max_offset + 1):
                    end_idx = n - 1 - offset
                    start_idx = end_idx - 5
                    window = df.iloc[start_idx : end_idx + 1]
                    matched, c5_shape, score = check_six_candle_window(window, mode=mode)
                    if matched:
                        all_matches.append(
                            MatchResult(
                                symbol=sym,
                                timeframe=tf,
                                candles_ago=offset,
                                window_start=df.loc[start_idx, "open_time"].strftime("%Y-%m-%d %H:%M"),
                                window_end=df.loc[end_idx, "open_time"].strftime("%Y-%m-%d %H:%M"),
                                c4_close=float(df.loc[end_idx - 1, "close"]),
                                c5_shape=c5_shape,
                                score=score,
                            )
                        )

            if done % 15 == 0 or done == total_checks:
                progress_bar.progress(done / total_checks)
                status_text.text(f"Progress: {done}/{total_checks} | Matches: {len(all_matches)}")

            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

    progress_bar.progress(1.0)

    if skipped_errors:
        with st.expander(f"Skipped requests ({sum(skipped_errors.values())})"):
            st.json(skipped_errors)

    if not all_matches:
        st.warning("No matching 6-candle patterns found. Try **loose** strictness or a wider lookback.")
    else:
        all_matches.sort(key=lambda m: (m.timeframe, m.candles_ago, -m.score))
        df_out = pd.DataFrame(
            [
                {
                    "Timeframe": m.timeframe,
                    "Symbol": m.symbol,
                    "Candles Ago": m.candles_ago,
                    "Window Start (UTC)": m.window_start,
                    "Window End (UTC)": m.window_end,
                    "C4 Close": m.c4_close,
                    "C5 Shape": m.c5_shape,
                    "Score": m.score,
                }
                for m in all_matches
            ]
        )
        st.success(f"Found **{len(df_out)}** matching pattern(s)!")
        st.dataframe(df_out, use_container_width=True, hide_index=True)

        st.download_button(
            label="⬇️ Download Results (CSV)",
            data=df_out.to_csv(index=False).encode("utf-8"),
            file_name="pattern_matches.csv",
            mime="text/csv",
        )
else:
    st.markdown(
        """
        ### How to use
        1. Set **Market**, **Timeframes**, **Candles back to search (0–150)**, and **Strictness** in the sidebar.
        2. Click **🚀 Run Scan**.
        3. Results appear in a table with a CSV download button.
        """
    )
