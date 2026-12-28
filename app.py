"""Binance spot scanner: Support -> Breakdown -> 2+ Rejections -> Breakout (same level)."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Public market-data host: no API key needed
BASE = "https://data-api.binance.vision/api/v3"
TIMEFRAMES = {"H4": "4h", "D1": "1d", "D3": "3d"}

_lock = threading.Lock()
_next_slot = 0.0


def api_get(path, params=None):
    """Rate-limited GET with retry."""
    global _next_slot
    for attempt in range(3):
        with _lock:
            wait = max(0.0, _next_slot - time.time())
            _next_slot = time.time() + wait + 0.025
        time.sleep(wait)
        r = requests.get(f"{BASE}/{path}", params=params, timeout=15)
        if r.status_code == 418:
            raise RuntimeError("Binance temporarily banned this IP. Try later.")
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 10)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limit: retries exhausted")


@st.cache_data(ttl=3600)
def get_pairs():
    info = api_get("exchangeInfo")
    return {s["symbol"]: s["quoteAsset"] for s in info["symbols"]
            if s["status"] == "TRADING" and s["isSpotTradingAllowed"]}


def get_candles(symbol, interval, newest, oldest):
    """Closed candles from `oldest` to `newest` candles ago (0 = latest closed)."""
    raw = api_get("klines", {"symbol": symbol, "interval": interval, "limit": oldest + 2})
    now_ms = time.time() * 1000
    rows = [k for k in raw if k[6] < now_ms]  # drop the still-forming candle
    rows = rows[max(0, len(rows) - oldest - 1): max(0, len(rows) - newest)]
    df = pd.DataFrame([k[:5] for k in rows], columns=["time", "open", "high", "low", "close"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df.astype({c: float for c in ["open", "high", "low", "close"]})


def detect(df, tol, buf, min_gap):
    """Return the best pattern in df, or None."""
    high, low, close = df.high.tolist(), df.low.tolist(), df.close.tolist()
    n = len(df)
    if n < 20:
        return None

    # Candidate levels: swing highs and swing lows
    levels = set()
    for i in range(2, n - 2):
        if high[i] == max(high[i - 2:i + 3]):
            levels.add(high[i])
        if low[i] == min(low[i - 2:i + 3]):
            levels.add(low[i])

    best, best_key = None, None
    for level in levels:
        floor = level * (1 - buf)
        ceiling = level * (1 + buf)
        for b in range(1, n):
            # 1) Breakdown: first close back inside the box
            if not (close[b - 1] >= floor and close[b] < floor):
                continue
            # 2) Support: 1-5 wicks held the level shortly before the breakdown
            support = [i for i in range(max(0, b - 12), b)
                       if abs(low[i] - level) <= level * tol and close[i] >= floor]
            if not 1 <= len(support) <= 5:
                continue

            rejections, pulled_back = [], False
            for i in range(b + 1, n):
                # 4) Breakout: close above, after 2+ rejections and a pullback
                if close[i] > ceiling:
                    if len(rejections) >= 2 and pulled_back:
                        touches = support + rejections
                        errors = [abs(low[j] - level) for j in support] + \
                                 [abs(high[j] - level) for j in rejections]
                        key = (i, len(rejections), len(support),
                               -sum(errors) / len(touches) / level)
                        if best_key is None or key > best_key:
                            best_key = key
                            best = {"level": level, "support": support,
                                    "breakdown": b, "rejections": rejections[:],
                                    "breakout": i}
                    break  # any close above ends this setup
                # 3) Resistance: wick reaches the level but close fails
                if i - b >= 3 and abs(high[i] - level) <= level * tol:
                    if pulled_back and (not rejections or i - rejections[-1] >= min_gap):
                        rejections.append(i)
                        pulled_back = False
                if close[i] < level * (1 - tol):
                    pulled_back = True
    return best


def scan_one(symbol, tf, cfg):
    df = get_candles(symbol, TIMEFRAMES[tf], *cfg["window"])
    p = detect(df, cfg["tol"], cfg["buf"], cfg["gap"])
    if not p:
        return None
    # Age is counted from the latest closed candle
    age = len(df) - 1 - p["breakout"] + cfg["window"][0]
    if age > cfg["max_age"]:
        return None
    return {"Pair": symbol, "TF": tf, "Level": p["level"],
            "Breakout (candles ago)": age,
            "Breakout time (UTC)": df.time[p["breakout"]],
            "Support touches": len(p["support"]),
            "Rejections": len(p["rejections"]),
            "Last close": df.close.iloc[-1],
            "Holding above": bool(df.close.iloc[-1] > p["level"]),
            "_df": df, "_p": p}


def plot(row):
    df, p = row["_df"], row["_p"]
    level = p["level"]
    fig = go.Figure(go.Candlestick(x=df.time, open=df.open, high=df.high,
                                   low=df.low, close=df.close, name=row["Pair"]))
    start, end = p["support"][0], p["breakout"]
    fig.add_shape(type="rect", x0=df.time[start], x1=df.time[end],
                  y0=df.low[start:end + 1].min(), y1=level,
                  fillcolor="rgba(80,120,255,0.15)", line=dict(color="orange"))
    fig.add_hline(y=level, line_color="orange")
    for name, idx, col, symbol, color in [
        ("Support", p["support"], "low", "triangle-up", "green"),
        ("Rejection", p["rejections"], "high", "triangle-down", "red"),
        ("Breakout", [p["breakout"]], "close", "star", "blue"),
    ]:
        fig.add_scatter(x=df.time.iloc[idx], y=df[col].iloc[idx], mode="markers",
                        name=name, marker=dict(symbol=symbol, size=12, color=color))
    fig.update_layout(height=550, xaxis_rangeslider_visible=False,
                      margin=dict(l=5, r=5, t=30, b=5),
                      title=f"{row['Pair']} {row['TF']}")
    st.plotly_chart(fig, use_container_width=True)


def main():
    st.set_page_config(page_title="S/R Breakout Scanner", layout="wide")
    st.title("Support → Resistance → Breakout Scanner")

    try:
        pairs = get_pairs()
    except Exception as e:
        st.error(f"Could not reach Binance: {e}")
        return

    with st.sidebar:
        tfs = st.multiselect("Timeframes", list(TIMEFRAMES), default=list(TIMEFRAMES))
        quotes = st.multiselect("Quote assets (empty = ALL pairs)",
                                sorted(set(pairs.values())))
        window = st.slider("Candle window (0 = latest closed)", 0, 180, (0, 180))
        max_age = st.slider("Breakout at most N candles ago", 0, 180, 180)
        tol = st.slider("Level tolerance %", 0.5, 5.0, 3.0, 0.5) / 100
        buf = st.slider("Close beyond level needed %", 0.0, 2.0, 0.5, 0.1) / 100
        gap = st.slider("Min candles between rejections", 3, 20, 6)
        run = st.button("Scan", type="primary")

    if run:
        symbols = [s for s, q in pairs.items() if not quotes or q in quotes]
        cfg = dict(window=window, max_age=max_age, tol=tol, buf=buf, gap=gap)
        results, failed = [], 0
        bar = st.progress(0.0, text="Scanning...")
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(scan_one, s, tf, cfg) for s in symbols for tf in tfs]
            for done, job in enumerate(as_completed(jobs), 1):
                try:
                    res = job.result()
                    if res:
                        results.append(res)
                except Exception:
                    failed += 1
                if done % 20 == 0 or done == len(jobs):
                    bar.progress(done / len(jobs), text=f"{done}/{len(jobs)}")
        st.session_state.results = sorted(results, key=lambda r: r["Breakout (candles ago)"])
        st.session_state.failed = failed

    if "results" not in st.session_state:
        st.info("Choose settings in the sidebar, then press Scan.")
        return

    results = st.session_state.results
    if st.session_state.failed:
        st.warning(f"{st.session_state.failed} requests failed; results may be incomplete.")
    if not results:
        st.write("No matches found.")
        return

    table = pd.DataFrame(results).drop(columns=["_df", "_p"])
    st.success(f"{len(table)} matches")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "matches.csv")
    i = st.selectbox("Chart", range(len(results)),
                     format_func=lambda i: f"{results[i]['Pair']} · {results[i]['TF']}")
    plot(results[i])


if __name__ == "__main__":
    main()
