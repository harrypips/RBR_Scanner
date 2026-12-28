"""Binance spot USDT-pair scanner: Support -> Breakdown -> 2+ Rejections -> Breakout (same level)."""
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

# =====================================================================
# SEARCH SETTINGS (defaults; each can also be changed in the sidebar)
# =====================================================================

# TOLERANCE: how close (in %) a wick must be to the level to count as a touch.
#   Higher -> wider zone, looser touches. It also demands a deeper pullback
#             (close this far below the level) between rejections.
#   Lower  -> only precise touches; pullbacks can be shallower.
TOLERANCE_PCT = 3.0

# CLOSE BUFFER: how far (in %) a candle must CLOSE beyond the level.
#   Higher -> only strong breakouts (and clearer breakdowns); usually fewer,
#             later signals.
#   Lower  -> earlier signals, but more false breakouts. 0 = any close beyond.
CLOSE_BUFFER_PCT = 0.5

# REJECTION GAP: minimum candles between two counted rejections.
#   Higher -> rejections must be well separated; fewer matches.
#   Lower  -> nearby wicks can count as separate rejections; more matches.
MIN_GAP = 6

# MIN REJECTIONS: failed attempts at the level needed before the breakout.
#   2 = your chart. 1 -> many more, weaker matches. 3+ -> rare matches.
MIN_REJECTIONS = 2

# BOX LENGTHS (in candles)
#   BOX1_MIN: rally from the wave low to the first close above the level.
#   BOX2_MIN / BOX2_MAX: time spent above the level before the breakdown.
#   BOX3_MIN: time spent below the level before the final breakout.
#   Raising a minimum -> bigger, cleaner structures; fewer matches.
#   Raising BOX2_MAX  -> allows a longer stay above; more matches.
BOX1_MIN = 10
BOX2_MIN = 5
BOX2_MAX = 60
BOX3_MIN = 15

# CANDLE WINDOW: (newest, oldest) candles ago to search; 0 = latest closed.
#   Wider -> can find longer patterns. Narrower -> only compact, recent ones.
WINDOW = (0, 180)

# MAX BREAKOUT AGE: hide breakouts older than this many candles.
#   Lower (e.g. 3) -> fresh signals only. Higher -> includes old ones.
MAX_AGE = 180

# WAVE DEPTH: how far (in %) below the level the initial wave must start.
#   Higher -> only strong rallies from well below; fewer matches.
#   Lower  -> accepts small waves; more matches.
WAVE_DEPTH_PCT = 10.0

# WAVE LOOKBACK: how many candles before the upward cross to search for
# the wave's low.
#   Higher -> accepts slow, long rallies. Lower -> only fast rallies.
WAVE_LOOKBACK = 60

# SUPPORT-TO-BREAKDOWN GAP: minimum candles BETWEEN the first support
# rejection candle and the candle that closes down into the box.
#   Higher -> price must hold above support longer; fewer matches.
#   Lower  -> accepts a quick breakdown; more matches.
SUPPORT_GAP = 2

# BOX FLOOR (always on): from the breakdown to the breakout, no wick may go
# below the low where the initial wave started.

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
    return [s["symbol"] for s in info["symbols"]
            if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
            and s["isSpotTradingAllowed"]]


def get_candles(symbol, interval, newest, oldest):
    """Closed candles from `oldest` to `newest` candles ago (0 = latest closed)."""
    raw = api_get("klines", {"symbol": symbol, "interval": interval, "limit": oldest + 2})
    now_ms = time.time() * 1000
    rows = [k for k in raw if k[6] < now_ms]  # drop the still-forming candle
    rows = rows[max(0, len(rows) - oldest - 1): max(0, len(rows) - newest)]
    df = pd.DataFrame([k[:5] for k in rows], columns=["time", "open", "high", "low", "close"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df.astype({c: float for c in ["open", "high", "low", "close"]})


def detect(df, c):
    """Return the best 3-box pattern in df, or None. c = settings dict."""
    high, low, close = df.high.tolist(), df.low.tolist(), df.close.tolist()
    n, tol, buf = len(df), c["tol"], c["buf"]
    if n < 30:
        return None

    levels = set()  # candidate levels: swing highs and swing lows
    for i in range(2, n - 2):
        if high[i] == max(high[i - 2:i + 3]):
            levels.add(high[i])
        if low[i] == min(low[i - 2:i + 3]):
            levels.add(low[i])

    best, best_key = None, None
    for level in levels:
        floor, ceiling = level * (1 - buf), level * (1 + buf)
        for b in range(1, n):  # b = breakdown (end of box 2)
            if not (close[b - 1] >= floor and close[b] < floor):
                continue

            # BOX 2: closes held above the level
            u = b - 1
            while u > 0 and close[u - 1] >= floor:
                u -= 1
            if u == 0 or not c["box2_min"] <= b - u <= c["box2_max"]:
                continue
            if max(close[u:b]) <= ceiling:
                continue
            support = [i for i in range(u + 1, b) if abs(low[i] - level) <= level * tol]
            if not support or b - support[0] - 1 < c["support_gap"]:
                continue

            # BOX 1: rally starting deep below the level
            start = u - 1
            while start > 0 and u - start < c["wave_lookback"] and close[start - 1] <= ceiling:
                start -= 1
            origin = min(range(start, u), key=low.__getitem__)
            if low[origin] > level * (1 - c["depth"]) or u - origin < c["box1_min"]:
                continue
            if low[b] < low[origin]:
                continue

            # BOX 3: rejections below the level, then breakout
            rejections, pulled_back = [], False
            for i in range(b + 1, n):
                if low[i] < low[origin]:  # fell below the wave start
                    break
                if close[i] > ceiling:
                    if (len(rejections) >= c["min_rej"] and pulled_back
                            and i - b >= c["box3_min"]):
                        errors = [abs(low[j] - level) for j in support] + \
                                 [abs(high[j] - level) for j in rejections]
                        key = (i, len(rejections), -sum(errors) / len(errors) / level)
                        if best_key is None or key > best_key:
                            best_key = key
                            best = {"level": level, "origin": origin, "cross": u,
                                    "support": support, "breakdown": b,
                                    "rejections": rejections[:], "breakout": i}
                    break
                if i - b >= 3 and abs(high[i] - level) <= level * tol:
                    if pulled_back and (not rejections or i - rejections[-1] >= c["gap"]):
                        rejections.append(i)
                        pulled_back = False
                if close[i] < level * (1 - tol):
                    pulled_back = True
    return best


def scan_one(symbol, tf, cfg):
    df = get_candles(symbol, TIMEFRAMES[tf], *cfg["window"])
    p = detect(df, cfg)
    if not p:
        return None
    # Age is counted from the latest closed candle
    age = len(df) - 1 - p["breakout"] + cfg["window"][0]
    if age > cfg["max_age"]:
        return None
    return {"Pair": symbol, "TF": tf, "Level": p["level"],
            "Breakout (candles ago)": age,
            "Breakout time (UTC)": df.time[p["breakout"]],
            "Wave start (UTC)": df.time[p["origin"]],
            "Box1 candles": p["cross"] - p["origin"],
            "Box2 candles": p["breakdown"] - p["cross"],
            "Box3 candles": p["breakout"] - p["breakdown"],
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
    origin, u, b, end = p["origin"], p["cross"], p["breakdown"], p["breakout"]
    for name, a, z, y0, y1 in [
        ("Box 1", origin, u, df.low[origin], level),
        ("Box 2", u, b, level, df.high[u:b].max()),
        ("Box 3", b, end, df.low[b:end + 1].min(), level),
    ]:
        fig.add_shape(type="rect", x0=df.time[a], x1=df.time[z], y0=y0, y1=y1,
                      fillcolor="rgba(60,180,100,0.12)", line=dict(color="gray"))
        fig.add_annotation(x=df.time[a], y=y1, text=name, showarrow=False,
                           xanchor="left", yanchor="bottom")
    fig.add_hline(y=level, line_color="orange")
    for name, idx, col, symbol, color in [
        ("Wave start", [origin], "low", "circle", "purple"),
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
        window = st.slider("Candle window (0 = latest closed)", 0, 180, WINDOW)
        max_age = st.slider("Breakout at most N candles ago", 0, 180, MAX_AGE,
                            help="Lower = fresher signals only")
        tol = st.slider("Level tolerance %", 0.5, 5.0, TOLERANCE_PCT, 0.5,
                        help="Higher = looser touches, deeper pullbacks needed") / 100
        buf = st.slider("Close beyond level needed %", 0.0, 2.0, CLOSE_BUFFER_PCT, 0.1,
                        help="Higher = stronger, usually later breakouts") / 100
        gap = st.slider("Min candles between rejections", 3, 20, MIN_GAP,
                        help="Higher = fewer matches")
        min_rej = st.slider("Min rejections", 1, 4, MIN_REJECTIONS,
                            help="Higher = stricter, fewer matches")
        box1_min = st.slider("Box 1 min candles", 3, 60, BOX1_MIN)
        box2_min, box2_max = st.slider("Box 2 length (min, max)", 2, 100,
                                       (BOX2_MIN, BOX2_MAX))
        box3_min = st.slider("Box 3 min candles", 5, 120, BOX3_MIN)
        depth = st.slider("Initial wave depth below level %", 2.0, 50.0, WAVE_DEPTH_PCT, 1.0,
                          help="Higher = only deep starting waves") / 100
        wave_lookback = st.slider("Initial wave lookback (candles)", 5, 120, WAVE_LOOKBACK,
                                  help="Higher = allows slower rallies")
        support_gap = st.slider("Min candles between support and breakdown", 0, 10,
                                SUPPORT_GAP, help="Higher = fewer matches")
        run = st.button("Scan", type="primary")

    if run:
        cfg = dict(window=window, max_age=max_age, tol=tol, buf=buf, gap=gap,
                   min_rej=min_rej, box1_min=box1_min, box2_min=box2_min,
                   box2_max=box2_max, box3_min=box3_min,
                   depth=depth, wave_lookback=wave_lookback,
                   support_gap=support_gap)
        results, failed = [], 0
        bar = st.progress(0.0, text="Scanning...")
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(scan_one, s, tf, cfg) for s in pairs for tf in tfs]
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
