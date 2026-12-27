from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

DEFAULT_BASE_URL = "https://api.binance.com"
TIMEOUT = 15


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


def log(msg: str) -> None:
    print(msg, flush=True)


def create_session(proxy: Optional[str] = None) -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "binance-pattern-scanner/1.1"})
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
    return session


def get_binance_pairs(
    session: requests.Session,
    base_url: str,
    quote_asset: str = "USDT",
    market: str = "spot",
) -> List[str]:
    if market == "futures":
        url = f"{base_url.rstrip('/')}/fapi/v1/exchangeInfo"
    else:
        url = f"{base_url.rstrip('/')}/api/v3/exchangeInfo"

    resp = session.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    data = resp.json()

    symbols: List[str] = []
    for item in data.get("symbols", []):
        status_ok = item.get("status") == "TRADING"
        quote_ok = item.get("quoteAsset") == quote_asset
        sym = item.get("symbol", "")
        if market == "futures":
            type_ok = item.get("contractType") == "PERPETUAL"
            if status_ok and quote_ok and type_ok:
                symbols.append(sym)
        else:
            spot_ok = item.get("isSpotTradingAllowed", True)
            if status_ok and quote_ok and spot_ok:
                if not sym.endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")):
                    symbols.append(sym)
    return sorted(symbols)


def fetch_klines(
    session: requests.Session,
    base_url: str,
    symbol: str,
    interval: str,
    market: str = "spot",
    limit: int = 220,
    retries: int = 3,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    if market == "futures":
        url = f"{base_url.rstrip('/')}/fapi/v1/klines"
    else:
        url = f"{base_url.rstrip('/')}/api/v3/klines"

    params = {"symbol": symbol, "interval": interval, "limit": limit}
    last_err: Optional[str] = None

    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=TIMEOUT)
            if resp.status_code == 429:
                last_err = "HTTP 429 (rate limited)"
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code in (403, 451):
                last_err = f"HTTP {resp.status_code} (blocked/restricted)"
                return None, last_err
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
            time.sleep(0.5 * (attempt + 1))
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


def scan_symbol_timeframe(
    symbol: str,
    timeframe: str,
    lookback: int,
    mode: str,
    base_url: str,
    market: str,
    proxy: Optional[str],
) -> Tuple[List[MatchResult], Optional[str]]:
    session = create_session(proxy=proxy)
    limit = min(500, lookback + 30)
    df, err = fetch_klines(session, base_url, symbol, timeframe, market=market, limit=limit)
    if df is None or len(df) < 6:
        return [], err

    matches: List[MatchResult] = []
    n = len(df)
    max_offset = min(lookback, n - 6)

    for offset in range(max_offset + 1):
        end_idx = n - 1 - offset
        start_idx = end_idx - 5
        window = df.iloc[start_idx : end_idx + 1]
        matched, c5_shape, score = check_six_candle_window(window, mode=mode)
        if matched:
            matches.append(
                MatchResult(
                    symbol=symbol,
                    timeframe=timeframe,
                    candles_ago=offset,
                    window_start=df.loc[start_idx, "open_time"].strftime("%Y-%m-%d %H:%M"),
                    window_end=df.loc[end_idx, "open_time"].strftime("%Y-%m-%d %H:%M"),
                    c4_close=float(df.loc[end_idx - 1, "close"]),
                    c5_shape=c5_shape,
                    score=score,
                )
            )
    return matches, None


def prompt_int(msg: str, min_val: int, max_val: int, default: int) -> int:
    raw = input(f"{msg} [{min_val}-{max_val}, default {default}]: ").strip()
    if not raw:
        return default
    val = int(raw)
    if not (min_val <= val <= max_val):
        raise ValueError(f"Value must be between {min_val} and {max_val}.")
    return val


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binance 6-Candle Pattern Scanner")
    parser.add_argument("--tf", choices=["1d", "4h", "both"], default=None)
    parser.add_argument("--lookback", type=int, default=None)
    parser.add_argument("--quote", type=str, default=None)
    parser.add_argument("--mode", choices=["balanced", "loose"], default=None)
    parser.add_argument("--market", choices=["spot", "futures"], default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--proxy", type=str, default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--non-interactive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log("=== Binance 6-Candle Pattern Scanner ===")

    interactive = not args.non_interactive and sys.stdin.isatty()

    if args.market:
        market = args.market
    elif interactive:
        market = (input("Market (spot or futures) [default: spot]: ").strip().lower() or "spot")
    else:
        market = "spot"
    if market not in ("spot", "futures"):
        market = "spot"

    if args.base_url:
        base_url = args.base_url
    else:
        base_url = "https://fapi.binance.com" if market == "futures" else DEFAULT_BASE_URL

    if args.tf:
        tf_input = args.tf
    elif interactive:
        tf_input = (input("Timeframe (1d, 4h, or both) [default: both]: ").strip().lower() or "both")
    else:
        tf_input = "both"

    if tf_input == "both":
        timeframes = ["1d", "4h"]
    elif tf_input in ("1d", "4h"):
        timeframes = [tf_input]
    else:
        raise ValueError("Invalid timeframe. Choose 1d, 4h, or both.")

    if args.lookback is not None:
        lookback = args.lookback
        if not (0 <= lookback <= 150):
            raise ValueError("lookback must be between 0 and 150.")
    elif interactive:
        lookback = prompt_int("How many candles back to search", 0, 150, 50)
    else:
        lookback = 50

    if args.quote:
        quote = args.quote.upper()
    elif interactive:
        quote = (input("Quote asset [default: USDT]: ").strip().upper() or "USDT")
    else:
        quote = "USDT"

    if args.mode:
        mode = args.mode
    elif interactive:
        mode = (input("Strictness (balanced or loose) [default: balanced]: ").strip().lower() or "balanced")
    else:
        mode = "balanced"
    if mode not in ("balanced", "loose"):
        mode = "balanced"

    proxy = args.proxy
    if not proxy and interactive:
        p_in = input("HTTP/HTTPS proxy (optional, press Enter to skip): ").strip()
        proxy = p_in or None

    session = create_session(proxy=proxy)
    try:
        symbols = get_binance_pairs(session, base_url=base_url, quote_asset=quote, market=market)
    except Exception as exc:
        log(f"ERROR: Failed to fetch Binance pairs from {base_url}: {exc}")
        log("Tip: If Binance is blocked in your region, try --market futures, --proxy http://127.0.0.1:PORT, or --base-url.")
        sys.exit(1)

    if not symbols:
        log(f"No active {market} {quote} pairs returned.")
        sys.exit(1)

    # Quick connectivity check on first symbol
    test_df, test_err = fetch_klines(session, base_url, symbols[0], timeframes[0], market=market, limit=30)
    if test_df is None:
        log(f"ERROR: Kline check failed for {symbols[0]} ({timeframes[0]}): {test_err}")
        log("Tip: Check your network/VPN/proxy or try --market futures.")
        sys.exit(1)

    log(f"Loaded {len(symbols)} {market} {quote} pairs. Scanning {timeframes} (0..{lookback} candles ago)...")

    all_matches: List[MatchResult] = []
    errors: Dict[str, int] = {}
    tasks = [(sym, tf) for tf in timeframes for sym in symbols]

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                scan_symbol_timeframe, sym, tf, lookback, mode, base_url, market, proxy
            ): (sym, tf)
            for sym, tf in tasks
        }
        for fut in as_completed(futures):
            completed += 1
            res, err = fut.result()
            if err:
                errors[err] = errors.get(err, 0) + 1
            if res:
                all_matches.extend(res)
            if completed % 250 == 0 or completed == len(tasks):
                log(f"Progress: {completed}/{len(tasks)} checks | Matches so far: {len(all_matches)}")

    if errors:
        log(f"Warnings/errors encountered: {errors}")

    all_matches.sort(key=lambda m: (m.timeframe, m.candles_ago, -m.score))

    log(f"\nTotal matches found: {len(all_matches)}")
    for m in all_matches[:100]:
        log(
            f"[{m.timeframe}] {m.symbol:<14} | ago={m.candles_ago:<3} | "
            f"{m.window_start} -> {m.window_end} | c4_close={m.c4_close:.6g} | "
            f"c5={m.c5_shape:<22} | score={m.score}"
        )

    if all_matches:
        out_file = "pattern_matches.csv"
        with open(out_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["timeframe", "symbol", "candles_ago", "window_start", "window_end", "c4_close", "c5_shape", "score"]
            )
            for m in all_matches:
                writer.writerow(
                    [m.timeframe, m.symbol, m.candles_ago, m.window_start, m.window_end, m.c4_close, m.c5_shape, m.score]
                )
        log(f"\nSaved all matches to {out_file}")


if __name__ == "__main__":
    main()
