# Binance Spot USDT — Three Bullish Impulse Boxes Screener

A Streamlit web application for screening **Binance Spot USDT** pairs on **1h**, **4h**, and **8h** timeframes over the past **180 days** for a multi-box bullish re-accumulation breakout pattern.

## Pattern Rules
1. **Candle 1 (C1):** Strong bullish impulse candle with small wicks opening the first box.
2. **Consolidation 1:** Auto-detected variable candle window (no manual candle-count input required).
3. **Candle 2 (C2):** Strong bullish candle that closes inside C1's body and strictly below C1's upper body (with optional toggle allowing dips below C1's range).
4. **Consolidation 2:** Auto-detected variable candle window.
5. **Invalidation Rule:** **If 2 or more candles close above C1's close before C3 breaks out, the pattern is invalid.** Only patterns with 0 or 1 close above C1's close prior to C3 are kept.
6. **Candle 3 (C3):** Strong bullish breakout candle closing above C1's upper body.

## Cloud / Endpoint Resilience
To avoid HTTP `451`/`403` errors on Streamlit Community Cloud, requests automatically fall back across:
- `https://data-api.binance.vision`
- `https://api.binance.com`
- `https://api-gcp.binance.com`
- `https://api.binance.us`

If `exchangeInfo` fails across all endpoints, the screener falls back to a built-in list of major USDT pairs instead of crashing.

## Local Setup & Run
```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Scanning all Spot USDT pairs on `1h` for 180 days makes many paginated requests to Binance's public REST API; use **Min 24h Quote Volume** and **Max Pairs to Scan** to stay well within rate limits.
- This tool is for technical research and screening only, not financial advice.
