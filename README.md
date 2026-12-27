# Binance USDT 4H Bullish RBR +3 Scanner

A Streamlit web app that fetches **all active Binance Spot USDT pairs** directly from Binance's public market-data API (no API key required) and scans **4H candles only** over the last **90 days** for strict **BUY** signals with **exactly 1 boxed candle**.

## Strict BUY Rules

1. **Timeframe:** `4H` only (native Binance closed klines).
2. **Pre-Setup Base:** Prior downward leg into a swing low + higher-low base + local resistance ceiling.
3. **Only 1 Bullish Candle Before Box:** `C-2` must be bearish or a doji (`close <= open`).
4. **C-1 (Ignition Candle):** Strong bullish candle closing near its high.
5. **Exactly 1 Boxed Candle (`C0`):** Small-body pause candle formed strictly **before** the breakout (at or below the resistance ceiling) and holding above `C-1`'s body midpoint.
6. **C+1 (Breakout Confirmation):** Strong bullish candle closing cleanly **above both `C0`'s high and the resistance ceiling**.
7. **20% Body Symmetry Rule:** `C-1` and `C+1` body sizes match within **max 20% difference**.
8. **C+3 Confirmation Rule:** Evaluated strictly at the 3rd closed candle after `C0` (`C+3`).

## Files Included

- `app.py` — Streamlit scanner using `data-api.binance.vision` (with fallback to `api.binance.com`).
- `requirements.txt` — Python dependencies (`streamlit`, `requests`, `pandas`, `numpy`, `plotly`).
- `README.md` — Documentation and deployment instructions.

## Deploy on Streamlit Community Cloud

Upload/replace `app.py`, `requirements.txt`, and `README.md` (exact lowercase `app.py` and `requirements.txt`) in your GitHub repository and commit. Streamlit Community Cloud installs `requirements.txt` and redeploys automatically.
