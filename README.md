# Binance & Bybit Spot USDT — H4 / H8 Strong Bullish Consolidation Screener

A Streamlit web app that scans **all Spot USDT pairs** across **Binance** and **Bybit** on **4h (H4)** and **8h (H8)** timeframes. Pairs listed on both exchanges are read from **Binance only** (no duplicate scanning).

## Screening Rules
1. **Timeframes:** `4h` and `8h` only.
2. **Strong Bullish Candle:**
   - Bullish (`close > open`).
   - Body is at least **60%** of total candle range (`high - low`).
   - Price change `((close - open) / open) * 100` is between **7% and 40%**.
3. **Consolidation Inside Range:**
   - At least **8 candles** after the bullish candle close within its `[low, high]` range.
   - If **any** subsequent candle closes strictly above `high` or below `low`, the pair is **discarded**.
4. **Output Table Columns:**
   1. `Sr. No.`
   2. `Pairs`
   3. `Number of candles inside bullish candle`

## Exchange Notes
- **Binance:** Uses fallback endpoints (`data-api.binance.vision`, `api.binance.com`, `api-gcp.binance.com`, `api.binance.us`) to reduce cloud `451`/`403` errors.
- **Bybit:** Uses `/v5/market/instruments-info` and `/v5/market/kline` (spot category). Because Bybit spot does not provide a native `8h` interval, `8h` candles for Bybit-only pairs are resampled from `4h` candles.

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
- For fastest scans, adjust **Max Pairs to Scan** in the sidebar; set it to `0` to scan all deduplicated Binance + Bybit Spot USDT pairs.
- For technical research and screening only, not financial advice.
