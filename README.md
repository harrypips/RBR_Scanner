# Binance & Bybit Spot USDT — H4 / H8 Strong Bullish Consolidation Screener

A Streamlit web app that scans **all Spot USDT pairs** across **Binance** and **Bybit** on **4h (H4)** and **8h (H8)** timeframes. Pairs listed on both exchanges are read from **Binance only**.

## Screening Rules
1. **Timeframes:** `4h` and `8h` only.
2. **Strong Bullish Candle:** Bullish (`close > open`), body ≥ **60%** of `(high - low)`, and move between **7% and 40%**.
3. **Consolidation & Breakout Inclusion:**
   - **Active Inside Range:** At least **8 candles** after the bullish candle close inside `[low, high]` with no close above `high` or below `low`.
   - **Post-Breakout ≥20% Gain:** At least **8 candles** initially stay inside `[low, high]` (no close below `low`), followed by a close above `high`, and a subsequent high achieving **≥20% gain** from the bullish candle's close.
4. **Output Table Columns:**
   - `Sr. No.`
   - `Pairs`
   - `Date Bullish Candle Formed`
   - `Number of candles inside bullish candle`
   - `Status`
   - `Max Gain After Close (%)`

## Local Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
