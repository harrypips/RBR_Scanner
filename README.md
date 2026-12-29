# Binance & Bybit Spot USDT — Active H8 Strong Bullish Consolidation Screener

A Streamlit web app that scans **all Spot USDT pairs** across **Binance** and **Bybit** on the **8h (H8) timeframe only** for **active setups only**. Pairs listed on both exchanges are read from **Binance only**.

## Screening Rules (Active H8 Setups Only)
1. **Timeframe:** `8h` (H8) only.
2. **Strong Bullish Candle:** Bullish (`close > open`), body ≥ **60%** of `(high - low)`, and move between **7% and 40%**.
3. **Active Inside Range:** At least **8 subsequent candles** close inside `[low, high]`. If **any** subsequent candle closes strictly above `high` or below `low`, the pair is discarded.
4. **Output Table Columns:**
   1. `Sr.no.`
   2. `Pair`
   3. `Numbers`
   4. `Date`

## Local Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
