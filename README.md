# Binance & Bybit Spot USDT — Active H4 / H8 Strong Bullish Consolidation Screener

A Streamlit web app that scans **all Spot USDT pairs** across **Binance** and **Bybit** on **4h (H4)** and **8h (H8)** timeframes for **active setups only**. Pairs listed on both exchanges are read from **Binance only**.

## Screening Rules (Active Setups Only)
1. **Timeframes:** `4h` and `8h` only.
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
