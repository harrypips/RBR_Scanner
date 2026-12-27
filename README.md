# Forex RBR +10 Candle Pattern Scanner

A Streamlit web app that scans Forex pairs (majors + crosses, including `CHFJPY`) across **H1, H2, H3, H4, H6, and H8** timeframes over the last **90 days** for the 3-candle **Rally-Base-Rally (RBR)** displacement pattern qualified strictly at candle **C+10**.

## Pattern Logic

1. **Pre-Setup Base (before `C-1`)**
   - Prior downward leg into a swing low (liquidity sweep).
   - Higher-low accumulation base formed after the sweep low.
   - Local resistance ceiling established ahead of breakout.
2. **3-Candle Bullish Displacement (`C-1`, `C0`, `C+1`)**
   - `C-1`: Strong bullish ignition candle closing near its high.
   - `C0`: Small-body pause ("boxed") candle holding above `C-1`'s body midpoint.
   - `C+1`: Strong bullish confirmation candle closing above `C0`'s high and the local ceiling.
3. **`C+10` Watchlist Screening Rule**
   - Zero closes below `C-1`'s low between `C+2` and `C+10`.
   - Clear expansion peak printed after `C+1`.
   - Controlled pullback toward the boxed zone by `C+10`.

## Files Included

- `app.py` — Complete Streamlit scanner app with interactive Plotly charts & CSV export.
- `requirements.txt` — Python dependencies for Streamlit Cloud or local runs.
- `README.md` — Setup and deployment guide.

## Deploy on Streamlit Community Cloud (Free)

1. Go to [GitHub](https://github.com) and create a new repository (for example, `forex-rbr-scanner`).
2. Click **Add file → Upload files** and upload:
   - `app.py`
   - `requirements.txt`
   - `README.md`
3. Click **Commit changes**.
4. Go to [Streamlit Community Cloud](https://share.streamlit.io) and sign in with your GitHub account.
5. Click **Create app → Yup, I have an app**:
   - **Repository:** select your new GitHub repo
   - **Branch:** `main`
   - **Main file path:** `app.py`
6. Click **Deploy!** Streamlit installs `requirements.txt` and launches your live scanner URL.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- Data is fetched as `1h` bars from Yahoo Finance (`yfinance`) and resampled locally into `H1`, `H2`, `H3`, `H4`, `H6`, and `H8`.
- You can also enter crypto or metals tickers in the sidebar's **Extra Yahoo Tickers** box (e.g., `BTC-USD`, `ETH-USD`, `GC=F`).
- Results are cached for 30 minutes (`@st.cache_data(ttl=1800)`) to keep scans fast.
