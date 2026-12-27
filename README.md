# Binance 6-Candle Pattern Scanner (Streamlit)

Interactive Streamlit web app to scan Binance Spot or USD-M Futures pairs on **1d** and **4h** timeframes for a custom 6-candle pattern across a `0–150` candle lookback window.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md`, and `.gitignore` to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repo, and set **Main file path** to `app.py`.
3. Click **Deploy**.
