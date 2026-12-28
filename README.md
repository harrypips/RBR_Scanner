# Binance S/R Breakout Scanner

Scans Binance spot USDT pairs on H4, D1 and D3 for this pattern, all at one price level (default ±3%):

- **Box 1 (rally):** starts at least 10% below the level and closes up through it.
- **Box 2 (above):** closes hold above the level, wicks test it (±3%), then a candle closes below.
- **Box 3 (below):** at least 2 rejections from below, no wick under the Box 1 low, then a close above.

At least 2 candles separate the first support wick and the breakdown.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Deploy

1. Push `app.py`, `requirements.txt` and `README.md` to a GitHub repo.
2. On https://share.streamlit.io create a new app, pick the repo and set the main file to `app.py`.

## Notes

- Uses Binance's public market-data endpoint, so no API key is needed.
- Only closed candles are used. Spot USDT pairs only.
- Scanning every USDT pair on three timeframes can take a minute or more.
- Settings and their effects are explained at the top of `app.py`.
- Some pairs have too little D3 history to match.
- Educational tool, not financial advice.
