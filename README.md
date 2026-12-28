# Binance S/R Breakout Scanner

Scans Binance spot USDT pairs on H4, D1 and D3 for this pattern, all at one price level (default ±3%):

0. **Initial wave:** price starts at least 10% below the level and breaks up through it.
1. **Support:** 1-5 candle wicks hold the level.
2. **Breakdown:** a candle closes below it (price enters the box).
3. **Resistance:** wicks reach the level but fail to close above, at least twice by default,
   separated by a minimum gap (default 6 candles) and a pullback.
4. **Breakout:** after another pullback, a candle closes above the level.

Extra rules: at least 2 candles (default) between the first support wick and the breakdown, and no wick in the box below the initial wave's low.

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
