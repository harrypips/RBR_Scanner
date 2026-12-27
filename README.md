# Binance Custom 6-Candle Pattern Scanner

Scans Binance Spot USDT pairs on **1d** and/or **4h** timeframes for a configurable 6-candle sequence within a user-selected lookback window (**0 to 150 candles**).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

You will be prompted for:
1. Timeframe (`1d`, `4h`, or `both`)
2. Lookback range (`0` to `150` candles from the latest closed candle)
3. Quote asset filter (default: `USDT`)
4. Strictness mode (`balanced` or `loose`)

Matches are printed in the terminal and optionally saved to `pattern_matches.csv`.

## Notes
- Uses Binance public REST endpoints (`/api/v3/exchangeInfo` and `/api/v3/klines`); no API key required.
- Respects rate limits with bounded concurrency and retry/backoff handling.
- Pattern detection is heuristic—always verify matches visually on TradingView.
