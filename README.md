# Binance Custom 6-Candle Pattern Scanner

Scans Binance Spot or USD-M Futures pairs on **1d** and/or **4h** timeframes for a configurable 6-candle sequence within a user-selected lookback window (**0 to 150 candles**).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run (Interactive)

```bash
python app.py
```

## Run (CLI Flags / Non-Interactive)

```bash
python app.py --market spot --tf both --lookback 50 --quote USDT --mode loose --non-interactive
```

Optional flags:
- `--proxy http://127.0.0.1:7890`
- `--market futures`
- `--workers 8`

## Troubleshooting
- If Binance Spot returns `HTTP 403` or `HTTP 451` in your region, try `--market futures` or pass `--proxy`.
- Matches are saved to `pattern_matches.csv`.
