# Confidential data

The raw market data used in this study is confidential and is not included in this repository.

The code expects these two files in this folder:

| File | Contents | Columns |
|---|---|---|
| `deribit_btcusdc_1h.csv` | Hourly BTC/USDC prices and volume | `datetime_utc, timestamp_ms, open, high, low, close, volume` |
| `deribit_btc_options_mark_price_1h.csv` | Hourly BTC option prices and volume by contract | `instrument_name, expiry, strike, option_type, datetime_utc, open, high, low, close, volume` |

Without them, model training, hyperparameter tuning, the risk-measure notebook and any script that loads the market data will not run. The saved predictions and result tables in this repository can still be viewed.
