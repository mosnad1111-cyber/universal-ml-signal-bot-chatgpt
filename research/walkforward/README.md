# Isolated XGBoost Walk-Forward Research

Research-only tool. It does not connect to PostgreSQL, Telegram, the live engine,
or signal execution. It fetches public OHLC via the existing market adapters.

## Comparison
- production_full: production XGBoost parameters and complete production feature set.
- research_lean: same labels and parameters, excluding raw EMA price levels and MACD histogram.
- BTC/USDT and Dukascopy XAU/USD; 5m, 15m and 1h.
- BUY and SELL are evaluated separately.

## Protocol
- Only completed candles are used.
- Higher-timeframe features are shifted to their candle close before as-of joining.
- Contiguous forward test folds do not overlap. Within each fold and direction, selected samples are greedily spaced by the label horizon to reduce overlapping outcome windows.
- Each fold is trained only on bars strictly before its test block.
- Unresolved future-label horizons at the end of training history are naturally purged. Test outcomes must also finish inside their own fold.
- Labels use the production baseline entry/SL/TP geometry and conservative same-candle handling.
- Reports AUC, PR-AUC, Brier score/skill, log loss, accuracy and balanced accuracy. Brier skill is benchmarked against the direction-specific training-period prevalence, never the test-period outcome rate.

## Run locally
Use Python 3.11+ in a fresh virtual environment. The default 20,000 bars provides enough matured, non-overlapping training samples; smaller datasets may fail the minimum sample gates. Install the repository requirements,
then run:

    python -m pip install -r requirements.txt
    python research/walkforward/run_xgb_walkforward.py --bars 20000 --folds 5

Subset example:

    python research/walkforward/run_xgb_walkforward.py --assets BTC GOLD --timeframes 5m 15m --bars 20000 --folds 5

Outputs are written to research_output/:
- run_manifest.json: source, exact time range, source warnings and errors.
- fold_metrics.csv: each fold and direction.
- summary.csv: fold-weighted aggregate metrics.

## Limitations
- BTC Binance Spot OHLCV may differ from a broker BTCUSD feed.
- Gold uses Dukascopy BID OHLC; volume is the existing constant neutral proxy, not traded volume.
- Results are OHLC label simulations, not real fills; no spread, slippage or commission.
- AUC is ranking quality, not probability calibration. Interpret alongside Brier skill and fold stability.
- This is not a deployment artifact. No bot rules are changed.
