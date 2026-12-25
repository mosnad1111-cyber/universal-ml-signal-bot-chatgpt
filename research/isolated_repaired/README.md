# Isolated repaired-bot research copy

This branch is a non-production copy based on the exact `main` commit
`54019be43772c0f033adcbead95817c61b82725a`. Nothing in this branch is
deployed to the original Render service.

## Actual-signal replay

`replay_walkforward.py` evaluates the original bot's same completed
signals. It does not create new signals, alter entry/SL/TP, or rewrite
outcomes. The candidate learns from each prior trade's real TP/SL outcome
only after `closed_at`, and predicts the next signal using its feature
snapshot at `created_at`. It uses expanding event-time walk-forward and
a fixed, predeclared L2 penalty (no hyperparameter selection on test rows).
Both models are scored on the same eligible signals.

The database connection is forced read-only with PostgreSQL
`default_transaction_read_only=on` and `SET TRANSACTION READ ONLY`.
Only SELECT is issued. No raw trade rows are written to this repository.

## Run locally

Set `RESEARCH_DATABASE_URL` to a SELECT-only PostgreSQL connection string,
then run:

```bash
python -m research.isolated_repaired.replay_walkforward
python -m unittest tests.test_isolated_actual_signal_replay -v
```

The manual GitHub Actions workflow also uses the secret
`RESEARCH_DATABASE_URL`. No credential or raw trade record is stored in
this repository. The workflow is manual-only.

## Limits

This is an offline candidate, not a claim that a flawless bot exists.
Its feature set is limited to numeric fields already stored in the original
signal snapshots; missing historical spread and taker-flow data are not
fabricated. The current history is small, so any apparent improvement must
survive larger sequential out-of-sample and paper-forward tests before
deployment. This branch must not be merged into `main` during this study.


## Lifecycle and market-data fixes in the research runtime

- Pending entries now expire only after 48 **completed** candles without an Entry touch. An expired setup is marked as a cancellation, not as a losing trade.
- Once Entry is touched, the position remains active until a real TP or SL event. The 48-candle setting is not an active-trade time stop.
- Training labels use the same two phases. No-entry and still-open samples are censored (NaN), not converted to fabricated losses. If Entry and an exit level occur in the same OHLC candle, SL is used conservatively because candle data cannot establish the intra-candle order.
- Binance Spot klines now retain quote volume, trade count, taker-buy base/quote volume and derive taker-buy ratio/imbalance. These values come from the provider's original kline fields.
- Gold still uses BID OHLC for signal-price parity. The research feed also requests Dukascopy ASK candles and adds ASK-close minus BID-close only when timestamps align completely. This is a same-candle OHLC spread proxy, **not** a tick-synchronous quote or guaranteed broker execution spread. If ASK history is unavailable or does not align, spread features are omitted.
- Optional market features are persisted in new research signal snapshots without changing the original XGBoost feature list. Existing completed production signals have no stored taker-flow or spread snapshots; the model treats those fields as missing and does not invent historical values.

## Actual-outcome model inside the isolated engine

The actual_outcome_model.py module is the runtime adapter for the second-layer model. It trains from TP/SL records read from RESEARCH_DATABASE_URL, through the same PostgreSQL read-only transaction used by the replay harness. It predicts the next setup using the original AI probability, original setup score, direction, timeframe, asset and stored market-feature snapshot.

The adapter is diagnostics-only by default. To run the copied bot as an isolated research runtime, configure:

- RESEARCH_RUNTIME=true
- RESEARCH_DATABASE_URL: source history; use a read-only DB role
- RESEARCH_WRITE_DATABASE_URL: a **different, dedicated research database** for signals, paper records and audit writes
- RESEARCH_APPLY_ACTUAL_OUTCOME_MODEL=true: optional; apply the candidate probabilities in the research copy after offline evaluation

The engine refuses to start in research mode without both database URLs, and it refuses identical source/write URLs. It also refuses a configured DATABASE_URL unless the research runtime and separate write DB have been explicitly configured. The original production DB is only the read-only source; no migrations or inserts are issued against it by this adapter.

Do not enable candidate execution simply because the model can be fitted. The old trade sample is small, and historic trades do not contain the new optional market features. Keep the candidate in shadow mode until a fresh walk-forward replay and a separate forward paper test support it.


## Historical same-signal replay — 25 December 2026

The read-only source database contained 249 completed real signals (118 TP, 131 SL). The new 48-completed-candle Entry rule would have accepted 247 and expired 2 pending entries before activation. Both excluded historical entries eventually closed as SL: one Gold 1h signal waited 100 bars and one BTC 5m signal waited 133 bars. A separate freshness guard also prevents new signals from being created from stale market candles, which is relevant to the Gold weekend case.

On the 247 lifecycle-eligible trades, the recorded entry/SL/TP levels imply **+107.013R** before commissions, spread and slippage (118 TP, 129 SL; expectancy +0.433R/trade; profit factor 1.83). Keeping all 249 original executions instead gives +105.013R. The difference is entirely the two late-entry SLs that the new pending-entry rule would have cancelled; it is not an AI-model profit gain.

The actual-outcome meta-model was evaluated walk-forward on the same eligible signals, predicting each one only from earlier closed eligible trades. It produced 174 common test predictions (70.4% coverage; minimum 70 earlier trades and at least 20 per class). On those events:

- Original AI: AUC 0.500, Brier 0.2580, log loss 0.7106, accuracy 54.0%, balanced accuracy 51.6%.
- Actual-outcome candidate: AUC 0.528, Brier 0.2495, log loss 0.6921, accuracy 50.6%, balanced accuracy 50.7%.
- Candidate precision/recall at 0.50: 47.2% / 51.9%; original AI: 52.0% / 16.0%.
- Paired bootstrap 95% intervals for candidate-minus-original were [-0.079, +0.148] for AUC and [-0.0281, +0.0100] for Brier. Both intervals include zero.

This is a mixed and not statistically conclusive result: probability ranking/calibration and recall move in the candidate's favor, while threshold accuracy, balanced accuracy and precision are lower. The candidate must remain in shadow mode; it is not evidence that it should replace the original AI.

None of the 247 eligible historical snapshots contains taker-buy flow, trade-count/quote-volume, or Gold spread fields (coverage 0/247 for each optional feature). Therefore this walk-forward comparison uses the features actually saved by the original bot. The new data pipeline collects these fields for future research signals; it does not retroactively fabricate them for this sample.
