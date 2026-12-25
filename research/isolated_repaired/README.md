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
