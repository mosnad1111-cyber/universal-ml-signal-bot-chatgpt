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

The read-only source database contained **249 completed real signals** (118 TP, 131 SL). Their original recorded entry/SL/TP levels imply **+105.013R** before transaction costs (expectancy +0.422R/trade, PF 1.80). This is the actual original trade ledger, not the model validation sample.

### Exact same-signal AI comparison

For the cleanest AI comparison, both models are evaluated on the **same 249 original signals**; a test prediction is emitted only after at least 70 earlier completed trades are available, including at least 20 TP and 20 SL. This yields 175 paired out-of-sample predictions:

- Original AI: AUC 0.501, Brier 0.25735, log loss 0.70920, accuracy 54.29%, balanced accuracy 51.64%, precision 52.0%, recall 16.05%.
- Actual-outcome meta-model: AUC 0.534, Brier 0.24909, log loss 0.69133, accuracy 53.71%, balanced accuracy 53.50%, precision 50.0%, recall 50.62%.
- Paired bootstrap 95% interval for candidate-minus-original: AUC [-0.077, +0.145], Brier [-0.0273, +0.0099]. Both include zero.

The candidate ranks and calibrates better on this small sample, and its recall rises, but accuracy and precision are lower. The result is **not statistically conclusive**. The second-layer model therefore remains shadow-only and must not replace the original AI.

### New-copy safety rules and resulting trade impact

The copied engine applies two separate guards before creating or activating a setup:

1. It rejects stale market data at signal creation. The freshness check allows the candle's own duration plus up to three further bar intervals of source lag.
2. It expires a pending Entry only after 48 completed market candles with no touch. An active trade has no 48-bar timeout; it remains open until TP or SL. An unresolved label at the end of available history is censored, not converted to a loss.

A correction to the historical comparison is important: wall-clock elapsed time must not be used as a count of Gold market candles because weekends and market closures are not bars. For Gold, the replay uses actual observed scan-audit candle records where they exist; if older audit history is absent, the wait count is marked unknown and the record is **not** excluded based on a guessed count. BTC is continuous, so elapsed intervals can be counted as bars.

On this database, the new feed-freshness rule rejects 3 stale signal snapshots (all later SLs). The 48-bar pending rule rejects 1 BTC 5m SELL that activated after 133 actual bars (also an SL). The model/replay keeps the other **245 signals**: 118 TP and 127 SL, with **+109.013R** before transaction costs, expectancy +0.445R/trade and PF 1.86. The +4R difference versus the original ledger is solely the four excluded SL trades, not an AI prediction gain. Historical Gold wait counts remain unknown for 33 older records with no scan-audit candle history; the replay retains them rather than inventing a bar count.

On the 245 operationally retained signals, there are 172 paired out-of-sample model predictions. Candidate AUC is 0.525 versus 0.505 for original AI; Brier 0.24958 versus 0.25855; log loss 0.69229 versus 0.71165. However, candidate accuracy is 48.84% versus 53.49%, and balanced accuracy is 49.00% versus 51.43%. Bootstrap intervals still include zero. This reinforces the decision to keep the candidate in shadow mode.

### Market data coverage

The old 249 original snapshots contain none of the five new microstructure fields (taker-buy ratio/imbalance, trade-count log, quote-volume log, Gold spread/ATR): historical coverage is 0/249. Binance Spot kline responses include quote volume, trade count, and taker-buy base/quote volume; the research adapter now retains these source fields rather than dropping them. Gold spread is added only when timestamp-aligned Dukascopy ASK and BID bars are both available. It is a same-candle close-price difference proxy, **not** a tick-synchronous or broker execution spread. If ASK history is unavailable, the spread feature remains missing. (Binance field definitions: [official kline documentation](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints#klinecandlestick-data); Dukascopy BID/ASK source support: [dukascopy-python documentation](https://pypi.org/project/dukascopy-python/4.0.1/).)

No current spread, synthetic order-flow, or missing historical values are inserted into the old trades. New microstructure features can only be evaluated on future signals captured after the research data pipeline is running.

### Verification status

This branch remains an isolated research copy and PR #69 remains draft/unmerged. The original Render service remains configured to deploy `main`, and its last verified live deployment is the unchanged base commit `54019be43772c0f033adcbead95817c61b82725a`. No original service, production environment variable, or production database row was modified.

Tests were added for provider-field retention, BID/ASK alignment, stale-feed rejection, lifecycle labels, actual-outcome runtime isolation, and R-metric aggregation. However, GitHub has not reported a CI run for the latest commits after those changes, so the latest code is **not yet fully CI-verified**. The isolated runtime also has not been deployed or paper-forward tested. Do not merge or deploy this branch until its latest CI passes, a dedicated writable research database is configured separately from the read-only source, and forward paper results are reviewed.
