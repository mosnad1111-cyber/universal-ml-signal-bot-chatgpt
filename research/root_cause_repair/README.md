# Isolated root-cause repair research

This package is research-only. It does not import the production Engine, database, Telegram client, or broker. It reads public historical market data and writes artifacts only inside the GitHub Actions workspace.

## Changes under test

1. **Signal-population alignment:** candidate events use the production technical scoring function, higher-timeframe direction filter, entry/SL/TP geometry, risk bounds, score threshold, and direction-gap rule. AI is set to a neutral 0.50 only to define the pre-AI candidate universe; the study does not claim these are identical to historically emitted Telegram signals.
2. **Two-stage learning:** Stage 1 predicts whether Entry is reached within 48 or 96 candles; incomplete observation windows are censored. Stage 2 predicts TP versus SL only after activation. No-entry and active-at-end cases are never silently relabeled as losses.
3. **Correct Gold execution side:** Gold signals use aligned Dukascopy BID and ASK candles. BUY entry uses ASK and exits use BID; SELL entry uses BID and exits use ASK. Same-bar ambiguity is scored conservatively as SL.
4. **Remove fabricated Gold volume from model inputs:** if Dukascopy has no usable volume field, `vol_ratio` is excluded from Gold model features. The technical score still follows production's neutral missing-volume behavior.
5. **Order-flow and regime features:** BTC research inputs include Binance taker-buy volume ratio, quote volume and trade count; Gold inputs include spread/ATR. Gold's constant volume proxy is excluded from learning.
6. **Leakage-safe feature handling:** no global full-history imputation is used; XGBoost's native missing-value handling avoids learning future medians.\n7. **Matched model comparison:** a production-feature baseline and a repaired feature set are evaluated on the same candidate events and the same OOS folds.\n8. **Temporal leakage control:** only TP/SL events resolved strictly before a fold start may train that fold.
9. **Probability calibration:** Platt calibration is fitted on the final chronological 20% of training events only. OOS test outcomes are never used to fit calibration or choose a threshold.
10. **Cost-aware evaluation:** reports expected R at 0, 0.10R, and 0.20R costs using the 2R:1R payoff assumption.

## Important data limitations

- Binance Spot historical klines provide real base-asset volume but not historical best bid/ask. BTC results therefore use spot OHLC lifecycle labels and are not represented as execution-accurate. A separate spread-sensitivity test is still required before economic conclusions.
- Dukascopy ASK support is required for Gold; the workflow deliberately fails rather than falling back to BID-only labels.
- OHLC cannot reveal intrabar event order. If entry and exit barriers are touched in the activation candle, the event is conservatively scored as SL.
- The event universe is production-rule-aligned, but uses neutral AI probability to avoid circularly selecting events with the same model being evaluated. It is not a replay of actual historical Telegram signals.
- This is a research comparison, not proof of profitability. No model is eligible for production from this workflow alone.

## Run

GitHub Actions workflow: **Isolated Root Cause Repair Research**.

No production code, runtime configuration, production database, Render service, or live model is modified.


## Follow-up diagnostic round

The follow-up extends Stage 1 entry-arrival labels to 1, 3, 6, 12, 24, 48, 96 and 192 candles. Short horizons are included because the first run showed that 48/96-candle entry labels were almost always positive, leaving too few negative examples for a meaningful classifier. A horizon is reported only when both classes have sufficient training support; a missing Stage 1 metric is a failed feasibility check, not a successful result.

The workflow also writes:
- `direction_fold_metrics.csv` and `direction_metrics.csv`: OOS metrics split by BUY/SELL, asset, timeframe, model and calibration.
- `timeframe_pooled_metrics.csv`: descriptive pooled comparisons by timeframe family and direction. These are distinct candidate populations, not a same-signal timeframe ablation.
- `model_match_audit.json`: verifies baseline and repaired feature models were evaluated on the same event IDs per task/fold.
- `research_diagnostics.json`: counts and interpretation limitations.

No threshold is optimized on OOS outcomes. TP/SL selection uses the prespecified break-even thresholds for 0, 0.10R and 0.20R cost assumptions. BTC execution costs remain unverified without historical bid/ask data.
