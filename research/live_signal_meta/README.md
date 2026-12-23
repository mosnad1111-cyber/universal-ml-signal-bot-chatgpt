# Live-signal Meta-Label Research (isolated)

This experiment is intentionally separate from production. It reuses the repository's
existing GoldAI.fit, GoldAI.probability, decision.build_setup, thresholds_for,
and signal_direction_allowed code to construct an out-of-sample signal stream.
It does not import Engine, DB, broker, Telegram, or Render controls.

## Method

1. Fit the current first-stage model only on candles strictly before the next block.
2. Generate candidates only when the existing decision function and configured
   score/AI/context/risk gates accept a setup.
3. Label each accepted candidate through the full Entry -> TP/SL lifecycle.
   No-entry and still-active cases at the end of downloaded history remain censored.
4. Use an initial OOS meta-warmup block, then chronological outer folds.
   Meta learners see only earlier OOS candidates whose TP/SL outcome resolved
   strictly before the next fold begins.
5. Compare logistic regression without weighting, logistic regression weighted
   by average inverse concurrency, and regularized histogram gradient boosting
   with the same uniqueness weights.
6. Replay each filter with the live one-open-signal-per-asset/timeframe constraint.
   Compare unfiltered and filtered streams on matching cohorts.
7. Report regime slices and explicit R-cost sensitivity scenarios. Cost values
   are stress tests, not broker-cost estimates.

## Safety boundary

No production database is accessed or written. No live bot, Render service,
broker, or Telegram connection is used. The workflow has read-only repository
permissions and only runs on this research branch. No deployment or merge is
performed by this workflow.

## Important limitations

- GitHub Actions uses repository code defaults and its own environment. It does
  not read secret runtime threshold overrides configured on Render.
- Candidate opportunities before the single-open guard are shadow events and
  can overlap. They are used for Meta training and uniqueness analysis, not
  treated as independent executed trades.
- The trade ledger separately applies the one-open-signal rule.
- OHLC bars cannot reveal intrabar order; ambiguous entry-bar exits are treated
  conservatively as SL by the shared lifecycle resolver.
- Actual spread, commissions, slippage, and broker fills are unavailable.
- Regime slices are descriptive and require fresh future validation before use.
