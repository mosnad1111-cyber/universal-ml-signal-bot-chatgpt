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
