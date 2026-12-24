# Isolated repaired-bot research copy

This branch is a non-production copy based on the exact `main` commit
`54019be43772c0f033adcbead95817c61b82725a`. Nothing in this branch is
deployed to the original Render service.

## Actual-signal replay

`replay_actual_signals.py` evaluates the original bot's *same completed
signals*. It does not create new signals, alter entry/SL/TP, or rewrite
outcomes. The candidate learns from each prior trade's real TP/SL outcome
only after `closed_at`, and predicts the next signal using its feature
snapshot at `created_at`. It uses expanding event-time walk-forward,
inner chronological penalty selection, and a common test sample for both
legacy and candidate probabilities.

The database connection is forced read-only with PostgreSQL
`default_transaction_read_only=on` and `SET TRANSACTION READ ONLY`.
Only SELECT is issued. No raw trade rows are written to this repository.

## Run locally

Set `RESEARCH_DATABASE_URL` to a read-only PostgreSQL connection string,
then run:

```bash
python -m research.isolated_repaired.replay_actual_signals
python -m unittest tests.test_isolated_actual_signal_replay -v
```

The connection user should itself have SELECT-only grants. Do not use a
production writer credential. The report prints aggregate metrics only.

## Important limits

This is an offline research harness, not a claim that a flawless bot exists.
The candidate's feature set is intentionally limited to numeric fields
already stored in the original signal snapshots; missing historical spread
and taker-flow data are not fabricated. Any missing or non-finite values
must be investigated before expanding the feature set. A better AUC on a
small sample is not sufficient for deployment; confidence intervals,
calibration, costs, and forward paper trading are required.
