#!/usr/bin/env python3
"""Full signal-lifecycle TP-vs-SL labels and chronological walk-forward.

NO_ENTRY and still-open-at-history-end are right-censored, not losses.
Read-only market-data research; no production DB, bot, or broker access.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from xgboost import XGBClassifier

from config import BTC_DATA_SYMBOL, GOLD_DATA_SYMBOL, RR, DIVISOR, SL_ATR_MULT, SIGNAL_LABEL_HORIZON_BARS
from market import fetch, add_features
from ai_engine import FEATURES, _label_direction

TFS = ("5m", "15m", "1h")
DIRS = ((1, "BUY"), (0, "SELL"))
TF_H = {"5m": 36, "15m": 24, "1h": 18}
PARAMS = dict(n_estimators=350, max_depth=4, learning_rate=0.035, subsample=0.85,
              colsample_bytree=0.85, min_child_weight=6, reg_alpha=0.15,
              reg_lambda=2.0, objective="binary:logistic", eval_metric="logloss",
              tree_method="hist", random_state=42, n_jobs=1)


def legacy_horizon(tf):
    return max(TF_H[tf], max(1, int(SIGNAL_LABEL_HORIZON_BARS)))


class OHLCIndex:
    """Segment tree that finds the first future candle touching a price/barrier."""
    def __init__(self, high, low):
        self.high = np.asarray(high, dtype=float)
        self.low = np.asarray(low, dtype=float)
        self.n = len(self.high)
        if self.n != len(self.low):
            raise ValueError("OHLC array length mismatch")
        self.size = 1
        while self.size < self.n:
            self.size *= 2
        self.maxh = np.full(2 * self.size, -np.inf)
        self.minl = np.full(2 * self.size, np.inf)
        self.maxh[self.size:self.size + self.n] = self.high
        self.minl[self.size:self.size + self.n] = self.low
        for k in range(self.size - 1, 0, -1):
            self.maxh[k] = max(self.maxh[2*k], self.maxh[2*k+1])
            self.minl[k] = min(self.minl[2*k], self.minl[2*k+1])

    def first_entry(self, price, start):
        if start >= self.n:
            return None
        def visit(node, left, right):
            if right <= start or left >= self.n:
                return None
            if self.minl[node] > price or self.maxh[node] < price:
                return None
            if right - left == 1:
                return left if self.low[left] <= price <= self.high[left] else None
            mid = (left + right) // 2
            ans = visit(node*2, left, mid)
            return ans if ans is not None else visit(node*2+1, mid, right)
        return visit(1, 0, self.size)

    def first_exit(self, stop, target, direction, start):
        if start >= self.n:
            return None
        buy = direction == "BUY"
        def possible(node):
            if buy:
                return self.minl[node] <= stop or self.maxh[node] >= target
            return self.maxh[node] >= stop or self.minl[node] <= target
        def leaf_hit(i):
            if buy:
                return self.low[i] <= stop or self.high[i] >= target
            return self.high[i] >= stop or self.low[i] <= target
        def visit(node, left, right):
            if right <= start or left >= self.n or not possible(node):
                return None
            if right - left == 1:
                return left if leaf_hit(left) else None
            mid = (left + right) // 2
            ans = visit(node*2, left, mid)
            return ans if ans is not None else visit(node*2+1, mid, right)
        return visit(1, 0, self.size)


def setup_levels(row, direction):
    close, atr = float(row["Close"]), float(row["atr"])
    hi, lo = float(row["high20"]), float(row["low20"])
    if not np.isfinite([close, atr, hi, lo]).all() or atr <= 0:
        return None
    span = max(hi - lo, atr)
    if direction == "BUY":
        entry = max(close, lo + span / DIVISOR)
        sl = min(lo - 0.10 * atr, entry - SL_ATR_MULT * atr)
        risk = entry - sl
        tp = entry + RR * risk
    else:
        entry = min(close, hi - span / DIVISOR)
        sl = max(hi + 0.10 * atr, entry + SL_ATR_MULT * atr)
        risk = sl - entry
        tp = entry - RR * risk
    risk_atr = risk / atr
    if not np.isfinite(risk_atr) or risk_atr < 0.55 or risk_atr > 3.0:
        return None
    return float(entry), float(sl), float(tp)


def resolve_lifecycle(tree, i, direction, entry, sl, tp):
    """Unlimited pending period, then first barrier; live-compatible conservative ties."""
    activation = tree.first_entry(entry, i + 1)
    if activation is None:
        return "CENSORED_NO_ENTRY", None, None
    high, low = tree.high[activation], tree.low[activation]
    hit_sl = (low <= sl) if direction == "BUY" else (high >= sl)
    hit_tp = (high >= tp) if direction == "BUY" else (low <= tp)
    # Live monitor treats any stop/target touch on the entry candle as an
    # ambiguous activation-bar exit and books it conservatively as SL.
    if hit_sl or hit_tp:
        return "SL", activation, activation
    exit_i = tree.first_exit(sl, tp, direction, activation + 1)
    if exit_i is None:
        return "CENSORED_ACTIVE", activation, None
    high, low = tree.high[exit_i], tree.low[exit_i]
    hit_sl = (low <= sl) if direction == "BUY" else (high >= sl)
    return ("SL" if hit_sl else "TP"), activation, exit_i


def enrich_context(symbol, tf, base):
    """Mirror Engine._enrich using only completed higher-timeframe candles."""
    x = base.copy().sort_index()
    needed = {"5m": ("15m", "1h"), "15m": ("1h",), "1h": ()}[tf]
    for htf, prefix in (("15m", "ctx15"), ("1h", "ctx1h")):
        if htf not in needed:
            x[prefix+"_trend"] = 0.0
            x[prefix+"_rsi"] = 50.0
            x[prefix+"_macd_hist"] = 0.0
            x[prefix+"_dist_ema20"] = 0.0
            continue
        hraw = fetch(symbol, htf)
        if len(hraw) > 1:
            hraw = hraw.iloc[:-1].copy()
        h = add_features(hraw).dropna()
        h[prefix+"_trend"] = np.where(
            (h.ema20 > h.ema50) & (h.ema50 > h.ema200), 1.0,
            np.where((h.ema20 < h.ema50) & (h.ema50 < h.ema200), -1.0, 0.0))
        h[prefix+"_rsi"] = h.rsi
        h[prefix+"_macd_hist"] = h.macd_hist
        h[prefix+"_dist_ema20"] = h.dist_ema20
        cols = [prefix+"_trend", prefix+"_rsi", prefix+"_macd_hist", prefix+"_dist_ema20"]
        h = h[cols]
        h.index = h.index + pd.Timedelta({"15m": "15min", "1h": "1h"}[htf])
        x = pd.merge_asof(x.sort_index(), h.sort_index(), left_index=True,
                          right_index=True, direction="backward")
    return x


def create_events(x, asset, tf):
    old_h = legacy_horizon(tf)
    legacy = {
        name: _label_direction(x, d, old_h, rr=RR, divisor=DIVISOR,
                               sl_atr_mult=SL_ATR_MULT, strategy="baseline", timeframe=tf)
        for d, name in DIRS
    }
    valid = np.isfinite(x[FEATURES[:-1]].to_numpy(dtype=float)).all(axis=1)
    touch = OHLCIndex(x.High.to_numpy(float), x.Low.to_numpy(float))
    rows, counts = [], Counter()
    for i in range(len(x) - 1):
        if not valid[i]:
            continue
        row = x.iloc[i]
        for _, direction in DIRS:
            levels = setup_levels(row, direction)
            if levels is None:
                continue
            entry, sl, tp = levels
            outcome, activation, resolved = resolve_lifecycle(touch, i, direction, entry, sl, tp)
            counts[direction + "_" + outcome] += 1
            old = legacy[direction].iloc[i]
            old_y = int(old) if pd.notna(old) else None
            new_y = 1 if outcome == "TP" else (0 if outcome == "SL" else None)
            rows.append({
                "asset": asset, "timeframe": tf, "signal_index": i,
                "signal_time": x.index[i].isoformat(), "direction": direction,
                "outcome": outcome, "new_y": new_y, "legacy_y": old_y,
                "activation_index": activation, "resolved_index": resolved,
                "entry_delay": activation - i if activation is not None else None,
                "lifecycle_bars": resolved - i if resolved is not None else None,
                "legacy_new_mismatch": (int(old_y != new_y)
                    if old_y is not None and new_y is not None else None),
            })
    events = pd.DataFrame(rows)
    if events.empty:
        return events, {"legacy_horizon": old_h, "status_counts": dict(counts)}
    events["event_id"] = (events.asset + "|" + events.timeframe + "|"
                          + events.signal_index.astype(str) + "|" + events.direction)
    events["signal_position"] = np.arange(len(events), dtype=int)
    audit = {
        "legacy_horizon_bars": old_h,
        "candidate_rows": int(len(events)),
        "status_counts": dict(counts),
    }
    matured = events[events.new_y.notna()]
    audit["resolved_tp_sl_cases"] = int(len(matured))
    audit["legacy_label_coverage_of_resolved_cases"] = (
        float(matured.legacy_y.notna().mean()) if len(matured) else None)
    audit["legacy_lifecycle_label_mismatches"] = int(
        matured.loc[matured.legacy_y.notna(), "legacy_new_mismatch"].fillna(0).sum())
    if len(matured):
        audit["median_entry_delay_bars"] = float(matured.entry_delay.median())
        audit["p90_entry_delay_bars"] = float(matured.entry_delay.quantile(.90))
        audit["share_entries_after_legacy_horizon"] = float(
            (matured.entry_delay > old_h).mean())
        audit["median_lifecycle_bars"] = float(matured.lifecycle_bars.median())
        audit["p90_lifecycle_bars"] = float(matured.lifecycle_bars.quantile(.90))
        audit["share_lifecycle_over_legacy_horizon"] = float(
            (matured.lifecycle_bars > old_h).mean())
    return events, audit


def make_X(x, events):
    pos = events.signal_index.to_numpy(dtype=int)
    z = x.iloc[pos][FEATURES[:-1]].reset_index(drop=True).copy()
    z["direction"] = events.direction.map({"BUY": 1, "SELL": 0}).to_numpy(dtype=int)
    return z[FEATURES]


def fit_model(train_X, train_y):
    if len(train_X) < 200:
        return None, "insufficient_training_rows:" + str(len(train_X))
    counts = train_y.value_counts()
    if train_y.nunique() != 2:
        return None, "single_training_class"
    if int(counts.min()) < 20:
        return None, "insufficient_minority_class:" + str(int(counts.min()))
    model = XGBClassifier(**PARAMS)
    model.fit(train_X[FEATURES], train_y.astype(int))
    return model, None


def metrics(y, p, train_rate):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    base = float(np.clip(train_rate, 1e-7, 1 - 1e-7))
    b = float(brier_score_loss(y, p))
    bb = float(brier_score_loss(y, np.full(len(y), base)))
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "tp": int(y.sum()), "sl": int(len(y)-y.sum()),
        "tp_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "brier": b, "baseline_train_rate": base, "baseline_brier": bb,
        "brier_skill": float(1-b/bb) if bb > 0 else None,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_probability": float(p.mean()),
    }


def run_one(asset, symbol, tf, bars, folds, min_train_bars):
    raw = fetch(symbol, tf, period=bars)
    source, warning = raw.attrs.get("market_data_source", "unknown"), raw.attrs.get("market_data_warning", "")
    if len(raw) > 1:
        raw = raw.iloc[:-1].copy()
    x = enrich_context(symbol, tf, add_features(raw)).replace([np.inf, -np.inf], np.nan)
    if len(x) <= min_train_bars + folds*100:
        raise RuntimeError("not enough completed bars: " + str(len(x)))
    events, audit = create_events(x, asset, tf)
    if events.empty:
        raise RuntimeError("no valid candidate events")
    X = make_X(x, events)
    resolved = events[events.new_y.notna()].copy()
    n = len(x)
    first_test = max(min_train_bars, int(n*.50))
    block = (n-first_test)//folds
    if block < 100:
        raise RuntimeError("test block too short")

    fold_rows, predictions, cohorts = [], [], []
    for fold in range(folds):
        start = first_test + fold*block
        end = first_test + (fold+1)*block if fold < folds-1 else n
        # Maturity is event-time based: no label may use information after cutoff.
        train_full = resolved[(resolved.signal_index < start) & (resolved.resolved_index < start)].copy()
        train_old = train_full[train_full.legacy_y.notna()].copy()
        # Exact same OOS cohort for both models, irrespective of legacy label availability.
        test = resolved[(resolved.signal_index >= start) & (resolved.signal_index < end)].copy()
        candidates_in_block = events[(events.signal_index >= start) & (events.signal_index < end)]
        if test.empty:
            continue
        cohorts.append({
            "asset": asset, "timeframe": tf, "fold": fold+1,
            "test_start": x.index[start].isoformat(), "test_end": x.index[end-1].isoformat(),
            "all_test_candidates": int(len(candidates_in_block)),
            "resolved_test_cases": int(len(test)),
            "right_censored_no_entry": int((candidates_in_block.outcome == "CENSORED_NO_ENTRY").sum()),
            "right_censored_active": int((candidates_in_block.outcome == "CENSORED_ACTIVE").sum()),
            "same_test_cases_for_both_models": int(len(test)),
            "test_legacy_label_coverage": float(test.legacy_y.notna().mean()),
        })
        test_X = X.iloc[test.signal_position.to_numpy(dtype=int)][FEATURES]
        y_test = test.new_y.astype(int).to_numpy()
        side = test.direction.to_numpy()
        fold_compare = {
            "asset": asset, "timeframe": tf, "fold": fold+1,
            "train_lifecycle_n": int(len(train_full)), "train_legacy_n": int(len(train_old)),
            "test_n_same_cases": int(len(test)), "test_tp": int(y_test.sum()),
            "test_sl": int(len(y_test)-y_test.sum()), "test_tp_rate": float(y_test.mean()),
        }
        for model_name, training, target_col in (
            ("legacy_fixed_horizon", train_old, "legacy_y"),
            ("lifecycle_until_exit", train_full, "new_y"),
        ):
            if training.empty:
                fold_compare[model_name+"_error"] = "empty_training"
                continue
            train_X = X.iloc[training.signal_position.to_numpy(dtype=int)][FEATURES]
            train_y = training[target_col].astype(int).reset_index(drop=True)
            model, error = fit_model(train_X, train_y)
            if error:
                fold_compare[model_name+"_error"] = error
                continue
            pred = model.predict_proba(test_X)[:, 1]
            train_rate = float(train_y.mean())
            pooled = metrics(y_test, pred, train_rate)
            fold_compare[model_name+"_pooled_auc"] = pooled["auc"]
            fold_compare[model_name+"_pooled_brier_skill"] = pooled["brier_skill"]
            fold_compare[model_name+"_train_tp_rate"] = train_rate
            for direction in ("BUY", "SELL"):
                mask = side == direction
                if not mask.any():
                    continue
                m = metrics(y_test[mask], pred[mask], train_rate)
                fold_rows.append({
                    "asset": asset, "timeframe": tf, "fold": fold+1,
                    "model": model_name, "direction": direction,
                    "train_n": int(len(train_y)), "test_n_same_cases": int(mask.sum()),
                    **m,
                })
            for record, probability in zip(test.to_dict("records"), pred):
                predictions.append({
                    "asset": asset, "timeframe": tf, "fold": fold+1,
                    "model": model_name, "event_id": record["event_id"],
                    "signal_time": record["signal_time"], "direction": record["direction"],
                    "truth_tp": int(record["new_y"]), "outcome": record["outcome"],
                    "legacy_y": record["legacy_y"], "probability_tp": float(probability),
                })
        fold_rows.append({
            **fold_compare, "model": "fold_comparison", "direction": "ALL",
            "legacy_pooled_auc": fold_compare.get("legacy_fixed_horizon_pooled_auc"),
            "lifecycle_pooled_auc": fold_compare.get("lifecycle_until_exit_pooled_auc"),
            "legacy_pooled_brier_skill": fold_compare.get("legacy_fixed_horizon_pooled_brier_skill"),
            "lifecycle_pooled_brier_skill": fold_compare.get("lifecycle_until_exit_pooled_brier_skill"),
        })
        print(f"{asset} {tf} fold {fold+1}: train full={len(train_full)}, legacy={len(train_old)}, same OOS={len(test)}", flush=True)

    audit.update({
        "asset": asset, "timeframe": tf, "completed_bars": int(len(x)),
        "first_utc": x.index[0].isoformat(), "last_utc": x.index[-1].isoformat(),
        "data_source": source, "data_warning": warning,
        "folds": folds, "initial_training_bars": first_test, "test_block_bars": block,
        "training_rule": "only cases resolved strictly before each OOS fold start",
        "test_rule": "legacy and lifecycle learners evaluated on identical resolved test candidates",
        "censoring_rule": "no entry by data end or activated but no exit by data end is right-censored and excluded, not labelled SL",
        "target_rule": "unlimited wait to Entry; then first TP/SL; activation-candle ambiguity and same-bar barrier collision count as SL",
        "database_access": False, "bot_write_access": False, "broker_access": False,
    })
    return fold_rows, predictions, cohorts, audit


def summarise(rows):
    frame = pd.DataFrame([r for r in rows if r.get("model") in ("legacy_fixed_horizon", "lifecycle_until_exit")])
    if frame.empty:
        return []
    output = []
    keys = ["asset", "timeframe", "model", "direction"]
    for key, g in frame.groupby(keys):
        row = dict(zip(keys, key))
        row["folds"] = int(g.auc.notna().sum())
        row["test_n_same_cases"] = int(g.test_n_same_cases.sum())
        row["tp"] = int(g.tp.sum())
        row["sl"] = int(g.sl.sum())
        row["tp_rate"] = row["tp"] / row["test_n_same_cases"] if row["test_n_same_cases"] else None
        for metric in ("auc", "pr_auc", "brier", "baseline_brier", "brier_skill", "log_loss", "mean_probability"):
            valid = g[g[metric].notna()]
            if len(valid):
                row[metric] = float(np.average(valid[metric], weights=valid.test_n_same_cases))
            else:
                row[metric] = None
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars", type=int, default=20000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-train-bars", type=int, default=8000)
    parser.add_argument("--assets", nargs="+", choices=("BTC", "GOLD"), default=["BTC", "GOLD"])
    parser.add_argument("--timeframes", nargs="+", choices=TFS, default=list(TFS))
    parser.add_argument("--out", default="research_output_lifecycle")
    args = parser.parse_args()
    if args.bars < 10000 or args.folds < 2 or args.min_train_bars < 1000:
        parser.error("require --bars >=10000, --folds >=2 and --min-train-bars >=1000")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    symbols = {"BTC": BTC_DATA_SYMBOL, "GOLD": GOLD_DATA_SYMBOL}
    fold_rows, predictions, cohorts, audits, errors = [], [], [], [], []
    for asset in args.assets:
        for tf in args.timeframes:
            try:
                a, p, c, audit = run_one(asset, symbols[asset], tf, args.bars, args.folds, args.min_train_bars)
                fold_rows.extend(a); predictions.extend(p); cohorts.extend(c); audits.append(audit)
            except Exception as exc:
                errors.append({"asset": asset, "timeframe": tf, "error": f"{type(exc).__name__}: {exc}"})
                print(f"ERROR {asset} {tf}: {type(exc).__name__}: {exc}", flush=True)
    summary = summarise(fold_rows)
    manifest = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "same-case OOS comparison of the old fixed-horizon label and full-lifecycle TP-vs-SL label",
        "algorithm": "same XGBoost hyperparameters and same feature vector in both learners",
        "walk_forward": "expanding chronological five-fold test blocks; training labels must have resolved before the fold cutoff",
        "same_cases": "both learners are scored on the exact same fully resolved OOS test event IDs in each fold",
        "censoring": "pending/no-entry and still-active-at-history-end are right-censored and never converted to SL",
        "limitations": [
            "candidate opportunities are generated per completed candle and direction; this is a hypothetical candidate stream, not just signals accepted by the live AI gates",
            "overlapping candidates are correlated and should not be treated as independent executed trades",
            "unresolved cases at the downloaded-history boundary are censored from binary TP-vs-SL scoring",
            "OHLC data cannot establish intrabar order; conservative live-compatible rules are used",
            "no broker spread, slippage, fees, or real fills are modelled",
        ],
        "database_access": False, "bot_write_access": False, "broker_access": False,
        "datasets": audits, "errors": errors,
    }
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(out/"fold_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(out/"summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out/"oos_predictions.csv", index=False)
    pd.DataFrame(cohorts).to_csv(out/"same_case_cohorts.csv", index=False)
    pd.DataFrame(audits).to_json(out/"lifecycle_audit.json", orient="records", indent=2)
    print("\nSUMMARY\n", pd.DataFrame(summary).to_string(index=False) if summary else "No scored folds.")
    print("\nAUDITS\n", pd.DataFrame(audits).to_string(index=False) if audits else "No audits.")
    print("errors:", len(errors), "output:", out.resolve())
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
