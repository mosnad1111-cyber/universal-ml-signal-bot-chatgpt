#!/usr/bin/env python3
"""Isolated live-signal meta-label and market-regime research.

The first-stage model and signal acceptance rules are reused from the bot.
No production DB, broker, Telegram, deployment, or bot-write path is imported.
All labels follow the full Entry -> TP/SL lifecycle; unresolved cases are censored.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "lifecycle_aligned"))

from config import (
    ASSETS, BTC_DATA_SYMBOL, GOLD_DATA_SYMBOL, RR, DIVISOR, SL_ATR_MULT,
    SIGNAL_LABEL_HORIZON_BARS, MODEL_HISTORY_BARS, thresholds_for,
    signal_direction_allowed,
)
from market import fetch, add_features
from ai_engine import GoldAI, FEATURES
from decision import build_setup
from run_lifecycle_walkforward import OHLCIndex, resolve_lifecycle, enrich_context

TIMEFRAMES = ("5m", "15m", "1h")
ASSETS_TO_RUN = {"BTC": BTC_DATA_SYMBOL, "GOLD": GOLD_DATA_SYMBOL}
META_FEATURES = [
    "direction_sign", "base_ai_probability", "base_score", "score_gap",
    "ai_margin_to_gate", "score_margin_to_gate", "risk_atr", "context_trend",
    "ctx15_trend", "ctx1h_trend", "context_alignment", "trend_regime",
    "atr_pct", "atr_rank", "volatility_regime", "trend_strength", "rsi",
    "macd_hist", "dist_ema20", "dist_ema50", "dist_ema200",
    "ret1", "ret3", "ret6", "range", "body", "upper_wick", "lower_wick",
    "breakout_up", "breakout_dn", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos",
]
MODEL_NAMES = ("logistic_unweighted", "logistic_uniqueness", "histgb_uniqueness")


def _finite(value, default=0.0):
    try:
        v = float(value)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _trend_regime(row):
    if row["ema20"] > row["ema50"] > row["ema200"]:
        return 1
    if row["ema20"] < row["ema50"] < row["ema200"]:
        return -1
    return 0


def _context_for_row(row, tf):
    ctx15 = int(_finite(row.get("ctx15_trend", 0)))
    ctx1h = int(_finite(row.get("ctx1h_trend", 0)))
    if tf == "5m":
        trend = 1 if ctx15 > 0 and ctx1h > 0 else (-1 if ctx15 < 0 and ctx1h < 0 else 0)
    elif tf == "15m":
        trend = ctx1h
    else:
        trend = 0
    return {"trend": trend}, ctx15, ctx1h


def _regime_name(value):
    return {-1: "bearish", 0: "mixed", 1: "bullish"}.get(int(value), "mixed")


def _vol_regime(atr_rank):
    if atr_rank < 1.0 / 3.0:
        return 0
    if atr_rank < 2.0 / 3.0:
        return 1
    return 2


def meta_feature_frame(events, volume_informative):
    keys = list(META_FEATURES)
    if volume_informative:
        keys.append("vol_ratio")
    frame = pd.DataFrame([{k: _finite(e.get(k), np.nan) for k in keys} for e in events], columns=keys)
    return frame.replace([np.inf, -np.inf], np.nan)


def sample_uniqueness(events, n_bars):
    """Average inverse concurrency over each resolved event's signal-to-exit interval."""
    if not events:
        return np.array([], dtype=float)
    diff = np.zeros(int(n_bars) + 1, dtype=float)
    intervals = []
    for e in events:
        start = max(0, min(int(n_bars) - 1, int(e["signal_index"])))
        end_value = e.get("resolved_index")
        end = int(n_bars) - 1 if end_value is None else max(start, min(int(n_bars) - 1, int(end_value)))
        intervals.append((start, end))
        diff[start] += 1.0
        if end + 1 < len(diff):
            diff[end + 1] -= 1.0
    concurrency = np.cumsum(diff[:-1])
    weights = []
    for start, end in intervals:
        local = concurrency[start:end + 1]
        weights.append(float(np.mean(1.0 / np.maximum(local, 1.0))))
    return np.asarray(weights, dtype=float)


def simulate_non_overlapping(events, n_bars, probability_column=None, threshold=None):
    """Replay Engine.db.open_for: one pending/active signal per asset/timeframe."""
    ordered = sorted(events, key=lambda e: (int(e["signal_index"]), str(e["event_id"])))
    lock_until = -1
    ledger = []
    skipped_busy = 0
    skipped_filter = 0
    for e in ordered:
        signal_i = int(e["signal_index"])
        if signal_i <= lock_until:
            skipped_busy += 1
            continue
        if probability_column is not None:
            p = e.get(probability_column)
            if p is None or not np.isfinite(_finite(p, np.nan)) or float(p) < float(threshold):
                skipped_filter += 1
                continue
        outcome = e.get("outcome")
        if outcome == "TP":
            gross_r = float(RR)
            status = "TP"
        elif outcome == "SL":
            gross_r = -1.0
            status = "SL"
        else:
            gross_r = None
            status = str(outcome or "CENSORED")
        resolved_i = e.get("resolved_index")
        lock_until = int(resolved_i) if resolved_i is not None else int(n_bars)
        ledger.append({
            "event_id": e["event_id"], "asset": e.get("asset", "TEST"), "timeframe": e.get("timeframe", "TEST"),
            "fold": e.get("fold"), "signal_index": signal_i, "signal_time": e.get("signal_time"),
            "direction": e.get("direction"), "outcome": status, "gross_r": gross_r,
            "resolved_index": resolved_i, "resolved_time": e.get("resolved_time"),
            "meta_probability": e.get(probability_column) if probability_column else None,
        })
    return ledger, {"skipped_busy": skipped_busy, "skipped_meta_filter": skipped_filter}


def trade_summary(ledger, cost_r):
    resolved = [r for r in ledger if r["gross_r"] is not None]
    gross = [float(r["gross_r"]) for r in resolved]
    net = [v - float(cost_r) for v in gross]
    wins = [v for v in net if v > 0]
    losses = [v for v in net if v < 0]
    equity = peak = max_dd = 0.0
    for value in net:
        equity += value
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    pf = (sum(wins) / abs(sum(losses))) if losses else (float("inf") if wins else 0.0)
    return {
        "selected_signals": int(len(ledger)),
        "resolved_trades": int(len(resolved)),
        "tp": int(sum(1 for r in resolved if r["outcome"] == "TP")),
        "sl": int(sum(1 for r in resolved if r["outcome"] == "SL")),
        "censored_open_at_data_end": int(len(ledger) - len(resolved)),
        "tp_rate": float(sum(1 for r in resolved if r["outcome"] == "TP") / len(resolved)) if resolved else None,
        "gross_net_r_before_cost": float(sum(gross)),
        "cost_r_per_resolved_trade": float(cost_r),
        "total_cost_r": float(cost_r) * len(resolved),
        "net_r": float(sum(net)),
        "expectancy_r_per_trade": float(np.mean(net)) if net else None,
        "profit_factor_after_cost": float(pf),
        "max_drawdown_r_after_cost": float(max_dd),
    }


def binary_metrics(y_true, probabilities, train_rate):
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        return {"n": 0, "auc": None, "pr_auc": None, "brier": None, "brier_skill": None}
    brier = float(brier_score_loss(y, p))
    baseline = float(brier_score_loss(y, np.full(len(y), float(train_rate))))
    two_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "tp_rate": float(np.mean(y)),
        "auc": float(roc_auc_score(y, p)) if two_classes else None,
        "pr_auc": float(average_precision_score(y, p)) if two_classes else None,
        "brier": brier,
        "train_prevalence_baseline_brier": baseline,
        "brier_skill": float(1.0 - brier / baseline) if baseline > 0 else None,
        "mean_probability": float(np.mean(p)),
    }


def train_meta_models(train_events, test_events, n_bars, volume_informative):
    """Fit only on earlier OOS candidates whose TP/SL outcomes matured before cutoff."""
    if len(train_events) < 60:
        return {}, {"status": "insufficient_rows", "train_n": len(train_events)}, None
    y_train = np.asarray([int(e["new_y"]) for e in train_events], dtype=int)
    counts = np.bincount(y_train, minlength=2)
    if int(counts.min()) < 15:
        return {}, {"status": "insufficient_class_support", "train_n": len(train_events),
                    "train_tp": int(counts[1]), "train_sl": int(counts[0])}, None

    x_train_raw = meta_feature_frame(train_events, volume_informative)
    x_test_raw = meta_feature_frame(test_events, volume_informative)
    medians = x_train_raw.median().fillna(0.0)
    x_train = x_train_raw.fillna(medians).fillna(0.0)
    x_test = x_test_raw.fillna(medians).fillna(0.0)
    uniqueness = sample_uniqueness(train_events, n_bars)
    weights = uniqueness / max(float(np.mean(uniqueness)), 1e-12)

    models = {}
    logistic_unweighted = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=1500, solver="lbfgs", random_state=42)
    )
    logistic_unweighted.fit(x_train, y_train)
    models["logistic_unweighted"] = logistic_unweighted

    logistic_weighted = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=1500, solver="lbfgs", random_state=42)
    )
    logistic_weighted.fit(x_train, y_train, logisticregression__sample_weight=weights)
    models["logistic_uniqueness"] = logistic_weighted

    hist = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.04, max_leaf_nodes=7,
        min_samples_leaf=20, l2_regularization=2.0, early_stopping=False,
        random_state=42
    )
    hist.fit(x_train, y_train, sample_weight=weights)
    models["histgb_uniqueness"] = hist

    details = {
        "status": "trained",
        "train_n": int(len(train_events)),
        "train_tp": int(counts[1]),
        "train_sl": int(counts[0]),
        "mean_uniqueness": float(np.mean(uniqueness)),
        "median_uniqueness": float(np.median(uniqueness)),
        "min_uniqueness": float(np.min(uniqueness)),
        "max_uniqueness": float(np.max(uniqueness)),
        "feature_count": int(x_train.shape[1]),
        "volume_feature_included": bool(volume_informative),
    }
    details["feature_names"] = list(x_train.columns)
    return (models, details, (medians, x_test, x_train.columns.tolist(), weights))


def extract_candidate_events(x, tree, ai, asset, tf, start, end, fold, source):
    min_score, min_ai = thresholds_for(tf, ASSETS_TO_RUN[asset])
    events = []
    for i in range(max(int(start), 220), min(int(end), len(x) - 1)):
        row = x.iloc[i]
        vals = np.asarray([_finite(row.get(k), np.nan) for k in FEATURES[:-1]], dtype=float)
        if not np.isfinite(vals).all():
            continue
        p_buy = ai.probability(tf, row, "BUY")
        p_sell = ai.probability(tf, row, "SELL")
        if p_buy is None and p_sell is None:
            continue
        context, ctx15, ctx1h = _context_for_row(row, tf)
        diagnostics = {}
        setup = build_setup(
            x.iloc[:i + 2],
            {"BUY": p_buy, "SELL": p_sell},
            RR, DIVISOR, SL_ATR_MULT,
            min_score, min_ai, context,
            diagnostics=diagnostics
        )
        if not setup or not signal_direction_allowed(tf, setup["direction"]):
            continue

        direction = setup["direction"]
        outcome, activation, resolved = resolve_lifecycle(
            tree, i, direction, float(setup["entry"]), float(setup["sl"]), float(setup["tp"])
        )
        y = 1 if outcome == "TP" else (0 if outcome == "SL" else None)
        stamp = pd.Timestamp(x.index[i])
        trend_regime = _trend_regime(row)
        atr_rank = _finite(row.get("atr_rank"), 0.5)
        vol_regime = _vol_regime(atr_rank)
        direction_sign = 1 if direction == "BUY" else -1
        context_trend = int(context["trend"])
        hour_angle = 2.0 * math.pi * (stamp.hour + stamp.minute / 60.0) / 24.0
        weekday_angle = 2.0 * math.pi * stamp.dayofweek / 7.0
        risk_atr = _finite(diagnostics.get("risk_atr"), 0.0)
        score_gap = _finite(diagnostics.get("score_gap"), 0.0)
        rec = {
            "event_id": f"{asset}|{tf}|{i}|{direction}",
            "asset": asset, "timeframe": tf, "fold": int(fold), "period": source,
            "signal_index": int(i), "signal_time": stamp.isoformat(),
            "direction": direction, "direction_sign": direction_sign,
            "outcome": outcome, "new_y": y,
            "activation_index": activation, "resolved_index": resolved,
            "resolved_time": pd.Timestamp(x.index[resolved]).isoformat() if resolved is not None else None,
            "entry_delay": int(activation - i) if activation is not None else None,
            "lifecycle_bars": int(resolved - i) if resolved is not None else None,
            "entry": float(setup["entry"]), "sl": float(setup["sl"]), "tp": float(setup["tp"]),
            "base_ai_probability": float(setup["ai_prob"]),
            "base_score": float(setup["score"]),
            "score_gap": score_gap,
            "ai_margin_to_gate": float(setup["ai_prob"]) - float(min_ai),
            "score_margin_to_gate": float(setup["score"]) - float(min_score),
            "risk_atr": risk_atr,
            "context_trend": context_trend, "ctx15_trend": ctx15, "ctx1h_trend": ctx1h,
            "context_alignment": (1 if context_trend == direction_sign else (0 if context_trend == 0 else -1)),
            "trend_regime": trend_regime, "trend_regime_name": _regime_name(trend_regime),
            "volatility_regime": vol_regime, "volatility_regime_name": ("low" if vol_regime == 0 else ("mid" if vol_regime == 1 else "high")),
            "hour_sin": math.sin(hour_angle), "hour_cos": math.cos(hour_angle),
            "weekday_sin": math.sin(weekday_angle), "weekday_cos": math.cos(weekday_angle),
        }
        for key in (
            "atr_pct", "atr_rank", "trend_strength", "rsi", "macd_hist",
            "dist_ema20", "dist_ema50", "dist_ema200", "ret1", "ret3", "ret6",
            "range", "body", "upper_wick", "lower_wick", "breakout_up", "breakout_dn",
            "vol_ratio",
        ):
            rec[key] = _finite(row.get(key), np.nan)
        events.append(rec)
    return events


def prepare_market(asset, tf, bars):
    symbol = ASSETS_TO_RUN[asset]
    raw = fetch(symbol, tf, period=bars)
    source = raw.attrs.get("market_data_source", "unknown")
    warning = raw.attrs.get("market_data_warning", "")
    volume_values = pd.to_numeric(raw.get("Volume", pd.Series(dtype=float)), errors="coerce").dropna()
    volume_unique = int(volume_values.nunique()) if len(volume_values) else 0
    volume_informative = bool(volume_unique > 10 and float(volume_values.std(ddof=0)) > 1e-12)
    if len(raw) > 1:
        raw = raw.iloc[:-1].copy()
    x = add_features(raw).dropna().copy()
    x = enrich_context(symbol, tf, x).replace([np.inf, -np.inf], np.nan)
    x = x.dropna(subset=FEATURES[:-1]).copy()
    if len(x) < 2500:
        raise RuntimeError(f"only {len(x)} usable feature bars; at least 2500 required")
    return x, {
        "symbol": symbol, "data_source": source, "data_warning": warning,
        "raw_bars": int(len(raw)), "usable_bars": int(len(x)),
        "first_utc": x.index[0].isoformat(), "last_utc": x.index[-1].isoformat(),
        "volume_unique_values": volume_unique, "volume_feature_informative": volume_informative,
        "gold_volume_caveat": ("Volume has <=10 distinct values or near-zero variation; vol_ratio omitted from meta-model."
                               if asset == "GOLD" and not volume_informative else None),
    }


def run_asset_timeframe(asset, tf, args):
    x, data_audit = prepare_market(asset, tf, args.bars)
    n = len(x)
    initial_train = min(args.train_bars, int(n * 0.60))
    warmup_end = min(n - args.folds * 200, initial_train + args.meta_warmup_bars)
    if initial_train < 2500 or warmup_end <= initial_train or n - warmup_end < args.folds * 200:
        raise RuntimeError(
            f"insufficient walk-forward layout: bars={n}, initial_train={initial_train}, "
            f"warmup_end={warmup_end}, folds={args.folds}"
        )
    tree = OHLCIndex(x.High.to_numpy(float), x.Low.to_numpy(float))
    symbol = ASSETS_TO_RUN[asset]
    meta_history = []
    all_oos = []
    fold_rows = []
    uniqueness_rows = []
    base_train_rows = []

    # Meta warm-up: base model is fitted only before this block; its signals are OOS.
    warm_start = initial_train
    warm_history_start = max(0, warm_start - args.train_bars)
    warm_ai = GoldAI()
    if not warm_ai.fit(
        tf, x.iloc[warm_history_start:warm_start].copy(), RR,
        divisor=DIVISOR, sl_atr_mult=SL_ATR_MULT
    ):
        raise RuntimeError("warm-up base model failed: " + str(warm_ai.errors.get(tf, "unknown")))
    warm_events = extract_candidate_events(
        x, tree, warm_ai, asset, tf, warm_start, warmup_end, 0, "meta_warmup"
    )
    meta_history.extend(warm_events)
    base_train_rows.append({
        "asset": asset, "timeframe": tf, "period": "meta_warmup",
        "train_start_index": warm_history_start, "train_end_index": warm_start,
        "generated_candidates": len(warm_events),
        "base_training_rows": warm_ai.metrics.get(tf, {}).get("deployment_training_rows"),
    })

    test_span = n - warmup_end
    block = test_span // args.folds
    for fold in range(args.folds):
        start = warmup_end + fold * block
        end = warmup_end + (fold + 1) * block if fold < args.folds - 1 else n
        hist_start = max(0, start - args.train_bars)
        base_ai = GoldAI()
        ok = base_ai.fit(
            tf, x.iloc[hist_start:start].copy(), RR,
            divisor=DIVISOR, sl_atr_mult=SL_ATR_MULT
        )
        if not ok:
            raise RuntimeError(
                f"base model failed fold {fold + 1}: {base_ai.errors.get(tf, 'unknown')}"
            )
        test_events = extract_candidate_events(
            x, tree, base_ai, asset, tf, start, end, fold + 1, "oos_test"
        )

        # Only earlier out-of-sample candidate events with fully matured exits can train Meta.
        train_events = [
            e for e in meta_history
            if e.get("new_y") is not None
            and e.get("resolved_index") is not None
            and int(e["signal_index"]) < start
            and int(e["resolved_index"]) < start
        ]
        models, meta_details, state = train_meta_models(
            train_events, test_events, n, data_audit["volume_feature_informative"]
        )
        x_test_meta = None
        x_feature_names = []
        if state:
            medians, x_test_meta, x_feature_names, train_weights = state
            # Record uniqueness distribution for every chronological training cohort.
            uniqueness_rows.append({
                "asset": asset, "timeframe": tf, "fold": fold + 1,
                "train_n": len(train_events),
                "mean_uniqueness": meta_details["mean_uniqueness"],
                "median_uniqueness": meta_details["median_uniqueness"],
                "min_uniqueness": meta_details["min_uniqueness"],
                "max_uniqueness": meta_details["max_uniqueness"],
            })

        prediction_matrix = {}
        for model_name, model in models.items():
            if x_test_meta is not None and len(test_events):
                prediction_matrix[model_name] = model.predict_proba(x_test_meta)[:, 1]
            else:
                prediction_matrix[model_name] = np.asarray([], dtype=float)

        fold_oos_events = []
        for j, event in enumerate(test_events):
            event = dict(event)
            for model_name in MODEL_NAMES:
                values = prediction_matrix.get(model_name, np.asarray([], dtype=float))
                event["p_" + model_name] = float(values[j]) if len(values) == len(test_events) else None
            all_oos.append(event)
            fold_oos_events.append(event)

        resolved_test = [e for e in fold_oos_events if e.get("new_y") is not None]
        y_test = [int(e["new_y"]) for e in resolved_test]
        base_prob = [float(e["base_ai_probability"]) for e in resolved_test]
        train_rate = float(np.mean([int(e["new_y"]) for e in train_events])) if train_events else 0.5
        base_m = binary_metrics(y_test, base_prob, train_rate)
        for model_name in MODEL_NAMES:
            preds = [e["p_" + model_name] for e in resolved_test]
            preds = [p for p in preds if p is not None]
            if len(preds) == len(resolved_test) and resolved_test:
                m = binary_metrics(y_test, preds, train_rate)
            else:
                m = {"n": 0, "auc": None, "pr_auc": None, "brier": None, "brier_skill": None}
            fold_rows.append({
                "asset": asset, "timeframe": tf, "fold": fold + 1,
                "model": model_name, "meta_status": meta_details.get("status"),
                "meta_train_n": meta_details.get("train_n", 0),
                "meta_train_tp": meta_details.get("train_tp"),
                "meta_train_sl": meta_details.get("train_sl"),
                "test_candidate_n": len(test_events),
                "test_resolved_n": len(resolved_test),
                "test_censored_n": len(test_events) - len(resolved_test),
                "base_auc": base_m.get("auc"), "base_brier_skill": base_m.get("brier_skill"),
                **{"meta_" + k: v for k, v in m.items()},
            })
        base_train_rows.append({
            "asset": asset, "timeframe": tf, "period": "oos_fold_" + str(fold + 1),
            "train_start_index": hist_start, "train_end_index": start,
            "generated_candidates": len(test_events),
            "base_training_rows": base_ai.metrics.get(tf, {}).get("deployment_training_rows"),
        })
        print(
            f"{asset} {tf} fold {fold + 1}: base_train={base_ai.metrics.get(tf, {}).get('deployment_training_rows')}, "
            f"meta_train={len(train_events)} ({meta_details.get('status')}), "
            f"oos_candidates={len(test_events)}, resolved={len(resolved_test)}",
            flush=True,
        )
        meta_history.extend(test_events)

    # Trade replay compares every filter on its own identical prediction-eligible cohort.
    strategy_rows = []
    ledgers = []
    cost_scenarios = (0.0, 0.025, 0.05, 0.10, 0.20)
    configurations = [("baseline_all_oos", None, None, all_oos)]
    for model_name in MODEL_NAMES:
        pcol = "p_" + model_name
        comparable = [e for e in all_oos if e.get(pcol) is not None]
        if not comparable:
            continue
        configurations.append(("baseline_same_cohort_" + model_name, None, None, comparable))
        for threshold in (0.50, 0.55, 0.60, 0.65):
            configurations.append((model_name + "_threshold_" + str(threshold).replace(".", "_"),
                                   pcol, threshold, comparable))

    for strategy_name, pcol, threshold, cohort in configurations:
        ledger, skipped = simulate_non_overlapping(
            cohort, n, probability_column=pcol, threshold=threshold
        )
        for trade in ledger:
            ledgers.append({"strategy": strategy_name, **trade})
        for cost in cost_scenarios:
            stats = trade_summary(ledger, cost)
            strategy_rows.append({
                "asset": asset, "timeframe": tf, "strategy": strategy_name,
                "meta_probability_column": pcol, "threshold": threshold,
                "candidate_cohort_n": len(cohort), "cost_scenario_r": cost,
                **stats, **skipped,
            })

    # Opportunity/regime report is explicitly descriptive; these candidates overlap.
    regime_rows = []
    resolved_oos = [e for e in all_oos if e.get("new_y") is not None]
    if resolved_oos:
        regime_frame = pd.DataFrame(resolved_oos)
        for (direction, trend, vol), group in regime_frame.groupby(
            ["direction", "trend_regime_name", "volatility_regime_name"], dropna=False
        ):
            wins = int((group.outcome == "TP").sum())
            losses = int((group.outcome == "SL").sum())
            regime_rows.append({
                "asset": asset, "timeframe": tf, "direction": direction,
                "trend_regime": trend, "volatility_regime": vol,
                "shadow_candidate_n": int(len(group)), "tp": wins, "sl": losses,
                "tp_rate": float(wins / len(group)),
                "gross_expected_r_per_candidate": float((2.0 * wins - losses) / len(group)),
                "overlapping_shadow_events": True,
            })

    # OOS prediction metrics and candidate counts are all retained for auditing.
    return {
        "data_audit": data_audit,
        "manifest": {
            "asset": asset, "timeframe": tf, "bars": n,
            "initial_base_training_bars": initial_train,
            "meta_warmup_start": warm_start, "meta_warmup_end": warmup_end,
            "oos_start": x.index[warmup_end].isoformat(),
            "oos_end": x.index[-1].isoformat(),
            "folds": args.folds, "base_training_window_bars": args.train_bars,
            "production_signal_rules": "GoldAI.fit + GoldAI.probability + decision.build_setup + thresholds_for + signal_direction_allowed, using code defaults/environment available in isolated runner",
            "entry_sl_tp": "levels returned by decision.build_setup; outcome resolved through full lifecycle until TP/SL",
            "single_open_signal": "trade replay enforces one pending/active signal per asset/timeframe, equivalent to Engine.db.open_for",
            "meta_training": "only prior OOS candidate events with resolved_index strictly before current fold start",
            "meta_models": list(MODEL_NAMES),
            "sample_weighting": "average inverse concurrency across signal-to-resolution intervals",
            "candidate_generation": "strategy-accepted candidates before single-open-slot guard; these shadow opportunities can overlap",
            "volume_feature_informative": data_audit["volume_feature_informative"],
        },
        "oos_events": all_oos,
        "fold_rows": fold_rows,
        "uniqueness_rows": uniqueness_rows,
        "strategy_rows": strategy_rows,
        "trade_ledger": ledgers,
        "regime_rows": regime_rows,
        "base_train_rows": base_train_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", nargs="+", choices=("BTC", "GOLD"), default=["BTC", "GOLD"])
    parser.add_argument("--timeframes", nargs="+", choices=TIMEFRAMES, default=list(TIMEFRAMES))
    parser.add_argument("--bars", type=int, default=20000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--train-bars", type=int, default=10000)
    parser.add_argument("--meta-warmup-bars", type=int, default=2000)
    parser.add_argument("--out", default="research_output_live_meta")
    args = parser.parse_args()
    if args.bars < 5000 or args.folds < 2 or args.train_bars < 2500 or args.meta_warmup_bars < 200:
        parser.error("require bars>=5000, folds>=2, train-bars>=2500, meta-warmup-bars>=200")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifests, oos, folds, uniqueness, strategies, ledgers, regimes, base_rows, errors = (
        [], [], [], [], [], [], [], [], []
    )
    for asset in args.assets:
        for tf in args.timeframes:
            try:
                result = run_asset_timeframe(asset, tf, args)
                manifests.append(result["manifest"] | {"data_audit": result["data_audit"]})
                oos.extend(result["oos_events"])
                folds.extend(result["fold_rows"])
                uniqueness.extend(result["uniqueness_rows"])
                strategies.extend(result["strategy_rows"])
                ledgers.extend(result["trade_ledger"])
                regimes.extend(result["regime_rows"])
                base_rows.extend(result["base_train_rows"])
            except Exception as exc:
                errors.append({"asset": asset, "timeframe": tf, "error": f"{type(exc).__name__}: {exc}"})
                print(f"ERROR {asset} {tf}: {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(oos).to_csv(out / "oos_candidate_predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "fold_predictive_metrics.csv", index=False)
    pd.DataFrame(uniqueness).to_csv(out / "sample_uniqueness.csv", index=False)
    pd.DataFrame(strategies).to_csv(out / "execution_cost_sensitivity.csv", index=False)
    pd.DataFrame(ledgers).to_csv(out / "non_overlapping_trade_ledger.csv", index=False)
    pd.DataFrame(regimes).to_csv(out / "market_regime_breakdown.csv", index=False)
    pd.DataFrame(base_rows).to_csv(out / "base_model_training_audit.csv", index=False)
    manifest = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "test whether a production-parity signal stream benefits from secondary meta-label filtering, overlap weighting, and regime-aware features",
        "base_model": "existing GoldAI XGBoost/HistGradientBoosting training and probability API; no algorithm replacement",
        "signal_acceptance": "existing decision.build_setup, existing thresholds_for defaults/environment and direction filter",
        "label": "full Entry -> TP/SL lifecycle; no-entry and active-at-history-end are censored, not losses",
        "walk_forward": "one OOS meta-warmup block followed by expanding chronological folds; base model fit only on bars before each generated block",
        "meta_leakage_rule": "a candidate enters meta training only if its signal and its TP/SL resolution both precede the next test-fold start",
        "meta_thresholds": [0.50, 0.55, 0.60, 0.65],
        "cost_scenarios_r_per_resolved_trade": [0.0, 0.025, 0.05, 0.10, 0.20],
        "cost_warning": "cost values are R-denominated sensitivity scenarios, not claims about actual broker spread, commissions, or slippage",
        "no_live_mutations": {
            "production_main_modified": False, "production_database_accessed": False,
            "database_writes": False, "broker_access": False, "telegram_access": False,
            "render_settings_or_deployments_changed": False,
        },
        "limitations": [
            "The signal stream is generated with the production decision functions and code defaults available to GitHub Actions; secret runtime environment overrides on Render are not read.",
            "Candidates before the one-open-slot guard are a shadow opportunity stream and may overlap; they are used for meta-learning and uniqueness diagnostics, not counted as independent executed trades.",
            "Execution ledgers separately enforce the live one-open-signal rule for each asset/timeframe.",
            "Trade returns use configured RR and SL geometry; actual fills, bid/ask spread, fees, and slippage are not available and are represented only by explicit R-cost sensitivity scenarios.",
            "OHLC bars cannot reveal intrabar order; the lifecycle resolver conservatively treats activation-bar TP/SL ambiguity and same-bar TP/SL collisions as SL.",
            "Market regime groups are descriptive and can be unstable when samples are small; no subgroup should be selected without a fresh future holdout.",
            "Gold volume is used only in meta features if the downloaded source has meaningful variation; the audit reports its actual observed variation.",
            "No strategy or model is recommended for production based on this experiment alone.",
        ],
        "datasets": manifests, "errors": errors,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nEXECUTION SUMMARY\n", pd.DataFrame(strategies).to_string(index=False) if strategies else "No trade simulations.")
    print("\nFOLD METRICS\n", pd.DataFrame(folds).to_string(index=False) if folds else "No predictive folds.")
    print("\nERRORS\n", json.dumps(errors, indent=2))
    print("Output:", out.resolve())
    if errors or not manifests:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
