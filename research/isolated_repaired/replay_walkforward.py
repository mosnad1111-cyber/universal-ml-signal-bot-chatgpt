"""Read-only, event-time replay using actual closed signals; no hypothetical labels."""
import json
import math
import os
import random
from datetime import datetime

import numpy as np

# Use scale-stable features from the original signal snapshot. Absolute EMA and
# MACD price levels are deliberately excluded: they encode the instrument's
# nominal price/regime rather than a portable technical relationship.
SNAPSHOT_FEATURES = (
    "rsi", "atr_pct", "ret1", "ret3", "ret6", "range", "body",
    "upper_wick", "lower_wick", "vol_ratio", "dist_ema20", "dist_ema50",
    "dist_ema200", "atr_rank", "trend_strength", "breakout_up", "breakout_dn",
    "dist_high20_atr", "dist_low20_atr", "ctx15_trend", "ctx15_rsi",
    "ctx15_dist_ema20", "ctx1h_trend", "ctx1h_rsi", "ctx1h_dist_ema20",
    "taker_buy_ratio", "taker_buy_imbalance", "trade_count_log",
    "quote_volume_log", "spread_atr",
)
OPTIONAL_FEATURES = (
    "taker_buy_ratio", "taker_buy_imbalance", "trade_count_log",
    "quote_volume_log", "spread_atr",
)
DIRECTIONAL_FEATURES = (
    "ret1", "ret3", "ret6", "body", "dist_ema20", "dist_ema50",
    "dist_ema200", "ctx15_trend", "ctx15_dist_ema20", "ctx1h_trend",
    "ctx1h_dist_ema20",
)
MIN_ROWS, MIN_CLASS = 70, 20
# The previous implementation added L2=5 directly to the gradient of the
# *mean* loss. That made regularization dozens/hundreds of times too strong.
# This is the equivalent of a fixed C=0.25 penalty, scaled by 1/N.
L2_STRENGTH = 4.0
from config import SIGNAL_LABEL_HORIZON_BARS as MAX_ENTRY_WAIT_BARS


def _dt(value):
    return value if isinstance(value, datetime) else datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )


def _safe_float(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _signal_fresh_at_creation(row, max_age_bars=3):
    seconds = {"5m": 300, "15m": 900, "1h": 3600}.get(str(row.get("timeframe")))
    if not seconds or not row.get("candle_time") or not row.get("created_at"):
        return None
    try:
        age_seconds = (
            _dt(row["created_at"]) - _dt(row["candle_time"])
        ).total_seconds() - seconds
    except (TypeError, ValueError):
        return None
    return age_seconds <= max_age_bars * seconds


def _entry_wait_bars(row):
    seconds = {"5m": 300, "15m": 900, "1h": 3600}.get(str(row.get("timeframe")))
    if not seconds or not row.get("candle_time") or not row.get("activation_candle_time"):
        return None
    if "BTC" in str(row.get("symbol", "")).upper():
        try:
            elapsed = (
                _dt(row["activation_candle_time"]) - _dt(row["candle_time"])
            ).total_seconds()
            return max(0.0, elapsed / seconds)
        except (TypeError, ValueError):
            return None
    # Gold bars are counted from recorded market-candle audit events. Weekends
    # and market closures are never converted into fictitious candles.
    try:
        count = int(row.get("observed_audit_bars"))
        return float(count) if count > 0 else None
    except (TypeError, ValueError):
        return None


def _lifecycle_exclusion_reason(row):
    fresh = _signal_fresh_at_creation(row)
    if fresh is False:
        return "stale_market_data"
    wait = _entry_wait_bars(row)
    if wait is None and ("candle_time" in row or "activation_candle_time" in row):
        return "entry_wait_unknown"
    if wait is not None and wait > MAX_ENTRY_WAIT_BARS:
        return "entry_expired_48_bars"
    return None


def _eligible_for_new_lifecycle(row):
    return _lifecycle_exclusion_reason(row) is None


def _feature_dict(row):
    features = row.get("features_json") or row.get("features") or {}
    if isinstance(features, str):
        try:
            return json.loads(features)
        except (TypeError, ValueError):
            return {}
    return features if isinstance(features, dict) else {}


def _optional_medians(rows):
    values = {key: [] for key in OPTIONAL_FEATURES}
    for row in rows:
        features = _feature_dict(row)
        for key in OPTIONAL_FEATURES:
            value = features.get(key)
            try:
                number = float(value)
                if math.isfinite(number):
                    values[key].append(number)
            except (TypeError, ValueError):
                continue
    return {
        key: float(np.median(numbers)) if numbers else 0.0
        for key, numbers in values.items()
    }


def _x(row, optional_medians=None):
    """Build the same directional, group-aware vector for replay and runtime."""
    features = _feature_dict(row)
    side = 1.0 if str(row.get("direction", "")).upper() == "BUY" else -1.0
    is_buy = side > 0
    symbol = str(row.get("symbol") or "").upper()
    timeframe = str(row.get("timeframe") or "")

    def value(key):
        return _safe_float(features.get(key), 0.0)

    # Directional variables are signed so positive means aligned with the trade.
    # RSI is centered at 50 before orientation; context fields follow the same rule.
    vector = [
        (value("rsi") - 50.0) * side,
        value("atr_pct"),
        value("ret1") * side,
        value("ret3") * side,
        value("ret6") * side,
        value("range"),
        value("body") * side,
        value("upper_wick"),
        value("lower_wick"),
        value("vol_ratio"),
        value("dist_ema20") * side,
        value("dist_ema50") * side,
        value("dist_ema200") * side,
        value("atr_rank"),
        value("trend_strength"),
        value("ctx15_trend") * side,
        (value("ctx15_rsi") - 50.0) * side,
        value("ctx15_dist_ema20") * side,
        value("ctx1h_trend") * side,
        (value("ctx1h_rsi") - 50.0) * side,
        value("ctx1h_dist_ema20") * side,
        value("dist_high20_atr") if is_buy else value("dist_low20_atr"),
        value("dist_low20_atr") if is_buy else value("dist_high20_atr"),
        value("breakout_up") if is_buy else value("breakout_dn"),
        value("breakout_dn") if is_buy else value("breakout_up"),
        float("BTC" in symbol),
        float(timeframe == "5m"),
        float(timeframe == "15m"),
        float(timeframe == "1h"),
        float(is_buy),
        _safe_float(row.get("ai_prob"), 0.0),
        _safe_float(row.get("ai_prob"), 0.0) * side,
        _safe_float(row.get("score"), 0.0) / 100.0,
        (_safe_float(row.get("score"), 0.0) / 100.0) * side,
    ]

    medians = optional_medians or {key: 0.0 for key in OPTIONAL_FEATURES}
    for key in OPTIONAL_FEATURES:
        raw = features.get(key)
        try:
            number = float(raw)
            valid = math.isfinite(number)
        except (TypeError, ValueError):
            number, valid = 0.0, False
        vector.append(number if valid else float(medians[key]))
        vector.append(0.0 if valid else 1.0)

    result = np.asarray(vector, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite snapshot for signal " + str(row.get("id")))
    return result


def _sigmoid(value):
    if value > 35:
        return 1.0 - 1e-12
    if value < -35:
        return 1e-12
    return 1.0 / (1.0 + math.exp(-value))


def fit(rows):
    """Fit regularized logistic regression on *past actual* TP/SL records only."""
    if not rows:
        raise ValueError("Cannot fit actual-outcome model without matured trades")
    targets = np.asarray([row["result"] == "TP" for row in rows], dtype=float)
    if len(np.unique(targets)) < 2:
        raise ValueError("Actual-outcome model requires both TP and SL examples")

    medians = _optional_medians(rows)
    matrix = np.vstack([_x(row, medians) for row in rows])
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1.0
    normalized = (matrix - mean) / scale

    sample_count = len(targets)
    weights = np.zeros(normalized.shape[1], dtype=float)
    prevalence = (float(targets.sum()) + 0.5) / (sample_count + 1.0)
    intercept = math.log(prevalence / (1.0 - prevalence))
    penalty = L2_STRENGTH / sample_count
    learning_rate = 0.08

    for _ in range(900):
        probabilities = np.asarray([
            _sigmoid(float(intercept + normalized[index] @ weights))
            for index in range(sample_count)
        ])
        errors = probabilities - targets
        gradient = normalized.T @ errors / sample_count + penalty * weights
        intercept_gradient = float(errors.mean())
        weight_step = learning_rate * gradient
        intercept_step = learning_rate * intercept_gradient
        weights -= weight_step
        intercept -= intercept_step
        if max(
            float(np.max(np.abs(weight_step))),
            abs(intercept_step),
        ) < 1e-8:
            break

    def predict(row):
        normalized_row = (_x(row, medians) - mean) / scale
        return _sigmoid(float(intercept + normalized_row @ weights))

    predict.optional_feature_medians = medians
    predict.feature_count = int(matrix.shape[1])
    predict.training_prevalence = prevalence
    return predict


def auc(pairs):
    positives = sum(label for label, _ in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(pairs, key=lambda item: item[1])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(
            ordered[pos][0] for pos in range(index, end)
        )
        index = end
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def metrics(pairs):
    count = len(pairs)
    if not count:
        return {"n": 0}
    truth = np.asarray([label for label, _ in pairs], dtype=int)
    probability = np.asarray([score for _, score in pairs], dtype=float)
    predicted = probability >= 0.5
    true_positive = int(np.sum(predicted & (truth == 1)))
    false_positive = int(np.sum(predicted & (truth == 0)))
    false_negative = int(np.sum((~predicted) & (truth == 1)))
    true_negative = int(np.sum((~predicted) & (truth == 0)))
    true_positive_rate = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )
    true_negative_rate = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive else 0.0
    )
    epsilon = 1e-12
    log_loss = float(np.mean(
        -truth * np.log(np.maximum(probability, epsilon))
        -(1 - truth) * np.log(np.maximum(1 - probability, epsilon))
    ))
    return {
        "n": count,
        "positive_rate": float(truth.mean()),
        "auc": auc(pairs),
        "brier": float(np.mean((probability - truth) ** 2)),
        "logloss": log_loss,
        "accuracy": float(np.mean(predicted == truth)),
        "balanced_accuracy": (true_positive_rate + true_negative_rate) / 2.0,
        "precision": (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        ),
        "recall": true_positive_rate,
    }


def walk_forward(rows, apply_lifecycle_filters=True):
    data = []
    for source in rows:
        row = dict(source)
        row["_created"] = _dt(row["created_at"])
        row["_closed"] = _dt(row["closed_at"])
        if row.get("result") not in ("TP", "SL"):
            continue
        if apply_lifecycle_filters and not _eligible_for_new_lifecycle(row):
            continue
        _x(row)
        data.append(row)
    data.sort(key=lambda row: (row["_created"], int(row.get("id") or 0)))

    output = []
    for row in data:
        # A label is usable only after its real TP/SL close time precedes this
        # signal. Merely having an earlier signal timestamp is not sufficient.
        training = [
            prior for prior in data
            if prior["_closed"] < row["_created"]
        ]
        positives = sum(prior["result"] == "TP" for prior in training)
        negatives = len(training) - positives
        if len(training) < MIN_ROWS or min(positives, negatives) < MIN_CLASS:
            continue
        candidate = fit(training)(row)
        output.append({
            "id": row.get("id"),
            "symbol": row["symbol"],
            "timeframe": row["timeframe"],
            "direction": row["direction"],
            "y": int(row["result"] == "TP"),
            "original": _safe_float(row.get("ai_prob"), 0.0),
            "candidate": candidate,
            "baseline": positives / len(training),
        })
    return output


def _block_bootstrap(original, candidate, rounds=2000, seed=7, block_size=8):
    """Paired circular block bootstrap to retain short-range trade clustering."""
    if not original:
        return {}
    rng = random.Random(seed)
    delta_auc = []
    delta_brier = []
    count = len(original)
    block_size = max(1, min(int(block_size), count))

    for _ in range(rounds):
        indices = []
        while len(indices) < count:
            start = rng.randrange(count)
            indices.extend((start + offset) % count for offset in range(block_size))
        indices = indices[:count]
        original_sample = [original[index] for index in indices]
        candidate_sample = [candidate[index] for index in indices]
        original_auc = auc(original_sample)
        candidate_auc = auc(candidate_sample)
        if original_auc is not None and candidate_auc is not None:
            delta_auc.append(candidate_auc - original_auc)
        delta_brier.append(
            metrics(candidate_sample)["brier"] - metrics(original_sample)["brier"]
        )

    def confidence_interval(values):
        if not values:
            return [None, None]
        values.sort()
        return [
            values[int(0.025 * len(values))],
            values[min(len(values) - 1, int(0.975 * len(values)))],
        ]

    return {
        "bootstrap": "paired_circular_blocks",
        "block_size": block_size,
        "delta_auc_ci95": confidence_interval(delta_auc),
        "prob_auc_improved": (
            sum(value > 0 for value in delta_auc) / len(delta_auc)
            if delta_auc else None
        ),
        "delta_brier_ci95": confidence_interval(delta_brier),
        "prob_brier_improved": (
            sum(value < 0 for value in delta_brier) / len(delta_brier)
            if delta_brier else None
        ),
    }


def actual_performance(rows):
    grouped = {}
    for row in rows:
        try:
            entry = float(row["entry"])
            stop = float(row["sl"])
            target = float(row["tp"])
            risk = abs(entry - stop)
            if not math.isfinite(risk) or risk <= 0:
                continue
            realized = abs(target - entry) / risk if row["result"] == "TP" else -1.0
        except (KeyError, TypeError, ValueError):
            continue
        asset = "BTC" if "BTC" in str(row["symbol"]).upper() else "Gold"
        key = f"{asset}|{row['timeframe']}|{row['direction']}"
        grouped.setdefault(key, []).append(realized)

    def summarize(values):
        winners = [value for value in values if value > 0]
        losses = [value for value in values if value < 0]
        gross_profit = sum(winners)
        gross_loss = -sum(losses)
        return {
            "trades": len(values),
            "tp": len(winners),
            "sl": len(losses),
            "win_rate": len(winners) / len(values) if values else 0.0,
            "net_r": sum(values),
            "expectancy_r": sum(values) / len(values) if values else 0.0,
            "profit_factor": gross_profit / gross_loss if gross_loss else None,
        }

    all_values = [value for group in grouped.values() for value in group]
    return {
        "overall": summarize(all_values),
        "groups": {
            key: summarize(values) for key, values in sorted(grouped.items())
        },
    }


def report(rows):
    raw = [row for row in rows if row.get("result") in ("TP", "SL")]
    reasons = {
        row.get("id"): _lifecycle_exclusion_reason(row)
        for row in raw
    }
    eligible = [
        row for row in raw
        if reasons.get(row.get("id")) is None
    ]
    stale = sum(reason == "stale_market_data" for reason in reasons.values())
    expired = sum(reason == "entry_expired_48_bars" for reason in reasons.values())
    unknown_wait = sum(reason == "entry_wait_unknown" for reason in reasons.values())

    # Both models see precisely the same original completed signals.
    same_signal_predictions = walk_forward(raw, apply_lifecycle_filters=False)
    same_original = [
        (row["y"], row["original"]) for row in same_signal_predictions
    ]
    same_candidate = [
        (row["y"], row["candidate"]) for row in same_signal_predictions
    ]

    # Policy-matched results exclude stale signals, expired entries, and any
    # historical Gold record whose candle-by-candle Entry wait cannot be proven.
    operational_predictions = walk_forward(
        eligible, apply_lifecycle_filters=False
    )
    original = [
        (row["y"], row["original"]) for row in operational_predictions
    ]
    candidate = [
        (row["y"], row["candidate"]) for row in operational_predictions
    ]
    baseline = [
        (row["y"], row["baseline"]) for row in operational_predictions
    ]

    grouped = {}
    for row in operational_predictions:
        key = f'{row["symbol"]}|{row["timeframe"]}|{row["direction"]}'
        grouped.setdefault(key, []).append(row)

    optional_coverage = {
        key: sum(
            _feature_dict(row).get(key) is not None for row in eligible
        )
        for key in OPTIONAL_FEATURES
    }
    group_auc_values = [
        metrics([(row["y"], row["original"]) for row in members])["auc"]
        for members in grouped.values()
        if len(members) >= 10
    ]
    group_auc_values = [
        value for value in group_auc_values if value is not None
    ]

    return {
        "source_rows": len(raw),
        "lifecycle_eligible_rows": len(eligible),
        "stale_market_data_rows": stale,
        "entry_expired_48_bars_rows": expired,
        "entry_wait_unknown_rows": unknown_wait,
        "common_test_rows": len(operational_predictions),
        "coverage": len(operational_predictions) / len(eligible) if eligible else 0.0,
        "same_original_signal_test_rows": len(same_signal_predictions),
        "same_original_signal_original_ai": metrics(same_original),
        "same_original_signal_candidate": metrics(same_candidate),
        "same_original_signal_paired_block_bootstrap": (
            _block_bootstrap(same_original, same_candidate)
            if same_signal_predictions else {}
        ),
        "operational_original_ai": metrics(original),
        "operational_candidate": metrics(candidate),
        "rolling_prevalence_baseline": metrics(baseline),
        "operational_original_group_macro_auc": (
            float(np.mean(group_auc_values)) if group_auc_values else None
        ),
        "paired_block_bootstrap": (
            _block_bootstrap(original, candidate)
            if operational_predictions else {}
        ),
        "actual_trade_performance": actual_performance(eligible),
        "market_feature_coverage": optional_coverage,
        "groups": {
            key: {
                "n": len(members),
                "original": metrics([
                    (row["y"], row["original"]) for row in members
                ]),
                "candidate": metrics([
                    (row["y"], row["candidate"]) for row in members
                ]),
            }
            for key, members in grouped.items()
        },
    }


def load_read_only(url=None):
    url = url or os.getenv("RESEARCH_DATABASE_URL", "")
    if not url:
        raise RuntimeError("RESEARCH_DATABASE_URL is required")
    import psycopg
    from psycopg.rows import dict_row

    sql = """SELECT s.id,s.symbol,s.timeframe,s.direction,s.result,s.created_at,s.closed_at,
    s.candle_time,s.activation_candle_time,s.ai_prob,s.score,s.entry,s.sl,s.tp,s.features_json,
    (SELECT COUNT(DISTINCT a.candle_time) FROM scan_audit a
     WHERE a.symbol=s.symbol AND a.timeframe=s.timeframe
      AND a.candle_time::timestamptz>s.candle_time::timestamptz
      AND a.candle_time::timestamptz<=s.activation_candle_time::timestamptz
    ) AS observed_audit_bars
    FROM signals s WHERE s.status='CLOSED' AND s.result IN ('TP','SL')
     AND s.features_json IS NOT NULL ORDER BY s.created_at,s.id"""
    with psycopg.connect(
        url, row_factory=dict_row,
        options="-c default_transaction_read_only=on"
    ) as connection:
        with connection.transaction():
            connection.execute("SET TRANSACTION READ ONLY")
            return [
                dict(row) for row in connection.execute(sql).fetchall()
            ]
