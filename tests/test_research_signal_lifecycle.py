import unittest

import numpy as np
import pandas as pd

from ai_engine import _label_direction
from engine import market_bar_freshness
from research.isolated_repaired.replay_walkforward import (
    OPTIONAL_FEATURES, _eligible_for_new_lifecycle, _entry_wait_bars,
    _optional_medians, _x, fit
)


def make_bars(count=65):
    index = pd.date_range("2026-01-01", periods=count, freq="5min", tz="UTC")
    frame = pd.DataFrame(index=index)
    frame["Open"] = 99.8
    frame["High"] = 99.9
    frame["Low"] = 99.6
    frame["Close"] = 99.8
    frame["atr"] = 1.0
    frame["high20"] = 102.0
    frame["low20"] = 99.0
    frame["ema20"] = 100.0
    frame["ema50"] = 99.0
    frame["ema200"] = 98.0
    frame["rsi"] = 55.0
    frame["macd_hist"] = 0.1
    frame["ctx15_trend"] = 0.0
    frame["ctx1h_trend"] = 0.0
    # Signal candle itself closes at 100; it is not eligible for Entry.
    frame.iloc[0, frame.columns.get_loc("Open")] = 100.0
    frame.iloc[0, frame.columns.get_loc("High")] = 100.1
    frame.iloc[0, frame.columns.get_loc("Low")] = 99.9
    frame.iloc[0, frame.columns.get_loc("Close")] = 100.0
    return frame


class SignalLifecycleTests(unittest.TestCase):
    def test_active_trade_can_reach_target_after_48_bars(self):
        frame = make_bars(65)
        frame.iloc[1, frame.columns.get_loc("High")] = 100.1
        frame.iloc[1, frame.columns.get_loc("Low")] = 99.9
        frame.iloc[55, frame.columns.get_loc("High")] = 102.4
        frame.iloc[55, frame.columns.get_loc("Low")] = 100.2
        labels = _label_direction(frame, 1, 48, rr=2.0, divisor=3.6, sl_atr_mult=1.15)
        self.assertEqual(float(labels.iloc[0]), 1.0)

    def test_entry_on_49th_future_candle_is_expired_unlabeled(self):
        frame = make_bars(60)
        frame.iloc[49, frame.columns.get_loc("High")] = 100.1
        frame.iloc[49, frame.columns.get_loc("Low")] = 99.9
        labels = _label_direction(frame, 1, 48, rr=2.0, divisor=3.6, sl_atr_mult=1.15)
        self.assertTrue(np.isnan(labels.iloc[0]))

    def test_ambiguous_activation_candle_is_conservative_loss(self):
        frame = make_bars(60)
        frame.iloc[1, frame.columns.get_loc("High")] = 102.4
        frame.iloc[1, frame.columns.get_loc("Low")] = 99.9
        labels = _label_direction(frame, 1, 48, rr=2.0, divisor=3.6, sl_atr_mult=1.15)
        self.assertEqual(float(labels.iloc[0]), 0.0)

    def test_unresolved_active_trade_is_censored_not_timeout_loss(self):
        frame = make_bars(60)
        frame.iloc[1, frame.columns.get_loc("High")] = 100.1
        frame.iloc[1, frame.columns.get_loc("Low")] = 99.9
        labels = _label_direction(frame, 1, 48, rr=2.0, divisor=3.6, sl_atr_mult=1.15)
        self.assertTrue(np.isnan(labels.iloc[0]))

    def test_live_higher_timeframe_direction_gate_applies_to_baseline_labels(self):
        frame = make_bars(65)
        frame["ctx15_trend"] = 1.0
        frame["ctx1h_trend"] = 1.0
        frame.iloc[1, frame.columns.get_loc("High")] = 100.1
        frame.iloc[1, frame.columns.get_loc("Low")] = 99.9
        frame.iloc[55, frame.columns.get_loc("High")] = 102.4
        frame.iloc[55, frame.columns.get_loc("Low")] = 100.2
        sell_labels = _label_direction(
            frame, 0, 48, rr=2.0, divisor=3.6, sl_atr_mult=1.15, timeframe="5m"
        )
        self.assertTrue(np.isnan(sell_labels.iloc[0]))


class MarketFreshnessTests(unittest.TestCase):
    def test_weekend_stale_gold_candle_is_rejected(self):
        result = market_bar_freshness(
            "2026-11-20T21:00:00+00:00",
            "1h",
            now="2026-11-23T00:00:00+00:00",
        )
        self.assertFalse(result["fresh"])
        self.assertGreater(result["age_seconds"], result["limit_seconds"])

    def test_recent_completed_candle_is_fresh(self):
        result = market_bar_freshness(
            "2026-12-25T12:00:00+00:00",
            "5m",
            now="2026-12-25T12:07:00+00:00",
        )
        self.assertTrue(result["fresh"])


class LifecycleEligibilityTests(unittest.TestCase):
    def test_old_signal_candle_is_rejected_as_stale_at_creation(self):
        row = {
            "symbol": "TVC:GOLD", "timeframe": "1h",
            "candle_time": "2026-11-20T21:00:00+00:00",
            "created_at": "2026-11-23T00:00:53+00:00",
            "activation_candle_time": "2026-11-25T01:00:00+00:00",
            "observed_audit_bars": 14,
        }
        self.assertFalse(_eligible_for_new_lifecycle(row))
        self.assertEqual(_entry_wait_bars(row), 14.0)

    def test_48_bar_expiry_counts_continuous_btc_candles(self):
        row = {
            "symbol": "BINANCE:BTCUSDT", "timeframe": "5m",
            "candle_time": "2026-12-20T02:00:00+00:00",
            "created_at": "2026-12-20T02:06:16+00:00",
            "activation_candle_time": "2026-12-20T13:05:00+00:00",
        }
        self.assertEqual(_entry_wait_bars(row), 133.0)
        self.assertFalse(_eligible_for_new_lifecycle(row))

    def test_unknown_gold_history_is_not_mistaken_for_48_elapsed_bars(self):
        row = {
            "symbol": "TVC:GOLD", "timeframe": "1h",
            "candle_time": "2026-11-10T10:00:00+00:00",
            "created_at": "2026-11-10T10:05:00+00:00",
            "activation_candle_time": "2026-11-13T10:00:00+00:00",
            "observed_audit_bars": 0,
        }
        self.assertIsNone(_entry_wait_bars(row))
        self.assertFalse(_eligible_for_new_lifecycle(row))


class OptionalMarketFeatureTests(unittest.TestCase):
    def _row(self, index, result, optional=None):
        features = {
            "rsi": 40.0 + index % 20, "atr_pct": 0.01,
            "ret1": 0.001, "ret3": 0.002, "ret6": 0.003,
            "range": 0.01, "body": 0.002, "vol_ratio": 1.2,
            "dist_ema20": 0.2, "dist_ema50": -0.1,
            "atr_rank": 0.5, "trend_strength": 0.4,
            "ctx15_trend": 1.0, "ctx1h_trend": -1.0,
        }
        features.update(optional or {})
        return {
            "id": index, "symbol": "BINANCE:BTCUSDT",
            "timeframe": "5m", "direction": "BUY" if index % 2 else "SELL",
            "result": result, "ai_prob": 0.35 + (index % 10) / 100,
            "score": 60 + index % 15, "features_json": features,
        }

    def test_optional_features_use_training_only_medians_and_missing_flags(self):
        rows = []
        for i in range(80):
            optional = {"taker_buy_ratio": 0.4 + (i % 5) / 10} if i % 2 else {}
            rows.append(self._row(i, "TP" if i % 2 else "SL", optional))
        medians = _optional_medians(rows)
        self.assertAlmostEqual(medians["taker_buy_ratio"], 0.6)
        vector_with_missing = _x(rows[0], medians)
        vector_with_value = _x(rows[1], medians)
        self.assertEqual(len(vector_with_missing), len(vector_with_value))
        self.assertTrue(np.isfinite(vector_with_missing).all())
        self.assertTrue(np.isfinite(vector_with_value).all())

    def test_model_fits_with_mixed_presence_without_zero_fabrication(self):
        rows = []
        for i in range(100):
            optional = (
                {"taker_buy_ratio": 0.75, "trade_count_log": 4.0, "quote_volume_log": 10.0}
                if i % 2 else
                {"taker_buy_ratio": 0.25, "trade_count_log": 3.0, "quote_volume_log": 9.0}
            )
            rows.append(self._row(i, "TP" if i % 2 else "SL", optional))
        predictor = fit(rows)
        self.assertTrue(0.0 < predictor(rows[0]) < 1.0)
        self.assertIn("taker_buy_ratio", predictor.optional_feature_medians)
        self.assertEqual(set(predictor.optional_feature_medians), set(OPTIONAL_FEATURES))


if __name__ == "__main__":
    unittest.main()
