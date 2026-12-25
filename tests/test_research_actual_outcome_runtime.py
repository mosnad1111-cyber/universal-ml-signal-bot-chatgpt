import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from engine import Engine
from research.isolated_repaired.actual_outcome_model import ActualOutcomeModel


def make_rows(count=100):
    rows = []
    for i in range(count):
        result = "TP" if i % 2 else "SL"
        features = {
            "rsi": 55.0 if result == "TP" else 42.0,
            "atr_pct": 0.01,
            "ret1": 0.002 if result == "TP" else -0.002,
            "ret3": 0.003 if result == "TP" else -0.003,
            "ret6": 0.004 if result == "TP" else -0.004,
            "range": 0.01, "body": 0.002, "vol_ratio": 1.1,
            "dist_ema20": 0.3, "dist_ema50": 0.2,
            "atr_rank": 0.5, "trend_strength": 0.4,
            "ctx15_trend": 1.0, "ctx1h_trend": 1.0,
        }
        rows.append({
            "id": i + 1,
            "symbol": "BINANCE:BTCUSDT",
            "timeframe": "5m",
            "direction": "BUY" if i % 2 else "SELL",
            "result": result,
            "created_at": "2025-01-01T00:00:00+00:00",
            "closed_at": "2025-01-01T01:00:00+00:00",
            "ai_prob": 0.65 if result == "TP" else 0.35,
            "score": 70.0 if result == "TP" else 60.0,
            "features_json": features,
        })
    return rows


class ActualOutcomeRuntimeTests(unittest.TestCase):
    def test_adapter_trains_only_from_matured_real_trade_rows(self):
        rows = make_rows()
        with patch(
            "research.isolated_repaired.actual_outcome_model.load_read_only",
            return_value=rows
        ) as read:
            model = ActualOutcomeModel("postgresql://readonly@source/recovery")
            now = datetime(2026, 12, 25, tzinfo=timezone.utc)
            self.assertTrue(model.refresh(force=True, now=now))
            self.assertTrue(model.ready)
            self.assertEqual(model.training_rows, 100)
            self.assertEqual(model.tp_rows, 50)
            self.assertEqual(model.sl_rows, 50)
            prediction = model.predict(
                rows[1]["features_json"], "BUY", 0.65, 70.0,
                symbol="BINANCE:BTCUSDT", timeframe="5m"
            )
            self.assertIsNotNone(prediction)
            snapshot = model._snapshot(
                rows[1]["features_json"], "BUY", 0.65, 70.0,
                symbol="BINANCE:BTCUSDT", timeframe="5m"
            )
            self.assertEqual(snapshot["symbol"], "BINANCE:BTCUSDT")
            self.assertEqual(snapshot["timeframe"], "5m")
            self.assertGreaterEqual(prediction, 0.0)
            self.assertLessEqual(prediction, 1.0)
            read.assert_called_once_with("postgresql://readonly@source/recovery")

    def test_failed_refresh_is_throttled_instead_of_querying_per_direction(self):
        with patch(
            "research.isolated_repaired.actual_outcome_model.load_read_only",
            return_value=make_rows(10)
        ) as read:
            model = ActualOutcomeModel("postgresql://readonly@source/recovery")
            self.assertFalse(model.refresh(force=True))
            self.assertFalse(model.refresh())
            read.assert_called_once()

    def test_engine_refuses_identical_research_source_and_write_database_names(self):
        env = {
            "RESEARCH_RUNTIME": "true",
            "RESEARCH_DATABASE_URL": "postgresql://readonly@prod-host/production",
            "RESEARCH_WRITE_DATABASE_URL": "postgresql://writer@other-host/production",
        }
        with patch.dict(os.environ, env, clear=False):
            with self.assertRaisesRegex(RuntimeError, "different database names"):
                Engine(lambda *args, **kwargs: True)


if __name__ == "__main__":
    unittest.main()
