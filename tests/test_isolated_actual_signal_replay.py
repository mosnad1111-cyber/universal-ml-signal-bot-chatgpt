import unittest
from datetime import datetime, timedelta, timezone

from research.isolated_repaired.replay_walkforward import (
    _block_bootstrap,
    actual_performance,
    auc,
    fit,
    walk_forward,
)


class ActualSignalReplayTests(unittest.TestCase):
    def _rows(self, count=100):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = []
        for i in range(count):
            result = "TP" if i % 2 else "SL"
            features = {
                "rsi": 55.0 if result == "TP" else 42.0,
                "atr_pct": 0.01,
                "ret1": 0.002 if result == "TP" else -0.002,
                "ret3": 0.003 if result == "TP" else -0.003,
                "ret6": 0.004 if result == "TP" else -0.004,
                "range": 0.01,
                "body": 0.002 if result == "TP" else -0.002,
                "upper_wick": 0.001,
                "lower_wick": 0.001,
                "vol_ratio": 1.1,
                "dist_ema20": 0.3 if result == "TP" else -0.3,
                "dist_ema50": 0.2 if result == "TP" else -0.2,
                "dist_ema200": 0.1 if result == "TP" else -0.1,
                "atr_rank": 0.5,
                "trend_strength": 0.4,
                "breakout_up": 1.0 if result == "TP" else 0.0,
                "breakout_dn": 1.0 if result == "SL" else 0.0,
                "dist_high20_atr": 1.2,
                "dist_low20_atr": 1.1,
                "ctx15_trend": 1.0 if result == "TP" else -1.0,
                "ctx15_rsi": 55.0 if result == "TP" else 42.0,
                "ctx15_dist_ema20": 0.2 if result == "TP" else -0.2,
                "ctx1h_trend": 1.0 if result == "TP" else -1.0,
                "ctx1h_rsi": 55.0 if result == "TP" else 42.0,
                "ctx1h_dist_ema20": 0.2 if result == "TP" else -0.2,
            }
            created = start + timedelta(days=i)
            rows.append({
                "id": i + 1,
                "symbol": "BINANCE:BTCUSDT",
                "timeframe": "5m",
                "direction": "BUY" if result == "TP" else "SELL",
                "result": result,
                "created_at": created.isoformat(),
                "closed_at": (created + timedelta(hours=1)).isoformat(),
                "ai_prob": 0.65 if result == "TP" else 0.35,
                "score": 70.0 if result == "TP" else 60.0,
                "features_json": features,
            })
        return rows

    def test_only_matured_history_is_used(self):
        predictions = walk_forward(self._rows())
        self.assertEqual(len(predictions), 30)
        self.assertEqual(predictions[0]["id"], 71)
        self.assertEqual(predictions[-1]["id"], 100)

    def test_auc_ties(self):
        self.assertAlmostEqual(auc([(1, 0.9), (0, 0.1)]), 1.0)
        self.assertAlmostEqual(auc([(1, 0.5), (0, 0.5)]), 0.5)
        self.assertIsNone(auc([(1, 0.9), (1, 0.8)]))

    def test_training_model_learns_direction_conditioned_real_outcomes(self):
        rows = self._rows()
        predictor = fit(rows)
        winner = next(row for row in rows if row["result"] == "TP")
        loser = next(row for row in rows if row["result"] == "SL")
        self.assertGreater(predictor(winner), predictor(loser))
        self.assertGreater(predictor(winner), 0.5)
        self.assertLess(predictor(loser), 0.5)
        self.assertGreater(predictor.feature_count, 30)

    def test_paired_bootstrap_uses_contiguous_blocks(self):
        original = [(i % 2, 0.45 + 0.01 * (i % 3)) for i in range(40)]
        candidate = [(i % 2, 0.40 + 0.02 * (i % 4)) for i in range(40)]
        result = _block_bootstrap(original, candidate, rounds=50, block_size=5)
        self.assertEqual(result["bootstrap"], "paired_circular_blocks")
        self.assertEqual(result["block_size"], 5)
        self.assertEqual(len(result["delta_auc_ci95"]), 2)

    def test_actual_r_is_calculated_from_real_entry_sl_tp_levels(self):
        rows = [
            {
                "symbol": "BINANCE:BTCUSDT", "timeframe": "5m",
                "direction": "BUY", "result": "TP",
                "entry": 100, "sl": 99, "tp": 102,
            },
            {
                "symbol": "TVC:GOLD", "timeframe": "5m",
                "direction": "SELL", "result": "SL",
                "entry": 100, "sl": 101, "tp": 98,
            },
        ]
        report = actual_performance(rows)
        self.assertEqual(report["overall"]["trades"], 2)
        self.assertEqual(report["overall"]["tp"], 1)
        self.assertEqual(report["overall"]["sl"], 1)
        self.assertAlmostEqual(report["overall"]["net_r"], 1.0)
        self.assertAlmostEqual(report["overall"]["profit_factor"], 2.0)


if __name__ == "__main__":
    unittest.main()
