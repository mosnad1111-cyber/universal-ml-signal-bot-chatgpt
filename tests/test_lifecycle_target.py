import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "lifecycle_aligned"))
from run_lifecycle_walkforward import OHLCIndex, resolve_lifecycle


class LifecycleTargetTests(unittest.TestCase):
    def test_entry_and_target_can_resolve_after_48_bars(self):
        high = [102.0] * 60
        low = [101.0] * 60
        high[50], low[50] = 101.5, 99.5
        high[55], low[55] = 103.5, 102.5
        outcome, activation, resolved = resolve_lifecycle(
            OHLCIndex(high, low), 0, "BUY", 100.0, 98.0, 103.0
        )
        self.assertEqual((outcome, activation, resolved), ("TP", 50, 55))

    def test_unactivated_candidate_is_censored_not_a_loss(self):
        high = [99.0] * 20
        low = [98.0] * 20
        result = resolve_lifecycle(OHLCIndex(high, low), 0, "BUY", 100.0, 97.0, 106.0)
        self.assertEqual(result, ("CENSORED_NO_ENTRY", None, None))

    def test_activated_but_unresolved_candidate_is_censored(self):
        high = [99.5] * 20
        low = [98.0] * 20
        high[2:], low[2:] = [100.5] * 18, [99.5] * 18
        outcome, activation, resolved = resolve_lifecycle(
            OHLCIndex(high, low), 0, "BUY", 100.0, 97.0, 106.0
        )
        self.assertEqual(outcome, "CENSORED_ACTIVE")
        self.assertEqual(activation, 2)
        self.assertIsNone(resolved)

    def test_ambiguous_activation_bar_is_conservatively_sl(self):
        high = [101.0, 104.0]
        low = [99.0, 96.0]
        result = resolve_lifecycle(OHLCIndex(high, low), 0, "BUY", 100.0, 97.0, 103.0)
        self.assertEqual(result, ("SL", 1, 1))

    def test_sell_target_uses_low_and_sell_stop_uses_high(self):
        high = [101.0, 100.0, 97.0]
        low = [99.0, 98.5, 96.5]
        result = resolve_lifecycle(OHLCIndex(high, low), 0, "SELL", 100.0, 103.0, 97.0)
        self.assertEqual(result, ("TP", 1, 2))

    def test_entry_query_finds_first_actual_intersection(self):
        high = [101.0, 99.0, 101.0, 102.0]
        low = [100.5, 98.0, 99.5, 100.0]
        self.assertEqual(OHLCIndex(high, low).first_entry(100.0, 1), 2)


if __name__ == "__main__":
    unittest.main()
