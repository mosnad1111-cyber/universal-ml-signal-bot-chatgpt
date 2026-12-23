import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live_signal_meta"))

from run_meta_label_walkforward import sample_uniqueness, simulate_non_overlapping, train_meta_models


class MetaLabelResearchTests(unittest.TestCase):
    def test_uniqueness_downweights_overlapping_intervals(self):
        events = [
            {"signal_index": 0, "resolved_index": 2},
            {"signal_index": 1, "resolved_index": 3},
        ]
        weights = sample_uniqueness(events, 5)
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(float(weights[0]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(float(weights[1]), 2.0 / 3.0, places=6)

    def test_non_overlapping_replay_matches_single_open_signal_rule(self):
        events = [
            {"event_id": "a", "signal_index": 0, "resolved_index": 3, "outcome": "TP"},
            {"event_id": "b", "signal_index": 1, "resolved_index": 2, "outcome": "SL"},
            {"event_id": "c", "signal_index": 4, "resolved_index": 5, "outcome": "SL"},
        ]
        ledger, counts = simulate_non_overlapping(events, 10)
        self.assertEqual([row["event_id"] for row in ledger], ["a", "c"])
        self.assertEqual(counts["skipped_busy"], 1)
        self.assertEqual([row["gross_r"] for row in ledger], [2.0, -1.0])

    def test_unresolved_open_signal_blocks_later_candidates(self):
        events = [
            {"event_id": "a", "signal_index": 0, "resolved_index": None, "outcome": "CENSORED_NO_ENTRY"},
            {"event_id": "b", "signal_index": 2, "resolved_index": 4, "outcome": "TP"},
        ]
        ledger, counts = simulate_non_overlapping(events, 10)
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["outcome"], "CENSORED_NO_ENTRY")
        self.assertEqual(counts["skipped_busy"], 1)

    def test_rejected_meta_candidate_does_not_lock_the_signal_slot(self):
        events = [
            {"event_id": "rejected", "signal_index": 0, "resolved_index": 4,
             "outcome": "TP", "p_meta": 0.40},
            {"event_id": "accepted", "signal_index": 1, "resolved_index": 3,
             "outcome": "SL", "p_meta": 0.80},
        ]
        ledger, counts = simulate_non_overlapping(
            events, 10, probability_column="p_meta", threshold=0.55
        )
        self.assertEqual([row["event_id"] for row in ledger], ["accepted"])
        self.assertEqual(counts["skipped_meta_filter"], 1)

    def test_insufficient_meta_training_returns_three_values(self):
        models, details, state = train_meta_models([], [], 100, False)
        self.assertEqual(models, {})
        self.assertEqual(details["status"], "insufficient_rows")
        self.assertIsNone(state)


if __name__ == "__main__":
    unittest.main()
