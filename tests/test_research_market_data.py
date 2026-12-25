import math
import unittest
from unittest.mock import patch

import pandas as pd

import market


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def kline_rows(count=250):
    rows = []
    for i in range(count):
        open_time = 1_700_000_000_000 + i * 300_000
        rows.append([
            open_time, "100", "101", "99", "100.5", "10",
            open_time + 299_999, "1005", "20", "6", "603", "0"
        ])
    return rows


class BinanceKlineFeatureTests(unittest.TestCase):
    def test_true_taker_flow_trade_count_and_quote_volume_are_preserved(self):
        with patch("market.requests.get", return_value=FakeResponse(kline_rows())):
            frame = market._fetch_binance_rest("5m", 250)

        self.assertEqual(len(frame), 250)
        self.assertAlmostEqual(float(frame.iloc[-1]["taker_buy_ratio"]), 0.6)
        self.assertAlmostEqual(float(frame.iloc[-1]["trade_count"]), 20.0)
        self.assertAlmostEqual(float(frame.iloc[-1]["quote_volume"]), 1005.0)
        features = market.add_features(frame)
        self.assertAlmostEqual(float(features.iloc[-1]["taker_buy_imbalance"]), 0.2)
        self.assertAlmostEqual(float(features.iloc[-1]["trade_count_log"]), math.log1p(20))
        self.assertAlmostEqual(float(features.iloc[-1]["quote_volume_log"]), math.log1p(1005))

    def test_dukascopy_bid_ask_spread_is_timestamp_aligned(self):
        index = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
        bid = pd.DataFrame({"Open": [100.0] * 3, "High": [101.0] * 3,
                            "Low": [99.0] * 3, "Close": [100.0] * 3,
                            "Volume": [1.0] * 3}, index=index)
        ask = bid.copy()
        ask["Close"] = 100.2

        def fake_fetch(timeframe, start, end, offer_side="BID"):
            return ask if offer_side == "ASK" else bid

        with patch("market._fetch_dukascopy_range", side_effect=fake_fetch):
            frame = market._fetch_dukascopy_gold_sides("5m", index[0], index[-1])

        self.assertTrue((frame["SpreadClose"].round(6) == 0.2).all())
        self.assertIn("historical BID+ASK", frame.attrs["bid_ask_history"])

    def test_missing_ask_history_does_not_create_spread_values(self):
        index = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
        bid = pd.DataFrame({"Open": [100.0] * 3, "High": [101.0] * 3,
                            "Low": [99.0] * 3, "Close": [100.0] * 3,
                            "Volume": [1.0] * 3}, index=index)

        def fake_fetch(timeframe, start, end, offer_side="BID"):
            if offer_side == "ASK":
                raise RuntimeError("ASK source unavailable")
            return bid

        with patch("market._fetch_dukascopy_range", side_effect=fake_fetch):
            frame = market._fetch_dukascopy_gold_sides("5m", index[0], index[-1])

        self.assertNotIn("SpreadClose", frame.columns)
        self.assertEqual(frame.attrs["bid_ask_history"], "unavailable")
        self.assertIn("ASK source unavailable", frame.attrs["spread_error"])


if __name__ == "__main__":
    unittest.main()
