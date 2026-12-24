import unittest
from datetime import datetime, timedelta, timezone

from research.isolated_repaired.replay_actual_signals import auc, walk_forward

class ActualSignalReplayTests(unittest.TestCase):
    def _rows(self, count=100):
        start=datetime(2026,1,1,tzinfo=timezone.utc)
        rows=[]
        for i in range(count):
            f={
              "rsi":float(35+(i%30)),"atr_pct":0.01,"ret1":0.001*(i%4),
              "ret3":0.002*(i%5),"ret6":0.003*(i%6),"range":0.01,
              "body":0.002,"vol_ratio":1.0+(i%3),"dist_ema20":float(i%7),
              "dist_ema50":float(i%9),"atr_rank":0.5,"trend_strength":float(i%5),
              "ctx15_trend":float(i%3-1),"ctx1h_trend":float(i%3-1),
            }
            created=start+timedelta(days=i)
            rows.append({
              "id":i+1,"symbol":"BINANCE:BTCUSDT","timeframe":"5m",
              "direction":"BUY" if i%2 else "SELL","result":"TP" if i%2 else "SL",
              "created_at":created.isoformat(),"closed_at":(created+timedelta(hours=1)).isoformat(),
              "ai_prob":0.4+(i%4)*0.03,"score":60+(i%10),"features_json":f,
            })
        return rows

    def test_walk_forward_only_emits_after_minimum_matured_history(self):
        rows=self._rows()
        predictions=walk_forward(rows)
        self.assertEqual(len(predictions),30)
        self.assertEqual(predictions[0]["id"],71)
        self.assertEqual(predictions[-1]["id"],100)

    def test_auc_and_tie_handling(self):
        self.assertAlmostEqual(auc([(1,0.9),(0,0.1)]),1.0)
        self.assertAlmostEqual(auc([(1,0.5),(0,0.5)]),0.5)
        self.assertIsNone(auc([(1,0.9),(1,0.8)]))

if __name__=="__main__":
    unittest.main()
