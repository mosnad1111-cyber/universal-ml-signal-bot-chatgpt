import unittest
from datetime import datetime,timedelta,timezone
from research.isolated_repaired.replay_walkforward import actual_performance,auc,walk_forward

class ActualSignalReplayTests(unittest.TestCase):
 def _rows(self,count=100):
  start=datetime(2026,1,1,tzinfo=timezone.utc); rows=[]
  for i in range(count):
   f={"rsi":35.0+i%30,"atr_pct":.01,"ret1":.001*(i%4),"ret3":.002*(i%5),
    "ret6":.003*(i%6),"range":.01,"body":.002,"vol_ratio":1.+i%3,
    "dist_ema20":float(i%7),"dist_ema50":float(i%9),"atr_rank":.5,
    "trend_strength":float(i%5),"ctx15_trend":float(i%3-1),"ctx1h_trend":float(i%3-1)}
   created=start+timedelta(days=i)
   rows.append({"id":i+1,"symbol":"BINANCE:BTCUSDT","timeframe":"5m",
    "direction":"BUY" if i%2 else "SELL","result":"TP" if i%2 else "SL",
    "created_at":created.isoformat(),"closed_at":(created+timedelta(hours=1)).isoformat(),
    "ai_prob":.4+(i%4)*.03,"score":60+i%10,"features_json":f})
  return rows
 def test_only_matured_history_is_used(self):
  p=walk_forward(self._rows())
  self.assertEqual(len(p),30); self.assertEqual(p[0]["id"],71); self.assertEqual(p[-1]["id"],100)
 def test_auc_ties(self):
  self.assertAlmostEqual(auc([(1,.9),(0,.1)]),1.)
  self.assertAlmostEqual(auc([(1,.5),(0,.5)]),.5)
  self.assertIsNone(auc([(1,.9),(1,.8)]))
 def test_actual_r_is_calculated_from_real_entry_sl_tp_levels(self):
  rows=[
   {"symbol":"BINANCE:BTCUSDT","timeframe":"5m","direction":"BUY","result":"TP","entry":100,"sl":99,"tp":102},
   {"symbol":"TVC:GOLD","timeframe":"5m","direction":"SELL","result":"SL","entry":100,"sl":101,"tp":98},
  ]
  report=actual_performance(rows)
  self.assertEqual(report["overall"]["trades"],2)
  self.assertEqual(report["overall"]["tp"],1)
  self.assertEqual(report["overall"]["sl"],1)
  self.assertAlmostEqual(report["overall"]["net_r"],1.0)
  self.assertAlmostEqual(report["overall"]["profit_factor"],2.0)

if __name__=="__main__":unittest.main()
