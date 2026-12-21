#!/usr/bin/env python3
"""Isolated post-activation trade-management comparison; never touches production."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL, RR, DIVISOR, SL_ATR_MULT
from market import fetch, add_features
from ai_engine import FEATURES
from run_xgb_walkforward import contexts, DIRS
HORIZON=144
STRIDE=12
COST_BPS=(0,2,5,10)
RULES={
 "baseline_fixed_2R":{"kind":"fixed"},
 "breakeven_at_0_5R":{"kind":"breakeven","trigger":0.5},
 "breakeven_at_1R":{"kind":"breakeven","trigger":1.0},
 "atr_trail_after_1R":{"kind":"trail","trigger":1.0,"atr_multiple":2.0},
 "time_exit_12_bars":{"kind":"time","bars":12},
 "time_exit_24_bars":{"kind":"time","bars":24},
}
def levels(x,i,d):
 r=x.iloc[i]; c=float(r.Close); a=float(r.atr); hi=float(r.high20); lo=float(r.low20)
 if not np.isfinite([c,a,hi,lo]).all() or a<=0:return None
 span=max(hi-lo,a); buy=d==1
 entry=max(c,lo+span/DIVISOR) if buy else min(c,hi-span/DIVISOR)
 stop=min(lo-.10*a,entry-SL_ATR_MULT*a) if buy else max(hi+.10*a,entry+SL_ATR_MULT*a)
 risk=entry-stop if buy else stop-entry
 if not np.isfinite(risk) or risk/a<.55 or risk/a>3:return None
 tp=entry+(RR*risk if buy else -RR*risk)
 return float(entry),float(stop),float(tp),float(risk)
def build_candidates(x):
 rows=[]; eid=0; valid=x[FEATURES[:-1]].notna().all(axis=1)
 for i in range(220,len(x)-HORIZON-1,STRIDE):
  if not valid.iloc[i]:continue
  for d,name in DIRS:
   lv=levels(x,i,d)
   if lv is None:continue
   entry,stop,tp,risk=lv; activation=None; status="NOT_ACTIVATED"
   for j in range(i+1,i+HORIZON+1):
    b=x.iloc[j]
    if not(float(b.Low)<=entry<=float(b.High)):continue
    activation=j
    sh=(float(b.Low)<=stop) if d==1 else (float(b.High)>=stop)
    th=(float(b.High)>=tp) if d==1 else (float(b.Low)<=tp)
    status="AMBIGUOUS_ACTIVATION" if sh or th else "ACTIVATED"
    break
   eid+=1
   rows.append(dict(event_id=eid,candidate_idx=i,activation_idx=activation,direction=d,
    direction_name=name,entry=entry,initial_stop=stop,tp=tp,risk=risk,status=status))
 return pd.DataFrame(rows)
def select_test_events(events,start,end):
 q=events[(events.candidate_idx>=start)&(events.candidate_idx+HORIZON<end)&(events.status=="ACTIVATED")]
 keep=[]
 for d,_ in DIRS:
  last=-10**12
  for r in q[q.direction==d].sort_values("candidate_idx").itertuples():
   if r.candidate_idx>=last+HORIZON+1:keep.append(r.event_id);last=r.candidate_idx
 return q[q.event_id.isin(keep)].copy()
def simulate(x,e,rule):
 d=int(e.direction); entry=float(e.entry); risk=float(e.risk); stop=float(e.initial_stop); tp=float(e.tp)
 act=int(e.activation_idx); spec=RULES[rule]; kind=spec["kind"]; trigger=float(spec.get("trigger",1e9))
 favorable_seen=False
 for j in range(act+1,min(act+HORIZON+1,len(x))):
  b=x.iloc[j]; prev=x.iloc[j-1]
  if kind=="breakeven" and favorable_seen:
   stop=max(stop,entry) if d==1 else min(stop,entry)
  if kind=="trail" and favorable_seen:
   pa=float(prev.atr) if pd.notna(prev.atr) else np.nan; pc=float(prev.Close)
   if np.isfinite(pa) and pa>0:
    candidate=pc-spec["atr_multiple"]*pa if d==1 else pc+spec["atr_multiple"]*pa
    stop=max(stop,candidate) if d==1 else min(stop,candidate)
  sh=(float(b.Low)<=stop) if d==1 else (float(b.High)>=stop)
  th=(float(b.High)>=tp) if d==1 else (float(b.Low)<=tp)
  if sh:
   gross=(stop-entry)/risk if d==1 else (entry-stop)/risk
   label="SL" if abs(stop-float(e.initial_stop))<1e-10 else ("BREAKEVEN" if abs(stop-entry)<1e-10 else "TRAIL_STOP")
   return gross,label,j-act,stop
  if th:return float(RR),"TP",j-act,tp
  hi=float(b.High); lo=float(b.Low)
  mfe=(hi-entry)/risk if d==1 else (entry-lo)/risk
  if mfe>=trigger and kind in ("breakeven","trail"):favorable_seen=True
  if kind=="time" and (j-act)>=int(spec["bars"]):
   px=float(b.Close); gross=(px-entry)/risk if d==1 else (entry-px)/risk
   return gross,"TIME_EXIT",j-act,px
 j=min(act+HORIZON,len(x)-1); px=float(x.iloc[j].Close)
 gross=(px-entry)/risk if d==1 else (entry-px)/risk
 return gross,"HORIZON_MARK",j-act,px
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--bars",type=int,default=20000)
 ap.add_argument("--folds",type=int,default=3); ap.add_argument("--timeframes",nargs="+",choices=("5m","1h"),default=["5m","1h"])
 ap.add_argument("--out",default="research_output/post_activation_management")
 q=ap.parse_args(); out=Path(q.out);out.mkdir(parents=True,exist_ok=True)
 trades=[]; metrics=[]; manifests=[]; errors=[]
 for tf in q.timeframes:
  try:
   print("START BTC",tf,flush=True)
   raw=fetch(BTC_DATA_SYMBOL,tf,period=q.bars);source=raw.attrs.get("market_data_source","unknown")
   if len(raw)>1:raw=raw.iloc[:-1].copy()
   x=contexts(BTC_DATA_SYMBOL,tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
   events=build_candidates(x);n=len(x);first=max(8000,int(n*.5));block=(n-first)//q.folds
   if block<=HORIZON+100:raise RuntimeError("test fold too short")
   for fold in range(q.folds):
    start=first+fold*block;end=first+(fold+1)*block if fold<q.folds-1 else n
    test=select_test_events(events,start,end)
    for e in test.itertuples(index=False):
     for rule in RULES:
      gross,label,held,exit_px=simulate(x,e,rule)
      for bps in COST_BPS:
       friction=(float(e.entry)*bps/10000.0)/float(e.risk)
       trades.append(dict(asset="BTC",timeframe=tf,fold=fold+1,event_id=e.event_id,
        candidate_idx=e.candidate_idx,activation_idx=e.activation_idx,direction=e.direction_name,
        rule=rule,cost_bps=bps,gross_r=gross,net_r=gross-friction,exit_type=label,
        holding_bars=held,entry=e.entry,exit_price=exit_px,risk=e.risk))
    print("FOLD","BTC",tf,fold+1,"selected_events",len(test),flush=True)
   manifests.append(dict(asset="BTC",timeframe=tf,bars=n,source=source,candidate_events=len(events),
    activated=int(events.status.eq("ACTIVATED").sum()),ambiguous_activation=int(events.status.eq("AMBIGUOUS_ACTIVATION").sum()),
    not_activated=int(events.status.eq("NOT_ACTIVATED").sum()),
    test_selected_events=int(sum(1 for t in trades if t["timeframe"]==tf and t["rule"]=="baseline_fixed_2R" and t["cost_bps"]==0)),
    horizon_bars=HORIZON,candidate_stride=STRIDE,folds=q.folds,
    method="Fixed entry/SL/TP geometry. Test events selected before management outcomes, non-overlapping per direction at HORIZON+1 spacing. Stop updates use only prior completed candle and apply next candle. If stop and TP touch same OHLC candle, stop wins. Time exits execute at that candle close. Horizon-open trades marked to final close. Per-trade comparison, not portfolio simulation.",
    warnings=["OHLC shadow simulation, not broker fills.","Both direction hypotheses may coexist; no portfolio-level netting or capital constraints.","Fees/spread/slippage approximated only by fixed entry-notional bps friction.","BTC Binance Spot feed may differ from live broker feed."]))
  except Exception as e:
   errors.append(dict(asset="BTC",timeframe=tf,error=f"{type(e).__name__}: {e}"));print("ERROR","BTC",tf,str(e),flush=True)
 df=pd.DataFrame(trades)
 if not df.empty:
  df.to_csv(out/"management_trade_results.csv",index=False)
  for keys,g in df.groupby(["asset","timeframe","fold","rule","cost_bps"]):
   asset,tf,fold,rule,bps=keys
   metrics.append(dict(asset=asset,timeframe=tf,fold=fold,rule=rule,cost_bps=bps,trades=len(g),
    mean_net_r=float(g.net_r.mean()),total_net_r=float(g.net_r.sum()),win_rate=float((g.net_r>0).mean()),
    tp=int(g.exit_type.eq("TP").sum()),stop_exits=int(g.exit_type.isin(["SL","BREAKEVEN","TRAIL_STOP"]).sum()),
    time_exits=int(g.exit_type.eq("TIME_EXIT").sum()),horizon_marks=int(g.exit_type.eq("HORIZON_MARK").sum()),
    median_holding_bars=float(g.holding_bars.median())))
  pd.DataFrame(metrics).to_csv(out/"management_summary.csv",index=False)
 manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),
  purpose="Compare prespecified post-activation management rules on BTC 5m and 1h while keeping entry geometry unchanged.",
  rules=RULES,data=manifests,errors=errors,cost_scenarios_bps=list(COST_BPS),
  database_access=False,bot_write_access=False,broker_access=False,
  limitations="Research-only shadow OHLC results. No production config, signal generation, database, broker, or deployment access. Per-trade not portfolio-level. Intrabar order unknown; conservative stop-first rule. Fixed bps friction is a sensitivity estimate, not actual execution cost.")
 (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
 print("FINISHED datasets",len(manifests),"trades",len(trades),"errors",len(errors),flush=True)
 if errors:raise SystemExit(2)
if __name__=="__main__":main()
