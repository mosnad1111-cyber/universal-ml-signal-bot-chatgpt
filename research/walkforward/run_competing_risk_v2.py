#!/usr/bin/env python3
"""Leakage-controlled competing-risk discrete-time survival research."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES
from run_xgb_walkforward import contexts,PARAMS,DIRS
HORIZON=144
DYNAMIC=("atr_pct","rsi","macd_hist","ret1","ret3","ret6","trend_strength","dist_ema20","atr_rank","vol_ratio")
SIGNAL=list(FEATURES[:-1]); BASE=SIGNAL+["direction"]
F1=BASE+["elapsed_wait","entry_distance_atr"]+["cur_"+k for k in DYNAMIC]
F2=BASE+["elapsed_after_activation","pnl_r","mfe_r","mae_r","tp_distance_r","sl_distance_r"]+["cur_"+k for k in DYNAMIC]
def levels(x,i,d):
 r=x.iloc[i];c=float(r.Close);a=float(r.atr);hi=float(r.high20);lo=float(r.low20)
 if not np.isfinite([c,a,hi,lo]).all() or a<=0:return None
 span=max(hi-lo,a);buy=d==1
 entry=max(c,lo+span/DIVISOR) if buy else min(c,hi-span/DIVISOR)
 stop=min(lo-.10*a,entry-SL_ATR_MULT*a) if buy else max(hi+.10*a,entry+SL_ATR_MULT*a)
 risk=entry-stop if buy else stop-entry
 if not np.isfinite(risk) or risk/a<.55 or risk/a>3:return None
 return entry,stop,entry+(RR*risk if buy else -RR*risk),risk
def row_features(signal,known,d,extra):
 z={k:float(signal[k]) for k in SIGNAL};z["direction"]=int(d)
 for k in DYNAMIC:
  v=known[k] if k in known and pd.notna(known[k]) else 0.;z["cur_"+k]=float(v)
 z.update(extra);return z
def build(x,stride):
 a1=[];a2=[];ev=[];eid=0;n=len(x);valid=x[SIGNAL].notna().all(axis=1)
 for i in range(220,n-HORIZON-1,stride):
  if not valid.iloc[i]:continue
  sig=x.iloc[i]
  for d,_ in DIRS:
   lv=levels(x,i,d)
   if lv is None:continue
   entry,stop,tp,risk=lv;eid+=1;activated=False;actstep=None;outcome="CENSORED";outstep=None;amb=False;mfe=0.;mae=0.
   for j in range(i+1,i+HORIZON+1):
    bar=x.iloc[j];known=x.iloc[j-1];step=j-i
    if not activated:
     dist=(entry-float(known.Close))/float(sig.atr) if d==1 else (float(known.Close)-entry)/float(sig.atr)
     z=row_features(sig,known,d,{"elapsed_wait":float(step-1),"entry_distance_atr":float(dist)})
     z.update(event_id=eid,candidate_idx=i,step=step,target=int(float(bar.Low)<=entry<=float(bar.High)));a1.append(z)
     if not(float(bar.Low)<=entry<=float(bar.High)):continue
     activated=True;actstep=step
     hs=(float(bar.Low)<=stop) if d==1 else (float(bar.High)>=stop)
     ht=(float(bar.High)>=tp) if d==1 else (float(bar.Low)<=tp)
     if hs or ht:outcome="SL";outstep=step;amb=True;break
     continue
    # Current bar j is predicted from known candle j-1 only.
    fav=max(0.,(float(known.High)-entry)/risk if d==1 else (entry-float(known.Low))/risk)
    adv=max(0.,(entry-float(known.Low))/risk if d==1 else (float(known.High)-entry)/risk)
    mfe=max(mfe,fav);mae=max(mae,adv);cl=float(known.Close)
    pnl=(cl-entry)/risk if d==1 else (entry-cl)/risk
    ex={"elapsed_after_activation":float(step-actstep-1),"pnl_r":pnl,"mfe_r":mfe,"mae_r":mae,
        "tp_distance_r":abs(tp-cl)/risk,"sl_distance_r":abs(cl-stop)/risk}
    z=row_features(sig,known,d,ex)
    hs=(float(bar.Low)<=stop) if d==1 else (float(bar.High)>=stop)
    ht=(float(bar.High)>=tp) if d==1 else (float(bar.Low)<=tp)
    label=2 if hs else (1 if ht else 0)
    z.update(event_id=eid,candidate_idx=i,step=step,target=label);a2.append(z)
    if label:outcome="SL" if label==2 else "TP";outstep=step;break
   ev.append(dict(event_id=eid,candidate_idx=i,direction=d,activated=activated,activation_step=actstep,
       activation_ambiguous=amb,outcome=outcome,outcome_step=outstep,entry=entry,risk=risk))
 return pd.DataFrame(a1),pd.DataFrame(a2),pd.DataFrame(ev)
def score(asset,tf,fold,tr,te,a1,a2):
 ti=set(tr.event_id);vi=set(te.event_id);tr1=a1[a1.event_id.isin(ti)];te1=a1[a1.event_id.isin(vi)]
 tr2=a2[a2.event_id.isin(ti)];te2=a2[a2.event_id.isin(vi)]
 if min(len(tr1),len(te1),len(tr2),len(te2))<30 or tr1.target.nunique()<2 or set(tr2.target.unique())!={0,1,2}:return [],[]
 m1=XGBClassifier(**PARAMS);m1.fit(tr1[F1],tr1.target.astype(int))
 p1=m1.predict_proba(te1[F1])[:,1];y1=te1.target.astype(int).to_numpy()
 ar=[dict(asset=asset,timeframe=tf,fold=fold,n_rows=len(y1),activation_rate_per_wait_bar=float(y1.mean()),
    auc=float(roc_auc_score(y1,p1)) if len(np.unique(y1))==2 else None,brier=float(brier_score_loss(y1,p1)),mean_probability=float(p1.mean()))]
 pp=dict(PARAMS);pp.update(objective="multi:softprob",num_class=3,eval_metric="mlogloss")
 m2=XGBClassifier(**pp);m2.fit(tr2[F2],tr2.target.astype(int))
 p2=m2.predict_proba(te2[F2]);y2=te2.target.astype(int).to_numpy();oh=np.eye(3)[y2]
 rr=[dict(asset=asset,timeframe=tf,fold=fold,n_rows=len(y2),continue_rows=int((y2==0).sum()),
    tp_rows=int((y2==1).sum()),sl_rows=int((y2==2).sum()),multiclass_brier=float(np.mean(np.sum((p2-oh)**2,axis=1))),
    log_loss=float(log_loss(y2,p2,labels=[0,1,2])),
    tp_auc=float(roc_auc_score((y2==1).astype(int),p2[:,1])) if len(np.unique((y2==1).astype(int)))==2 else None,
    sl_auc=float(roc_auc_score((y2==2).astype(int),p2[:,2])) if len(np.unique((y2==2).astype(int)))==2 else None,
    mean_p_continue=float(p2[:,0].mean()),mean_p_tp=float(p2[:,1].mean()),mean_p_sl=float(p2[:,2].mean()))]
 eligible=te[(te.activated==True)&(te.activation_ambiguous==False)]
 counts=eligible.outcome.value_counts().to_dict()
 rr.append(dict(asset=asset,timeframe=tf,fold=fold,n_events_post_activation=len(eligible),tp_events=int(counts.get("TP",0)),
    sl_events=int(counts.get("SL",0)),right_censored_events=int(counts.get("CENSORED",0)),
    immediate_ambiguous_sl_events=int(te.activation_ambiguous.sum()),nonactivated_events=int((te.activated==False).sum()),
    note="Outcome counts only; no P&L or threshold-selection claim."))
 return rr,ar
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--bars",type=int,default=20000);ap.add_argument("--folds",type=int,default=5)
 ap.add_argument("--stride",type=int,default=12);ap.add_argument("--assets",nargs="+",default=["BTC","GOLD"])
 ap.add_argument("--timeframes",nargs="+",default=["5m","15m","1h"]);ap.add_argument("--out",default="research_output/competing_risk")
 q=ap.parse_args();out=Path(q.out);out.mkdir(parents=True,exist_ok=True)
 syms={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL};mr=[];ar=[];man=[];errs=[]
 for asset in q.assets:
  for tf in q.timeframes:
   try:
    raw=fetch(syms[asset],tf,period=q.bars);src=raw.attrs.get("market_data_source","unknown")
    if len(raw)>1:raw=raw.iloc[:-1].copy()
    x=contexts(syms[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
    a1,a2,events=build(x,q.stride);n=len(x);first=max(8000,int(n*.5));block=(n-first)//q.folds
    if block<=HORIZON+100:raise RuntimeError("fold block too short")
    for f in range(q.folds):
     st=first+f*block;en=first+(f+1)*block if f<q.folds-1 else n
     tr=events[events.candidate_idx+HORIZON<st];te=events[(events.candidate_idx>=st)&(events.candidate_idx+HORIZON<en)]
     chosen=[]
     for d,_ in DIRS:
      last=-10**12
      for e in te[te.direction==d].sort_values("candidate_idx").itertuples(index=False):
       if e.candidate_idx>=last+HORIZON+1:chosen.append(e.event_id);last=e.candidate_idx
     te=te[te.event_id.isin(chosen)]
     r,b=score(asset,tf,f+1,tr,te,a1,a2);mr+=r;ar+=b
     print("FOLD_DONE",asset,tf,f+1,"train",len(tr),"test_nonoverlap",len(te),flush=True)
    man.append(dict(asset=asset,symbol=syms[asset],timeframe=tf,bars=n,source=src,events=len(events),
      stage1_rows=len(a1),stage2_rows=len(a2),horizon_bars=HORIZON,candidate_stride=q.stride,
      method="Every bar-t target uses features known at close of t-1; separate activation and post-activation hazards; same-activation-candle TP/SL ambiguous outcomes conservatively SL and excluded from stage-2 fit; right-censored paths contribute continuation rows; expanding chronological folds; test events non-overlap per direction with 145-bar spacing; training outcomes purged by full horizon.",
      gold_volume_warning="Gold vol_ratio is a constant proxy." if asset=="GOLD" else None))
   except Exception as e:
    errs.append(dict(asset=asset,timeframe=tf,error=f"{type(e).__name__}: {e}"));print("ERROR",asset,tf,str(e),flush=True)
 pd.DataFrame(mr).to_csv(out/"competing_risk_metrics.csv",index=False);pd.DataFrame(ar).to_csv(out/"activation_metrics.csv",index=False)
 manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),purpose="Leakage-controlled discrete-time competing-risk hazard; no profitability simulation.",
   database_access=False,bot_write_access=False,broker_access=False,horizons=[24,48,96,144],
   cost_sensitivity="Not run in this stage; no valid event-level entry filter is evaluated.",
   assets=man,errors=errs,limitations="OHLC shadow paths, not broker fills; same-bar ordering unknown; dynamic features lagged one full candle; no P&L inference; Gold volume proxy; live bot unchanged.")
 (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
 print("FINISHED errors",len(errs),"metrics",len(mr),flush=True)
 if errs:raise SystemExit(2)
if __name__=="__main__":main()
