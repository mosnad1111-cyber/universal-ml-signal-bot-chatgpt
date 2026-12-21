#!/usr/bin/env python3
"""Isolated two-stage activation and competing-risk research; no live-system access.
Corrected run command is validated in the research workflow."""
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from xgboost import XGBClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES
from run_xgb_walkforward import contexts

TFS=("5m","15m","1h"); DIRS=((1,"BUY"),(0,"SELL")); MAX_H=144; ACT_H=48
FEATS=[f for f in FEATURES if f!="direction"]
BINARY=dict(n_estimators=240,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,
 min_child_weight=8,reg_alpha=.2,reg_lambda=3,objective="binary:logistic",eval_metric="logloss",
 tree_method="hist",random_state=42,n_jobs=1)
MULTI={**BINARY,"objective":"multi:softprob","num_class":3,"eval_metric":"mlogloss"}

def geometry(x,i,d):
 c=float(x.Close.iloc[i]); a=float(x.atr.iloc[i]); hi=float(x.high20.iloc[i]); lo=float(x.low20.iloc[i])
 if not np.isfinite([c,a,hi,lo]).all() or a<=0:return None
 span=max(hi-lo,a); buy=d==1
 e=max(c,lo+span/DIVISOR) if buy else min(c,hi-span/DIVISOR)
 s=min(lo-.1*a,e-SL_ATR_MULT*a) if buy else max(hi+.1*a,e+SL_ATR_MULT*a)
 risk=e-s if buy else s-e
 if not np.isfinite(risk) or risk/a<.55 or risk/a>3:return None
 t=e+RR*risk if buy else e-RR*risk
 return e,s,t

def outcome(x,i,d,g):
 e,s,t=g; hi=x.High.to_numpy(float); lo=x.Low.to_numpy(float); act=None
 for j in range(i+1,min(len(x),i+ACT_H+1)):
  if lo[j]<=e<=hi[j]:act=j;break
 if act is None:return {"activated":0,"event":0,"duration":0,"bar_i":i}
 ev=0; dur=min(MAX_H,len(x)-act)
 for k in range(dur):
  j=act+k; ht=hi[j]>=t if d else lo[j]<=t; hs=lo[j]<=s if d else hi[j]>=s
  if hs or (ht and hs):ev=2;dur=k+1;break
  if ht:ev=2 if k==0 else 1;dur=k+1;break
 return {"activated":1,"event":ev,"duration":dur,"bar_i":i,"activation_i":act,
         "censored":ev==0}

def hazard_expand(df):
 rows=[]
 for r in df.itertuples(index=False):
  if not r.activated:continue
  for k in range(1,int(r.duration)+1):
   z={f:getattr(r,f) for f in FEATS};z["direction"]=r.direction;z["elapsed"]=k/MAX_H
   z["event"]=int(r.event) if (not r.censored and k==r.duration) else 0
   rows.append(z)
 return pd.DataFrame(rows)

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--bars",type=int,default=20000);p.add_argument("--folds",type=int,default=5)
 p.add_argument("--min-train-bars",type=int,default=8000)
 p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
 p.add_argument("--timeframes",nargs="+",choices=TFS,default=list(TFS));p.add_argument("--out",default="two_stage_output")
 a=p.parse_args(); symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
 reports=[];data=[];errors=[]
 for asset in a.assets:
  for tf in a.timeframes:
   try:
    raw=fetch(symbols[asset],tf,period=a.bars);source=raw.attrs.get("market_data_source","unknown")
    if len(raw)>1:raw=raw.iloc[:-1].copy()
    x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
    valid=x[FEATS[:-1]].notna().all(axis=1).to_numpy(); examples=[]
    for d,name in DIRS:
     for i in range(a.min_train_bars,len(x)-MAX_H-ACT_H-2):
      if not valid[i]:continue
      g=geometry(x,i,d)
      if g is None:continue
      z=outcome(x,i,d,g);z.update({f:x[f].iloc[i] for f in FEATS[:-1]})
      z.update({"direction":d,"direction_name":name,"time":x.index[i]});examples.append(z)
    df=pd.DataFrame(examples).sort_values("bar_i").reset_index(drop=True)
    if df.empty:raise RuntimeError("no valid labeled candidates")
    n=len(x);first=max(a.min_train_bars,int(n*.5));block=(n-first)//a.folds
    for fold in range(a.folds):
     lo=first+fold*block;hi=first+(fold+1)*block if fold<a.folds-1 else n
     tr=df[df.bar_i < lo-MAX_H-ACT_H];te=df[(df.bar_i>=lo)&(df.bar_i<hi-MAX_H-ACT_H)]
     for d,name in DIRS:
      q=tr[tr.direction==d];v=te[te.direction==d]
      if len(q)<200 or q.activated.nunique()<2 or v.empty:continue
      s1=XGBClassifier(**BINARY);s1.fit(q[FEATS],q.activated.astype(int))
      p1=np.clip(s1.predict_proba(v[FEATS])[:,1],1e-6,1-1e-6);y1=v.activated.to_numpy(int)
      b=brier_score_loss(y1,p1);base=float(q.activated.mean());bb=brier_score_loss(y1,np.full(len(y1),base))
      stage1={"n":len(v),"activation_rate":float(y1.mean()),
       "auc":float(roc_auc_score(y1,p1)) if len(np.unique(y1))==2 else None,
       "brier":float(b),"brier_skill":float(1-b/bb) if bb else None,
       "log_loss":float(log_loss(y1,p1,labels=[0,1]))}
      hr=hazard_expand(q)
      if len(hr)<1000 or hr.event.nunique()<3:
       stage2={"error":"insufficient_competing_risk_rows","hazard_rows":len(hr)}
      else:
       s2=XGBClassifier(**MULTI);s2.fit(hr[FEATS+["direction","elapsed"]],hr.event.astype(int))
       # Per-test-sample cumulative incidence at each horizon; censoring stays unresolved.
       scored=[]
       for r in v[v.activated==1].itertuples(index=False):
        surv=1.;tp=0.;sl=0.;snap={}
        for k in range(1,MAX_H+1):
         z={f:getattr(r,f) for f in FEATS};z.update({"direction":r.direction,"elapsed":k/MAX_H})
         pr=s2.predict_proba(pd.DataFrame([z])[FEATS+["direction","elapsed"]])[0]
         tp+=surv*pr[1];sl+=surv*pr[2];surv*=pr[0]
         if k in (48,96,144):snap[k]=(tp,sl,surv)
        for h,(pt,ps,pu) in snap.items():
         # At horizon h, events that happened earlier remain absorbing outcomes.
         # A sample censored before h is excluded; otherwise it is unresolved at h.
         if bool(r.censored) and int(r.duration)<h:continue
         actual=(0 if bool(r.censored) or int(r.duration)>h else int(r.event))
         scored.append({"h":h,"actual":actual,"p":[pu,pt,ps]})
       metrics=[]
       for h in (48,96,144):
        z=[r for r in scored if r["h"]==h]
        if not z:continue
        yy=np.eye(3)[[r["actual"] for r in z]];pp=np.array([r["p"] for r in z])
        metrics.append({"horizon":h,"n":len(z),"tp":sum(r["actual"]==1 for r in z),
         "sl":sum(r["actual"]==2 for r in z),"unresolved":sum(r["actual"]==0 for r in z),
         "multiclass_brier":float(np.mean(np.sum((pp-yy)**2,axis=1)))})
       stage2={"hazard_train_rows":len(hr),"time_dependent_metrics":metrics}
      reports.append({"asset":asset,"timeframe":tf,"fold":fold+1,"direction":name,
       "train_n":len(q),"test_n":len(v),"stage1":stage1,"stage2":stage2})
      print(asset,tf,fold+1,name,stage1,stage2,flush=True)
    data.append({"asset":asset,"timeframe":tf,"bars":len(x),"candidates":len(df),"source":source,
      "start":str(x.index[0]),"end":str(x.index[-1])})
   except Exception as e:errors.append({"asset":asset,"timeframe":tf,"error":str(e)})
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 (out/"two_stage_report.json").write_text(json.dumps(reports,indent=2,default=str))
 (out/"two_stage_manifest.json").write_text(json.dumps({"run_utc":datetime.now(timezone.utc).isoformat(),
  "method":"stage 1 entry activation; stage 2 discrete-time competing risks (continue/TP/SL)",
  "unresolved":"right-censored; never relabeled TP or SL","database_access":False,"bot_write_access":False,
  "datasets":data,"errors":errors},indent=2))
 print("datasets",len(data),"fold-direction reports",len(reports),"errors",len(errors),flush=True)
 if errors:raise SystemExit(2)
if __name__=="__main__":main()
