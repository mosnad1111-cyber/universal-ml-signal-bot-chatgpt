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

def calibration_bins(y, p, bins=10):
 y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
 edges=np.linspace(0.0,1.0,bins+1); out=[]
 for i in range(bins):
  mask=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
  if mask.any(): out.append({"lo":float(edges[i]),"hi":float(edges[i+1]),"n":int(mask.sum()),
   "mean_probability":float(p[mask].mean()),"observed_rate":float(y[mask].mean())})
 return out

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
    print("START_DATASET",asset,tf,flush=True)
    raw=fetch(symbols[asset],tf,period=a.bars);source=raw.attrs.get("market_data_source","unknown")
    if len(raw)>1:raw=raw.iloc[:-1].copy()
    x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
    valid=x[FEATS].notna().all(axis=1).to_numpy(); examples=[]
    for d,name in DIRS:
     for i in range(a.min_train_bars,len(x)-MAX_H-ACT_H-2):
      if not valid[i]:continue
      g=geometry(x,i,d)
      if g is None:continue
      z=outcome(x,i,d,g);z.update({f:x[f].iloc[i] for f in FEATS})
      z.update({"direction":d,"direction_name":name,"time":x.index[i]});examples.append(z)
    df=pd.DataFrame(examples).sort_values("bar_i").reset_index(drop=True)
    print("DATASET_READY",asset,tf,"bars",len(x),"candidates",len(df),flush=True)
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
       "log_loss":float(log_loss(y1,p1,labels=[0,1])),
       "calibration_bins":calibration_bins(y1,p1)}
      hr=hazard_expand(q)
      if len(hr)<1000 or hr.event.nunique()<3:
       stage2={"error":"insufficient_competing_risk_rows","hazard_rows":len(hr)}
      else:
       s2=XGBClassifier(**MULTI);s2.fit(hr[FEATS+["direction","elapsed"]],hr.event.astype(int))
       # Batch sample x horizon predictions instead of thousands of one-row model calls.
       va=v[v.activated==1].reset_index(drop=True)
       metrics=[]
       if len(va):
        base=va[FEATS+["direction"]].to_numpy(dtype=float)
        expanded=np.repeat(base,MAX_H,axis=0)
        infer=pd.DataFrame(expanded,columns=FEATS+["direction"])
        infer["elapsed"]=np.tile(np.arange(1,MAX_H+1,dtype=float)/MAX_H,len(va))
        pred=np.empty((len(infer),3),dtype=float)
        for lo_i in range(0,len(infer),32768):
         hi_i=min(lo_i+32768,len(infer))
         pred[lo_i:hi_i]=s2.predict_proba(infer.iloc[lo_i:hi_i][FEATS+["direction","elapsed"]])
        pred=pred.reshape(len(va),MAX_H,3)
        cont=pred[:,:,0]
        surv_before=np.concatenate([np.ones((len(va),1)),np.cumprod(cont[:,:-1],axis=1)],axis=1)
        tp_cum=np.cumsum(surv_before*pred[:,:,1],axis=1)
        sl_cum=np.cumsum(surv_before*pred[:,:,2],axis=1)
        unresolved=np.cumprod(cont,axis=1)
        va_rows=list(va.itertuples(index=False))
        train_va=q[q.activated==1].reset_index(drop=True)
        train_rows=list(train_va.itertuples(index=False))
        for h in (48,96,144):
         keep=np.array([not (bool(r.censored) and int(r.duration)<h) for r in va_rows])
         if not keep.any():continue
         actual=np.array([0 if bool(r.censored) or int(r.duration)>h else int(r.event)
                          for r in va_rows],dtype=int)[keep]
         pp=np.column_stack([unresolved[:,h-1],tp_cum[:,h-1],sl_cum[:,h-1]])[keep]
         yy=np.eye(3)[actual]
         tr_keep=np.array([not (bool(r.censored) and int(r.duration)<h) for r in train_rows])
         tr_actual=np.array([0 if bool(r.censored) or int(r.duration)>h else int(r.event)
                             for r in train_rows],dtype=int)[tr_keep]
         train_prior=np.bincount(tr_actual,minlength=3).astype(float)
         train_prior=train_prior/train_prior.sum()
         model_brier=float(np.mean(np.sum((pp-yy)**2,axis=1)))
         train_null=float(np.mean(np.sum((train_prior[None,:]-yy)**2,axis=1)))
         class_cal={}
         for cls,label in enumerate(("unresolved","tp","sl")):
          class_cal[label]=calibration_bins((actual==cls).astype(int),pp[:,cls])
         metrics.append({"horizon":h,"n":int(keep.sum()),"tp":int((actual==1).sum()),
          "sl":int((actual==2).sum()),"unresolved":int((actual==0).sum()),
          "multiclass_brier":model_brier,"train_prior":train_prior.tolist(),
          "train_baseline_brier":train_null,
          "brier_skill_vs_train_prior":float(1-model_brier/train_null) if train_null else None,
          "multiclass_log_loss":float(log_loss(actual,pp,labels=[0,1,2])),
          "class_calibration_bins":class_cal})
       stage2={"hazard_train_rows":len(hr),"time_dependent_metrics":metrics}

      reports.append({"asset":asset,"timeframe":tf,"fold":fold+1,"direction":name,
       "train_n":len(q),"test_n":len(v),"stage1":stage1,"stage2":stage2})
      print(asset,tf,fold+1,name,stage1,stage2,flush=True)
    data.append({"asset":asset,"timeframe":tf,"bars":len(x),"candidates":len(df),"source":source,
      "start":str(x.index[0]),"end":str(x.index[-1])})
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/"two_stage_report.json").write_text(json.dumps(reports,indent=2,default=str))
    (out/"two_stage_manifest.json").write_text(json.dumps({"run_utc":datetime.now(timezone.utc).isoformat(),
     "method":"stage 1 entry activation; stage 2 discrete-time competing risks (continue/TP/SL)",
     "unresolved":"right-censored; never relabeled TP or SL","database_access":False,"bot_write_access":False,
     "datasets":data,"errors":errors,"partial":True},indent=2))
    print("CHECKPOINT_SAVED",asset,tf,"reports",len(reports),flush=True)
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
