#!/usr/bin/env python3
"""Isolated label-horizon sensitivity experiment; no DB, bot, broker, or production access."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES,_label_direction
from run_xgb_walkforward import contexts,PARAMS,DIRS
HORIZONS=(24,48,96,144,288)
def make_rows(x,labels,start,end,horizon):
    part=x.iloc[start:end]; pos=x.index.get_indexer(part.index)
    mature=(pos+horizon)<end
    valid=part[FEATURES[:-1]].notna().all(axis=1).to_numpy()
    rows=[]
    for d,name in DIRS:
        y=labels[d].reindex(part.index); mask=valid & y.notna().to_numpy() & mature
        if mask.any():
            z=part.loc[mask,FEATURES[:-1]].copy(); z["direction"]=d
            z["_target"]=y.loc[z.index].astype(int).to_numpy()
            rows.append(z)
    return pd.concat(rows).sort_index(kind="stable") if rows else pd.DataFrame()
def nonoverlap(frame,gap,full_index):
    if frame.empty: return frame
    # Count spacing on the complete candle index, not only eligible labeled rows.
    positions={pd.Timestamp(t):i for i,t in enumerate(full_index)}
    keep=set()
    for d,_ in DIRS:
        part=frame[frame.direction==d].sort_index(kind="stable"); last=-10**12
        for ts in part.index:
            q=positions[pd.Timestamp(ts)]
            if q>=last+gap: keep.add((pd.Timestamp(ts),d)); last=q
    mask=[(pd.Timestamp(ts),int(d)) in keep for ts,d in zip(frame.index,frame.direction)]
    return frame.loc[mask].sort_index(kind="stable")
def training_rows(hist,horizon,gap,tf):
    labels={d:_label_direction(hist,d,horizon,rr=RR,divisor=DIVISOR,sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}
    valid=hist[FEATURES[:-1]].notna().all(axis=1); parts=[]
    for d,_ in DIRS:
        m=valid & labels[d].notna()
        if m.any():
            z=hist.loc[m,FEATURES[:-1]].copy(); z["direction"]=d
            z["_target"]=labels[d].loc[z.index].astype(int).to_numpy(); parts.append(z)
    frame=pd.concat(parts).sort_index(kind="stable") if parts else pd.DataFrame()
    # Match production training: retain every matured historical row. Only the
    # held-out test signals are non-overlapping to avoid overstating test evidence.
    return frame
def main():
    p=argparse.ArgumentParser(); p.add_argument("--bars",type=int,default=20000); p.add_argument("--folds",type=int,default=5)
    p.add_argument("--min-train-bars",type=int,default=8000)
    p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=("5m","15m","1h"),default=["5m","15m","1h"])
    p.add_argument("--out",default="research_output/horizon_sensitivity"); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
    rows=[]; manifests=[]; errors=[]
    for asset in a.assets:
      for tf in a.timeframes:
       try:
        print("START",asset,tf,flush=True); raw=fetch(symbols[asset],tf,period=a.bars)
        source=raw.attrs.get("market_data_source","unknown")
        if len(raw)>1: raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        n=len(x); first=max(a.min_train_bars,int(n*.50)); block=(n-first)//a.folds
        if block<400: raise RuntimeError(f"test block too small: {block}")
        for horizon in HORIZONS:
         gap=max(49,horizon+1)
         labels={d:_label_direction(x,d,horizon,rr=RR,divisor=DIVISOR,sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}
         for fold in range(a.folds):
          start=first+fold*block; end=first+(fold+1)*block if fold<a.folds-1 else n
          train=training_rows(x.iloc[:start].copy(),horizon,gap,tf)
          test=nonoverlap(make_rows(x,labels,start,end,horizon),gap,x.index)
          if train.empty or test.empty:
           rows.append({"asset":asset,"timeframe":tf,"horizon":horizon,"fold":fold+1,"model":"none","direction":"ALL","train_n":len(train),"test_n":len(test),"skip":"empty_after_maturity_and_nonoverlap"})
           continue
          for model_name,features in (("production_full",list(FEATURES)),("drop_context",[f for f in FEATURES if not f.startswith(("ctx15_","ctx1h_"))])):
           for d,name in DIRS:
            te=test[test.direction==d]; tr=train
            if len(te)<5 or len(tr)<120 or tr._target.nunique()<2: continue
            counts=tr._target.value_counts()
            if int(counts.min())<20: continue
            model=XGBClassifier(**PARAMS); model.fit(tr[features],tr._target.astype(int))
            prob=model.predict_proba(te[features])[:,1]; y=te._target.to_numpy(int)
            prevalence=float(tr._target.mean()); b=float(brier_score_loss(y,prob)); base=float(brier_score_loss(y,np.full(len(y),prevalence)))
            rows.append({"asset":asset,"timeframe":tf,"horizon":horizon,"gap_bars":gap,"fold":fold+1,"model":model_name,"direction":name,"train_n":len(tr),"test_n":len(te),"test_tp":int(y.sum()),"test_sl":int(len(y)-y.sum()),"test_tp_rate":float(y.mean()),"train_tp_rate":prevalence,"auc":float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,"pr_auc":float(average_precision_score(y,prob)) if len(np.unique(y))==2 else None,"brier":b,"baseline_brier_train":base,"brier_skill_train":float(1-b/base) if base>0 else None,"mean_probability":float(prob.mean()),"probability_std":float(prob.std())})
         print("HORIZON_DONE",asset,tf,horizon,flush=True)
        manifests.append({"asset":asset,"symbol":symbols[asset],"timeframe":tf,"bars":n,"source":source,"start":str(x.index[0]),"end":str(x.index[-1]),"horizons":list(HORIZONS),"folds":a.folds,"method":"expanding chronological walk-forward; train labels recomputed only on past; test labels must mature before fold end; training and test rows spaced by max(48,horizon) bars"})
       except Exception as e:
        errors.append({"asset":asset,"timeframe":tf,"error":f"{type(e).__name__}: {e}"}); print("ERROR",asset,tf,str(e),flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/"horizon_sensitivity_folds.csv",index=False)
    if not df.empty:
      good=df[df.model!="none"]
      if not good.empty:
       summary=good.groupby(["asset","timeframe","horizon","model","direction"],dropna=False).agg(folds=("fold","nunique"),n=("test_n","sum"),tp=("test_tp","sum"),sl=("test_sl","sum"),auc=("auc","mean"),pr_auc=("pr_auc","mean"),brier=("brier","mean"),brier_skill_train=("brier_skill_train","mean"),test_tp_rate=("test_tp_rate","mean"),train_tp_rate=("train_tp_rate","mean"),mean_probability=("mean_probability","mean"),probability_std=("probability_std","mean")).reset_index()
       summary.to_csv(out/"horizon_sensitivity_summary.csv",index=False)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Test whether the current 48-bar ML label horizon mismatches eventual signal outcomes and whether longer horizons improve out-of-sample discrimination/calibration.","horizons_bars":list(HORIZONS),"geometry":"same production baseline entry/SL/TP geometry; RR/divisor/SL ATR parameters imported from research config","sampling":"training retains all matured rows to match production; test signals are greedily non-overlapping per direction with spacing=max(49,horizon+1) full candles","validation":"expanding chronological folds; test labels fully mature before fold end; no random split or test-fold tuning","models":"production-like pooled XGBoost and exploratory drop-context ablation","database_access":False,"bot_write_access":False,"broker_access":False,"data":manifests,"errors":errors,"limitations":"OHLC shadow labels, not broker fills; horizons are observation windows, not live expiry; longer horizons reduce eligible samples; metrics are not profitability evidence."}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("FINISHED rows",len(df),"errors",len(errors),flush=True)
    if errors: raise SystemExit(2)
if __name__=="__main__": main()
