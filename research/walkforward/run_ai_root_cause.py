#!/usr/bin/env python3
"""Isolated diagnosis of production XGBoost: pooled vs directional, constants, and feature families.
Read-only market-data research. No database, bot, broker, or production access.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES,_label_direction
from run_xgb_walkforward import contexts,PARAMS,horizon_for,DIRS

def train_frame(hist,tf):
    h=horizon_for(tf)
    labels={d:_label_direction(hist,d,h,rr=RR,divisor=DIVISOR,
             sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}
    base=hist[FEATURES[:-1]]
    valid=base.notna().all(axis=1)
    parts=[]
    for d,_ in DIRS:
        mask=valid & labels[d].notna()
        if mask.any():
            z=base.loc[mask].copy()
            z["direction"]=d
            z["_target"]=labels[d].loc[mask].astype(int).values
            parts.append(z)
    return pd.concat(parts).sort_index(kind="stable") if parts else pd.DataFrame()

def test_rows(x,labels,start,end,h):
    test=x.iloc[start:end]
    positions=x.index.get_indexer(test.index)
    within=(positions+h)<end
    valid=test[FEATURES[:-1]].notna().all(axis=1).to_numpy()
    rows=[]
    for d,name in DIRS:
        y=labels[d].reindex(test.index)
        mask=valid & y.notna().to_numpy() & within
        if not mask.any(): continue
        z=test.loc[mask,FEATURES[:-1]].copy()
        z["direction"]=d
        z["_target"]=y.loc[z.index].astype(int).to_numpy()
        z["_direction_name"]=name
        rows.append(z)
    return pd.concat(rows).sort_index(kind="stable") if rows else pd.DataFrame()

def score_fold(model_name,train,test,tf,fold,asset,features,mode):
    out=[]
    for d,name in DIRS:
        tr=train if mode=="pooled" else train[train.direction==d]
        te=test[test.direction==d]
        if len(te)<10 or tr.empty or tr._target.nunique()<2:
            continue
        counts=tr._target.value_counts()
        if int(counts.min())<20 or len(tr)<120:
            continue
        use_features=list(features)
        if mode=="directional":
            use_features=[f for f in use_features if f!="direction"]
        model=XGBClassifier(**PARAMS)
        model.fit(tr[use_features],tr["_target"].astype(int))
        p=model.predict_proba(te[use_features])[:,1]
        y=te["_target"].to_numpy(int)
        auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
        prevalence=float(tr["_target"].mean())
        brier=float(brier_score_loss(y,p))
        baseline=float(brier_score_loss(y,np.full(len(y),prevalence)))
        out.append({"asset":asset,"timeframe":tf,"fold":fold,"model":model_name,
          "direction":name,"train_n":len(tr),"test_n":len(te),"test_tp_rate":float(y.mean()),
          "train_tp_rate":prevalence,"auc":auc,"pr_auc":float(average_precision_score(y,p)),
          "brier":brier,"baseline_brier_train":baseline,
          "brier_skill_train":float(1-brier/baseline) if baseline>0 else None,
          "mean_probability":float(p.mean()),"probability_std":float(p.std())})
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bars",type=int,default=20000)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--min-train-bars",type=int,default=8000)
    p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=("5m","15m","1h"),default=["5m","15m","1h"])
    p.add_argument("--out",default="research_output/ai_root_cause")
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
    rows=[];quality=[];manifests=[];errors=[]
    for asset in a.assets:
      for tf in a.timeframes:
       try:
        print("START",asset,tf,flush=True)
        raw=fetch(symbols[asset],tf,period=a.bars)
        source=raw.attrs.get("market_data_source","unknown")
        if len(raw)>1: raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        h=horizon_for(tf); n=len(x)
        first=max(a.min_train_bars,int(n*.50)); block=(n-first)//a.folds
        if block<100: raise RuntimeError(f"test block too small: {block}")
        # Feature-quality audit is calculated on training data only for each fold.
        labels={d:_label_direction(x,d,h,rr=RR,divisor=DIVISOR,
             sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}
        for fold in range(a.folds):
         start=first+fold*block; end=first+(fold+1)*block if fold<a.folds-1 else n
         hist=x.iloc[:start].copy()
         train=train_frame(hist,tf)
         test=test_rows(x,labels,start,end,h)
         if train.empty or test.empty:
            quality.append({"asset":asset,"timeframe":tf,"fold":fold+1,"train_n":len(train),"test_n":len(test),"skip":"empty"})
            continue
         variable=[f for f in FEATURES if train[f].nunique(dropna=True)>1]
         constants=[f for f in FEATURES if f not in variable]
         for f in FEATURES:
            quality.append({"asset":asset,"timeframe":tf,"fold":fold+1,"feature":f,
              "train_unique_values":int(train[f].nunique(dropna=True)),
              "train_missing":int(train[f].isna().sum()),
              "train_std":float(train[f].std()) if train[f].notna().any() else None,
              "constant_in_train":bool(train[f].nunique(dropna=True)<=1)})
         variants=[
          ("production_pooled_full", "pooled", FEATURES),
          ("pooled_drop_constant", "pooled", variable),
          ("pooled_drop_vol_ratio", "pooled", [f for f in FEATURES if f!="vol_ratio"]),
          ("pooled_drop_context", "pooled", [f for f in FEATURES if not f.startswith(("ctx15_","ctx1h_"))]),
          ("separate_direction_full", "directional", FEATURES),
         ]
         for name,mode,features in variants:
            rows.extend(score_fold(name,train,test,tf,fold+1,asset,features,mode))
         print("FOLD",asset,tf,fold+1,"train",len(train),"test",len(test),
               "constant_features",",".join(constants),flush=True)
        manifests.append({"asset":asset,"symbol":symbols[asset],"timeframe":tf,
          "bars":n,"source":source,"start":str(x.index[0]),"end":str(x.index[-1]),
          "label_horizon_bars":h,"folds":a.folds,"test_block_bars":block,
          "gold_volume_warning":"Gold volume is constant proxy; vol_ratio should be constant and carries no market information." if asset=="GOLD" else None})
       except Exception as e:
        errors.append({"asset":asset,"timeframe":tf,"error":f"{type(e).__name__}: {e}"})
        print("ERROR",asset,tf,str(e),flush=True)
    fold_df=pd.DataFrame(rows)
    fold_df.to_csv(out/"model_diagnostic_folds.csv",index=False)
    pd.DataFrame(quality).to_csv(out/"feature_quality_by_fold.csv",index=False)
    if not fold_df.empty:
      keys=["asset","timeframe","model","direction"]
      summary=fold_df.groupby(keys,dropna=False).agg(
        folds=("fold","nunique"),n=("test_n","sum"),auc=("auc","mean"),
        pr_auc=("pr_auc","mean"),brier=("brier","mean"),
        brier_skill_train=("brier_skill_train","mean"),
        test_tp_rate=("test_tp_rate","mean"),train_tp_rate=("train_tp_rate","mean"),
        mean_probability=("mean_probability","mean"),probability_std=("probability_std","mean")
      ).reset_index()
      summary.to_csv(out/"model_diagnostic_summary.csv",index=False)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),
      "method":"expanding chronological walk-forward; labels are recomputed on history ending before each test fold; test labels must mature within that fold",
      "models":"production-like pooled XGBoost, pooled with constant features removed, pooled without vol_ratio, pooled without context, and separate BUY/SELL XGBoost models",
      "training":"all eligible matured historical rows, same XGBoost hyperparameters as production; no test-fold tuning",
      "features":"exact production FEATURES; constant/missing feature diagnostics are fit-fold-specific",
      "labels":"same baseline _label_direction function, RR/divisor/SL geometry from research branch config; unresolved outcomes excluded; ambiguous activation-bar TP treated conservatively as SL",
      "database_access":False,"bot_write_access":False,"broker_access":False,
      "data":manifests,"errors":errors,
      "limitations":"OHLC simulated outcomes, not fills; results are diagnostics, not evidence of live profitability; directional models and feature ablations are research alternatives only."}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("FINISHED folds",len(fold_df),"feature_rows",len(quality),"errors",len(errors),flush=True)
    if errors: raise SystemExit(2)
if __name__=="__main__": main()
