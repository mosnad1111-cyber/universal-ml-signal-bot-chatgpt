#!/usr/bin/env python3
"""Isolated, cost-stressed, non-overlapping walk-forward signal test.
No PostgreSQL, live bot, Telegram, or broker access.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES,_label_direction
from run_xgb_walkforward import contexts,PARAMS,horizon_for

DIRS=((1,"BUY"),(0,"SELL"))
GAP=48
COST_BPS=(0,2,5,10)
THRESHOLDS=(None,0.35,0.40,0.45,0.50,0.55)

def setup_geometry(x,i,d):
    c=float(x.Close.iloc[i]); a=float(x.atr.iloc[i]); hi=float(x.high20.iloc[i]); lo=float(x.low20.iloc[i])
    if not np.isfinite([c,a,hi,lo]).all() or a<=0:return None
    span=max(hi-lo,a)
    if d==1:
        entry=max(c,lo+span/DIVISOR)
        stop=min(lo-.10*a,entry-SL_ATR_MULT*a)
    else:
        entry=min(c,hi-span/DIVISOR)
        stop=max(hi+.10*a,entry+SL_ATR_MULT*a)
    risk=(entry-stop) if d==1 else (stop-entry)
    if not np.isfinite(risk) or risk<=0 or risk/a<.55 or risk/a>3:return None
    return entry,float(risk)

def spaced_training(hist,labels,gap):
    base=hist[FEATURES[:-1]]
    valid=base.notna().all(axis=1)
    parts=[]
    for d,_ in DIRS:
        y=labels[d].reindex(base.index)
        mask=valid & y.notna()
        z=base.loc[mask].copy()
        if z.empty:continue
        z["direction"]=d;z["_target"]=y.loc[mask].astype(int).to_numpy()
        z["_bar"]=hist.index.get_indexer(z.index)
        z=z.sort_values("_bar")
        chosen=[];last=-10**12
        for idx,bar in zip(z.index,z["_bar"].to_numpy(dtype=int)):
            if int(bar)>=last+gap:
                chosen.append(idx);last=int(bar)
        if chosen:parts.append(z.loc[chosen])
    return pd.concat(parts).sort_index(kind="stable") if parts else pd.DataFrame()

def build_test_candidates(x,labels,start,end,h):
    test=x.iloc[start:end]
    valid=test[FEATURES[:-1]].notna().all(axis=1)
    positions=x.index.get_indexer(test.index)
    within=pd.Series((positions+h)<end,index=test.index)
    parts=[]
    for d,name in DIRS:
        y=labels[d].reindex(test.index)
        mask=valid & y.notna() & within
        for ts in test.index[mask]:
            i=int(x.index.get_loc(ts))
            geom=setup_geometry(x,i,d)
            if geom is None:continue
            entry,risk=geom
            row={f:float(x.loc[ts,f]) for f in FEATURES[:-1]}
            row.update({"direction":d,"direction_name":name,"_target":int(y.loc[ts]),
                        "bar_i":i,"time":ts.isoformat(),"entry":entry,"risk":risk})
            parts.append(row)
    return pd.DataFrame(parts)

def choose_spaced(frame,threshold,last_bar):
    if frame.empty:return [],last_bar
    # At most one direction per candle; prefer the higher predicted TP probability.
    one=frame.sort_values(["bar_i","probability"],ascending=[True,False],kind="stable").drop_duplicates("bar_i")
    if threshold is not None:one=one[one.probability>=threshold]
    selected=[]
    for r in one.sort_values("bar_i").to_dict("records"):
        if int(r["bar_i"])>=last_bar+GAP:
            selected.append(r);last_bar=int(r["bar_i"])
    return selected,last_bar

def max_drawdown(values):
    if len(values)==0:return 0.0
    curve=np.cumsum(np.asarray(values,dtype=float))
    peaks=np.maximum.accumulate(np.r_[0.0,curve])
    return float(np.max(peaks-np.r_[0.0,curve]))

def stats(trades):
    if not trades:return {"trades":0}
    out={"trades":len(trades),"tp":sum(int(t["target"]) for t in trades),
         "sl":sum(1-int(t["target"]) for t in trades)}
    out["win_rate"]=out["tp"]/out["trades"]
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bars",type=int,default=20000);p.add_argument("--folds",type=int,default=5)
    p.add_argument("--min-train-bars",type=int,default=8000)
    p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=("5m","15m","1h"),default=["5m","15m","1h"])
    p.add_argument("--out",default="research_output/costed_nonoverlap")
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
    all_trades=[];fold_rows=[];manifests=[];errors=[]
    for asset in a.assets:
      for tf in a.timeframes:
       try:
        print("START",asset,tf,flush=True)
        raw=fetch(symbols[asset],tf,period=a.bars)
        source=raw.attrs.get("market_data_source","unknown")
        if len(raw)>1:raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        h=horizon_for(tf);n=len(x);first=max(a.min_train_bars,int(n*.5));block=(n-first)//a.folds
        labels={d:_label_direction(x,d,h,rr=RR,divisor=DIVISOR,sl_atr_mult=SL_ATR_MULT,
                                   strategy="baseline",timeframe=tf) for d,_ in DIRS}
        last_by_threshold={t:-GAP for t in THRESHOLDS}
        if block<100:raise RuntimeError("test block too small")
        for fold in range(a.folds):
         start=first+fold*block;end=first+(fold+1)*block if fold<a.folds-1 else n
         # Recompute labels on history ending at the fold boundary. This purges
         # any training outcome whose observation horizon would cross into test.
         hist=x.iloc[:start].copy()
         train_labels={d:_label_direction(hist,d,h,rr=RR,divisor=DIVISOR,
             sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}
         train=spaced_training(hist,train_labels,GAP)
         if len(train)<120 or train["_target"].nunique()<2 or train["_target"].value_counts().min()<15:
          fold_rows.append({"asset":asset,"timeframe":tf,"fold":fold+1,
            "train_n":len(train),"raw_test_candidates":0,"skip_reason":"insufficient_spaced_training_rows_or_class_count"})
          print("SKIP_FOLD",asset,tf,fold+1,"train",len(train),flush=True)
          continue
         model=XGBClassifier(**PARAMS)
         model.fit(train[FEATURES],train["_target"].astype(int))
         candidates=build_test_candidates(x,labels,start,end,h)
         if candidates.empty:continue
         candidates["probability"]=model.predict_proba(candidates[FEATURES])[:,1]
         truth=candidates["_target"].to_numpy(int);probs=candidates["probability"].to_numpy(float)
         auc=float(roc_auc_score(truth,probs)) if len(np.unique(truth))==2 else None
         base=float(train["_target"].mean());brier=float(brier_score_loss(truth,probs))
         base_brier=float(brier_score_loss(truth,np.full(len(truth),base)))
         fold_rows.append({"asset":asset,"timeframe":tf,"fold":fold+1,"train_n":len(train),
          "raw_test_candidates":len(candidates),"raw_tp_rate":float(truth.mean()),"auc":auc,
          "brier":brier,"train_base_brier":base_brier,
          "brier_skill":float(1-brier/base_brier) if base_brier else None})
         for threshold in THRESHOLDS:
          selected,last=choose_spaced(candidates,threshold,last_by_threshold[threshold])
          last_by_threshold[threshold]=last
          for r in selected:
           all_trades.append({"asset":asset,"timeframe":tf,"fold":fold+1,
            "threshold":"ALL" if threshold is None else threshold,"direction":r["direction_name"],
            "bar_i":int(r["bar_i"]),"time":r["time"],"entry":float(r["entry"]),
            "risk":float(r["risk"]),"probability":float(r["probability"]),
            "target":int(r["_target"]),"gross_r":2.0 if int(r["_target"])==1 else -1.0})
         print("FOLD",asset,tf,fold+1,"train",len(train),"raw_test",len(candidates),
               "AUC",auc,"BrierSkill",fold_rows[-1]["brier_skill"],flush=True)
        manifests.append({"asset":asset,"timeframe":tf,"bars":n,"source":source,
          "start":str(x.index[0]),"end":str(x.index[-1]),"horizon_bars":h,
          "nonoverlap_spacing_bars":GAP,"test_block_bars":block})
       except Exception as e:
        errors.append({"asset":asset,"timeframe":tf,"error":f"{type(e).__name__}: {e}"})
        print("ERROR",asset,tf,str(e),flush=True)
    ledger=pd.DataFrame(all_trades)
    if not ledger.empty:
      ledger=ledger.sort_values(["asset","timeframe","threshold","bar_i"]).reset_index(drop=True)
      rows=[]
      group_keys=["asset","timeframe","threshold"]
      for key,g in ledger.groupby(group_keys,sort=True):
       base={"asset":key[0],"timeframe":key[1],"threshold":key[2],
             **stats(g.to_dict("records"))}
       for bps in COST_BPS:
        cost_r=(g["entry"].to_numpy(float)*bps/10000.0)/g["risk"].to_numpy(float)
        net=g["gross_r"].to_numpy(float)-cost_r
        wins=net[net>0].sum();losses=-net[net<0].sum()
        base.update({f"net_expectancy_{bps}bps":float(net.mean()),
          f"net_total_r_{bps}bps":float(net.sum()),
          f"profit_factor_{bps}bps":float(wins/losses) if losses>0 else None,
          f"max_drawdown_r_{bps}bps":max_drawdown(net)})
       for direction,dg in g.groupby("direction"):
        base[f"{direction.lower()}_n"]=len(dg)
        base[f"{direction.lower()}_tp_rate"]=float(dg["target"].mean())
       rows.append(base)
      pd.DataFrame(rows).to_csv(out/"cost_sensitivity_summary.csv",index=False)
      ledger.to_csv(out/"selected_trade_ledger.csv",index=False)
    pd.DataFrame(fold_rows).to_csv(out/"fold_model_metrics.csv",index=False)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),
      "method":"expanding chronological walk-forward; direction-specific 48-bar spacing; one selected direction per candle; global 48-bar trade spacing per strategy and asset/timeframe",
      "labels":"production baseline entry/SL/TP geometry; same-candle TP/SL ambiguity conservatively SL; unresolved rows excluded",
      "selection":"one direction per candle chosen by highest out-of-sample model TP probability; thresholds are exploratory, not tuned on test outcomes",
      "cost_scenarios":"all-in round-trip friction stress assumptions of 0,2,5,10 basis points of entry notional; includes spread, commission and slippage as a combined scenario, not broker-specific quotes",
      "gross_payoff":"TP +2R; SL -1R; net R subtracts entry-notional basis-point friction divided by price risk",
      "data_sources":manifests,"database_access":False,"bot_write_access":False,
      "errors":errors,"limits":"OHLC label simulations, not actual fills; cost scenarios are sensitivities and must be replaced with actual broker fee/spread/slippage data before operational conclusions"}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("FINISHED datasets",len(manifests),"trades",len(all_trades),"errors",len(errors),flush=True)
    if errors:raise SystemExit(2)

if __name__=="__main__":main()
