#!/usr/bin/env python3
"""Event-level post-activation outcome model comparison; research only."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from config import BTC_DATA_SYMBOL,GOLD_DATA_SYMBOL,RR,DIVISOR,SL_ATR_MULT
from market import fetch,add_features
from ai_engine import FEATURES
from run_xgb_walkforward import contexts,PARAMS,DIRS

HORIZON=144
STRIDE=12
DYNAMIC=("atr_pct","rsi","macd_hist","ret1","ret3","ret6","trend_strength","dist_ema20","atr_rank","vol_ratio")
SIGNAL=list(FEATURES[:-1])
BASE=SIGNAL+["direction"]
STATE=["elapsed_to_activation","pnl_r_at_activation","tp_distance_r_at_activation","sl_distance_r_at_activation"]+["act_"+k for k in DYNAMIC]
VARIANTS={"signal_only":BASE,"state_only":["direction"]+STATE,"signal_plus_state":BASE+STATE}
COST_BPS=(0,2,5,10)

def levels(x,i,d):
    r=x.iloc[i];c=float(r.Close);a=float(r.atr);hi=float(r.high20);lo=float(r.low20)
    if not np.isfinite([c,a,hi,lo]).all() or a<=0:return None
    span=max(hi-lo,a);buy=d==1
    entry=max(c,lo+span/DIVISOR) if buy else min(c,hi-span/DIVISOR)
    stop=min(lo-.10*a,entry-SL_ATR_MULT*a) if buy else max(hi+.10*a,entry+SL_ATR_MULT*a)
    risk=entry-stop if buy else stop-entry
    if not np.isfinite(risk) or risk/a<.55 or risk/a>3:return None
    tp=entry+(RR*risk if buy else -RR*risk)
    return float(entry),float(stop),float(tp),float(risk)

def build_events(x,stride):
    rows=[];eid=0;n=len(x)
    valid=x[SIGNAL].notna().all(axis=1)
    for i in range(220,n-HORIZON-1,stride):
        if not valid.iloc[i]:continue
        sig=x.iloc[i]
        for d,name in DIRS:
            lv=levels(x,i,d)
            if lv is None:continue
            entry,stop,tp,risk=lv;eid+=1
            activated=False;activation_step=None;outcome="NOT_ACTIVATED";outstep=None
            state=None
            for j in range(i+1,i+HORIZON+1):
                bar=x.iloc[j];step=j-i
                if not activated:
                    if not(float(bar.Low)<=entry<=float(bar.High)):continue
                    activated=True;activation_step=step
                    hs=(float(bar.Low)<=stop) if d==1 else (float(bar.High)>=stop)
                    ht=(float(bar.High)>=tp) if d==1 else (float(bar.Low)<=tp)
                    if hs or ht:
                        outcome="AMBIGUOUS_ACTIVATION_SL";outstep=step
                        break
                    # Features are frozen at the activation candle close. Do not use
                    # that candle's high/low for MFE/MAE: intrabar ordering is unknown.
                    cl=float(bar.Close)
                    pnl=(cl-entry)/risk if d==1 else (entry-cl)/risk
                    z={k:float(sig[k]) for k in SIGNAL}
                    z["direction"]=int(d)
                    z["elapsed_to_activation"]=float(step)
                    z["pnl_r_at_activation"]=float(pnl)
                    z["tp_distance_r_at_activation"]=float(abs(tp-cl)/risk)
                    z["sl_distance_r_at_activation"]=float(abs(cl-stop)/risk)
                    for k in DYNAMIC:
                        v=bar[k] if k in bar and pd.notna(bar[k]) else 0.
                        z["act_"+k]=float(v)
                    state=z
                    continue
                # Future outcome bars begin strictly AFTER the activation candle.
                hs=(float(bar.Low)<=stop) if d==1 else (float(bar.High)>=stop)
                ht=(float(bar.High)>=tp) if d==1 else (float(bar.Low)<=tp)
                if hs or ht:
                    outcome="SL" if hs else "TP" # conservative if both hit
                    outstep=step
                    break
            if activated and outcome=="NOT_ACTIVATED":outcome="CENSORED"
            row=dict(event_id=eid,candidate_idx=i,direction=int(d),direction_name=name,
                     entry=entry,risk=risk,activation_step=activation_step,
                     outcome=outcome,outcome_step=outstep)
            if state:row.update(state)
            rows.append(row)
    return pd.DataFrame(rows)

def choose_test_events(frame,start,end):
    q=frame[(frame.candidate_idx>=start)&(frame.candidate_idx+HORIZON<end)]
    chosen=[]
    for d,_ in DIRS:
        last=-10**12
        for r in q[q.direction==d].sort_values("candidate_idx").itertuples(index=False):
            if int(r.candidate_idx)>=last+HORIZON+1:
                chosen.append(int(r.event_id));last=int(r.candidate_idx)
    return q[q.event_id.isin(chosen)].copy()

def metric_row(model_name,asset,tf,fold,train,test,features):
    if len(train)<100 or train.outcome.isin(["TP","SL"]).sum()<80 or train.outcome.nunique()<2:
        return None,None
    tr=train[train.outcome.isin(["TP","SL"])].copy()
    te=test[test.outcome.isin(["TP","SL"])].copy()
    if len(te)<20 or te.outcome.nunique()<2:return None,None
    if min(tr.outcome.value_counts().reindex(["TP","SL"],fill_value=0))<15:return None,None
    ytr=(tr.outcome=="TP").astype(int);y=(te.outcome=="TP").astype(int)
    model=XGBClassifier(**PARAMS)
    model.fit(tr[features],ytr)
    p=model.predict_proba(te[features])[:,1]
    prevalence=float(ytr.mean())
    brier=float(brier_score_loss(y,p));base=float(brier_score_loss(y,np.full(len(y),prevalence)))
    row=dict(asset=asset,timeframe=tf,fold=fold,model=model_name,train_n=len(tr),test_n=len(te),
      test_tp=int(y.sum()),test_sl=int(len(y)-y.sum()),test_win_rate=float(y.mean()),
      train_win_rate=prevalence,auc=float(roc_auc_score(y,p)),brier=brier,
      brier_skill_train=float(1-brier/base) if base>0 else None,
      log_loss=float(log_loss(y,p,labels=[0,1])),mean_probability=float(p.mean()),
      probability_gap=float(p.mean()-y.mean()))
    pred=te[["event_id","candidate_idx","direction_name","entry","risk","outcome"]].copy()
    # Preserve dataset identity because event_id restarts for each asset/timeframe.
    pred.insert(0,"timeframe",tf);pred.insert(0,"asset",asset)
    pred["model"]=model_name;pred["probability_tp"]=p
    return row,pred

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bars",type=int,default=20000);ap.add_argument("--folds",type=int,default=5)
    ap.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    ap.add_argument("--timeframes",nargs="+",choices=("5m","15m","1h"),default=["5m","15m","1h"])
    ap.add_argument("--out",default="research_output/event_level_comparison")
    q=ap.parse_args();out=Path(q.out);out.mkdir(parents=True,exist_ok=True)
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
    metrics=[];predictions=[];costs=[];manifests=[];errors=[]
    for asset in q.assets:
      for tf in q.timeframes:
       try:
        print("START",asset,tf,flush=True)
        raw=fetch(symbols[asset],tf,period=q.bars);source=raw.attrs.get("market_data_source","unknown")
        if len(raw)>1:raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        events=build_events(x,STRIDE);n=len(x)
        first=max(8000,int(n*.5));block=(n-first)//q.folds
        if block<=HORIZON+100:raise RuntimeError("test fold too short")
        for fold in range(q.folds):
            start=first+fold*block;end=first+(fold+1)*block if fold<q.folds-1 else n
            # Only events whose entire observation window ended before test start
            # may enter training. Censored events are reported, never forced to SL.
            train=events[(events.candidate_idx+HORIZON<start)&
                         (events.outcome.isin(["TP","SL"]))].copy()
            test_all=choose_test_events(events,start,end)
            test=test_all[test_all.outcome.isin(["TP","SL"])].copy()
            for name,features in VARIANTS.items():
                row,pred=metric_row(name,asset,tf,fold+1,train,test,features)
                if row:
                    metrics.append(row);predictions.append(pred)
            # Economic baseline for the same matured, non-overlapping activated events.
            if not test.empty:
                for direction,g in test.groupby("direction_name"):
                    for bps in COST_BPS:
                        gross=np.where(g.outcome.eq("TP"),RR,-1.0)
                        friction=(g.entry.to_numpy(float)*bps/10000.0)/g.risk.to_numpy(float)
                        net=gross-friction
                        costs.append(dict(asset=asset,timeframe=tf,fold=fold+1,direction=direction,
                          cost_bps=bps,trades=len(g),tp=int(g.outcome.eq("TP").sum()),
                          sl=int(g.outcome.eq("SL").sum()),win_rate=float(g.outcome.eq("TP").mean()),
                          gross_expectancy_r=float(gross.mean()),net_expectancy_r=float(net.mean()),
                          net_total_r=float(net.sum())))
            print("FOLD",asset,tf,fold+1,"train_resolved",len(train),
                  "test_selected",len(test_all),"test_resolved",len(test),flush=True)
        manifests.append(dict(asset=asset,symbol=symbols[asset],timeframe=tf,bars=n,
          source=source,candidate_events=len(events),activated=int(events.activation_step.notna().sum()),
          ambiguous_activation=int(events.outcome.eq("AMBIGUOUS_ACTIVATION_SL").sum()),
          censored=int(events.outcome.eq("CENSORED").sum()),
          not_activated=int(events.outcome.eq("NOT_ACTIVATED").sum()),
          resolved_tp=int(events.outcome.eq("TP").sum()),resolved_sl=int(events.outcome.eq("SL").sum()),
          horizon_bars=HORIZON,candidate_stride=STRIDE,
          method="Event-level outcome after activation. State features frozen at activation candle close; outcome scanning starts on the following candle. Same-activation-candle TP/SL ambiguity excluded and counted separately. Right-censored events excluded from binary fit, not mislabeled. Chronological expanding folds; training events fully mature before test; test candidate events non-overlap per direction at horizon+1 spacing.",
          gold_volume_warning="Gold vol_ratio is a constant proxy." if asset=="GOLD" else None))
       except Exception as e:
        errors.append(dict(asset=asset,timeframe=tf,error=f"{type(e).__name__}: {e}"))
        print("ERROR",asset,tf,str(e),flush=True)
    pd.DataFrame(metrics).to_csv(out/"event_model_metrics.csv",index=False)
    if predictions:pd.concat(predictions,ignore_index=True).to_csv(out/"event_predictions.csv",index=False)
    pd.DataFrame(costs).to_csv(out/"event_cost_sensitivity.csv",index=False)
    manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),
      purpose="Compare original signal-only, activation-state-only, and combined features for eventual TP/SL on individual activated events.",
      variants={k:v for k,v in VARIANTS.items()},data=manifests,errors=errors,
      database_access=False,bot_write_access=False,broker_access=False,
      cost_scenarios_bps=list(COST_BPS),
      limitations="OHLC shadow events, not broker fills. Model predicts eventual outcome only after activation candle closes; it cannot be interpreted as a pre-entry filter. Costs are gross event economics, not evidence a post-entry filter can avoid trades. Censored events are excluded from binary model fitting and reported separately. Gold volume is a constant proxy; BTC Binance Spot may differ from live broker feed.")
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("FINISHED datasets",len(manifests),"metric_rows",len(metrics),"errors",len(errors),flush=True)
    if errors:raise SystemExit(2)
if __name__=="__main__":main()
