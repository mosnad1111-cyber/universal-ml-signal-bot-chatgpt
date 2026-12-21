#!/usr/bin/env python3
"""Competing-risk discrete-time survival research. Isolated: no DB/bot/broker access."""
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
from ai_engine import FEATURES
from run_xgb_walkforward import contexts,PARAMS,DIRS

HORIZON=144
DYNAMIC=("atr_pct","rsi","macd_hist","ret1","ret3","ret6","trend_strength","dist_ema20","atr_rank","vol_ratio")
BASE=list(FEATURES)

def setup_levels(x,i,d):
    r=x.iloc[i]; close=float(r.Close); atr=float(r.atr)
    hi=float(r.high20); lo=float(r.low20)
    if not np.isfinite([close,atr,hi,lo]).all() or atr<=0: return None
    span=max(hi-lo,atr); buy=(d==1)
    entry=max(close,lo+span/DIVISOR) if buy else min(close,hi-span/DIVISOR)
    stop=min(lo-.10*atr,entry-SL_ATR_MULT*atr) if buy else max(hi+.10*atr,entry+SL_ATR_MULT*atr)
    risk=entry-stop if buy else stop-entry
    if not np.isfinite(risk) or risk<=0 or risk/atr<.55 or risk/atr>3.0: return None
    target=entry+RR*risk if buy else entry-RR*risk
    return entry,stop,target,risk

def add_row(out,event_id,idx,step,signal,current,direction,extra,target):
    row={k:float(signal[k]) for k in FEATURES[:-1]}
    row["direction"]=int(direction)
    for k in DYNAMIC:
        row["cur_"+k]=float(current[k]) if k in current and pd.notna(current[k]) else 0.0
    row.update(extra); row.update({"event_id":event_id,"candidate_idx":idx,"step":step,"target":target})
    out.append(row)

def build_events(x,horizon,stride):
    s1=[]; s2=[]; events=[]; n=len(x); eid=0
    valid=x[BASE[:-1]].notna().all(axis=1)
    for i in range(220,n-horizon-1,stride):
        if not valid.iloc[i]: continue
        signal=x.iloc[i]
        for d,_ in DIRS:
            levels=setup_levels(x,i,d)
            if levels is None: continue
            entry,stop,target,risk=levels; eid+=1
            activated=False; activation_step=None; outcome="CENSORED"; outcome_step=None
            mfe=0.0; mae=0.0
            for j in range(i+1,i+horizon+1):
                bar=x.iloc[j]; step=j-i
                high=float(bar.High); low=float(bar.Low); close=float(bar.Close)
                if not activated:
                    dist=(entry-close)/float(signal.atr) if d==1 else (close-entry)/float(signal.atr)
                    touch=low<=entry<=high
                    extra={"elapsed":float(step),"entry_distance_atr":float(dist)}
                    add_row(s1,eid,i,step,signal,bar,d,extra,1 if touch else 0)
                    if not touch: continue
                    activated=True; activation_step=step
                    hit_sl=(low<=stop) if d==1 else (high>=stop)
                    hit_tp=(high>=target) if d==1 else (low<=target)
                    # Entry/exit order inside the activation OHLC candle is unknown: resolve conservatively as SL.
                    if hit_sl or hit_tp:
                        outcome="SL"; outcome_step=step
                if activated:
                    if outcome_step is not None and step>outcome_step: break
                    favorable=max(0.0,(high-entry)/risk if d==1 else (entry-low)/risk)
                    adverse=max(0.0,(entry-low)/risk if d==1 else (high-entry)/risk)
                    signed=(close-entry)/risk if d==1 else (entry-close)/risk
                    extra={"elapsed_after_activation":float(step-activation_step),
                           "pnl_r":float(signed),"mfe_r":float(max(mfe,favorable)),
                           "mae_r":float(max(mae,adverse)),
                           "tp_distance_r":float(abs(target-close)/risk),
                           "sl_distance_r":float(abs(close-stop)/risk)}
                    mfe=max(mfe,favorable); mae=max(mae,adverse)
                    # Activation candle with ambiguous barrier touch is SL; otherwise it is a continuation bar.
                    label=0
                    if outcome_step==step: label=2
                    elif step>activation_step:
                        hit_sl=(low<=stop) if d==1 else (high>=stop)
                        hit_tp=(high>=target) if d==1 else (low<=target)
                        if hit_sl: outcome="SL"; outcome_step=step; label=2
                        elif hit_tp: outcome="TP"; outcome_step=step; label=1
                    add_row(s2,eid,i,step,signal,bar,d,extra,label)
                    if outcome_step==step: break
            events.append({"event_id":eid,"candidate_idx":i,"direction":d,
                "activated":activated,"activation_step":activation_step,
                "outcome":outcome,"outcome_step":outcome_step,
                "entry":entry,"risk":risk,"horizon":horizon})
    return pd.DataFrame(s1),pd.DataFrame(s2),pd.DataFrame(events)

def model_features(frame,stage):
    excluded={"event_id","candidate_idx","step","target"}
    return [c for c in frame.columns if c not in excluded]

def cumulative_hazards(prob):
    surv=1.0; tp=0.0; sl=0.0; out=[]
    for p in prob:
        tp += surv*float(p[1]); sl += surv*float(p[2])
        surv *= float(p[0])
        out.append((tp,sl,surv))
    return out

def predict_events(events,s1,s2,m1,m2,f1,f2):
    preds=[]
    for e in events.itertuples(index=False):
        a=s1[s1.event_id==e.event_id].sort_values("step")
        pa=m1.predict_proba(a[f1])[:,1] if len(a) else np.array([])
        p_activate=float(1-np.prod(1-pa)) if len(pa) else 0.0
        b=s2[s2.event_id==e.event_id].sort_values("step")
        if len(b):
            probs=m2.predict_proba(b[f2])
            curve=cumulative_hazards(probs)
        else: curve=[]
        row=e._asdict(); row["p_activate"]=p_activate
        for h in (24,48,96,144):
            q=curve[min(h,len(curve))-1] if curve and len(curve)>=h else ((curve[-1]) if curve else (0.,0.,1.))
            row[f"p_tp_{h}"]=q[0]; row[f"p_sl_{h}"]=q[1]; row[f"p_open_{h}"]=q[2]
        preds.append(row)
    return pd.DataFrame(preds)

def score_fold(asset,tf,fold,train_events,test_events,s1,s2):
    train_ids=set(train_events.event_id); test_ids=set(test_events.event_id)
    tr1=s1[s1.event_id.isin(train_ids)]; te1=s1[s1.event_id.isin(test_ids)]
    tr2=s2[s2.event_id.isin(train_ids)]; te2=s2[s2.event_id.isin(test_ids)]
    if len(tr1)<300 or len(te1)<50 or len(tr2)<300 or len(te2)<50: return [],[]
    f1=model_features(tr1,"activation"); f2=model_features(tr2,"competing")
    if tr1.target.nunique()<2 or set(tr2.target.unique())!={0,1,2}: return [],[]
    m1=XGBClassifier(**PARAMS); m1.fit(tr1[f1],tr1.target.astype(int))
    params=dict(PARAMS); params.update({"objective":"multi:softprob","num_class":3,"eval_metric":"mlogloss"})
    m2=XGBClassifier(**params); m2.fit(tr2[f2],tr2.target.astype(int))
    predicted=predict_events(test_events,te1,te2,m1,m2,f1,f2)
    rows=[]
    activated=predicted[predicted.activated==True].copy()
    for h in (24,48,96,144):
        resolved_tp=(activated.outcome=="TP") & (activated.outcome_step<=h)
        resolved_sl=(activated.outcome=="SL") & (activated.outcome_step<=h)
        ytp=resolved_tp.astype(int).to_numpy(); ysl=resolved_sl.astype(int).to_numpy()
        ptp=activated[f"p_tp_{h}"].to_numpy(); psl=activated[f"p_sl_{h}"].to_numpy()
        if len(activated):
            rows.append({"asset":asset,"timeframe":tf,"fold":fold,"stage":"post_activation",
              "horizon":h,"n":len(activated),"tp":int(ytp.sum()),"sl":int(ysl.sum()),
              "unresolved":int(len(activated)-ytp.sum()-ysl.sum()),
              "tp_auc":float(roc_auc_score(ytp,ptp)) if len(np.unique(ytp))==2 else None,
              "sl_auc":float(roc_auc_score(ysl,psl)) if len(np.unique(ysl))==2 else None,
              "tp_brier":float(brier_score_loss(ytp,ptp)),
              "sl_brier":float(brier_score_loss(ysl,psl)),
              "mean_p_tp":float(ptp.mean()),"mean_p_sl":float(psl.mean())})
        # Expected R uses the conditional post-activation cumulative incidence and activation probability.
        for threshold in (0.0,0.10,0.20):
            all_ev=predicted.copy()
            ev=all_ev.p_activate.to_numpy()*(2*all_ev[f"p_tp_{h}"].to_numpy()-all_ev[f"p_sl_{h}"].to_numpy())
            chosen=all_ev.loc[ev>threshold]
            chosen=chosen[chosen.activated==True]
            resolved=chosen[chosen.outcome.isin(["TP","SL"]) & (chosen.outcome_step<=h)]
            if len(resolved):
                gross=np.where(resolved.outcome=="TP",2.0,-1.0)
                cost=(2*0.0/10000.0)*resolved.entry.to_numpy()/resolved.risk.to_numpy()
                for bps in (0,2,5,10):
                    net=gross-(2*bps/10000.0)*resolved.entry.to_numpy()/resolved.risk.to_numpy()
                    rows.append({"asset":asset,"timeframe":tf,"fold":fold,"stage":"filtered_trade_sim",
                      "horizon":h,"ev_threshold":threshold,"cost_bps":bps,
                      "n_selected_activated":len(chosen),"n_resolved":len(resolved),
                      "n_unresolved":len(chosen)-len(resolved),"win_rate":float(np.mean(gross>0)),
                      "net_r":float(net.sum()),"net_r_per_resolved":float(net.mean())})
    # Activation model discrimination on candidate-level cumulative hazard.
    y=predicted.activated.astype(int).to_numpy(); p=predicted.p_activate.to_numpy()
    act=[{"asset":asset,"timeframe":tf,"fold":fold,"stage":"activation","n":len(y),
          "activation_rate":float(y.mean()),"auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
          "brier":float(brier_score_loss(y,p)),"mean_probability":float(p.mean())}]
    return rows,act

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bars",type=int,default=20000); ap.add_argument("--folds",type=int,default=5)
    ap.add_argument("--stride",type=int,default=12); ap.add_argument("--assets",nargs="+",default=["BTC","GOLD"])
    ap.add_argument("--timeframes",nargs="+",default=["5m","15m","1h"])
    ap.add_argument("--out",default="research_output/competing_risk")
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}
    metric_rows=[]; activation_rows=[]; manifests=[]; errors=[]
    for asset in a.assets:
      for tf in a.timeframes:
       try:
        raw=fetch(symbols[asset],tf,period=a.bars)
        source=raw.attrs.get("market_data_source","unknown")
        if len(raw)>1: raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        s1,s2,events=build_events(x,HORIZON,a.stride)
        if events.empty: raise RuntimeError("No valid signal events generated")
        n=len(x); first=max(8000,int(n*.50)); block=(n-first)//a.folds
        if block<=HORIZON+100: raise RuntimeError(f"fold block too short: {block}")
        for fold in range(a.folds):
            start=first+fold*block; end=first+(fold+1)*block if fold<a.folds-1 else n
            # Only training events whose full 144-bar follow-up matured before the test boundary.
            tr=events[events.candidate_idx+HORIZON<start].copy()
            te=events[(events.candidate_idx>=start)&(events.candidate_idx+HORIZON<end)].copy()
            # Greedy non-overlap per direction, measured on the complete candle index.
            chosen=[]
            for d,_ in DIRS:
                last=-10**12
                for e in te[te.direction==d].sort_values("candidate_idx").itertuples(index=False):
                    if e.candidate_idx>=last+HORIZON+1:
                        chosen.append(e.event_id); last=e.candidate_idx
            te=te[te.event_id.isin(chosen)].copy()
            rr,aa=score_fold(asset,tf,fold+1,tr,te,s1,s2)
            metric_rows.extend(rr); activation_rows.extend(aa)
            print("FOLD_DONE",asset,tf,fold+1,"train_events",len(tr),"test_nonoverlap",len(te),flush=True)
        manifests.append({"asset":asset,"symbol":symbols[asset],"timeframe":tf,"bars":n,
          "source":source,"events":len(events),"stage1_rows":len(s1),"stage2_rows":len(s2),
          "horizon_bars":HORIZON,"candidate_stride":a.stride,
          "method":"discrete-time activation hazard plus 3-class competing-risk hazard (continue/TP/SL); unresolved event histories right-censored; expanding chronological folds; test events non-overlapping per direction with 145-bar spacing; train events purged by full horizon",
          "gold_volume_warning":"Gold volume is a constant neutral proxy; vol_ratio is not market information." if asset=="GOLD" else None})
       except Exception as exc:
        errors.append({"asset":asset,"timeframe":tf,"error":f"{type(exc).__name__}: {exc}"})
        print("ERROR",asset,tf,type(exc).__name__,str(exc),flush=True)
    pd.DataFrame(metric_rows).to_csv(out/"competing_risk_metrics.csv",index=False)
    pd.DataFrame(activation_rows).to_csv(out/"activation_metrics.csv",index=False)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),"purpose":"Separate entry activation from post-activation competing TP/SL hazards; censored cases are not labeled as losses.",
      "database_access":False,"bot_write_access":False,"broker_access":False,
      "horizons":[24,48,96,144],"cost_bps":[0,2,5,10],"assets":manifests,"errors":errors,
      "limitations":"Historical OHLC shadow paths, not broker fills; no intra-bar ordering is inferred; ambiguous activation-bar exits count conservatively as SL; candidate setup geometry mirrors the current baseline; no production settings are changed."}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("FINISHED errors",len(errors),"metrics",len(metric_rows),flush=True)
    if errors: raise SystemExit(2)
if __name__=="__main__": main()
