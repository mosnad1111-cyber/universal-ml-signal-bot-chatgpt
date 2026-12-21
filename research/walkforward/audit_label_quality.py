#!/usr/bin/env python3
"""Read-only label-censoring audit for the production baseline setup geometry."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from datetime import datetime, timezone
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from config import BTC_DATA_SYMBOL, GOLD_DATA_SYMBOL, RR, DIVISOR, SL_ATR_MULT, SIGNAL_LABEL_HORIZON_BARS
from market import fetch, add_features
from ai_engine import FEATURES
from run_xgb_walkforward import contexts

def classify(x, direction, horizon):
    close=x["Close"].to_numpy(float); high=x["High"].to_numpy(float); low=x["Low"].to_numpy(float)
    atr=x["atr"].to_numpy(float); high20=x["high20"].to_numpy(float); low20=x["low20"].to_numpy(float)
    out=[]
    for i in range(max(0,len(x)-horizon)):
        if not all(np.isfinite(v) for v in (close[i],atr[i],high20[i],low20[i])) or atr[i]<=0: continue
        span=max(high20[i]-low20[i],atr[i])
        if direction=="BUY":
            entry=max(close[i],low20[i]+span/DIVISOR)
            stop=min(low20[i]-.10*atr[i],entry-SL_ATR_MULT*atr[i])
        else:
            entry=min(close[i],high20[i]-span/DIVISOR)
            stop=max(high20[i]+.10*atr[i],entry+SL_ATR_MULT*atr[i])
        risk=(entry-stop) if direction=="BUY" else (stop-entry)
        risk_atr=risk/atr[i]
        if not np.isfinite(risk_atr) or risk_atr<.55 or risk_atr>3.0: continue
        target=entry+RR*risk if direction=="BUY" else entry-RR*risk
        active=False; activation=None; outcome=None; entry_bars=None; outcome_bars=None
        for j in range(i+1,min(len(x),i+horizon+1)):
            if not active:
                if not (low[j]<=entry<=high[j]): continue
                active=True; activation=j; entry_bars=j-i
            hit_tp=high[j]>=target if direction=="BUY" else low[j]<=target
            hit_sl=low[j]<=stop if direction=="BUY" else high[j]>=stop
            if hit_tp and hit_sl:
                outcome="AMBIGUOUS_BOTH"; outcome_bars=j-i; break
            if hit_sl:
                outcome="SL"; outcome_bars=j-i; break
            if hit_tp:
                outcome="AMBIGUOUS_ENTRY_TP" if j==activation else "TP"
                outcome_bars=j-i; break
        if outcome is None:
            outcome="TIMEOUT_AFTER_ENTRY" if active else "NO_ENTRY"
        out.append({"time":x.index[i],"direction":direction,"outcome":outcome,
                    "entry_bars":entry_bars,"outcome_bars":outcome_bars})
    return pd.DataFrame(out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bars",type=int,default=20000)
    p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=("5m","15m","1h"),default=["5m","15m","1h"])
    p.add_argument("--out",default="research_output/label_quality.csv")
    a=p.parse_args()
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}; rows=[]; manifests=[]
    horizons=sorted(set([max(1,int(SIGNAL_LABEL_HORIZON_BARS)),96,144]))
    for asset in a.assets:
      for tf in a.timeframes:
        raw=fetch(symbols[asset],tf,period=a.bars)
        if len(raw)>1: raw=raw.iloc[:-1].copy()
        x=contexts(symbols[asset],tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
        valid=x[FEATURES[:-1]].notna().all(axis=1)
        for horizon in horizons:
          for direction in ("BUY","SELL"):
            frame=classify(x,direction,horizon)
            if frame.empty: continue
            feature_frame=frame.loc[frame.time.isin(x.index[valid])].copy()
            counts=feature_frame.outcome.value_counts()
            total=len(frame); feature_total=len(feature_frame)
            tp=int(counts.get("TP",0)); sl=int(counts.get("SL",0))
            ambiguous_both=int(counts.get("AMBIGUOUS_BOTH",0))
            ambiguous_entry_tp=int(counts.get("AMBIGUOUS_ENTRY_TP",0))
            timeout_after_entry=int(counts.get("TIMEOUT_AFTER_ENTRY",0))
            no_entry=int(counts.get("NO_ENTRY",0))
            # Production maps both OHLC-ambiguous cases to class 0 (loss).
            production_labelled=tp+sl+ambiguous_both+ambiguous_entry_tp
            unambiguous_resolved=tp+sl
            rows.append({"asset":asset,"timeframe":tf,"direction":direction,"horizon_bars":horizon,
              "horizon_hours":horizon*{"5m":5,"15m":15,"1h":60}[tf]/60,
              "eligible_setups":total,"feature_valid_setups":feature_total,
              "tp":tp,"sl":sl,"ambiguous_both":ambiguous_both,
              "ambiguous_entry_tp":ambiguous_entry_tp,
              "production_loss_labels":sl+ambiguous_both+ambiguous_entry_tp,
              "production_labelled_setups":production_labelled,
              "timeout_after_entry":timeout_after_entry,"no_entry":no_entry,
              "training_tp_rate":float(tp/production_labelled) if production_labelled else None,
              "training_label_coverage":float(production_labelled/feature_total) if feature_total else None,
              "unresolved_feature_share":float((timeout_after_entry+no_entry)/feature_total) if feature_total else None,
              "ambiguous_share_of_labels":float((ambiguous_both+ambiguous_entry_tp)/production_labelled) if production_labelled else None,
              "resolved_tp_rate":float(tp/unambiguous_resolved) if unambiguous_resolved else None,
              "resolved_share_of_features":float(unambiguous_resolved/feature_total) if feature_total else None,
              "median_bars_to_entry":float(feature_frame.entry_bars.dropna().median()) if feature_frame.entry_bars.notna().any() else None,
              "median_bars_to_outcome":float(feature_frame.outcome_bars.dropna().median()) if feature_frame.outcome_bars.notna().any() else None})
        manifests.append({"asset":asset,"timeframe":tf,"bars":len(x),"first":x.index[0].isoformat(),"last":x.index[-1].isoformat(),
          "source":raw.attrs.get("market_data_source","unknown"),"warning":raw.attrs.get("market_data_warning","")})
        print(f"Audited {asset} {tf}: {len(x)} completed candles",flush=True)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),"purpose":"quantify omitted NO_ENTRY and TIMEOUT cases plus ambiguous OHLC outcomes",
      "horizons_bars":horizons,"data":manifests,"database_access":False,"bot_write_access":False}
    out.with_name("label_quality_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__": main()
