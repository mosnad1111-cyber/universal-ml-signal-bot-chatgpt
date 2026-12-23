"""Isolated root-cause repair experiment. Reads public market data only; never imports DB/Telegram/Engine."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
from xgboost import XGBClassifier
import market
from config import RR, DIVISOR, SL_ATR_MULT, thresholds_for
from ai_engine import FEATURES
from decision import _score_direction
from .market_data import fetch_research_data


TFS = ("5m", "15m", "1h")
DIRS = ("BUY", "SELL")
BASE_FEATURES = [f for f in FEATURES if f != "direction"]


def enrich_context(symbol, tf, x):
    x = x.copy().sort_index()
    required = {"5m": ("15m", "1h"), "15m": ("1h",), "1h": ()}[tf]
    for htf, prefix in (("15m", "ctx15"), ("1h", "ctx1h")):
        if htf not in required:
            for name, value in (("trend",0.0),("rsi",50.0),("macd_hist",0.0),("dist_ema20",0.0)):
                x[prefix+"_"+name] = value
            continue
        hraw = market.fetch(symbol, htf, period=12000)
        if len(hraw) > 1:
            hraw = hraw.iloc[:-1].copy()
        h = market.add_features(hraw).dropna(subset=["ema20","ema50","ema200","rsi","macd_hist","dist_ema20"])
        h[prefix+"_trend"] = np.where((h.ema20>h.ema50)&(h.ema50>h.ema200),1.0,
                                      np.where((h.ema20<h.ema50)&(h.ema50<h.ema200),-1.0,0.0))
        h[prefix+"_rsi"], h[prefix+"_macd_hist"], h[prefix+"_dist_ema20"] = h.rsi, h.macd_hist, h.dist_ema20
        h = h[[prefix+"_trend",prefix+"_rsi",prefix+"_macd_hist",prefix+"_dist_ema20"]].copy()
        h.index = h.index + pd.Timedelta({"15m":"15min","1h":"1h"}[htf])
        x = pd.merge_asof(x.sort_index(),h.sort_index(),left_index=True,right_index=True,direction="backward")
    return x


def context_for_row(row, tf):
    if tf == "5m":
        a,b = int(row.get("ctx15_trend",0)), int(row.get("ctx1h_trend",0))
        return {"trend": 1 if a>0 and b>0 else (-1 if a<0 and b<0 else 0)}
    if tf == "15m":
        return {"trend": int(row.get("ctx1h_trend",0))}
    return {"trend": 0}


def candidate_levels(row, direction):
    close, atr = float(row.Close), float(row.atr)
    hi, lo = float(row.high20), float(row.low20)
    span = max(hi-lo,atr)
    if direction == "BUY":
        entry=max(close,lo+span/DIVISOR)
        sl=min(lo-0.10*atr,entry-SL_ATR_MULT*atr)
        tp=entry+RR*(entry-sl)
    else:
        entry=min(close,hi-span/DIVISOR)
        sl=max(hi+0.10*atr,entry+SL_ATR_MULT*atr)
        tp=entry-RR*(sl-entry)
    risk=abs(entry-sl)/atr
    if not np.isfinite(risk) or risk<0.55 or risk>3.0:
        return None
    return float(entry),float(sl),float(tp)


def make_events(x, raw, asset, tf):
    """Use production scoring/filters, but neutral AI=0.5 to create the pre-AI candidate universe."""
    rows=[]
    symbol="TVC:GOLD" if asset=="GOLD" else "BINANCE:BTCUSDT"
    min_score,_=thresholds_for(tf,symbol)
    for i in range(220,len(x)-1):
        row=x.iloc[i]
        valid_cols=[f for f in BASE_FEATURES if not (asset=="GOLD" and f=="vol_ratio")]
        if not np.isfinite(row[valid_cols].to_numpy(dtype=float)).all():
            continue
        ctx=context_for_row(row,tf)
        scored=[]
        for direction in DIRS:
            if ctx["trend"]>0 and direction!="BUY": continue
            if ctx["trend"]<0 and direction!="SELL": continue
            score=float(_score_direction(row,direction,0.5,ctx))
            levels=candidate_levels(row,direction)
            if levels is not None:
                scored.append((score,direction,levels))
        if not scored: continue
        scored.sort(key=lambda z:z[0],reverse=True)
        if scored[0][0] < min_score: continue
        if len(scored)>1 and scored[0][0]-scored[1][0] < 7.0: continue
        score,direction,levels=scored[0]
        entry,sl,tp=levels
        feature_cols=[f for f in BASE_FEATURES if f in x.columns]
        if asset=="GOLD":
            # Gold's former constant Volume proxy must not be a learned feature.
            feature_cols=[f for f in feature_cols if f!="vol_ratio"]
        features=row[feature_cols].astype(float).to_dict()
        features["direction"] = 1 if direction=="BUY" else 0
        features["regime_volatility"] = float(row.get("atr_rank",0.5))
        features["regime_trend"] = float(row.get("trend_strength",0.0))
        for extra in ("taker_buy_ratio","trade_count_log","quote_volume_log"):
            if extra in row.index:
                features[extra]=float(row[extra]) if pd.notna(row[extra]) else np.nan
        if asset=="GOLD":
            spread=float(row.get("spread_close",np.nan))
            features["spread_atr"] = spread/float(row.atr) if np.isfinite(spread) else np.nan
        rows.append({"asset":asset,"timeframe":tf,"signal_index":i,"signal_time":x.index[i].isoformat(),
                     "direction":direction,"technical_score":score,"entry":entry,"sl":sl,"tp":tp,
                     "features":features})
    return rows


def _touch(high,low,price):
    return low <= price <= high


class RangeTouchIndex:
    """Segment tree for first future candle touching an entry or either barrier."""
    def __init__(self, high, low):
        self.high=np.asarray(high,dtype=float); self.low=np.asarray(low,dtype=float)
        self.n=len(self.high); self.size=1
        while self.size<self.n: self.size*=2
        self.maxh=np.full(2*self.size,-np.inf); self.minl=np.full(2*self.size,np.inf)
        self.maxh[self.size:self.size+self.n]=self.high
        self.minl[self.size:self.size+self.n]=self.low
        for k in range(self.size-1,0,-1):
            self.maxh[k]=max(self.maxh[2*k],self.maxh[2*k+1])
            self.minl[k]=min(self.minl[2*k],self.minl[2*k+1])

    def first_touch(self, price, start):
        def visit(node,left,right):
            if right<=start or left>=self.n or self.minl[node]>price or self.maxh[node]<price: return None
            if right-left==1: return left
            mid=(left+right)//2
            found=visit(node*2,left,mid)
            return found if found is not None else visit(node*2+1,mid,right)
        return visit(1,0,self.size) if start<self.n else None

    def first_barrier(self, stop, target, direction, start):
        buy=direction=="BUY"
        def possible(node):
            return (self.minl[node]<=stop or self.maxh[node]>=target) if buy else (self.maxh[node]>=stop or self.minl[node]<=target)
        def visit(node,left,right):
            if right<=start or left>=self.n or not possible(node): return None
            if right-left==1: return left
            mid=(left+right)//2
            found=visit(node*2,left,mid)
            return found if found is not None else visit(node*2+1,mid,right)
        return visit(1,0,self.size) if start<self.n else None

def resolve_event(event, x, asset, entry_index=None, exit_index=None):
    """Correct side-of-market lifecycle for gold; BTC historical spread is unavailable."""
    i=event["signal_index"]; direction=event["direction"]
    if asset=="GOLD":
        bid_h=x.bid_High.to_numpy(float); bid_l=x.bid_Low.to_numpy(float)
        ask_h=x.ask_High.to_numpy(float); ask_l=x.ask_Low.to_numpy(float)
    else:
        bid_h=x.High.to_numpy(float); bid_l=x.Low.to_numpy(float)
        # No historical BTC ASK history in Binance OHLC klines. Mark execution as
        # unpriced; use midpoint lifecycle for classification, not a fake spread.
        ask_h=bid_h; ask_l=bid_l
    entry,sl,tp=event["entry"],event["sl"],event["tp"]
    entry_h,entry_l=(ask_h,ask_l) if direction=="BUY" else (bid_h,bid_l)
    exit_h,exit_l=(bid_h,bid_l) if direction=="BUY" else (ask_h,ask_l)
    if entry_index is None: entry_index=RangeTouchIndex(entry_h,entry_l)
    if exit_index is None: exit_index=RangeTouchIndex(exit_h,exit_l)
    activation=entry_index.first_touch(entry,i+1)
    if activation is None: return {"activation":None,"resolved":None,"entry_status":"CENSORED_NO_ENTRY","outcome":None}
    hit_sl=(exit_l[activation]<=sl) if direction=="BUY" else (exit_h[activation]>=sl)
    hit_tp=(exit_h[activation]>=tp) if direction=="BUY" else (exit_l[activation]<=tp)
    if hit_sl or hit_tp: return {"activation":activation,"resolved":activation,"entry_status":"ACTIVATED","outcome":"SL"}
    j=exit_index.first_barrier(sl,tp,direction,activation+1)
    if j is None: return {"activation":activation,"resolved":None,"entry_status":"ACTIVATED","outcome":"CENSORED_ACTIVE"}
    hit_sl=(exit_l[j]<=sl) if direction=="BUY" else (exit_h[j]>=sl)
    return {"activation":activation,"resolved":j,"entry_status":"ACTIVATED","outcome":"SL" if hit_sl else "TP"}


def fit_model(X,y):
    if len(X)<120 or y.nunique()!=2 or int(y.value_counts().min())<20:
        return None
    model=XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.03,subsample=.8,
        colsample_bytree=.8,min_child_weight=8,reg_alpha=.3,reg_lambda=3.0,
        objective="binary:logistic",eval_metric="logloss",tree_method="hist",random_state=42,n_jobs=1)
    model.fit(X,y.astype(int))
    return model


def calibrate(raw_p,y):
    """Platt scaling fitted only on the chronological calibration slice."""
    p=np.clip(np.asarray(raw_p,float),1e-5,1-1e-5)
    z=np.log(p/(1-p)).reshape(-1,1)
    if len(np.unique(y))<2 or len(y)<40: return None
    cal=LogisticRegression(C=1.0,solver="lbfgs")
    cal.fit(z,np.asarray(y,dtype=int))
    return cal


def score_binary(y,p,train_rate):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    base=np.full(len(y),float(train_rate))
    brier=float(brier_score_loss(y,p)); bb=float(brier_score_loss(y,base))
    return {"n":int(len(y)),"positive_rate":float(y.mean()),
      "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
      "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
      "brier":brier,"brier_skill":float(1-brier/bb) if bb>0 else None,
      "log_loss":float(log_loss(y,p,labels=[0,1])),
      "mean_probability":float(p.mean())}


def score_fold(y,p,train_rate,cost_r):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    base=np.full(len(y),float(train_rate))
    brier=float(brier_score_loss(y,p)); bb=float(brier_score_loss(y,base))
    threshold=(1.0+cost_r)/(1.0+RR)
    take=p>=threshold
    net=np.where(y==1,RR,-1.0)-cost_r
    return {"n":int(len(y)),"tp_rate":float(y.mean()),
      "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
      "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
      "brier":brier,"brier_skill":float(1-brier/bb) if bb>0 else None,
      "log_loss":float(log_loss(y,p,labels=[0,1])),
      "breakeven_threshold":threshold,"selected_n":int(take.sum()),
      "selected_tp_rate":float(y[take].mean()) if take.any() else None,
      "selected_net_r_per_trade":float(net[take].mean()) if take.any() else None}


def run_one(asset,tf,bars,folds,out):
    symbol="TVC:GOLD" if asset=="GOLD" else "BINANCE:BTCUSDT"
    raw=fetch_research_data(asset,tf,bars)
    if len(raw)>1: raw=raw.iloc[:-1].copy()
    x=market.add_features(raw).replace([np.inf,-np.inf],np.nan)
    # Keep neutral volume only for the production scoring formula; do not train on
    # a fabricated constant Gold volume feature.
    if asset=="GOLD" and x["vol_ratio"].isna().all(): x["vol_ratio"]=np.nan
    x=enrich_context(symbol,tf,x)
    if asset=="GOLD":
        # decision scoring treats missing volume as neutral; the model excludes it.
        x["vol_ratio"]=np.nan
    else:
        x["vol_ratio"]=x["vol_ratio"].fillna(1.0)
    events=make_events(x,raw,asset,tf)
    if not events: raise RuntimeError(f"No candidate events for {asset} {tf}")
    if asset=="GOLD":
        buy_entry_hi,buy_entry_lo=x.ask_High.to_numpy(float),x.ask_Low.to_numpy(float)
        buy_exit_hi,buy_exit_lo=x.bid_High.to_numpy(float),x.bid_Low.to_numpy(float)
        sell_entry_hi,sell_entry_lo=x.bid_High.to_numpy(float),x.bid_Low.to_numpy(float)
        sell_exit_hi,sell_exit_lo=x.ask_High.to_numpy(float),x.ask_Low.to_numpy(float)
    else:
        buy_entry_hi,buy_entry_lo=x.High.to_numpy(float),x.Low.to_numpy(float)
        buy_exit_hi,buy_exit_lo=buy_entry_hi,buy_entry_lo
        sell_entry_hi,sell_entry_lo=buy_entry_hi,buy_entry_lo
        sell_exit_hi,sell_exit_lo=buy_exit_hi,buy_exit_lo
    buy_entry_index=RangeTouchIndex(buy_entry_hi,buy_entry_lo)
    buy_exit_index=RangeTouchIndex(buy_exit_hi,buy_exit_lo)
    sell_entry_index=RangeTouchIndex(sell_entry_hi,sell_entry_lo)
    sell_exit_index=RangeTouchIndex(sell_exit_hi,sell_exit_lo)
    resolved=[]
    for e in events:
        if e["direction"]=="BUY":
            life=resolve_event(e,x,asset,buy_entry_index,buy_exit_index); eindex=buy_entry_index
        else:
            life=resolve_event(e,x,asset,sell_entry_index,sell_exit_index); eindex=sell_entry_index
        touch=eindex.first_touch(e["entry"],e["signal_index"]+1)
        for horizon in (48,96,192):
            if touch is not None and touch<=e["signal_index"]+horizon: life["entry_within_"+str(horizon)]=1
            elif e["signal_index"]+horizon<len(x): life["entry_within_"+str(horizon)]=0
            else: life["entry_within_"+str(horizon)]=None
        resolved.append({**e,**life})
    df=pd.DataFrame(resolved)
    df["event_id"]=df.asset+"|"+df.timeframe+"|"+df.signal_index.astype(str)+"|"+df.direction
    # Only TP/SL-resolved events train the conditional second-stage classifier.
    matured=df[df.outcome.isin(["TP","SL"])].copy()
    if len(matured)<200: raise RuntimeError(f"Too few matured TP/SL events: {len(matured)}")
    feat_names=list(df.iloc[0].features.keys())
    Xevents=pd.DataFrame(df.features.tolist(),index=df.index)[feat_names].replace([np.inf,-np.inf],np.nan)
    Xfull=Xevents.loc[matured.index]
    # Do not impute using the full history: XGBoost handles NaNs natively.
    # This avoids leaking future feature distributions into earlier folds.
    base_names=[f for f in BASE_FEATURES if f in Xevents.columns and not (asset=="GOLD" and f=="vol_ratio")]+["direction"]
    repair_extras=[f for f in ("taker_buy_ratio","trade_count_log","quote_volume_log","spread_atr") if f in Xevents.columns]
    feature_sets={"production_feature_baseline":base_names,
                  "repaired_market_features":base_names+repair_extras}
    y=(matured.outcome=="TP").astype(int)
    # Time folds are defined by candle positions, not row order. Labels are
    # eligible for training only if the exit occurred before the fold starts.
    first=int(len(x)*.50); block=(len(x)-first)//folds
    if block<100: raise RuntimeError("Test fold too short")
    fold_rows=[]; pred_rows=[]
    for k in range(folds):
        start=first+k*block; end=first+(k+1)*block if k<folds-1 else len(x)
        train=matured[(matured.signal_index<start)&(matured.resolved<start)]
        test=matured[(matured.signal_index>=start)&(matured.signal_index<end)]
        if len(train)<200 or len(test)<30: continue
        # Stage 1: probability of Entry activation within a declared horizon.
        # A miss after 48/96 bars is a horizon-specific negative, not a permanent
        # no-entry claim; incomplete windows remain censored and are excluded.
        for horizon in (48,96):
            label_col="entry_within_"+str(horizon)
            eligible=df[df[label_col].notna()].copy()
            train_entry=eligible[(eligible.signal_index<start)&
                                 ((eligible.signal_index+horizon)<start)]
            test_entry=eligible[(eligible.signal_index>=start)&(eligible.signal_index<end)]
            if len(train_entry)<200 or len(test_entry)<30: continue
            cut_entry=int(len(train_entry)*.80)
            tr_entry=train_entry.iloc[:cut_entry]; cal_entry=train_entry.iloc[cut_entry:]
            if len(tr_entry)<120 or len(cal_entry)<40: continue
            for entry_model_name,entry_feature_names in feature_sets.items():
                Xe=Xevents[entry_feature_names]
                me=fit_model(Xe.loc[tr_entry.index],tr_entry[label_col].astype(int))
                if me is None: continue
                pc=me.predict_proba(Xe.loc[cal_entry.index])[:,1]
                ce=calibrate(pc,cal_entry[label_col].astype(int))
                raw_p=me.predict_proba(Xe.loc[test_entry.index])[:,1]
                clipped=np.clip(raw_p,1e-5,1-1e-5)
                cal_p=ce.predict_proba(np.log(clipped/(1-clipped)).reshape(-1,1))[:,1] if ce else raw_p
                for calibration_name,probabilities in (("raw",raw_p),("platt",cal_p)):
                    fold_rows.append({"asset":asset,"timeframe":tf,"fold":k+1,
                        "model":entry_model_name,"task":"entry_within_"+str(horizon),
                        "calibration":calibration_name,"feature_count":len(entry_feature_names),
                        "train_n":len(tr_entry),"calibration_n":len(cal_entry),
                        "test_n":len(test_entry),"cost_r":None,
                        **score_binary(test_entry[label_col].astype(int),
                                       probabilities,float(tr_entry[label_col].mean()))})
                for eid,truth,pr,pcal in zip(test_entry.event_id,test_entry[label_col],raw_p,cal_p):
                    pred_rows.append({"task":"entry_within_"+str(horizon),"event_id":eid,
                        "asset":asset,"timeframe":tf,"fold":k+1,"model":entry_model_name,
                        "truth":int(truth),"probability_raw":float(pr),
                        "probability_calibrated":float(pcal)})
        # Stage 2: conditional TP-vs-SL after Entry activation.
        # Chronological train/calibration split. Calibration never sees OOS test.
        cut=int(len(train)*.80)
        tr=train.iloc[:cut]; cal=train.iloc[cut:]
        if len(tr)<120 or len(cal)<40: continue
        for model_name,feature_names in feature_sets.items():
            Xset=Xfull[feature_names]
            Xi=Xset.loc[tr.index]; Xc=Xset.loc[cal.index]; Xt=Xset.loc[test.index]
            model=fit_model(Xi,tr.outcome.eq("TP").astype(int))
            if model is None: continue
            pc=model.predict_proba(Xc)[:,1]
            calibrator=calibrate(pc,cal.outcome.eq("TP").astype(int))
            raw_test=model.predict_proba(Xt)[:,1]
            clipped=np.clip(raw_test,1e-5,1-1e-5)
            calibrated=calibrator.predict_proba(np.log(clipped/(1-clipped)).reshape(-1,1))[:,1] if calibrator else raw_test
            for calibration_name,probabilities in (("raw",raw_test),("platt",calibrated)):
                for cost in (0.0,0.10,0.20):
                    metrics=score_fold(test.outcome.eq("TP").astype(int),probabilities,
                                       float(tr.outcome.eq("TP").mean()),cost)
                    fold_rows.append({"asset":asset,"timeframe":tf,"fold":k+1,
                                      "model":model_name,"calibration":calibration_name,
                                      "feature_count":len(feature_names),
                                      "train_n":len(tr),"calibration_n":len(cal),"test_n":len(test),
                                      "cost_r":cost,**metrics})
            for eid,pr,pcal,outcome in zip(test.event_id,raw_test,calibrated,test.outcome):
                pred_rows.append({"task":"tp_vs_sl","event_id":eid,"asset":asset,"timeframe":tf,"fold":k+1,
                                  "model":model_name,"outcome":outcome,"probability_raw":float(pr),
                                  "probability_calibrated":float(pcal)})
    audit={"asset":asset,"timeframe":tf,"bars":len(x),"candidate_events":len(df),
      "matured_tp_sl":len(matured),"censored_no_entry":int((df.entry_status=="CENSORED_NO_ENTRY").sum()),
      "censored_active":int((df.outcome=="CENSORED_ACTIVE").sum()),
      "entry_within_48_observed":int(df.entry_within_48.notna().sum()),
      "entry_within_48_positive":int((df.entry_within_48==1).sum()),
      "entry_within_96_observed":int(df.entry_within_96.notna().sum()),
      "entry_within_96_positive":int((df.entry_within_96==1).sum()),
      "entry_within_192_observed":int(df.entry_within_192.notna().sum()),
      "entry_within_192_positive":int((df.entry_within_192==1).sum()),
      "tp":int((df.outcome=="TP").sum()),"sl":int((df.outcome=="SL").sum()),
      "feature_names":feat_names,"market_source":raw.attrs.get("market_data_source",raw.attrs.get("market_data_source","unknown")),
      "volume_semantics":raw.attrs.get("volume_semantics","provider volume"),
      "spread_available":bool(asset=="GOLD"),
      "btc_execution_warning":"Historical BTC best bid/ask is not present in Binance OHLC klines; BTC labels are midpoint/spot-only and require spread sensitivity before any execution claim." if asset=="BTC" else None,
      "gold_execution_rule":"BUY entry ASK / exits BID; SELL entry BID / exits ASK" if asset=="GOLD" else None,
      "training_rule":"candidate events use production technical score and higher-timeframe filters with neutral AI probability; TP/SL model is conditional on actual entry activation; only outcomes resolved before fold start enter training",
      "calibration_rule":"Platt calibration uses the last chronological 20% of the training cohort; OOS test is never used for calibration or threshold selection",
      "database_access":False,"production_write_access":False,"broker_access":False}
    return fold_rows,pred_rows,audit


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bars",type=int,default=20000); p.add_argument("--folds",type=int,default=5)
    p.add_argument("--assets",nargs="+",choices=["BTC","GOLD"],default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=list(TFS),default=list(TFS))
    p.add_argument("--out",default="research_output_root_cause_repair")
    a=p.parse_args()
    if a.bars<5000 or a.folds<2: p.error("require --bars >= 5000 and --folds >= 2")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; preds=[]; audits=[]; errors=[]
    for asset in a.assets:
        for tf in a.timeframes:
            try:
                r,pr,au=run_one(asset,tf,a.bars,a.folds,out); rows+=r; preds+=pr; audits.append(au)
                print(f"{asset} {tf}: candidates={au['candidate_events']} resolved={au['matured_tp_sl']} OOS folds={sum(z['asset']==asset and z['timeframe']==tf for z in rows)}",flush=True)
            except Exception as exc:
                errors.append({"asset":asset,"timeframe":tf,"error":f"{type(exc).__name__}: {exc}"})
                print(f"ERROR {asset} {tf}: {type(exc).__name__}: {exc}",flush=True)
    pd.DataFrame(rows).to_csv(out/"fold_metrics.csv",index=False)
    pd.DataFrame(preds).to_csv(out/"oos_predictions.csv",index=False)
    pd.DataFrame(audits).to_json(out/"data_audit.json",orient="records",indent=2)
    summary={"folds":a.folds,"bars_requested":a.bars,"audits":audits,"errors":errors,
             "metrics_rows":len(rows),"prediction_rows":len(preds),
             "production_modified":False,"database_written":False}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    if not rows or errors: raise SystemExit(1)


if __name__=="__main__":
    main()
