#!/usr/bin/env python3
"""Read-only, isolated chronological XGBoost walk-forward research runner."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from datetime import datetime, timezone
import sys

# Make repository-root modules (config.py, market.py, ai_engine.py) importable
# when this file is executed directly from its nested research directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, accuracy_score, balanced_accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import PredefinedSplit
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from config import BTC_DATA_SYMBOL, GOLD_DATA_SYMBOL, RR, DIVISOR, SL_ATR_MULT, SIGNAL_LABEL_HORIZON_BARS
from market import fetch, add_features
from ai_engine import FEATURES, _label_direction

TF=("5m","15m","1h")
DIRS=((1,"BUY"),(0,"SELL"))
HORIZON={"5m":36,"15m":24,"1h":18}
FULL=list(FEATURES)
NO_DIRECTION=[f for f in FULL if f != "direction"]
LEAN=[f for f in FULL if f not in {"ema9","ema20","ema50","ema200","macd_hist"}]
# Prespecified feature ablations: each removes one coherent information family.
FEATURE_SETS={
    "production_full": FULL,
    "research_lean": LEAN,
    "no_context": [f for f in FULL if not f.startswith(("ctx15_","ctx1h_"))],
    "no_candle_shape": [f for f in FULL if f not in {"body","upper_wick","lower_wick"}],
    "no_volatility": [f for f in FULL if f not in {"atr_pct","atr_rank"}],
    "no_volume": [f for f in FULL if f != "vol_ratio"],
    "no_momentum_macd": [f for f in FULL if f not in {"ret1","ret3","ret6","macd","macd_signal","macd_hist"}],
}
PARAMS=dict(n_estimators=350,max_depth=4,learning_rate=.035,subsample=.85,colsample_bytree=.85,min_child_weight=6,reg_alpha=.15,reg_lambda=2.0,objective="binary:logistic",eval_metric="logloss",tree_method="hist",random_state=42,n_jobs=1)

def horizon_for(tf):
    return max(HORIZON[tf],max(1,int(SIGNAL_LABEL_HORIZON_BARS)))

def contexts(symbol, tf, frame):
    x=frame.copy().sort_index()
    needed={"5m":("15m","1h"),"15m":("1h",),"1h":()}[tf]
    for htf,prefix in (("15m","ctx15"),("1h","ctx1h")):
        if htf not in needed:
            x[prefix+"_trend"]=0.0; x[prefix+"_rsi"]=50.0
            x[prefix+"_macd_hist"]=0.0; x[prefix+"_dist_ema20"]=0.0
            continue
        hraw=fetch(symbol,htf)
        if len(hraw)>1: hraw=hraw.iloc[:-1].copy()
        h=add_features(hraw).dropna()
        trend=np.where((h.ema20>h.ema50)&(h.ema50>h.ema200),1,np.where((h.ema20<h.ema50)&(h.ema50<h.ema200),-1,0))
        h[prefix+"_trend"]=trend; h[prefix+"_rsi"]=h.rsi
        h[prefix+"_macd_hist"]=h.macd_hist; h[prefix+"_dist_ema20"]=h.dist_ema20
        h=h[[prefix+"_trend",prefix+"_rsi",prefix+"_macd_hist",prefix+"_dist_ema20"]]
        h.index=h.index+pd.Timedelta({"15m":"15min","1h":"1h"}[htf])
        x=pd.merge_asof(x.sort_index(),h.sort_index(),left_index=True,right_index=True,direction="backward")
    return x

def labels_for(x,tf):
    h=horizon_for(tf)
    return {d:_label_direction(x,d,h,rr=RR,divisor=DIVISOR,sl_atr_mult=SL_ATR_MULT,strategy="baseline",timeframe=tf) for d,_ in DIRS}

def nonoverlap(frame, gap):
    """Greedy chronological selection per direction; avoid duplicate-index lookup."""
    if frame is None or frame.empty:
        return frame
    unique_times = sorted(pd.Timestamp(t) for t in frame.index.unique())
    positions = {t: i for i, t in enumerate(unique_times)}
    selected = set()
    for direction, _ in DIRS:
        part = frame[frame["direction"] == direction].sort_index(kind="stable")
        last = -10**12
        for ts in part.index:
            pos = positions[pd.Timestamp(ts)]
            if pos >= last + gap:
                selected.add((pd.Timestamp(ts), direction))
                last = pos
    mask = [(pd.Timestamp(ts), int(d)) in selected for ts, d in zip(frame.index, frame["direction"])]
    return frame.loc[mask].sort_index(kind="stable")

def make_training(history, labels, gap, deduplicate=True):
    base=history[FEATURES[:-1]]
    valid=base.notna().all(axis=1)
    parts=[]
    for d,_ in DIRS:
        mask=valid & labels[d].notna()
        if mask.any():
            z=base.loc[mask].copy(); z["direction"]=d
            z["_target"]=labels[d].loc[mask].astype(int).values; parts.append(z)
    frame=pd.concat(parts).sort_index(kind="stable") if parts else None
    return (nonoverlap(frame,gap) if deduplicate else frame) if frame is not None else None

def fit(frame, features, algorithm="xgb", gap=48, direction=None):
    if frame is None or frame.empty: return None,"no_training_rows"
    fit_frame=frame
    if algorithm == "xgb_directional":
        if direction is None: return None,"direction_required"
        fit_frame=frame[frame["direction"]==direction].copy()
        features=[f for f in features if f!="direction"]
    min_rows=150 if algorithm=="xgb_directional" else 200
    if len(fit_frame)<min_rows or fit_frame["_target"].nunique()!=2:
        return None,"insufficient_rows_or_single_class"
    counts=fit_frame["_target"].value_counts()
    if int(counts.min())<30: return None,"insufficient_class_count:"+str(int(counts.min()))
    if algorithm == "hist_gradient_boosting":
        model=HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=15,
            l2_regularization=2.0,random_state=42)
        model.fit(fit_frame[features],fit_frame["_target"])
    elif algorithm == "xgb_balanced":
        scale=float(counts.get(0,0)/max(1,counts.get(1,0)))
        model=XGBClassifier(**{**PARAMS,"scale_pos_weight":scale})
        model.fit(fit_frame[features],fit_frame["_target"])
    elif algorithm == "xgb_platt":
        # Chronological inner calibration split; leave a full label horizon unused
        # between base-model training and calibration to reduce overlap leakage.
        unique_times=sorted(pd.Timestamp(t) for t in fit_frame.index.unique())
        split_pos=int(len(unique_times)*0.80)
        train_end_pos=split_pos-max(1,int(gap))
        if train_end_pos<1 or split_pos>=len(unique_times):
            return None,"insufficient_times_for_chronological_calibration"
        train_cutoff=unique_times[train_end_pos]
        calibration_start=unique_times[split_pos]
        selected=(fit_frame.index<train_cutoff)|(fit_frame.index>=calibration_start)
        calibration_frame=fit_frame.loc[selected].copy()
        fold=np.where(calibration_frame.index>=calibration_start,0,-1)
        base_rows=calibration_frame.loc[fold==-1]
        calibration_rows=calibration_frame.loc[fold==0]
        if len(base_rows)<200 or len(calibration_rows)<60:
            return None,"insufficient_rows_for_chronological_calibration"
        calibration_counts=calibration_rows["_target"].value_counts()
        if calibration_rows["_target"].nunique()!=2 or int(calibration_counts.min())<20:
            return None,"insufficient_class_count_in_calibration_window"
        cv=PredefinedSplit(test_fold=fold)
        model=CalibratedClassifierCV(
            estimator=XGBClassifier(**PARAMS),method="sigmoid",cv=cv,ensemble=True
        )
        model.fit(calibration_frame[features],calibration_frame["_target"])
    else:
        model=XGBClassifier(**PARAMS)
        model.fit(fit_frame[features],fit_frame["_target"])
    return model,None

def metrics(y,p,baseline_rate):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    if not len(y): return {"n":0}
    base=float(np.clip(baseline_rate,1e-7,1-1e-7)); b=float(brier_score_loss(y,p)); bb=float(brier_score_loss(y,np.full(len(y),base)))
    both=len(np.unique(y))==2; pred=(p>=.5).astype(int)
    return {"n":int(len(y)),"tp":int(y.sum()),"sl":int(len(y)-y.sum()),"tp_rate":float(y.mean()),
      "auc":float(roc_auc_score(y,p)) if both else None,
      "pr_auc":float(average_precision_score(y,p)) if both else None,
      "brier":b,"baseline_brier":bb,"baseline_train_rate":base,"brier_skill":float(1-b/bb) if bb>0 else None,
      "log_loss":float(log_loss(y,p,labels=[0,1])),"accuracy":float(accuracy_score(y,pred)),
      "balanced_accuracy":float(balanced_accuracy_score(y,pred)) if both else None,
      "mean_probability":float(p.mean())}

def permutation_rows(model, xt, truth, features, base_probability, asset, tf, fold, direction, model_name, repeats=5):
    """Held-out permutation importance; positive delta means the feature helps."""
    rng=np.random.default_rng(20261220 + fold)
    base_auc=float(roc_auc_score(truth,base_probability)) if len(np.unique(truth))==2 else None
    base_brier=float(brier_score_loss(truth,base_probability))
    rows=[]
    for feature in features:
        if feature == "direction":
            continue  # constant within this directional test cohort
        auc_deltas=[]; brier_deltas=[]
        original=xt[feature].to_numpy(copy=True)
        for _ in range(repeats):
            permuted=xt.copy()
            permuted[feature]=rng.permutation(original)
            p=model.predict_proba(permuted[features])[:,1]
            if base_auc is not None:
                auc_deltas.append(base_auc-float(roc_auc_score(truth,p)))
            brier_deltas.append(float(brier_score_loss(truth,p))-base_brier)
        rows.append({
            "asset":asset,"timeframe":tf,"fold":fold,"direction":direction,
            "model":model_name,"feature":feature,"repeats":repeats,
            "delta_auc_mean":float(np.mean(auc_deltas)) if auc_deltas else None,
            "delta_brier_mean":float(np.mean(brier_deltas)),
            "base_auc":base_auc,"base_brier":base_brier,"test_n":int(len(truth))
        })
    return rows

def run(asset,symbol,tf,bars,folds,min_train):
    print(f"\n[{asset} {tf}] fetching {bars} candles",flush=True)
    raw=fetch(symbol,tf,period=bars); source=raw.attrs.get("market_data_source","unknown"); warning=raw.attrs.get("market_data_warning","")
    if len(raw)>1: raw=raw.iloc[:-1].copy()
    x=contexts(symbol,tf,add_features(raw)).replace([np.inf,-np.inf],np.nan)
    yall=labels_for(x,tf); n=len(x); gap=horizon_for(tf)
    if n<min_train+folds*100: raise RuntimeError(f"Only {n} completed bars; insufficient for requested folds")
    first=max(min_train,int(n*.50)); block=(n-first)//folds
    if block<100: raise RuntimeError(f"Test block too small: {block}")
    rows=[]; permutation=[]
    for k in range(folds):
        start=first+k*block; end=first+(k+1)*block if k<folds-1 else n
        hist=x.iloc[:start].copy()
        history_labels=labels_for(hist,tf)
        train=make_training(hist,history_labels,gap,deduplicate=True)
        train_all=make_training(hist,history_labels,gap,deduplicate=False)
        test=x.iloc[start:end]; valid=test[FEATURES[:-1]].notna().all(axis=1)
        for d,dname in DIRS:
            yt=yall[d].reindex(test.index)
            # Require the full label observation horizon to finish inside this test fold.
            positions=x.index.get_indexer(test.index)
            within_fold=pd.Series((positions+gap)<end,index=test.index)
            mask=valid & yt.notna() & within_fold
            if not mask.any(): continue
            candidates=test.loc[mask,FEATURES[:-1]].copy()
            candidates["direction"]=d
            candidates["_target"]=yt.loc[mask].astype(int).values
            candidates=nonoverlap(candidates,gap)
            if candidates.empty: continue
            xt=candidates[FEATURES[:-1]].copy(); xt["direction"]=d
            truth=candidates["_target"].to_numpy(dtype=int)
            experiments=[(name,features,"xgb",train) for name,features in FEATURE_SETS.items()]
            experiments.extend([
                ("hist_gradient_boosting_full",FULL,"hist_gradient_boosting",train),
                ("xgb_balanced",FULL,"xgb_balanced",train),
                ("xgb_platt",FULL,"xgb_platt",train),
                ("directional_xgb",NO_DIRECTION,"xgb_directional",train),
                ("production_all_samples_full",FULL,"xgb",train_all),
            ])
            for name,features,algorithm,fit_train in experiments:
                model,error=fit(fit_train,features,algorithm,gap=gap,direction=d)
                if error:
                    rows.append({"asset":asset,"timeframe":tf,"fold":k+1,"direction":dname,"model":name,"error":error,"train_rows":len(fit_train) if fit_train is not None else 0})
                    continue
                train_direction=fit_train[fit_train["direction"]==d] if fit_train is not None else pd.DataFrame()
                if train_direction.empty:
                    rows.append({"asset":asset,"timeframe":tf,"fold":k+1,"direction":dname,"model":name,"error":"no_directional_training_rows","train_rows":len(fit_train) if fit_train is not None else 0})
                    continue
                baseline_rate=float(train_direction["_target"].mean())
                p=model.predict_proba(xt[features])[:,1]; m=metrics(truth,p,baseline_rate)
                if name in ("production_full","research_lean"):
                    permutation.extend(permutation_rows(model,xt[features],truth,features,p,asset,tf,k+1,dname,name,repeats=5))
                rows.append({"asset":asset,"timeframe":tf,"fold":k+1,"direction":dname,"model":name,"train_rows":len(fit_train),"test_start":str(xt.index[0]),"test_end":str(xt.index[-1]),**m})
                print(f" fold={k+1} {dname} {name} n={m['n']} AUC={m['auc']} BrierSkill={m['brier_skill']}",flush=True)
    manifest={"asset":asset,"symbol":symbol,"timeframe":tf,"requested_bars":bars,"completed_bars":n,
      "first_utc":x.index[0].isoformat(),"last_utc":x.index[-1].isoformat(),"source":source,
      "source_warning":warning,"folds":folds,"test_block_bars":block,"nonoverlap_gap_bars":gap}
    return rows,permutation,manifest

def summarize(rows):
    valid=[r for r in rows if "error" not in r]; out=[]
    keys=sorted({(r["asset"],r["timeframe"],r["direction"],r["model"]) for r in valid})
    for key in keys:
        g=[r for r in valid if (r["asset"],r["timeframe"],r["direction"],r["model"])==key]
        total=sum(r["n"] for r in g); row=dict(zip(("asset","timeframe","direction","model"),key))
        row.update(folds_scored=len(g),n=total,tp=sum(r["tp"] for r in g),sl=sum(r["sl"] for r in g))
        row["tp_rate"]=row["tp"]/total if total else None
        for metric in ("auc","pr_auc","brier","baseline_brier","baseline_train_rate","brier_skill","log_loss","accuracy","balanced_accuracy","mean_probability"):
            vals=[(r[metric],r["n"]) for r in g if r.get(metric) is not None]
            row[metric]=sum(v*w for v,w in vals)/sum(w for _,w in vals) if vals else None
        out.append(row)
    return out

def main():
    p=argparse.ArgumentParser(description="Isolated BTC/Gold XGBoost walk-forward benchmark")
    p.add_argument("--bars",type=int,default=20000); p.add_argument("--folds",type=int,default=5)
    p.add_argument("--min-train-bars",type=int,default=8000)
    p.add_argument("--assets",nargs="+",choices=("BTC","GOLD"),default=["BTC","GOLD"])
    p.add_argument("--timeframes",nargs="+",choices=TF,default=list(TF))
    p.add_argument("--out",default="research_output"); a=p.parse_args()
    if a.bars<10000 or a.folds<2: p.error("--bars >=10000 and --folds >=2 required")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    symbols={"BTC":BTC_DATA_SYMBOL,"GOLD":GOLD_DATA_SYMBOL}; rows=[]; permutation=[]; manifests=[]; errors=[]
    for asset in a.assets:
        for tf in a.timeframes:
            try:
                r,pi,m=run(asset,symbols[asset],tf,a.bars,a.folds,a.min_train_bars); rows+=r; permutation+=pi; manifests.append(m)
            except Exception as exc:
                errors.append({"asset":asset,"timeframe":tf,"error":f"{type(exc).__name__}: {exc}"})
                print(f"ERROR {asset} {tf}: {type(exc).__name__}: {exc}",flush=True)
    summary=summarize(rows)
    manifest={"run_utc":datetime.now(timezone.utc).isoformat(),"method":"expanding chronological walk-forward",
      "train_cutoff":"strictly before each test block; unresolved future-label horizon excluded automatically",
      "test_blocks":"contiguous and non-overlapping; samples within each direction are greedily spaced by the label horizon",
      "labels":"production baseline entry/SL/TP geometry; unresolved rows excluded; ambiguous same-candle outcome is conservative SL",
      "models":{"production_full":"production XGBoost hyperparameters and all production features",
        "research_lean":"same XGBoost/labels excluding raw EMA levels and MACD histogram",
        "no_context":"XGBoost with ctx15/ctx1h features removed",
        "no_candle_shape":"XGBoost with body and wick features removed",
        "no_volatility":"XGBoost with ATR pct/rank features removed",
        "no_volume":"XGBoost with vol_ratio removed; important for Gold because its volume field is a constant proxy",
        "no_momentum_macd":"XGBoost with returns and MACD-family features removed",
        "hist_gradient_boosting_full":"scikit-learn HistGradientBoosting with full production feature set; alternative algorithm benchmark",
        "xgb_balanced":"XGBoost with scale_pos_weight computed only from each fold's training labels",
        "xgb_platt":"XGBoost with sigmoid probability calibration fitted on a later chronological calibration slice separated by the label horizon",
        "directional_xgb":"Separate XGBoost fit for BUY and SELL using the same fold but without a direction feature",
        "production_all_samples_full":"XGBoost with production features and hyperparameters trained on every eligible labeled row, matching production training sample inclusion without research non-overlap thinning"},
      "ablation_design":"Feature-family ablations use identical chronological folds, labels, and candidate rows. Additional diagnostics compare class weighting, chronological Platt calibration, separate directional models, and production-style training on all eligible overlapping rows versus research training with non-overlap thinning. Calibration data is later than base-model training and separated by a label-horizon purge. No tuning on test folds.",
      "permutation_importance":"For production_full and research_lean only, each held-out fold/direction independently shuffles each non-constant feature 5 times; delta_auc=baseline AUC minus permuted AUC, delta_brier=permuted Brier minus baseline Brier. Positive values indicate useful held-out contribution; negative values suggest noise or harmful reliance. Correlated features can mask one another.",
      "limitations":"OHLC simulations, not broker fills; no spread/slippage/fees; AUC is ranking, Brier skill measures calibration vs constant base rate; permutation importance is fold-specific and correlational, not causal.",
      "database_access":False,"bot_write_access":False,"data":manifests,"errors":errors}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    pd.DataFrame(rows).to_csv(out/"fold_metrics.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(permutation).to_csv(out/"permutation_importance.csv",index=False)
    print("\nSUMMARY\n",pd.DataFrame(summary).to_string(index=False) if summary else "No scored folds.")
    print("Output:",out.resolve(),"Errors:",len(errors))
    if errors: raise SystemExit(2)

if __name__=="__main__": main()
