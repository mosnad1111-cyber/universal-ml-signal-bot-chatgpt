"""Post-run OOS diagnostics: direction splits, entry horizons, timeframe and matched-event checks."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

MODELS=("production_feature_baseline","repaired_market_features")
RR=2.0

def _metrics(g, calibration, cost=None):
    y=g["truth"].astype(int).to_numpy()
    p=np.clip(g[f"probability_{calibration}"].astype(float).to_numpy(),1e-6,1-1e-6)
    train_rate=np.clip(g["training_rate"].astype(float).to_numpy(),1e-6,1-1e-6)
    base=np.full(len(y),float(np.mean(train_rate)))
    bs=float(brier_score_loss(y,p))
    base_bs=float(brier_score_loss(y,base))
    result={"n":len(y),"positive_rate":float(y.mean()),
            "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
            "brier":bs,"brier_skill":float(1-bs/base_bs) if base_bs>0 else None,
            "log_loss":float(log_loss(y,p,labels=[0,1])),
            "mean_probability":float(p.mean())}
    if cost is not None:
        threshold=(1.0+cost)/(1.0+RR)
        take=p>=threshold
        net=np.where(y==1,RR,-1.0)-cost
        result.update({"cost_r":cost,"break_even_threshold":threshold,
            "selected_n":int(take.sum()),
            "selected_positive_rate":float(y[take].mean()) if take.any() else None,
            "selected_net_r_per_trade":float(net[take].mean()) if take.any() else None,
            "selected_total_net_r":float(net[take].sum()) if take.any() else 0.0})
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="research_output_root_cause_repair")
    a=p.parse_args()
    root=Path(a.input)
    pred=pd.read_csv(root/"oos_predictions.csv")
    if pred.empty: raise SystemExit("OOS prediction file is empty")
    parts=pred.event_id.astype(str).str.split(r"\|",regex=True,expand=True)
    if parts.shape[1]<4: raise SystemExit("Unexpected event_id format")
    pred["direction"]=parts[3]
    if "truth" not in pred.columns:
        pred["truth"]=np.nan
    # Stage-2 predictions persist the resolved class as outcome ("TP"/"SL").
    # Reconstruct the binary truth explicitly; Stage-1 rows already carry 0/1 truth.
    tp_mask=pred.task.eq("tp_vs_sl")
    if pred.loc[tp_mask,"outcome"].isna().any():
        raise SystemExit("TP/SL predictions contain missing outcomes")
    pred.loc[tp_mask,"truth"]=pred.loc[tp_mask,"outcome"].eq("TP").astype(int)
    pred["truth"]=pd.to_numeric(pred.truth,errors="coerce")
    pred["training_rate"]=pd.to_numeric(pred.training_rate,errors="coerce")
    if pred.training_rate.isna().any(): raise SystemExit("Missing fold training rates in OOS predictions")
    rows=[]
    for (task,asset,tf,direction,fold,model),g in pred.groupby(["task","asset","timeframe","direction","fold","model"]):
        for cal in ("raw","calibrated"):
            rows.append({"task":task,"asset":asset,"timeframe":tf,"direction":direction,
                         "fold":int(fold),"model":model,"calibration":cal,
                         **_metrics(g,cal,0.0 if task=="tp_vs_sl" else None)})
            if task=="tp_vs_sl":
                for cost in (0.10,0.20):
                    rows.append({"task":task,"asset":asset,"timeframe":tf,"direction":direction,
                         "fold":int(fold),"model":model,"calibration":cal,
                         **_metrics(g,cal,cost)})
    fold_metrics=pd.DataFrame(rows)
    fold_metrics.to_csv(root/"direction_fold_metrics.csv",index=False)
    pooled=[]
    for (task,asset,tf,direction,model),g in pred.groupby(["task","asset","timeframe","direction","model"]):
        for cal in ("raw","calibrated"):
            pooled.append({"task":task,"asset":asset,"timeframe":tf,"direction":direction,
                           "model":model,"calibration":cal,**_metrics(g,cal,0.0 if task=="tp_vs_sl" else None)})
            if task=="tp_vs_sl":
                for cost in (0.10,0.20):
                    pooled.append({"task":task,"asset":asset,"timeframe":tf,"direction":direction,
                           "model":model,"calibration":cal,**_metrics(g,cal,cost)})
    pd.DataFrame(pooled).to_csv(root/"direction_metrics.csv",index=False)
    # Pooled timeframe comparison, separately for each asset, direction, task and model.
    tf_rows=[]
    for (task,asset,direction,model),g in pred.groupby(["task","asset","direction","model"]):
        for cal in ("raw","calibrated"):
            tf_rows.append({"task":task,"asset":asset,"direction":direction,"model":model,
                            "calibration":cal,"timeframes_included":"|".join(sorted(g.timeframe.unique())),
                            **_metrics(g,cal,0.0 if task=="tp_vs_sl" else None)})
            if task=="tp_vs_sl":
                for cost in (0.10,0.20):
                    tf_rows.append({"task":task,"asset":asset,"direction":direction,"model":model,
                            "calibration":cal,"timeframes_included":"|".join(sorted(g.timeframe.unique())),
                            **_metrics(g,cal,cost)})
    pd.DataFrame(tf_rows).to_csv(root/"timeframe_pooled_metrics.csv",index=False)
    # Both feature sets must score exactly the same event IDs within each task/fold/asset/TF.
    keys=["task","asset","timeframe","fold"]
    audits=[]
    for key,g in pred.groupby(keys):
        left=set(g.loc[g.model.eq(MODELS[0]),"event_id"])
        right=set(g.loc[g.model.eq(MODELS[1]),"event_id"])
        audits.append({"task":key[0],"asset":key[1],"timeframe":key[2],"fold":int(key[3]),
                       "baseline_events":len(left),"repaired_events":len(right),
                       "intersection":len(left&right),"only_baseline":len(left-right),
                       "only_repaired":len(right-left),"matched":left==right})
    match={"groups":audits,"all_groups_matched":all(x["matched"] for x in audits),
           "prediction_rows":len(pred),"event_rows_unique_per_model_task_fold":
           int(pred.groupby(["task","asset","timeframe","fold","model","event_id"]).size().max())==1}
    (root/"model_match_audit.json").write_text(json.dumps(match,indent=2))
    diagnostics={
      "direction_counts":pred.groupby(["task","asset","timeframe","direction","model"]).size().reset_index(name="n").to_dict("records"),
      "entry_task_horizons":sorted(pred.loc[pred.task.str.startswith("entry_within_"),"task"].unique().tolist()),
      "tp_sl_prediction_rows":int(pred.task.eq("tp_vs_sl").sum()),
      "entry_prediction_rows":int(pred.task.str.startswith("entry_within_").sum()),
      "all_model_comparisons_matched":match["all_groups_matched"],
      "production_modified":False,"database_written":False,
      "interpretation_note":"OOS metrics are research diagnostics only. Timeframe pooled rows combine distinct timeframe-specific candidate events and are not same-signal timeframe ablations. BTC execution costs remain unknown without historical bid/ask."
    }
    (root/"research_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps({"direction_rows":len(pooled),"timeframe_rows":len(tf_rows),
                      "entry_prediction_rows":diagnostics["entry_prediction_rows"],
                      "tp_sl_prediction_rows":diagnostics["tp_sl_prediction_rows"],
                      "all_model_comparisons_matched":match["all_groups_matched"]},indent=2))
if __name__=="__main__": main()
