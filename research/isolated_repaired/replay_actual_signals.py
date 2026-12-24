"""Read-only walk-forward replay of the bot's actual completed TP/SL signals."""
from __future__ import annotations
import json, math, os, random
from datetime import datetime
from typing import Any
import numpy as np

FEATURE_KEYS = ("rsi","atr_pct","ret1","ret3","ret6","range","body","vol_ratio",
                "dist_ema20","dist_ema50","atr_rank","trend_strength","ctx15_trend","ctx1h_trend")
LAMBDA_GRID = (1.0, 5.0, 15.0)
MIN_TRAIN_ROWS, MIN_CLASS_ROWS = 70, 20

def _time(v):
    return v if isinstance(v, datetime) else datetime.fromisoformat(str(v).replace("Z","+00:00"))

def _x(r):
    f = r.get("features_json") or r.get("features") or {}
    f = json.loads(f) if isinstance(f, str) else f
    tf, side = str(r["timeframe"]), str(r["direction"]).upper()
    values = [float(f.get(k, 0.0)) for k in FEATURE_KEYS]
    values += [float(side == "BUY"), float(tf == "5m"), float(tf == "15m"),
               float("BTC" in str(r["symbol"]).upper()),
               float(r.get("ai_prob") or 0.0), float(r.get("score") or 0.0)/100.0]
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f"non-finite feature snapshot: signal id={r.get('id')}")
    return a

def _sigmoid(v):
    if v >= 30: return 1.0-1e-12
    if v <= -30: return 1e-12
    return 1.0/(1.0+math.exp(-v))

def fit_model(rows, penalty):
    x = np.vstack([_x(r) for r in rows])
    y = np.asarray([int(r["result"] == "TP") for r in rows], dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z, w = (x-mean)/scale, np.zeros(x.shape[1]+1)
    for _ in range(350):
        p = np.asarray([_sigmoid(float(v)) for v in w[0] + z @ w[1:]])
        err = p-y
        grad = np.r_[err.mean(), (z.T @ err)/len(y) + penalty*w[1:]]
        w -= 0.15*grad
    def predict(row):
        v = (_x(row)-mean)/scale
        return _sigmoid(float(w[0] + v @ w[1:]))
    return predict

def _ll(pairs):
    e=1e-12
    return float(np.mean([-y*math.log(max(e,p))-(1-y)*math.log(max(e,1-p)) for y,p in pairs]))

def _choose_penalty(train):
    cut=int(len(train)*0.8); a,b=train[:cut],train[cut:]
    if len(a)<25 or len(b)<10 or len({r["result"] for r in a})<2: return 5.0
    return min(LAMBDA_GRID, key=lambda lam:_ll([(int(r["result"]=="TP"),fit_model(a,lam)(r)) for r in b]))

def auc(pairs):
    pos=sum(y for y,_ in pairs); neg=len(pairs)-pos
    if not pos or not neg: return None
    s=sorted(pairs,key=lambda z:z[1]); ranks=0.0; i=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[j][1]==s[i][1]: j+=1
        ranks += ((i+1+j)/2)*sum(s[k][0] for k in range(i,j)); i=j
    return (ranks-pos*(pos+1)/2)/(pos*neg)

def metrics(pairs):
    n=len(pairs)
    if not n: return {"n":0}
    y=np.asarray([a for a,_ in pairs],dtype=int); p=np.asarray([b for _,b in pairs],dtype=float)
    pred=p>=.5; tp=int(np.sum(pred&(y==1))); fp=int(np.sum(pred&(y==0)))
    fn=int(np.sum((~pred)&(y==1))); tn=int(np.sum((~pred)&(y==0)))
    tpr=tp/(tp+fn) if tp+fn else 0.; tnr=tn/(tn+fp) if tn+fp else 0.
    return {"n":n,"positive_rate":float(y.mean()),"auc":auc(pairs),
            "brier":float(np.mean((p-y)**2)),"logloss":_ll(pairs),
            "accuracy":(tp+tn)/n,"balanced_accuracy":(tpr+tnr)/2,
            "precision":tp/(tp+fp) if tp+fp else 0.,"recall":tpr}

def walk_forward(rows):
    data=[]
    for source in rows:
        r=dict(source); r["_created"]=_time(r["created_at"]); r["_closed"]=_time(r["closed_at"])
        if r["result"] not in ("TP","SL"): continue
        _x(r); data.append(r)
    data.sort(key=lambda r:(r["_created"],int(r.get("id") or 0)))
    out=[]
    for r in data:
        # A row can train a later signal only after its actual close timestamp.
        train=[q for q in data if q["_closed"] < r["_created"]]
        pos=sum(q["result"]=="TP" for q in train); neg=len(train)-pos
        if len(train)<MIN_TRAIN_ROWS or min(pos,neg)<MIN_CLASS_ROWS: continue
        model=fit_model(train,_choose_penalty(train))
        out.append({"id":r.get("id"),"symbol":r["symbol"],"timeframe":r["timeframe"],
          "direction":r["direction"],"y":int(r["result"]=="TP"),
          "original":float(r.get("ai_prob") or 0.),"repaired":model(r),
          "baseline":pos/len(train)})
    return out

def _bootstrap(original,repaired,rounds=5000,seed=7):
    rng=random.Random(seed); da=[]; db=[]; n=len(original)
    for _ in range(rounds):
        ix=[rng.randrange(n) for _ in range(n)]
        o=[original[i] for i in ix]; r=[repaired[i] for i in ix]
        ao,ar=auc(o),auc(r)
        if ao is not None and ar is not None: da.append(ar-ao)
        db.append(metrics(r)["brier"]-metrics(o)["brier"])
    def ci(a):
        a.sort(); return [a[int(.025*len(a))],a[min(len(a)-1,int(.975*len(a)))]]
    return {"delta_auc_ci95":ci(da),"prob_auc_improved":sum(v>0 for v in da)/len(da),
            "delta_brier_ci95":ci(db),"prob_brier_improved":sum(v<0 for v in db)/len(db)}

def build_report(rows):
    pred=walk_forward(rows)
    o=[(r["y"],r["original"]) for r in pred]
    n=[(r["y"],r["repaired"]) for r in pred]
    b=[(r["y"],r["baseline"]) for r in pred]
    groups={}
    for r in pred:
        k=f'{r["symbol"]}|{r["timeframe"]}|{r["direction"]}'
        groups.setdefault(k,[]).append(r)
    return {"source_rows":len(rows),"common_test_rows":len(pred),
      "coverage":len(pred)/len(rows) if rows else 0.,
      "original_ai":metrics(o),"repaired_model":metrics(n),
      "rolling_prevalence_baseline":metrics(b),
      "paired_bootstrap":_bootstrap(o,n) if pred else {},
      "groups":{k:{"n":len(v),"original_ai":metrics([(r["y"],r["original"]) for r in v]),
        "repaired_model":metrics([(r["y"],r["repaired"]) for r in v])} for k,v in groups.items()}}

def load_rows_read_only(database_url=None):
    url=database_url or os.getenv("RESEARCH_DATABASE_URL","")
    if not url: raise RuntimeError("Set RESEARCH_DATABASE_URL; the connection is forced read-only.")
    import psycopg
    from psycopg.rows import dict_row
    sql="""SELECT id,symbol,timeframe,direction,result,created_at,closed_at,ai_prob,score,features_json
           FROM signals WHERE status='CLOSED' AND result IN ('TP','SL')
           AND features_json IS NOT NULL ORDER BY created_at,id"""
    with psycopg.connect(url,row_factory=dict_row,options="-c default_transaction_read_only=on") as c:
        with c.transaction():
            c.execute("SET TRANSACTION READ ONLY")
            return [dict(r) for r in c.execute(sql).fetchall()]

if __name__=="__main__":
    print(json.dumps(build_report(load_rows_read_only()),indent=2,ensure_ascii=False))
