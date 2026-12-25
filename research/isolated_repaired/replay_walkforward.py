"""Read-only, event-time replay using actual closed signals; no hypothetical labels."""
import json, math, os, random
from datetime import datetime
import numpy as np

FEATURES=("rsi","atr_pct","ret1","ret3","ret6","range","body","vol_ratio",
 "dist_ema20","dist_ema50","atr_rank","trend_strength","ctx15_trend","ctx1h_trend")
OPTIONAL_FEATURES=("taker_buy_ratio","taker_buy_imbalance","trade_count_log",
 "quote_volume_log","spread_atr")
MIN_ROWS,MIN_CLASS,L2=70,20,5.0
from config import SIGNAL_LABEL_HORIZON_BARS as MAX_ENTRY_WAIT_BARS

def _dt(v):
 return v if isinstance(v,datetime) else datetime.fromisoformat(str(v).replace("Z","+00:00"))

def _signal_fresh_at_creation(r, max_age_bars=3):
 seconds={"5m":300,"15m":900,"1h":3600}.get(str(r.get("timeframe")))
 if not seconds or not r.get("candle_time") or not r.get("created_at"):
  return None
 try:
  age_seconds=(_dt(r["created_at"])-_dt(r["candle_time"])).total_seconds()-seconds
 except (TypeError,ValueError):
  return None
 # candle_time is the candle open. Allow its duration plus up to three
 # completed-bar intervals of source lag, as enforced by market_bar_freshness().
 return age_seconds <= max_age_bars*seconds

def _entry_wait_bars(r):
 seconds={"5m":300,"15m":900,"1h":3600}.get(str(r.get("timeframe")))
 if not seconds or not r.get("candle_time") or not r.get("activation_candle_time"):
  return None
 # Crypto is continuously traded, so elapsed intervals equal completed 24/7 bars.
 if "BTC" in str(r.get("symbol","")).upper():
  try:
   elapsed=(_dt(r["activation_candle_time"])-_dt(r["candle_time"])).total_seconds()
   return max(0.0,elapsed/seconds)
  except (TypeError,ValueError):
   return None
 # For Gold, use actual observed scan candle records. Do not count closed
 # weekends as bars and do not infer missing candles from wall-clock time.
 observed=r.get("observed_audit_bars")
 try:
  count=int(observed)
  return float(count) if count>0 else None
 except (TypeError,ValueError):
  return None

def _lifecycle_exclusion_reason(r):
 fresh=_signal_fresh_at_creation(r)
 if fresh is False:
  return "stale_market_data"
 wait=_entry_wait_bars(r)
 # Synthetic unit-test rows without lifecycle timestamps are allowed. Actual
 # historical rows must have a verifiable wait count before entering the
 # policy-matched training/test sample.
 if wait is None and ("candle_time" in r or "activation_candle_time" in r):
  return "entry_wait_unknown"
 if wait is not None and wait > MAX_ENTRY_WAIT_BARS:
  return "entry_expired_48_bars"
 return None

def _eligible_for_new_lifecycle(r):
 # Only records with verifiable source freshness and entry-wait duration are
 # admitted to the policy-matched set. Unknown historic Gold waits are held
 # out of this set, never treated as either a win, loss, or confirmed expiry.
 return _lifecycle_exclusion_reason(r) is None

def _feature_dict(r):
 f=r.get("features_json") or r.get("features") or {}
 return json.loads(f) if isinstance(f,str) else f

def _optional_medians(rows):
 values={k:[] for k in OPTIONAL_FEATURES}
 for r in rows:
  f=_feature_dict(r)
  for k in OPTIONAL_FEATURES:
   try:
    v=float(f.get(k))
    if math.isfinite(v): values[k].append(v)
   except (TypeError,ValueError):
    pass
 return {k:(float(np.median(v)) if v else 0.0) for k,v in values.items()}

def _x(r, optional_medians=None):
 f=_feature_dict(r)
 v=[float(f.get(k,0)) for k in FEATURES]
 v += [float(str(r["direction"]).upper()=="BUY"),float(r["timeframe"]=="5m"),
       float(r["timeframe"]=="15m"),float("BTC" in str(r["symbol"]).upper()),
       float(r.get("ai_prob") or 0),float(r.get("score") or 0)/100]
 medians=optional_medians or {k:0.0 for k in OPTIONAL_FEATURES}
 optional=[]; missing=[]
 for k in OPTIONAL_FEATURES:
  try:
   value=float(f.get(k))
   valid=math.isfinite(value)
  except (TypeError,ValueError):
   value=0.0; valid=False
  optional.append(value if valid else float(medians[k]))
  missing.append(0.0 if valid else 1.0)
 v += optional + missing
 x=np.asarray(v,dtype=float)
 if not np.isfinite(x).all(): raise ValueError("Non-finite snapshot for signal "+str(r.get("id")))
 return x

def _sig(v):
 if v>30:return 1-1e-12
 if v< -30:return 1e-12
 return 1/(1+math.exp(-v))

def fit(rows):
 if not rows: raise ValueError("Cannot fit actual-outcome model without matured trades")
 y=np.asarray([r["result"]=="TP" for r in rows],dtype=float)
 if len(np.unique(y))<2: raise ValueError("Actual-outcome model requires both TP and SL examples")
 medians=_optional_medians(rows)
 x=np.vstack([_x(r,medians) for r in rows])
 mu=x.mean(0); sd=x.std(0); sd[sd==0]=1
 z=(x-mu)/sd; w=np.zeros(x.shape[1]+1)
 for _ in range(350):
  p=np.asarray([_sig(float(v)) for v in w[0]+z@w[1:]])
  e=p-y; g=np.r_[e.mean(),z.T@e/len(y)+L2*w[1:]]
  w-=.15*g
 def predict(row): return _sig(float(w[0]+((_x(row,medians)-mu)/sd)@w[1:]))
 predict.optional_feature_medians=medians
 return predict

def auc(pairs):
 p=sum(y for y,_ in pairs); n=len(pairs)-p
 if not p or not n:return None
 s=sorted(pairs,key=lambda z:z[1]); ranks=0.; i=0
 while i<len(s):
  j=i+1
  while j<len(s) and s[j][1]==s[i][1]:j+=1
  ranks+=((i+1+j)/2)*sum(s[k][0] for k in range(i,j)); i=j
 return (ranks-p*(p+1)/2)/(p*n)

def metrics(pairs):
 n=len(pairs)
 if not n:return {"n":0}
 y=np.asarray([a for a,_ in pairs],int); p=np.asarray([b for _,b in pairs],float)
 pred=p>=.5; tp=int(np.sum(pred&(y==1))); fp=int(np.sum(pred&(y==0)))
 fn=int(np.sum((~pred)&(y==1))); tn=int(np.sum((~pred)&(y==0)))
 tpr=tp/(tp+fn) if tp+fn else 0.; tnr=tn/(tn+fp) if tn+fp else 0.
 eps=1e-12
 ll=float(np.mean(-y*np.log(np.maximum(p,eps))-(1-y)*np.log(np.maximum(1-p,eps))))
 return {"n":n,"positive_rate":float(y.mean()),"auc":auc(pairs),
  "brier":float(np.mean((p-y)**2)),"logloss":ll,"accuracy":(tp+tn)/n,
  "balanced_accuracy":(tpr+tnr)/2,"precision":tp/(tp+fp) if tp+fp else 0.,"recall":tpr}

def walk_forward(rows, apply_lifecycle_filters=True):
 data=[]
 for src in rows:
  r=dict(src); r["_created"]=_dt(r["created_at"]); r["_closed"]=_dt(r["closed_at"])
  if r["result"] not in ("TP","SL"):continue
  if apply_lifecycle_filters and not _eligible_for_new_lifecycle(r):continue
  _x(r); data.append(r)
 data.sort(key=lambda r:(r["_created"],int(r.get("id") or 0)))
 out=[]
 for r in data:
  # Only actual outcomes closed before this signal was created may train it.
  tr=[q for q in data if q["_closed"]<r["_created"]]
  pos=sum(q["result"]=="TP" for q in tr); neg=len(tr)-pos
  if len(tr)<MIN_ROWS or min(pos,neg)<MIN_CLASS:continue
  out.append({"id":r.get("id"),"symbol":r["symbol"],"timeframe":r["timeframe"],
   "direction":r["direction"],"y":int(r["result"]=="TP"),
   "original":float(r.get("ai_prob") or 0),"candidate":fit(tr)(r),
   "baseline":pos/len(tr)})
 return out

def _bootstrap(o,c,rounds=5000,seed=7):
 rng=random.Random(seed); da=[]; db=[]; n=len(o)
 for _ in range(rounds):
  ix=[rng.randrange(n) for _ in range(n)]
  a=[o[i] for i in ix]; b=[c[i] for i in ix]
  aa,bb=auc(a),auc(b)
  if aa is not None and bb is not None:da.append(bb-aa)
  db.append(metrics(b)["brier"]-metrics(a)["brier"])
 def ci(v):
  v.sort(); return [v[int(.025*len(v))],v[min(len(v)-1,int(.975*len(v)))]]
 return {"delta_auc_ci95":ci(da),"prob_auc_improved":sum(x>0 for x in da)/len(da),
  "delta_brier_ci95":ci(db),"prob_brier_improved":sum(x<0 for x in db)/len(db)}

def actual_performance(rows):
 grouped={}
 for r in rows:
  try:
   entry=float(r["entry"]); stop=float(r["sl"]); target=float(r["tp"])
   risk=abs(entry-stop)
   if not math.isfinite(risk) or risk<=0: continue
   realized=abs(target-entry)/risk if r["result"]=="TP" else -1.0
  except (KeyError,TypeError,ValueError):
   continue
  asset="BTC" if "BTC" in str(r["symbol"]).upper() else "Gold"
  key=f"{asset}|{r['timeframe']}|{r['direction']}"
  grouped.setdefault(key,[]).append(realized)
 def summarize(values):
  wins=[v for v in values if v>0]
  losses=[v for v in values if v<0]
  gross_profit=sum(wins); gross_loss=-sum(losses)
  return {"trades":len(values),"tp":len(wins),"sl":len(losses),
   "win_rate":len(wins)/len(values) if values else 0.0,
   "net_r":sum(values),"expectancy_r":sum(values)/len(values) if values else 0.0,
   "profit_factor":gross_profit/gross_loss if gross_loss else None}
 all_values=[v for values in grouped.values() for v in values]
 return {"overall":summarize(all_values),
  "groups":{k:summarize(v) for k,v in sorted(grouped.items())}}

def report(rows):
 raw=[r for r in rows if r.get("result") in ("TP","SL")]
 reasons={r.get("id"): _lifecycle_exclusion_reason(r) for r in raw}
 eligible=[r for r in raw if reasons.get(r.get("id")) is None]
 stale=sum(reason=="stale_market_data" for reason in reasons.values())
 expired=sum(reason=="entry_expired_48_bars" for reason in reasons.values())
 unknown_wait=sum(reason=="entry_wait_unknown" for reason in reasons.values())
 # Pure model comparison: exact same 249 original completed signals on both
 # models, with only event-time history availability limiting prediction rows.
 same_signal_p=walk_forward(raw, apply_lifecycle_filters=False)
 same_o=[(r["y"],r["original"]) for r in same_signal_p]
 same_c=[(r["y"],r["candidate"]) for r in same_signal_p]
 # Operational view: the same new engine's freshness and pending-entry rules.
 p=walk_forward(eligible, apply_lifecycle_filters=False)
 o=[(r["y"],r["original"]) for r in p]
 c=[(r["y"],r["candidate"]) for r in p]
 b=[(r["y"],r["baseline"]) for r in p]
 g={}
 for r in p:g.setdefault(f'{r["symbol"]}|{r["timeframe"]}|{r["direction"]}',[]).append(r)
 optional_coverage={k:sum(1 for r in eligible if _feature_dict(r).get(k) is not None) for k in OPTIONAL_FEATURES}
 return {"source_rows":len(raw),"lifecycle_eligible_rows":len(eligible),
  "stale_market_data_rows":stale,"entry_expired_48_bars_rows":expired,
  "entry_wait_unknown_rows":unknown_wait,
  "common_test_rows":len(p),"coverage":len(p)/len(eligible) if eligible else 0,
  "same_original_signal_test_rows":len(same_signal_p),
  "same_original_signal_original_ai":metrics(same_o),
  "same_original_signal_candidate":metrics(same_c),
  "same_original_signal_paired_bootstrap":_bootstrap(same_o,same_c) if same_signal_p else {},
  "operational_original_ai":metrics(o),"operational_candidate":metrics(c),
  "rolling_prevalence_baseline":metrics(b),
  "paired_bootstrap":_bootstrap(o,c) if p else {},
  "actual_trade_performance":actual_performance(eligible),
  "market_feature_coverage":optional_coverage,
  "groups":{k:{"n":len(v),"original":metrics([(r["y"],r["original"]) for r in v]),
   "candidate":metrics([(r["y"],r["candidate"]) for r in v])} for k,v in g.items()}}

def load_read_only(url=None):
 url=url or os.getenv("RESEARCH_DATABASE_URL","")
 if not url:raise RuntimeError("RESEARCH_DATABASE_URL is required")
 import psycopg
 from psycopg.rows import dict_row
 sql="""SELECT s.id,s.symbol,s.timeframe,s.direction,s.result,s.created_at,s.closed_at,
 s.candle_time,s.activation_candle_time,s.ai_prob,s.score,s.entry,s.sl,s.tp,s.features_json,
 (SELECT COUNT(DISTINCT a.candle_time) FROM scan_audit a
  WHERE a.symbol=s.symbol AND a.timeframe=s.timeframe
   AND a.candle_time::timestamptz>s.candle_time::timestamptz
   AND a.candle_time::timestamptz<=s.activation_candle_time::timestamptz
 ) AS observed_audit_bars
 FROM signals s WHERE s.status='CLOSED' AND s.result IN ('TP','SL')
 AND s.features_json IS NOT NULL ORDER BY s.created_at,s.id"""
 with psycopg.connect(url,row_factory=dict_row,options="-c default_transaction_read_only=on") as c:
  with c.transaction():
   c.execute("SET TRANSACTION READ ONLY")
   return [dict(r) for r in c.execute(sql).fetchall()]

if __name__=="__main__":
 print(json.dumps(report(load_read_only()),indent=2,ensure_ascii=False))
