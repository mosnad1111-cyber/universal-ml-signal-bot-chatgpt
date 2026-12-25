import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, average_precision_score, f1_score
from config import SIGNAL_LABEL_HORIZON_BARS

warnings.filterwarnings('ignore')

BASE_FEATURES = [
    'ema9','ema20','ema50','ema200','atr_pct','rsi','macd','macd_signal','macd_hist',
    'ret1','ret3','ret6','range','body','upper_wick','lower_wick','vol_ratio',
    'dist_ema20','dist_ema50','dist_ema200','atr_rank','trend_strength',
    'breakout_up','breakout_dn','dist_high20_atr','dist_low20_atr'
]
CONTEXT_FEATURES = [
    'ctx15_trend','ctx15_rsi','ctx15_macd_hist','ctx15_dist_ema20',
    'ctx1h_trend','ctx1h_rsi','ctx1h_macd_hist','ctx1h_dist_ema20'
]
FEATURES = BASE_FEATURES + CONTEXT_FEATURES + ['direction']


def _label_direction(x, direction, horizon, rr=2.0, divisor=3.6, sl_atr_mult=1.15, strategy='baseline', timeframe=None, resolved_positions=None):
    """Match the live signal lifecycle: wait for Entry, then hold until TP/SL.

    Entry is allowed during the first horizon completed candles after the
    signal candle. After Entry, the trade remains active without a time expiry.
    Ambiguous Entry-candle exits are conservatively labelled SL, consistent
    with Engine.monitor(). No-entry and still-open samples remain unlabeled.
    """
    y = np.full(len(x), np.nan)
    high = x['High'].to_numpy(dtype=float)
    low = x['Low'].to_numpy(dtype=float)
    close = x['Close'].to_numpy(dtype=float)
    atr = x['atr'].to_numpy(dtype=float)
    high20 = x['high20'].to_numpy(dtype=float)
    low20 = x['low20'].to_numpy(dtype=float)
    entry_horizon = max(1, int(horizon))

    if not np.isfinite(divisor) or divisor <= 0 or not np.isfinite(sl_atr_mult) or sl_atr_mult <= 0:
        raise ValueError("divisor and sl_atr_mult must be positive finite numbers")

    for i in range(max(0, len(x) - 1)):
        if not all(np.isfinite(v) for v in (close[i], atr[i], high20[i], low20[i])) or atr[i] <= 0:
            continue

        span = max(high20[i] - low20[i], atr[i])
        ema20 = float(x['ema20'].iloc[i]) if 'ema20' in x else float(close[i])
        ema50 = float(x['ema50'].iloc[i]) if 'ema50' in x else float(close[i])
        ema200 = float(x['ema200'].iloc[i]) if 'ema200' in x else float(close[i])
        rsi = float(x['rsi'].iloc[i]) if 'rsi' in x else 50.0
        macd_hist = float(x['macd_hist'].iloc[i]) if 'macd_hist' in x else 0.0
        is_buy = direction == 1
        ctx15 = float(x['ctx15_trend'].iloc[i]) if 'ctx15_trend' in x else 0.0
        ctx1h = float(x['ctx1h_trend'].iloc[i]) if 'ctx1h_trend' in x else 0.0
        context_trend = 1 if timeframe == '5m' and ctx15 > 0 and ctx1h > 0 else (
            -1 if timeframe == '5m' and ctx15 < 0 and ctx1h < 0 else (
                ctx1h if timeframe == '15m' else 0
            )
        )
        if strategy != 'baseline':
            if context_trend > 0 and not is_buy:
                continue
            if context_trend < 0 and is_buy:
                continue

        if strategy == 'baseline':
            if is_buy:
                entry = max(close[i], low20[i] + span / divisor)
                stop = min(low20[i] - 0.10 * atr[i], entry - sl_atr_mult * atr[i])
            else:
                entry = min(close[i], high20[i] - span / divisor)
                stop = max(high20[i] + 0.10 * atr[i], entry + sl_atr_mult * atr[i])
        elif strategy == 'trend_pullback':
            aligned = (ema20 > ema50 > ema200) if is_buy else (ema20 < ema50 < ema200)
            rsi_ok = (45 <= rsi <= 62) if is_buy else (38 <= rsi <= 55)
            if not aligned or not rsi_ok or abs(close[i] - ema20) > 0.75 * atr[i]:
                continue
            entry = ema20
            stop = min(low20[i] - 0.10 * atr[i], entry - sl_atr_mult * atr[i]) if is_buy else max(high20[i] + 0.10 * atr[i], entry + sl_atr_mult * atr[i])
        elif strategy == 'breakout_retest':
            is_breakout = close[i] > high20[i] if is_buy else close[i] < low20[i]
            if not is_breakout:
                continue
            entry = high20[i] if is_buy else low20[i]
            stop = entry - sl_atr_mult * atr[i] if is_buy else entry + sl_atr_mult * atr[i]
        elif strategy == 'momentum_continuation':
            aligned = (ema20 > ema50 > ema200) if is_buy else (ema20 < ema50 < ema200)
            momentum_ok = (rsi >= 55 and macd_hist > 0) if is_buy else (rsi <= 45 and macd_hist < 0)
            if not aligned or not momentum_ok:
                continue
            entry = close[i]
            stop = entry - sl_atr_mult * atr[i] if is_buy else entry + sl_atr_mult * atr[i]
        else:
            raise ValueError(f'Unknown strategy: {strategy}')

        risk = entry - stop if is_buy else stop - entry
        target = entry + rr * risk if is_buy else entry - rr * risk
        risk_atr = risk / atr[i]
        if not np.isfinite(risk_atr) or risk_atr < 0.55 or risk_atr > 3.0:
            continue

        # Phase 1: the Entry wait is limited to the configured candle window.
        activation_j = None
        entry_window_end = min(len(x), i + 1 + entry_horizon)
        for j in range(i + 1, entry_window_end):
            if low[j] <= entry <= high[j]:
                activation_j = j
                break
        if activation_j is None:
            continue

        # Entry and exit within the same OHLC candle have unknown ordering.
        hit_activation_sl = low[activation_j] <= stop if is_buy else high[activation_j] >= stop
        hit_activation_tp = high[activation_j] >= target if is_buy else low[activation_j] <= target
        if hit_activation_sl or hit_activation_tp:
            y[i] = 0
            if resolved_positions is not None:
                resolved_positions[i] = activation_j
            continue

        # Phase 2: after activation, the live trade has no 48-bar expiry.
        for j in range(activation_j + 1, len(x)):
            hit_stop = low[j] <= stop if is_buy else high[j] >= stop
            hit_target = high[j] >= target if is_buy else low[j] <= target
            if hit_stop:
                y[i] = 0
                if resolved_positions is not None:
                    resolved_positions[i] = j
                break
            if hit_target:
                y[i] = 1
                if resolved_positions is not None:
                    resolved_positions[i] = j
                break
    return pd.Series(y, index=x.index)


# Optional microstructure fields for the isolated actual-outcome research model.
# Kept separate from FEATURES so the original XGBoost model remains comparable.
RESEARCH_MARKET_FEATURES = [
    'taker_buy_ratio', 'taker_buy_imbalance', 'trade_count_log',
    'quote_volume_log', 'spread_atr',
]

class GoldAI:
    def __init__(self):
        self.models = {}; self.metrics = {}; self.trained_at = {}; self.errors = {}

    def fit(self, timeframe, raw_df, rr=2.0, feedback=None, divisor=3.6, sl_atr_mult=1.15, fast_mode=False, strategy='baseline'):
        x = raw_df.copy()
        # Exactly 48 completed candles are allowed for a pending Entry.
        # Once activated, labels remain open until TP or SL, matching the monitor.
        horizon = max(1, int(SIGNAL_LABEL_HORIZON_BARS))
        resolved_positions = {d: {} for d in (1, 0)}
        labels = {
            d: _label_direction(
                x, d, horizon, rr, divisor, sl_atr_mult, strategy, timeframe,
                resolved_positions=resolved_positions[d]
            )
            for d in (1, 0)
        }
        base = x[FEATURES[:-1]].copy()
        base_valid = base.notna().all(axis=1)

        # Important: do NOT require both BUY and SELL labels to exist on the
        # same candle. That unnecessarily discards 1H samples and can bias the
        # model toward candles where both hypothetical trades resolved.
        valid_by_direction = {d: base_valid & labels[d].notna() for d in (1, 0)}
        all_valid_idx = base.index[valid_by_direction[1] | valid_by_direction[0]]
        # In fast walk-forward mode, the caller supplies only history available
        # at the fold's decision timestamp. Labels near the end remain NaN until
        # their full outcome horizon matures, so these rows are safe to train on.
        # Avoid a second internal split/purge: it needlessly removes valid rows
        # from already-small strategy-specific folds. Normal/live fitting keeps
        # its chronological validation and purge path below.
        if fast_mode:
            parts = []
            for direction in (1, 0):
                idx = base.index[valid_by_direction[direction]]
                if len(idx):
                    d = base.loc[idx].copy()
                    d['direction'] = direction
                    d['_label'] = labels[direction].loc[idx].astype(int).values
                    parts.append(d)
            if not parts:
                self.errors[timeframe] = 'insufficient_training_rows:0'
                return False
            all_labeled = pd.concat(parts).sort_index(kind='stable')
            yall = all_labeled['_label']
            class_counts = yall.value_counts()
            min_class_count = int(class_counts.min()) if len(class_counts) else 0
            unique_candles = int(all_labeled.index.nunique())
            direction_counts = all_labeled['direction'].value_counts()
            # Sparse strategy labels are generated only when the exact setup
            # geometry is tradable and its Entry/SL/TP outcome is observable.
            # A 160-row gate blocked balanced folds with 114-144 matured rows.
            # Keep a conservative floor on total observations, distinct candles,
            # and both outcome classes rather than fitting on tiny/imbalanced data.
            min_fast_rows = 100
            min_fast_candles = 50
            min_fast_class_rows = 30
            if (len(all_labeled) < min_fast_rows
                    or unique_candles < min_fast_candles
                    or yall.nunique() < 2
                    or min_class_count < min_fast_class_rows):
                self.errors[timeframe] = (
                    f'insufficient_training_distribution:rows={len(all_labeled)} '
                    f'candles={unique_candles} classes={yall.nunique()} '
                    f'min_class_rows={min_class_count} '
                    f'buy_rows={int(direction_counts.get(1, 0))} '
                    f'sell_rows={int(direction_counts.get(0, 0))}'
                )
                return False
            Xall = all_labeled[FEATURES]
            try:
                from xgboost import XGBClassifier
                model = XGBClassifier(n_estimators=350,max_depth=4,learning_rate=0.035,subsample=0.85,colsample_bytree=0.85,min_child_weight=6,reg_alpha=0.15,reg_lambda=2.0,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=42,n_jobs=1)
                model.fit(Xall, yall)
                engine = 'XGBoost'
            except Exception as exc:
                self.errors[timeframe] = f'XGBoost: {type(exc).__name__}: {exc}'
                model=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.045,max_leaf_nodes=15,l2_regularization=1.0,random_state=42)
                model.fit(Xall, yall)
                engine='HistGradientBoosting'
            metrics = {
                'engine': engine, 'training_rows': int(len(Xall)),
                'deployment_training_rows': int(len(Xall)),
                'training_candles': int(len(set(all_labeled.index))),
                'deployment_training_candles': int(len(set(all_labeled.index))),
                'fast_mode': True,
                'training_class_counts': {str(k): int(v) for k, v in class_counts.items()},
            }
            if hasattr(model, 'feature_importances_'):
                imp=np.asarray(model.feature_importances_,dtype=float)
                metrics['top_features']=[{'feature':k,'importance':float(v)} for k,v in sorted(zip(FEATURES,imp),key=lambda z:z[1],reverse=True)[:10]]
            self.models[timeframe]=model; self.metrics[timeframe]=metrics
            self.trained_at[timeframe]=time.time(); self.errors.pop(timeframe,None); return True

        # Split by unique candle timestamp first. No future timestamp can enter
        # training, and BUY/SELL copies of one candle stay in the same split.
        split_pos = int(len(all_valid_idx) * 0.80)
        if split_pos <= 0 or split_pos >= len(all_valid_idx):
            self.errors[timeframe] = 'invalid_temporal_split'; return False
        split_time = all_valid_idx[split_pos]

        # Purge any training label whose actual Entry-to-exit lifecycle reaches
        # the validation boundary. Active trades have no fixed exit horizon,
        # so a 48-candle purge would leak future TP/SL outcomes.
        split_loc = int(x.index.get_indexer([split_time])[0])
        candle_positions = {stamp: pos for pos, stamp in enumerate(x.index)}
        train_parts=[]; val_parts=[]
        purged_rows = 0
        for direction in (1, 0):
            idx = base.index[valid_by_direction[direction]]
            earlier_idx = idx[idx < split_time]
            train_values = [
                stamp for stamp in earlier_idx
                if resolved_positions[direction].get(candle_positions[stamp], len(x)) < split_loc
            ]
            purged_rows += len(earlier_idx) - len(train_values)
            train_idx = pd.Index(train_values)
            val_idx = idx[idx >= split_time]
        purged_candles = purged_rows
            if len(train_idx):
                d=base.loc[train_idx].copy(); d['direction']=direction; d['_label']=labels[direction].loc[train_idx].astype(int).values; train_parts.append(d)
            if len(val_idx):
                d=base.loc[val_idx].copy(); d['direction']=direction; d['_label']=labels[direction].loc[val_idx].astype(int).values; val_parts.append(d)

        if not train_parts or not val_parts:
            self.errors[timeframe]='insufficient_temporal_split'; return False
        train=pd.concat(train_parts).sort_index(kind='stable'); val=pd.concat(val_parts).sort_index(kind='stable')
        Xtr=train[FEATURES]; ytr=train['_label']; Xv=val[FEATURES]; yv=val['_label']
        # Strategy-specific labels are intentionally sparse. The old 600-row
        # training gate rejected valid purged folds (350-596 rows in production),
        # so every retrain failed even when both outcome classes were present.
        # Keep a conservative floor and require enough examples of each class;
        # validation may contain one class in a chronological fold.
        min_train_rows = 200
        min_validation_rows = 40
        min_samples_per_class = 20
        class_counts = ytr.value_counts()
        min_class_count = int(class_counts.min()) if len(class_counts) else 0
        if (
            len(Xtr) < min_train_rows
            or len(Xv) < min_validation_rows
            or ytr.nunique() < 2
            or min_class_count < min_samples_per_class
        ):
            self.errors[timeframe] = (
                f'insufficient_training_distribution:train_rows={len(Xtr)} '
                f'train_classes={ytr.nunique()} min_class_rows={min_class_count} '
                f'val_rows={len(Xv)} val_classes={yv.nunique()}'
            )
            return False
        # A chronological validation fold can legitimately contain one class,
        # especially for strategy-specific labels and short history windows.
        # The model only needs both classes in the training set. Validation
        # metrics below already skip AUC when the validation fold is single-class.

        # Walk-forward backtests only need the final deployment model for each
        # fold. Skip the separate validation fit/metrics fit and train once on
        # the exact same purged train+validation rows used by the normal final
        # refit below. This roughly halves model-fitting work without reducing
        # tree count or changing the feature/label/risk definitions.
        if fast_mode:
            all_labeled = pd.concat([train, val]).sort_index(kind='stable')
            Xall = all_labeled[FEATURES]
            yall = all_labeled['_label']
            try:
                from xgboost import XGBClassifier
                model = XGBClassifier(n_estimators=350,max_depth=4,learning_rate=0.035,subsample=0.85,colsample_bytree=0.85,min_child_weight=6,reg_alpha=0.15,reg_lambda=2.0,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=42,n_jobs=1)
                model.fit(Xall, yall)
                engine = 'XGBoost'
            except Exception as exc:
                self.errors[timeframe]=f'XGBoost: {type(exc).__name__}: {exc}'
                model=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.045,max_leaf_nodes=15,l2_regularization=1.0,random_state=42)
                model.fit(Xall, yall)
                engine='HistGradientBoosting'
            metrics = {
                'engine': engine, 'training_rows': int(len(Xall)),
                'deployment_training_rows': int(len(Xall)),
                'training_candles': int(len(set(all_labeled.index))),
                'deployment_training_candles': int(len(set(all_labeled.index))),
                'fast_mode': True,
            }
            if hasattr(model, 'feature_importances_'):
                imp=np.asarray(model.feature_importances_,dtype=float)
                metrics['top_features']=[{'feature':k,'importance':float(v)} for k,v in sorted(zip(FEATURES,imp),key=lambda z:z[1],reverse=True)[:10]]
            self.models[timeframe]=model; self.metrics[timeframe]=metrics
            self.trained_at[timeframe]=time.time(); self.errors.pop(timeframe,None); return True

        try:
            from xgboost import XGBClassifier
            model=XGBClassifier(n_estimators=350,max_depth=4,learning_rate=0.035,subsample=0.85,colsample_bytree=0.85,min_child_weight=6,reg_alpha=0.15,reg_lambda=2.0,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=42,n_jobs=1)
            model.fit(Xtr,ytr,eval_set=[(Xv,yv)],verbose=False); engine='XGBoost'
        except Exception as exc:
            self.errors[timeframe]=f'XGBoost: {type(exc).__name__}: {exc}'
            model=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.045,max_leaf_nodes=15,l2_regularization=1.0,random_state=42)
            model.fit(Xtr,ytr); engine='HistGradientBoosting'

        pv=model.predict_proba(Xv)[:,1]
        val_direction=val['direction'].to_numpy()
        default_cutoff = 0.50
        default_pred = (pv >= default_cutoff).astype(int)
        metrics={
            'engine':engine,'training_rows':int(len(Xtr)),'validation_rows':int(len(Xv)),
            'training_candles':int(len(set(train.index))),'validation_candles':int(len(set(val.index))),'purged_candles':int(purged_candles),
            'auc':float(roc_auc_score(yv,pv)) if yv.nunique()==2 else None,
            'accuracy':float(accuracy_score(yv,default_pred)),
            'precision':float(precision_score(yv,default_pred,zero_division=0)),
            'recall':float(recall_score(yv,default_pred,zero_division=0)),
            'pr_auc':float(average_precision_score(yv,pv)) if yv.nunique()==2 else None,
            'positive_rate':float(ytr.mean()),'validation_positive_rate':float(yv.mean()),
            'validation_baseline_accuracy':float(max(yv.mean(),1-yv.mean())),
            'validation_mean_probability':float(np.mean(pv)),
            'validation_brier':float(np.mean((pv-yv.to_numpy())**2)),
            'reported_classification_cutoff':default_cutoff,
        }
        # The pooled metrics compare probabilities across two different conditional
        # tasks (BUY and SELL). Keep them for traceability, but also publish a
        # direction-macro view so cross-direction score offsets cannot dominate AUC.
        metrics['pooled_auc'] = metrics['auc']
        metrics['pooled_pr_auc'] = metrics['pr_auc']
        metrics['auc_scope'] = 'pooled_across_buy_sell; interpret_with_directional_metrics'
        # Report threshold sensitivity explicitly; production thresholds are
        # configured separately and must not be implied by this diagnostic grid.
        threshold_grid = (0.30, 0.40, 0.50, 0.60)
        for cutoff in threshold_grid:
            pred = (pv >= cutoff).astype(int)
            suffix = f'{cutoff:.2f}'.replace('.', '_')
            metrics[f'thr_{suffix}_precision'] = float(precision_score(yv,pred,zero_division=0))
            metrics[f'thr_{suffix}_recall'] = float(recall_score(yv,pred,zero_division=0))
            metrics[f'thr_{suffix}_f1'] = float(f1_score(yv,pred,zero_division=0))
            metrics[f'thr_{suffix}_predicted_positive_rate'] = float(np.mean(pred))
        # Direction-specific AUC is essential: a combined AUC can hide that
        # BUY and SELL behave very differently, especially on 1H.
        for d, name in ((1,'buy'),(0,'sell')):
            mask=val_direction==d
            direction_truth = yv.iloc[mask]
            direction_prob = pv[mask]
            metrics[f'{name}_auc'] = float(roc_auc_score(direction_truth,direction_prob)) if mask.sum() >= 10 and direction_truth.nunique()==2 else None
            metrics[f'{name}_validation_rows']=int(mask.sum())
            metrics[f'{name}_positive_rate']=float(direction_truth.mean()) if mask.sum() else None
            metrics[f'{name}_baseline_accuracy']=float(max(direction_truth.mean(),1-direction_truth.mean())) if mask.sum() else None
            metrics[f'{name}_pr_auc'] = float(average_precision_score(direction_truth,direction_prob)) if mask.sum() and direction_truth.nunique()==2 else None
            prevalence = float(direction_truth.mean()) if mask.sum() else None
            if mask.sum():
                truth_values = direction_truth.to_numpy(dtype=float)
                probability_values = np.asarray(direction_prob, dtype=float)
                brier = float(np.mean((probability_values - truth_values) ** 2))
                baseline_brier = float(np.mean((truth_values - prevalence) ** 2))
                metrics[f'{name}_mean_probability'] = float(np.mean(probability_values))
                metrics[f'{name}_brier'] = brier
                metrics[f'{name}_brier_baseline'] = baseline_brier
                metrics[f'{name}_brier_skill'] = (
                    float(1.0 - brier / baseline_brier) if baseline_brier > 0 else None
                )
            else:
                metrics[f'{name}_mean_probability'] = None
                metrics[f'{name}_brier'] = None
                metrics[f'{name}_brier_baseline'] = None
                metrics[f'{name}_brier_skill'] = None
            for cutoff in threshold_grid:
                suffix = f'{cutoff:.2f}'.replace('.', '_')
                direction_pred = (direction_prob >= cutoff).astype(int)
                threshold_precision = float(precision_score(direction_truth,direction_pred,zero_division=0)) if mask.sum() else None
                metrics[f'{name}_thr_{suffix}_precision'] = threshold_precision
                metrics[f'{name}_thr_{suffix}_precision_lift'] = (
                    float(threshold_precision - prevalence)
                    if threshold_precision is not None and prevalence is not None else None
                )
                metrics[f'{name}_thr_{suffix}_recall'] = float(recall_score(direction_truth,direction_pred,zero_division=0)) if mask.sum() else None
                metrics[f'{name}_thr_{suffix}_f1'] = float(f1_score(direction_truth,direction_pred,zero_division=0)) if mask.sum() else None
                metrics[f'{name}_thr_{suffix}_predicted_positive_rate'] = float(np.mean(direction_pred)) if mask.sum() else None

        directional_auc_values = [
            metrics.get('buy_auc'), metrics.get('sell_auc')
        ]
        directional_auc_values = [value for value in directional_auc_values if value is not None]
        directional_pr_values = [
            metrics.get('buy_pr_auc'), metrics.get('sell_pr_auc')
        ]
        directional_pr_values = [value for value in directional_pr_values if value is not None]
        metrics['directional_macro_auc'] = (
            float(np.mean(directional_auc_values)) if directional_auc_values else None
        )
        metrics['directional_macro_pr_auc'] = (
            float(np.mean(directional_pr_values)) if directional_pr_values else None
        )
        metrics['directional_auc_sides'] = len(directional_auc_values)
        metrics['directional_pr_auc_sides'] = len(directional_pr_values)

        # Keep the chronological holdout metrics above untouched, but refit the
        # deployment model on every label that is already fully observable at this
        # training timestamp. _label_direction leaves the most recent horizon
        # candles unlabeled, so these outcomes have matured and do not leak future
        # information. Previously the live/WF model discarded the newest 20% of
        # available history after using it only for validation.
        all_labeled = pd.concat([train, val]).sort_index(kind='stable')
        Xall = all_labeled[FEATURES]
        yall = all_labeled['_label']
        model.fit(Xall, yall)
        metrics['deployment_training_rows'] = int(len(Xall))
        metrics['deployment_training_candles'] = int(len(set(all_labeled.index)))

        if hasattr(model, 'feature_importances_'):
            imp=np.asarray(model.feature_importances_,dtype=float)
            pairs=sorted(zip(FEATURES,imp),key=lambda z:z[1],reverse=True)[:10]
            metrics['top_features']=[{'feature':k,'importance':float(v)} for k,v in pairs]

        self.models[timeframe]=model; self.metrics[timeframe]=metrics
        self.trained_at[timeframe]=time.time(); self.errors.pop(timeframe,None); return True

    def probability(self, timeframe, row, direction):
        model=self.models.get(timeframe)
        if model is None: return None
        vals={k:float(row.get(k,np.nan)) for k in FEATURES[:-1]}; vals['direction']=1 if direction=='BUY' else 0
        X=pd.DataFrame([vals],columns=FEATURES)
        if X.isna().any().any(): return None
        try: return float(model.predict_proba(X)[0,1])
        except Exception: return None

    def info(self): return self.metrics.copy()
