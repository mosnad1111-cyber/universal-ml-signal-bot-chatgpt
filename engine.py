import os
import time
from urllib.parse import urlsplit
import threading
import traceback
from datetime import datetime, timezone
import pandas as pd
from config import *
from market import fetch, add_features, confirmed_pivots
from ai_engine import GoldAI
from decision import build_setup, _score_direction
from db import DB
from research.isolated_repaired.actual_outcome_model import ActualOutcomeModel


def market_bar_freshness(last_bar_open, timeframe, now=None, max_age_bars=3):
    """Check latest provider candle age; fail closed on stale/out-of-order data."""
    seconds = {'5m': 300, '15m': 900, '1h': 3600}.get(timeframe)
    if seconds is None:
        raise ValueError(f'Unsupported timeframe for freshness check: {timeframe}')
    last_open = pd.Timestamp(last_bar_open)
    if last_open.tzinfo is None:
        last_open = last_open.tz_localize('UTC')
    else:
        last_open = last_open.tz_convert('UTC')
    current = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize('UTC')
    else:
        current = current.tz_convert('UTC')
    last_bar_close = last_open + pd.Timedelta(seconds=seconds)
    age_seconds = max(0.0, (current - last_bar_close).total_seconds())
    limit_seconds = float(max_age_bars * seconds)
    return {
        'fresh': age_seconds <= limit_seconds,
        'age_seconds': age_seconds,
        'limit_seconds': limit_seconds,
        'last_bar_open': last_open.isoformat(),
        'last_bar_close': last_bar_close.isoformat(),
    }


class Engine:
    def __init__(self, send):
        self.send = send
        research_runtime = os.getenv('RESEARCH_RUNTIME', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
        self.outcome_model = None
        self.apply_actual_outcome_model = False
        if research_runtime:
            read_url = os.getenv('RESEARCH_DATABASE_URL', '').strip()
            write_url = os.getenv('RESEARCH_WRITE_DATABASE_URL', '').strip()
            if not read_url or not write_url:
                raise RuntimeError(
                    'RESEARCH_RUNTIME requires separate RESEARCH_DATABASE_URL (read-only source) '
                    'and RESEARCH_WRITE_DATABASE_URL (isolated writable research database).'
                )
            read_parts = urlsplit(read_url)
            write_parts = urlsplit(write_url)
            same_database = (
                read_url.rstrip('/') == write_url.rstrip('/')
                or (
                    read_parts.path.rstrip('/').lower()
                    == write_parts.path.rstrip('/').lower()
                )
            )
            if same_database:
                raise RuntimeError(
                    'Research source and write databases must have different database names/paths.'
                )
            # DB uses DATABASE_URL for all writable signal/audit tables. Pin it
            # to the isolated research DB before constructing DB; historical
            # outcomes are loaded only through the read-only adapter.
            os.environ['DATABASE_URL'] = write_url
            self.outcome_model = ActualOutcomeModel(read_url)
            self.apply_actual_outcome_model = (
                os.getenv('RESEARCH_APPLY_ACTUAL_OUTCOME_MODEL', 'false').strip().lower()
                in ('1', 'true', 'yes', 'on')
            )
        elif os.getenv('DATABASE_URL', '').strip():
            raise RuntimeError(
                'Safety stop: this research branch refuses DATABASE_URL unless '
                'RESEARCH_RUNTIME=true and a distinct RESEARCH_WRITE_DATABASE_URL is set.'
            )
        self.db = DB(DB_PATH)
        self.ai = {a['symbol']: GoldAI() for a in ASSETS.values()}
        # Retire only the legacy BTC 1h paper experiment; live signals remain untouched.
        self.db.delete_paper_trial('btc_1h_trend_pullback_score65_ai60_v1')
        self.stop_event = threading.Event()
        self.last_model = 0
        self.last_train_attempt = 0
        self.last_context = {}
        self.last_diagnostics = {f'{s}|{tf}': {} for s in self.ai for tf in TIMEFRAMES}
        self.last_scan_at = {f'{s}|{tf}': 0 for s in self.ai for tf in TIMEFRAMES}
        self.model_training_ok = {}
        self.scan_counts = {f'{s}|{tf}': 0 for s in self.ai for tf in TIMEFRAMES}
        self.reject_counts = {f'{s}|{tf}': {} for s in self.ai for tf in TIMEFRAMES}

    def fmt(self, n): return f'{float(n):,.2f}'
    def _completed(self, df): return df.iloc[:-1].copy() if len(df) > 1 else df

    def _context(self, tf, target_index, symbol):
        ctx = {}
        sources = {'5m': ['15m', '1h'], '15m': ['1h'], '1h': []}
        for htf in sources.get(tf, []):
            try:
                d = self._completed(add_features(fetch(symbol, htf)).dropna())
                d.index = d.index + pd.Timedelta({'15m': '15min', '1h': '1h'}[htf])
                if len(d):
                    before = d.loc[d.index <= target_index]
                    r = before.iloc[-1] if len(before) else d.iloc[0]
                    trend = 1 if r['ema20'] > r['ema50'] > r['ema200'] else (-1 if r['ema20'] < r['ema50'] < r['ema200'] else 0)
                    ctx[htf] = {'trend': trend, 'rsi': float(r['rsi']), 'macd_hist': float(r['macd_hist']), 'dist_ema20': float(r['dist_ema20'])}
            except Exception as exc:
                ctx[htf] = {'trend': 0, 'rsi': 50.0, 'macd_hist': 0.0, 'dist_ema20': 0.0, 'error': str(exc)}
        return ctx

    def _enrich(self, tf, x, symbol):
        x = x.copy()
        for htf, prefix in [('15m', 'ctx15'), ('1h', 'ctx1h')]:
            needed = (tf == '5m' and htf in ('15m', '1h')) or (tf == '15m' and htf == '1h')
            if needed:
                try:
                    h = add_features(self._completed(fetch(symbol, htf))).dropna()
                    h = h[['ema20','ema50','ema200','rsi','macd_hist','dist_ema20']].copy(); h['trend'] = 0
                    h.loc[(h.ema20 > h.ema50) & (h.ema50 > h.ema200), 'trend'] = 1
                    h.loc[(h.ema20 < h.ema50) & (h.ema50 < h.ema200), 'trend'] = -1
                    h = h.rename(columns={'trend':prefix+'_trend','rsi':prefix+'_rsi','macd_hist':prefix+'_macd_hist','dist_ema20':prefix+'_dist_ema20'}).drop(columns=['ema20','ema50','ema200'])
                    h.index = h.index + pd.Timedelta({'15m': '15min', '1h': '1h'}[htf])
                    x = pd.merge_asof(x.sort_index(), h.sort_index(), left_index=True, right_index=True, direction='backward')
                except Exception:
                    x[prefix+'_trend']=0; x[prefix+'_rsi']=50; x[prefix+'_macd_hist']=0; x[prefix+'_dist_ema20']=0
            else:
                x[prefix+'_trend']=0; x[prefix+'_rsi']=50; x[prefix+'_macd_hist']=0; x[prefix+'_dist_ema20']=0
        return x

    def _thresholds(self, tf, symbol=None):
        return thresholds_for(tf, symbol)

    def signal_text(self, s):
        side = '🟢 شراء' if s['direction'] == 'BUY' else '🔴 بيع'; p = s['ai_prob'] * 100
        asset = next((a for a in ASSETS.values() if a['symbol'] == s['symbol']), {'label': s['symbol'], 'icon': '📈'})
        return (f'🚨 <b>إشارة {asset["label"]} جديدة</b>\n\n{asset["icon"]} <b>{asset["label"]}:</b> {s["symbol"]}\n⏱️ <b>الفريم:</b> {s["timeframe"]}\n📌 <b>الاتجاه:</b> {side}\n\n🎯 <b>الدخول:</b> {self.fmt(s["entry"])}\n🛑 <b>وقف الخسارة:</b> {self.fmt(s["sl"])}\n💰 <b>الهدف:</b> {self.fmt(s["tp"])}\n⚖️ <b>RR:</b> 1:{RR:g}\n🤖 <b>درجة الجودة:</b> {s["score"]:.1f}/100\n🧠 <b>تقدير AI:</b> {p:.1f}%\n🟡 <b>الحالة:</b> انتظار التفعيل\n\n⚠️ للتحليل والتنفيذ اليدوي فقط.')

    def train_models(self):
        successes=0; expected=len(self.ai)*len(TIMEFRAMES)
        for symbol, ai in self.ai.items():
            for tf in TIMEFRAMES:
                key=f'{symbol}|{tf}'
                try:
                    history=self._completed(fetch(symbol,tf,period=MODEL_HISTORY_BARS))
                    x=self._enrich(tf,add_features(history).dropna(),symbol)
                    ok=ai.fit(tf,x,RR,divisor=DIVISOR,sl_atr_mult=SL_ATR_MULT); self.model_training_ok[key]=bool(ok)
                    if ok:
                        successes+=1
                        fit_info = ai.metrics.get(tf, {})
                        print(f"[model-fit] {symbol} {tf}: success engine={fit_info.get('engine','-')} rows={fit_info.get('deployment_training_rows', fit_info.get('training_rows','-'))}", flush=True)
                    else:
                        ai.errors.setdefault(tf,'fit_returned_false')
                        print(f"[model-fit] ERROR {symbol} {tf}: {ai.errors.get(tf, 'fit_returned_false')}", flush=True)
                except Exception as exc:
                    self.model_training_ok[key]=False; ai.errors[tf]=f'{type(exc).__name__}: {exc}'; traceback.print_exc()
        self.last_model=time.time() if successes == expected else 0
        return successes

    def scan(self, tf, symbol=GOLD_DATA_SYMBOL):
        key=f'{symbol}|{tf}'; ai=self.ai[symbol]
        diag={'symbol':symbol,'timeframe':tf,'scan_time':time.time(),'model_ready':tf in ai.models}
        self.last_scan_at[key]=diag['scan_time']; self.last_diagnostics[key]=diag
        try:
            df=fetch(symbol,tf,period=MODEL_HISTORY_BARS); diag['raw_bars']=len(df)
            if len(df) < 2:
                diag['reject']='insufficient_raw_bars'; self.last_diagnostics[key]=diag; return None
            freshness=market_bar_freshness(df.index[-1],tf)
            diag['market_data_freshness']=freshness
            if not freshness['fresh']:
                diag['reject']='stale_market_data'
                self.last_diagnostics[key]=diag
                return None
            x=self._enrich(tf,add_features(df).dropna(),symbol); diag['feature_bars']=len(x)
            if len(x)<300: diag['reject']='insufficient_feature_bars'; return None
            if tf not in ai.models: diag['reject']='model_not_ready'; return None
            row=x.iloc[-2]; diag['candle_time']=row.name.isoformat(); diag['last_raw_time']=df.index[-1].isoformat()
            # Preserve the exact decision context so BUY rejections can be
            # separated into market-regime, model, score, entry-risk and execution causes.
            for field in ('Open','High','Low','Close','atr','atr_pct','rsi','macd_hist',
                          'ema20','ema50','ema200','trend_strength','dist_ema20',
                          'dist_ema50','dist_ema200','vol_ratio','breakout_up','breakout_dn'):
                if field in row and pd.notna(row[field]):
                    diag[f'feature_{field.lower()}'] = float(row[field])
            diag['ctx15_trend'] = int(row.get('ctx15_trend', 0) or 0)
            diag['ctx1h_trend'] = int(row.get('ctx1h_trend', 0) or 0)
            diag['return_1'] = float(row.get('ret1', 0) or 0)
            diag['return_3'] = float(row.get('ret3', 0) or 0)
            diag['return_6'] = float(row.get('ret6', 0) or 0)
            probs={'BUY':ai.probability(tf,row,'BUY'),'SELL':ai.probability(tf,row,'SELL')}
            diag['buy_ai']=None if probs['BUY'] is None else round(probs['BUY'],4); diag['sell_ai']=None if probs['SELL'] is None else round(probs['SELL'],4)
            ctx=self._context(tf,row.name,symbol); self.last_context[key]=ctx; context={'trend':0}
            if tf=='5m':
                t15=ctx.get('15m',{}).get('trend',0); t1h=ctx.get('1h',{}).get('trend',0); context['trend']=1 if t15>0 and t1h>0 else (-1 if t15<0 and t1h<0 else 0)
            elif tf=='15m': context['trend']=ctx.get('1h',{}).get('trend',0)
            diag['context_trend']=context['trend']

            # The actual-outcome model is a second layer trained only on
            # previously closed real signals from the read-only source DB.
            # Its predictions are shadow diagnostics unless the isolated
            # research runtime explicitly enables candidate execution.
            candidate_probs = {}
            if self.outcome_model is not None:
                for direction in ('BUY', 'SELL'):
                    base_prob = probs.get(direction)
                    if base_prob is None:
                        candidate_probs[direction] = None
                        continue
                    base_score = round(_score_direction(row, direction, base_prob, context), 1)
                    candidate_probs[direction] = self.outcome_model.predict(
                        row, direction, round(float(base_prob), 3), base_score,
                        symbol=symbol, timeframe=tf
                    )
                diag['actual_outcome_training_rows'] = self.outcome_model.training_rows
                diag['actual_outcome_tp_rows'] = self.outcome_model.tp_rows
                diag['actual_outcome_sl_rows'] = self.outcome_model.sl_rows
                diag['actual_outcome_model_error'] = self.outcome_model.last_error
                diag['actual_outcome_ai'] = {
                    k: (round(v, 4) if v is not None else None)
                    for k, v in candidate_probs.items()
                }
                if self.apply_actual_outcome_model:
                    if not any(v is not None for v in candidate_probs.values()):
                        diag['reject'] = 'actual_outcome_model_not_ready'
                        self.last_diagnostics[key] = diag
                        return None
                    probs = candidate_probs
                    diag['probability_source'] = 'actual_outcome_meta_model'
                else:
                    diag['probability_source'] = 'original_xgboost_shadow'

            # Build both directional shadow candidates independently of live
            # acceptance filters. These are research-only and never create trades.
            shadow = {}
            for shadow_direction in ('BUY', 'SELL'):
                shadow_probs = {shadow_direction: probs.get(shadow_direction)}
                shadow_diag = {}
                candidate = build_setup(
                    x, shadow_probs, RR, DIVISOR, SL_ATR_MULT,
                    0, 0, {'trend': 0}, diagnostics=shadow_diag, min_gap=0
                )
                if candidate:
                    shadow[shadow_direction] = {
                        'entry': float(candidate['entry']), 'sl': float(candidate['sl']),
                        'tp': float(candidate['tp']), 'score': float(candidate['score']),
                        'ai_prob': float(candidate['ai_prob']),
                    }
            diag['shadow_candidates'] = shadow
            self._evaluate_pending_scan_audit(symbol, tf, x)

            min_score, min_ai=self._thresholds(tf, symbol); diag['min_score_required']=min_score; diag['min_ai_required']=min_ai
            setup=build_setup(x,probs,RR,DIVISOR,SL_ATR_MULT,min_score,min_ai,context,diagnostics=diag)
            if not setup: self.last_diagnostics[key]=diag; return None
            if not signal_direction_allowed(tf,setup['direction']):
                diag['reject']='strategy_filter_'+tf+'_'+setup['direction'].lower(); self.last_diagnostics[key]=diag; return None
            highs,lows=confirmed_pivots(df,PIVOT_LEN); rh=highs[-1][0] if highs else 0; rl=lows[-1][0] if lows else 0
            setup.update({'symbol':symbol,'timeframe':tf,'wave_key':f'{symbol}:{tf}:{rh}:{rl}:{setup["candle_time"]}'})
            if self.db.open_for(symbol,tf):
                diag['reject']='open_signal_exists'; self.last_diagnostics[key]=diag; return None
            if not getattr(self.send,'__self__',None) or not self.send.__self__.ready():
                diag['reject']='telegram_not_ready'; self.last_diagnostics[key]=diag; return None
            sid=self.db.create(setup)
            if not sid: diag['reject']='database_create_failed'; self.last_diagnostics[key]=diag; return None
            setup['id']=sid
            if not self.send(self.signal_text(setup)):
                self.db.cancel(sid,'NOT_SENT'); diag['reject']='telegram_send_failed'; self.last_diagnostics[key]=diag; return None
            diag['accepted']=True; diag['telegram_sent']=True; self.last_diagnostics[key]=diag; return setup
        except Exception as exc:
            diag['reject']=f'exception:{type(exc).__name__}:{exc}'; self.last_diagnostics[key]=diag; raise

    def _evaluate_pending_scan_audit(self, symbol, timeframe, frame):
        """Resolve shadow candidates using the same two-phase lifecycle as live signals."""
        horizon = max(1, int(SIGNAL_LABEL_HORIZON_BARS))
        completed = frame.iloc[:-1] if len(frame) > 1 else frame.iloc[0:0]
        if completed.empty:
            return
        try:
            pending = self.db.pending_scan_audit(symbol, timeframe, 2000)
        except Exception as exc:
            print(f'[scan-audit] pending read failed {symbol} {timeframe}: {type(exc).__name__}: {exc}', flush=True)
            return
        for raw_item in pending:
            try:
                item = dict(raw_item)
                signal_time = pd.Timestamp(item['candle_time'])
                future = completed.loc[completed.index > signal_time]
                if future.empty:
                    continue
                entry_window = future.iloc[:horizon]
                for direction in ('BUY', 'SELL'):
                    prefix = direction.lower()
                    entry = item.get(f'{prefix}_entry')
                    if entry is None or item.get(f'{prefix}_outcome') is not None:
                        continue
                    entry = float(entry)
                    sl = float(item[f'{prefix}_sl'])
                    tp = float(item[f'{prefix}_tp'])
                    touches = entry_window[
                        (entry_window['Low'] <= entry) & (entry_window['High'] >= entry)
                    ]
                    if touches.empty:
                        # A pending setup is only expired after 48 complete
                        # bars have passed. It is not labelled a loss.
                        if len(entry_window) >= horizon:
                            self.db.resolve_scan_audit_candidate(
                                item['id'], direction, 'NO_ENTRY', horizon
                            )
                        continue

                    activation_time = touches.index[0]
                    after_activation = future.loc[future.index >= activation_time]
                    outcome = None
                    evaluated = 0
                    for candle_time, bar in after_activation.iterrows():
                        evaluated += 1
                        high = float(bar['High'])
                        low = float(bar['Low'])
                        if candle_time == activation_time:
                            # Entry and exit order cannot be recovered from OHLC.
                            outcome = self._activation_bar_exit(
                                direction, high, low, sl, tp
                            )
                            if outcome:
                                break
                            continue
                        outcome = self._bar_exit(direction, high, low, sl, tp)
                        if outcome:
                            break

                    # An activated trade with no observed TP/SL remains open;
                    # never manufacture a TIMEOUT from the 48-bar entry window.
                    if outcome is not None:
                        self.db.resolve_scan_audit_candidate(
                            item['id'], direction, outcome, evaluated
                        )
            except Exception as exc:
                print(f"[scan-audit] resolve failed id={item.get('id')}: {type(exc).__name__}: {exc}", flush=True)

    def _record_scan_outcome(self, tf, symbol=GOLD_DATA_SYMBOL):
        key=f'{symbol}|{tf}'
        self.scan_counts[key]=self.scan_counts.get(key,0)+1
        d=self.last_diagnostics.get(key,{})
        reason=d.get('reject')
        if reason:
            counts=self.reject_counts.setdefault(key,{})
            counts[reason]=counts.get(reason,0)+1
        # Persist every scan, including rejected BUY/SELL candidates, for the
        # next 14-day diagnostic window. This is research telemetry only.
        try:
            self.db.record_scan_event(d)
        except Exception as exc:
            print(f"[scan-audit] write failed {symbol} {tf}: {type(exc).__name__}: {exc}", flush=True)

    def diagnostics_text(self):
        lines=['🔎 <b>تشخيص محرك الإشارات</b>','']
        labels={'score_below_threshold':'الـScore أقل من الحد المطلوب','ai_below_threshold':'احتمال AI أقل من الحد المطلوب','risk_out_of_range':'المخاطرة خارج النطاق','model_not_ready':'النموذج غير جاهز','open_signal_exists':'توجد إشارة مفتوحة لهذا الفريم','telegram_not_ready':'Telegram غير جاهز لاستقبال الإشارة','telegram_send_failed':'تعذر إرسال الإشارة عبر Telegram','insufficient_feature_bars':'عدد الشموع غير كافٍ','no_model_probabilities':'لا توجد نتيجة من النموذج','direction_ambiguous':'اتجاه الشراء والبيع غير واضح','against_higher_timeframe_trend':'الإشارة تعاكس اتجاه الفريم الأعلى','invalid_atr':'قيمة ATR غير صالحة','invalid_risk':'المخاطرة غير صالحة','insufficient_bars':'عدد الشموع غير كافٍ'}
        for asset in ASSETS.values():
            lines += [f'{asset["icon"]} <b>{asset["label"]}</b>','']
            for tf in TIMEFRAMES:
                key=f'{asset["symbol"]}|{tf}'; d=self.last_diagnostics.get(key,{})
                if not d: lines += [f'⏱️ <b>{tf}</b>: لم يتم الفحص بعد','']; continue
                lines += [f'⏱️ <b>{tf}</b>',f'🤖 النموذج: {"جاهز" if d.get("model_ready") else "غير جاهز"}',f'🔁 مرات الفحص المسجلة: {self.scan_counts.get(key,0)}']
                common=sorted(self.reject_counts.get(key,{}).items(),key=lambda z:z[1],reverse=True)[:3]
                if common: lines.append('📉 أكثر أسباب الرفض: '+ '، '.join(f'{labels.get(k,k)} ({v})' for k,v in common))
                if 'raw_bars' in d: lines.append(f'📚 البيانات: {d["raw_bars"]} شمعة')
                if 'candle_time' in d: lines.append(f'🕐 الشمعة: {d["candle_time"]}')
                if 'buy_ai' in d: lines.append(f'🟢 AI شراء: {d["buy_ai"]*100:.1f}%' if d['buy_ai'] is not None else '🟢 AI شراء: —')
                if 'sell_ai' in d: lines.append(f'🔴 AI بيع: {d["sell_ai"]*100:.1f}%' if d['sell_ai'] is not None else '🔴 AI بيع: —')
                if 'buy_score' in d: lines.append(f'📈 Score شراء: {d["buy_score"]:.1f}')
                if 'sell_score' in d: lines.append(f'📉 Score بيع: {d["sell_score"]:.1f}')
                if 'min_score_required' in d: lines.append(f'🎯 حد Score: {d["min_score_required"]:.0f}')
                if 'min_ai_required' in d: lines.append(f'🧠 حد AI: {d["min_ai_required"]*100:.0f}%')
                if 'context_trend' in d: lines.append(f'🧭 اتجاه الفريمات الأعلى: {d["context_trend"]:+d}')
                if d.get('reject'): lines.append(f'❌ السبب: <b>{labels.get(d["reject"],d["reject"])}</b>')
                elif d.get('accepted'): lines.append('✅ النتيجة: تم قبول الإعداد وإرسال الإشارة')
                lines.append('')
        return '\n'.join(lines)

    @staticmethod
    def _bar_exit(direction, high, low, sl, tp):
        """Resolve one OHLC bar conservatively; SL wins if both levels are touched."""
        hit_sl = low <= sl if direction == 'BUY' else high >= sl
        hit_tp = high >= tp if direction == 'BUY' else low <= tp
        if hit_sl:
            return 'SL'
        if hit_tp:
            return 'TP'
        return None

    @staticmethod
    def _activation_bar_exit(direction, high, low, sl, tp):
        hit_sl = low <= sl if direction == 'BUY' else high >= sl
        hit_tp = high >= tp if direction == 'BUY' else low <= tp
        return 'SL' if hit_sl or hit_tp else None

    def monitor(self):
        while not self.stop_event.is_set():
            for s in self.db.all_open():
                try:
                    symbol=s['symbol']
                    asset=next((a for a in ASSETS.values() if a['symbol']==symbol), {'label':symbol,'icon':'📈'})
                    df=fetch(symbol,s['timeframe'])
                    if df is None or len(df)<2:
                        continue
                    # The last bar is still forming. Use it only to detect a
                    # pending Entry touch; exits are resolved once its OHLC is final.
                    completed=df.iloc[:-1]
                    if s['status']=='WAITING':
                        after=pd.Timestamp(s['candle_time'])
                        pending=df.loc[df.index > after]
                        entry_horizon=max(1,int(SIGNAL_LABEL_HORIZON_BARS))
                        entry_window=pending.iloc[:entry_horizon]
                        touched=entry_window[
                            (entry_window['Low'] <= float(s['entry'])) &
                            (entry_window['High'] >= float(s['entry']))
                        ]
                        if touched.empty:
                            # Do not expire on an incomplete 48th candle.
                            # Only complete candles consume the pending-entry budget.
                            completed_pending=completed.loc[completed.index > after]
                            if len(completed_pending) >= entry_horizon:
                                self.db.cancel(s['id'],'ENTRY_EXPIRED_48_BARS')
                                self.send(
                                    f'⌛ <b>انتهت صلاحية انتظار الدخول — {asset["label"]}</b>\\n'
                                    f'لم يصل السعر إلى مستوى الدخول خلال {entry_horizon} شمعة مكتملة؛ '
                                    'أُلغيت الإشارة دون تسجيلها كصفقة خاسرة.'
                                )
                            continue
                        activation_time=touched.index[0]
                        self.db.activate(s['id'],s['entry'],activation_time.isoformat())
                        self.send(f'🟢 <b>تم تفعيل صفقة {asset["label"]}</b>\\n\\n⏱️ {s["timeframe"]}\\n📍 الدخول: {self.fmt(s["entry"])}\\n🛑 SL: {self.fmt(s["sl"])}\\n🎯 TP: {self.fmt(s["tp"])}')
                        # If the Entry candle has already closed, OHLC cannot
                        # prove whether SL/TP happened before Entry. Match the
                        # backtest's conservative ambiguous-entry treatment.
                        if activation_time in completed.index:
                            bar=completed.loc[activation_time]
                            outcome=self._activation_bar_exit(s['direction'],float(bar['High']),float(bar['Low']),float(s['sl']),float(s['tp']))
                            if outcome:
                                price=float(s['sl'] if outcome=='SL' else s['tp'])
                                self.db.close(s['id'],outcome,price)
                                self.send(f'❌ <b>إغلاق محافظ في شمعة الدخول — {asset["label"]}</b>\\nتم احتساب النتيجة {outcome} بسبب تعذّر معرفة ترتيب لمس الدخول ومستوى الخروج داخل الشمعة.')
                    elif s['status']=='ACTIVE':
                        activation_time=s['activation_candle_time']
                        if not activation_time:
                            # Legacy active rows predate this field. Start
                            # monitoring from the currently forming candle.
                            activation_time=df.index[-1].isoformat()
                            self.db.set_activation_candle(s['id'],activation_time)
                            continue
                        activation_time=pd.Timestamp(activation_time)
                        eligible=completed.loc[completed.index >= activation_time]
                        if eligible.empty:
                            continue
                        outcome=None
                        exit_price=None
                        exit_time=None
                        for candle_time,bar in eligible.iterrows():
                            # The activation candle is always ambiguous: if an
                            # exit level is touched, score it as SL conservatively.
                            result=(self._activation_bar_exit(s['direction'],float(bar['High']),float(bar['Low']),float(s['sl']),float(s['tp'])) if candle_time == activation_time else self._bar_exit(s['direction'],float(bar['High']),float(bar['Low']),float(s['sl']),float(s['tp'])))
                            if result:
                                outcome=result
                                exit_price=float(s['sl'] if result=='SL' else s['tp'])
                                exit_time=candle_time
                                break
                        if outcome:
                            self.db.close(s['id'],outcome,exit_price)
                            if outcome=='SL':
                                self.send(f'❌ <b>ضرب وقف الخسارة — {asset["label"]}</b>\\n⏱️ {s["timeframe"]}\\n💵 السعر: {self.fmt(exit_price)}')
                            else:
                                self.send(f'✅ <b>تحقق الهدف TP — {asset["label"]}</b>\\n⏱️ {s["timeframe"]}\\n💵 السعر: {self.fmt(exit_price)}\\n🎉 نتيجة: +{RR:g}R')
                except Exception as exc:
                    print(f'[monitor] ERROR signal={s.get("id")}: {type(exc).__name__}: {exc}',flush=True)
                    traceback.print_exc()
            time.sleep(MONITOR_SECONDS)


    def scanner(self):
        if self.stop_event.wait(15): return
        while not self.stop_event.is_set():
            try:
                now=time.time()
                missing_models=any(tf not in ai.models for ai in self.ai.values() for tf in TIMEFRAMES)
                refresh_due=now-self.last_model>MODEL_REFRESH_HOURS*3600
                retry_ready=now-self.last_train_attempt>=300
                if (refresh_due or missing_models) and retry_ready:
                    self.last_train_attempt=now; self.train_models()
                for symbol in self.ai:
                    for tf in TIMEFRAMES:
                        try:
                            result = self.scan(tf,symbol)
                            self._record_scan_outcome(tf,symbol)
                            d = self.last_diagnostics.get(f'{symbol}|{tf}', {})
                            print(
                                f"[scan] {symbol} {tf}: "
                                f"result={'SENT' if result else 'NO_SIGNAL'} "
                                f"model_ready={d.get('model_ready')} "
                                f"bars={d.get('raw_bars','-')} "
                                f"candle={d.get('candle_time','-')} "
                                f"buy_ai={d.get('buy_ai','-')} sell_ai={d.get('sell_ai','-')} "
                                f"buy_score={d.get('buy_score','-')} sell_score={d.get('sell_score','-')} "
                                f"risk_atr={d.get('risk_atr','-')} "
                                f"reject={d.get('reject','-')}"
                            )
                        except Exception as exc:
                            self._record_scan_outcome(tf,symbol)
                            print(f"[scan] ERROR {symbol} {tf}: {type(exc).__name__}: {exc}")
                            traceback.print_exc()
            except Exception:
                traceback.print_exc()
            time.sleep(SCAN_SECONDS)

    @staticmethod
    def _realized_r(row):
        """Return outcome in R; this signal ledger contains no broker transaction costs."""
        try:
            risk = abs(float(row['entry']) - float(row['sl']))
            if not risk or not pd.notna(risk):
                return None
            result = row.get('result')
            if result == 'TP':
                return abs(float(row['tp']) - float(row['entry'])) / risk
            if result == 'SL':
                return -1.0
            close_price = row.get('close_price')
            if result == 'TIMEOUT' and close_price is not None:
                move = float(close_price) - float(row['entry'])
                if row.get('direction') == 'SELL':
                    move = -move
                return move / risk
            return 0.0
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None

    @staticmethod
    def _performance_summary(trades):
        ordered = sorted(trades, key=lambda item: (str(item.get('closed_at') or ''), int(item.get('id') or 0)))
        values = [float(item['_r']) for item in ordered]
        winners = [value for value in values if value > 1e-12]
        losers = [value for value in values if value < -1e-12]
        gross_profit, gross_loss = sum(winners), abs(sum(losers))
        equity = peak = max_dd = 0.0
        win_streak = loss_streak = max_win_streak = max_loss_streak = 0
        for value in values:
            equity += value
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)
            if value > 1e-12:
                win_streak += 1; loss_streak = 0
            elif value < -1e-12:
                loss_streak += 1; win_streak = 0
            else:
                win_streak = loss_streak = 0
            max_win_streak = max(max_win_streak, win_streak)
            max_loss_streak = max(max_loss_streak, loss_streak)
        count = len(values)
        return {
            'trades': count, 'wins': len(winners), 'losses': len(losers),
            'flats': count - len(winners) - len(losers),
            'win_rate': 100.0 * len(winners) / count if count else 0.0,
            'net_r': sum(values), 'expectancy': sum(values) / count if count else 0.0,
            'profit_factor': gross_profit / gross_loss if gross_loss else (float('inf') if gross_profit else 0.0),
            'avg_win': sum(winners) / len(winners) if winners else 0.0,
            'avg_loss': sum(losers) / len(losers) if losers else 0.0,
            'max_drawdown': max_dd, 'max_win_streak': max_win_streak,
            'max_loss_streak': max_loss_streak,
        }

    @staticmethod
    def _fmt_performance(summary):
        pf = summary['profit_factor']
        pf_text = '∞' if pf == float('inf') else f'{pf:.2f}'
        return (f"{summary['trades']} صفقة | WR {summary['win_rate']:.1f}% | "
                f"R الإجمالي {summary['net_r']:+.2f}R | Exp {summary['expectancy']:+.2f}R | Profit Factor {pf_text}")

    @staticmethod
    def _cost_adjusted_summary(trades, cost_r):
        adjusted = []
        for row in trades:
            item = dict(row)
            item['_r'] = float(item['_r']) - float(cost_r)
            adjusted.append(item)
        return Engine._performance_summary(adjusted)

    @staticmethod
    def _performance_cohorts(trades, field, bands):
        """Group real closed signals by a stored confidence/score band."""
        grouped = {}
        for row in trades:
            raw = row.get(field)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not pd.notna(value):
                continue
            band_label = None
            for label, lower, upper in bands:
                if value >= lower and (upper is None or value < upper):
                    band_label = label
                    break
            if band_label is None:
                continue
            key = (
                str(row.get('symbol') or ''),
                str(row.get('timeframe') or ''),
                str(row.get('direction') or ''),
                band_label,
            )
            grouped.setdefault(key, []).append(row)

        results = []
        for (symbol, timeframe, direction, band), members in grouped.items():
            summary = Engine._performance_summary(members)
            pf = summary['profit_factor']
            results.append({
                'symbol': symbol,
                'timeframe': timeframe,
                'direction': direction,
                'band': band,
                'trades': summary['trades'],
                'wins': summary['wins'],
                'losses': summary['losses'],
                'win_rate_pct': summary['win_rate'],
                'net_r': summary['net_r'],
                'expectancy_r': summary['expectancy'],
                'profit_factor': None if pf == float('inf') else pf,
                'profit_factor_infinite': pf == float('inf'),
                'small_sample': summary['trades'] < 20,
            })
        return sorted(
            results,
            key=lambda row: (
                row['symbol'], row['timeframe'], row['direction'], row['band']
            ),
        )

    @staticmethod
    def _performance_cross_cohorts(trades, score_bands, ai_bands):
        """Group closed signals by joint Score x AI band, keeping symbol/timeframe/side separate."""
        def find_band(raw, bands):
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return None
            if not pd.notna(value) or value in (float('inf'), float('-inf')):
                return None
            for label, lower, upper in bands:
                if value >= lower and (upper is None or value < upper):
                    return label
            return None

        grouped = {}
        for row in trades:
            score_band = find_band(row.get('score'), score_bands)
            ai_band = find_band(row.get('ai_prob'), ai_bands)
            if score_band is None or ai_band is None:
                continue
            key = (
                str(row.get('symbol') or ''),
                str(row.get('timeframe') or ''),
                str(row.get('direction') or ''),
                score_band,
                ai_band,
            )
            grouped.setdefault(key, []).append(row)

        score_order = {label: index for index, (label, _, _) in enumerate(score_bands)}
        ai_order = {label: index for index, (label, _, _) in enumerate(ai_bands)}
        results = []
        for (symbol, timeframe, direction, score_band, ai_band), members in grouped.items():
            summary = Engine._performance_summary(members)
            pf = summary['profit_factor']
            results.append({
                'symbol': symbol,
                'timeframe': timeframe,
                'direction': direction,
                'score_band': score_band,
                'ai_band': ai_band,
                'trades': summary['trades'],
                'wins': summary['wins'],
                'losses': summary['losses'],
                'flats': summary['flats'],
                'win_rate_pct': summary['win_rate'],
                'net_r': summary['net_r'],
                'expectancy_r': summary['expectancy'],
                'profit_factor': None if pf == float('inf') else pf,
                'profit_factor_infinite': pf == float('inf'),
                'small_sample': summary['trades'] < 20,
            })
        return sorted(
            results,
            key=lambda row: (
                row['symbol'], row['timeframe'], row['direction'],
                score_order[row['score_band']], ai_order[row['ai_band']],
            ),
        )
    def signal_performance_cohorts(self, limit=10000):
        """Actual closed-signal results grouped by stored AI probability and Score."""
        limit = max(1, min(int(limit), 10000))
        recent = [dict(row) for row in self.db.recent(limit)]
        closed_rows = [row for row in recent if row.get('status') == 'CLOSED']
        trades = []
        for row in closed_rows:
            realized = self._realized_r(row)
            if realized is None or not pd.notna(realized):
                continue
            item = dict(row)
            item['_r'] = float(realized)
            trades.append(item)

        ai_bands = (
            ('<30%', 0.0, 0.30),
            ('30–40%', 0.30, 0.40),
            ('40–50%', 0.40, 0.50),
            ('50–60%', 0.50, 0.60),
            ('60%+', 0.60, None),
        )
        score_bands = (
            ('<60', 0.0, 60.0),
            ('60–65', 60.0, 65.0),
            ('65–70', 65.0, 70.0),
            ('70–75', 70.0, 75.0),
            ('75+', 75.0, None),
        )
        ai_cohorts = self._performance_cohorts(trades, 'ai_prob', ai_bands)
        score_cohorts = self._performance_cohorts(trades, 'score', score_bands)
        joint_cohorts = self._performance_cross_cohorts(trades, score_bands, ai_bands)
        joint_covered = sum(row['trades'] for row in joint_cohorts)
        return {
            'source': 'closed_signals_ledger_not_scan_audit_shadow',
            'records_examined': len(recent),
            'closed_records': len(closed_rows),
            'closed_trades_with_valid_r': len(trades),
            'ai_probability_bands': ai_cohorts,
            'score_bands': score_cohorts,
            'score_ai_joint_cohorts': joint_cohorts,
            'score_ai_joint_covered_records': joint_covered,
            'score_ai_joint_missing_metadata_records': len(trades) - joint_covered,
        }

    def stats_text(self):
        # The report deliberately uses only the most recent 10,000 stored signal
        # records and excludes WAITING/ACTIVE/CANCELLED rows from performance.
        recent = [dict(row) for row in self.db.recent(10000)]
        lines = [
            '📊 <b>تقرير الأداء التشخيصي حسب الأصل والفريم والاتجاه</b>',
            'النطاق: آخر 10,000 سجل محفوظ كحد أقصى؛ وتُحتسب الصفقات المغلقة ذات نتيجة قابلة للحساب فقط.',
            'النتائج بوحدة R قبل السبريد والانزلاق وعمولات الوسيط الفعلية. حساسية 0.05R و0.10R افتراضات وليست رسوم وسيط مؤكدة.',
        ]
        for asset in ASSETS.values():
            symbol = asset['symbol']
            ai = self.ai[symbol]
            asset_rows = [row for row in recent if row['symbol'] == symbol]
            closed = [row for row in asset_rows if row['status'] == 'CLOSED']
            waiting = sum(row['status'] == 'WAITING' for row in asset_rows)
            active = sum(row['status'] == 'ACTIVE' for row in asset_rows)
            targets = sum(row.get('result') == 'TP' for row in closed)
            stops = sum(row.get('result') == 'SL' for row in closed)
            timeouts = sum(row.get('result') == 'TIMEOUT' for row in closed)
            trades = []
            for row in closed:
                realized = self._realized_r(row)
                if realized is not None and pd.notna(realized):
                    enriched = dict(row)
                    enriched['_r'] = float(realized)
                    trades.append(enriched)
            overall = self._performance_summary(trades)
            scores = [float(row['score']) for row in trades if row.get('score') is not None]
            probabilities = [float(row['ai_prob']) for row in trades if row.get('ai_prob') is not None]
            pf = overall['profit_factor']
            pf_text = '∞' if pf == float('inf') else f'{pf:.2f}'
            lines.extend([
                '', f"{asset['icon']} <b>{asset['label']}</b>",
                f'📌 بانتظار الدخول: {waiting} | 🟢 مفعّلة: {active} | 🔒 مغلقة: {len(closed)}',
                f'✅ TP: {targets} | ❌ SL: {stops} | ⏳ TIMEOUT: {timeouts}',
                f"📈 رابحة/خاسرة/تعادل حسب R: {overall['wins']}/{overall['losses']}/{overall['flats']}",
                f"🎯 نسبة الصفقات ذات R موجب: <b>{overall['win_rate']:.1f}%</b>",
                f"⚖️ إجمالي R: <b>{overall['net_r']:+.2f}R</b> | Expectancy: {overall['expectancy']:+.3f}R/صفقة",
                f"💰 متوسط الربح: {overall['avg_win']:+.2f}R | متوسط الخسارة: {overall['avg_loss']:+.2f}R | Profit Factor: {pf_text}",
                f"📉 أقصى تراجع: {overall['max_drawdown']:.2f}R | أطول سلسلة ربح/خسارة: {overall['max_win_streak']}/{overall['max_loss_streak']}",
            ])
            if scores:
                lines.append(f'🧮 متوسط Score: {sum(scores) / len(scores):.1f}/100')
            if probabilities:
                lines.append(f'🧠 متوسط AI: {sum(probabilities) / len(probabilities) * 100:.1f}%')
            for cost in (0.05, 0.10):
                cost_summary = self._cost_adjusted_summary(trades, cost)
                cost_pf = cost_summary['profit_factor']
                cost_pf_text = '∞' if cost_pf == float('inf') else f'{cost_pf:.2f}'
                lines.append(
                    f"🧾 حساسية تكلفة {cost:.2f}R/صفقة: صافي {cost_summary['net_r']:+.2f}R | "
                    f"Exp {cost_summary['expectancy']:+.3f}R | PF {cost_pf_text}"
                )

            lines.append('⏱️ <b>تفصيل الفريمات والاتجاهات</b>')
            for tf in TIMEFRAMES:
                tf_trades = [row for row in trades if row.get('timeframe') == tf]
                tf_summary = self._performance_summary(tf_trades)
                lines.append(f"\n<b>{tf}</b>: {self._fmt_performance(tf_summary)} | DD {tf_summary['max_drawdown']:.2f}R")
                for direction in ('BUY', 'SELL'):
                    directional = [row for row in tf_trades if row.get('direction') == direction]
                    summary = self._performance_summary(directional)
                    label = '🟢 شراء' if direction == 'BUY' else '🔴 بيع'
                    if not directional:
                        lines.append(f'  {label}: لا توجد صفقات مغلقة.')
                        continue
                    lines.append(f'  {label}: {self._fmt_performance(summary)} | DD {summary["max_drawdown"]:.2f}R')
                    for cost in (0.05, 0.10):
                        adjusted = self._cost_adjusted_summary(directional, cost)
                        adjusted_pf = adjusted['profit_factor']
                        adjusted_pf_text = '∞' if adjusted_pf == float('inf') else f'{adjusted_pf:.2f}'
                        lines.append(
                            f'    بعد تكلفة افتراضية {cost:.2f}R: {adjusted["net_r"]:+.2f}R | '
                            f'Exp {adjusted["expectancy"]:+.3f}R | PF {adjusted_pf_text}'
                        )
                    if len(directional) < 20:
                        lines.append('    ⚠️ عينة صغيرة؛ لا يُعتمد عليها وحدها لتغيير شروط التداول.')

            ai_bands = (
                ('<30%', 0.0, 0.30), ('30–40%', 0.30, 0.40),
                ('40–50%', 0.40, 0.50), ('50–60%', 0.50, 0.60),
                ('60%+', 0.60, None),
            )
            ai_cohorts = self._performance_cohorts(trades, 'ai_prob', ai_bands)
            lines.append('\n🧪 <b>نتائج الصفقات الفعلية حسب نطاق AI</b>')
            shown_cohorts = 0
            for tf in TIMEFRAMES:
                for direction in ('BUY', 'SELL'):
                    for cohort in ai_cohorts:
                        if cohort['timeframe'] != tf or cohort['direction'] != direction or cohort['trades'] < 3:
                            continue
                        label = 'شراء' if direction == 'BUY' else 'بيع'
                        warning = ' ⚠️ عينة صغيرة' if cohort['small_sample'] else ''
                        lines.append(
                            f"  {tf} {label} AI {cohort['band']}: n={cohort['trades']} | "
                            f"WR {cohort['win_rate_pct']:.1f}% | R {cohort['net_r']:+.2f} | "
                            f"Exp {cohort['expectancy_r']:+.3f}{warning}"
                        )
                        shown_cohorts += 1
            if not shown_cohorts:
                lines.append('  لا توجد مجموعات AI تضم ثلاث صفقات مغلقة على الأقل.')

            score_bands = (
                ('<60', 0.0, 60.0), ('60–65', 60.0, 65.0),
                ('65–70', 65.0, 70.0), ('70–75', 70.0, 75.0),
                ('75+', 75.0, None),
            )
            joint_cohorts = self._performance_cross_cohorts(trades, score_bands, ai_bands)
            joint_covered = sum(row['trades'] for row in joint_cohorts)
            lines.append('\n🧩 <b>نتائج تقاطع Score × AI للصفقات المغلقة</b>')
            lines.append(
                '  تغطية التقاطع: {}/{} صفقة؛ بيانات Score أو AI غير المتاحة: {}.'.format(
                    joint_covered, len(trades), len(trades) - joint_covered
                )
            )
            shown_joint = 0
            for tf in TIMEFRAMES:
                for direction in ('BUY', 'SELL'):
                    for cohort in joint_cohorts:
                        if cohort['timeframe'] != tf or cohort['direction'] != direction or cohort['trades'] < 3:
                            continue
                        label = 'شراء' if direction == 'BUY' else 'بيع'
                        warning = ' ⚠️ عينة صغيرة' if cohort['small_sample'] else ''
                        pf_text = '∞' if cohort['profit_factor_infinite'] else format(cohort['profit_factor'], '.2f')
                        lines.append(
                            '  {} {} Score {} × AI {}: n={} | WR {:.1f}% | R {:+.2f} | Exp {:+.3f} | PF {}{}'.format(
                                tf, label, cohort['score_band'], cohort['ai_band'],
                                cohort['trades'], cohort['win_rate_pct'], cohort['net_r'],
                                cohort['expectancy_r'], pf_text, warning
                            )
                        )
                        shown_joint += 1
            if not shown_joint:
                lines.append('  لا توجد مجموعات مشتركة تضم ثلاث صفقات مغلقة على الأقل.')
            lines.append('  التفاصيل الكاملة، بما فيها المجموعات الأصغر، متاحة في بيانات /signal-performance.')

            lines.append('\n🧠 <b>تشخيص جودة نموذج AI حسب الفريم والاتجاه</b>')
            metrics = ai.info()
            for tf in TIMEFRAMES:
                value = metrics.get(tf, {})
                if not value:
                    lines.append(f"{tf}: ❌ {ai.errors.get(tf, 'بيانات النموذج غير متوفرة')}")
                    continue
                def metric_text(key):
                    raw = value.get(key)
                    return f'{float(raw):.3f}' if raw is not None else '—'
                training_rows = int(value.get('training_rows', 0) or 0)
                deployment_rows = int(value.get('deployment_training_rows', training_rows) or 0)
                lines.append(
                    f"{tf}: {value.get('engine', '-')} | AUC مجمّع {metric_text('auc')} | "
                    f"AUC متوسط اتجاهي {metric_text('directional_macro_auc')} | "
                    f"Accuracy مجمّع {metric_text('accuracy')} | Precision {metric_text('precision')} | "
                    f"Recall {metric_text('recall')} | PR-AUC مجمّع {metric_text('pr_auc')} | "
                    f"PR-AUC متوسط اتجاهي {metric_text('directional_macro_pr_auc')} | "
                    f"تدريب للتحقق {training_rows:,} | إعادة تدريب نهائية {deployment_rows:,}"
                )
                if value.get('validation_rows') is not None:
                    lines.append(
                        f"  تحقق: {int(value['validation_rows']):,} صف | "
                        f"إيجابي {float(value.get('validation_positive_rate', 0.0))*100:.1f}% | "
                        f"خط أساس Accuracy {float(value.get('validation_baseline_accuracy', 0.0))*100:.1f}% | "
                        f"مقاييس التصنيف عند عتبة 50%"
                    )
                for label, prefix in (('BUY', 'buy'), ('SELL', 'sell')):
                    rows = value.get(f'{prefix}_validation_rows')
                    lines.append(
                        f"  AUC {label}: {metric_text(prefix+'_auc')} | n={int(rows or 0)} | "
                        f"إيجابي {float(value.get(prefix+'_positive_rate') or 0.0)*100:.1f}% | "
                        f"خط أساس {float(value.get(prefix+'_baseline_accuracy') or 0.0)*100:.1f}% | "
                        f"Precision@0.50 {metric_text(prefix+'_thr_0_50_precision')} | "
                        f"Recall@0.50 {metric_text(prefix+'_thr_0_50_recall')} | "
                        f"PR-AUC {metric_text(prefix+'_pr_auc')} | "
                        f"Brier {metric_text(prefix+'_brier')} | "
                        f"Brier Skill {metric_text(prefix+'_brier_skill')}"
                    )
                    for cutoff in (0.30, 0.40, 0.50, 0.60):
                        suffix = f'{cutoff:.2f}'.replace('.', '_')
                        lift = value.get(prefix+'_thr_'+suffix+'_precision_lift')
                        lift_text = f"{float(lift)*100:+.1f} نقطة مئوية" if lift is not None else '—'
                        lines.append(
                            f"    عتبة {cutoff:.0%}: Precision {metric_text(prefix+'_thr_'+suffix+'_precision')} "
                            f"(فرق عن معدل الإيجابية {lift_text}) | "
                            f"Recall {metric_text(prefix+'_thr_'+suffix+'_recall')} | "
                            f"F1 {metric_text(prefix+'_thr_'+suffix+'_f1')} | "
                            f"توقع إيجابي {float(value.get(prefix+'_thr_'+suffix+'_predicted_positive_rate') or 0.0)*100:.1f}%"
                        )
            lines.append(
                'ℹ️ مقاييس AI من عينة التحقق التاريخية وليست نسبة نجاح الصفقات. '
                'Accuracy تُقرأ بجانب خط الأساس وتوزيع الفئات، ولا تكفي وحدها للحكم.'
            )
        return '\n'.join(lines)

    def start(self):
        """Start the background market scanner and open-trade monitor."""
        if getattr(self, "_started", False):
            return
        self._started = True
        self.stop_event.clear()
        threading.Thread(
            target=self.scanner,
            name="market-scanner",
            daemon=True,
        ).start()
        threading.Thread(
            target=self.monitor,
            name="trade-monitor",
            daemon=True,
        ).start()
