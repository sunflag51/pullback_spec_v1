"""指定条件再現版 v1.0 / Streamlit. Research, not automatic orders."""
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import pandas as pd

VERSION = '指定条件改善版 v3.0'
OHLCV = ['Open','High','Low','Close','Volume']

@dataclass(frozen=True)
class Settings:
    box_lookback: int = 35
    high_zone_pct: float = 5.0
    squeeze_range_pct: float = 4.5
    upper_wick_count_th: int = 2
    rs_period: int = 20
    rs_rebound_min_pct: float = 1.0
    stop_buffer_pct: float = 1.5
    valley_tolerance_pct: float = 5.0
    previous_box: bool = False  # comparison only; default matches request

def resolve_benchmark_auto(ticker, manual=None):
    if manual and manual.strip(): return manual.strip().upper()
    t = ticker.strip().upper()
    for suffix, bench in [('.T','^N225'),('.HK','^HSI'),('.L','^FTSE'),('.DE','^GDAXI'),('.TO','^GSPTSE'),('-USD','BTC-USD')]:
        if t.endswith(suffix): return bench
    return '^GSPC'

def normalize_data(raw, ticker=None):
    """Daily exchange-local date, no forward fill; reject malformed candles."""
    d = raw.copy()
    if isinstance(d.columns, pd.MultiIndex):
        if ticker:
            for level in range(d.columns.nlevels):
                if ticker in d.columns.get_level_values(level):
                    d = d.xs(ticker, axis=1, level=level); break
        if isinstance(d.columns,pd.MultiIndex):
            for level in range(d.columns.nlevels):
                if set(OHLCV).issubset(set(d.columns.get_level_values(level))):
                    d.columns = d.columns.get_level_values(level); break
    if not set(OHLCV).issubset(d.columns) or d.columns.duplicated().any():
        raise ValueError('OHLCVの列を一意に取得できません。')
    d = d[OHLCV].apply(pd.to_numeric, errors='coerce')
    idx = pd.DatetimeIndex(pd.to_datetime(d.index))
    if idx.tz is not None: idx = idx.tz_localize(None)
    d.index = idx.normalize()
    d = d.sort_index().loc[lambda x: ~x.index.duplicated(keep='last')]
    d = d.replace([np.inf,-np.inf], np.nan).dropna()
    valid = ((d[['Open','High','Low','Close']]>0).all(axis=1)&(d.Volume>=0)&
             (d.High>=d[['Open','Close','Low']].max(axis=1))&
             (d.Low<=d[['Open','Close','High']].min(axis=1)))
    return d.loc[valid].copy()

def prepare_indicators(d):
    x = d.copy(); c,h,l,v = x.Close,x.High,x.Low,x.Volume
    for n in (20,50,200): x[f'SMA{n}']=c.rolling(n,min_periods=n).mean()
    rng=h-l
    mult=((2*c-h-l)/rng.replace(0,np.nan)).where(rng!=0,0.)
    x['CMF']=(mult*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    x['OBV']=(np.sign(c.diff()).fillna(0)*v).cumsum()
    lo=x.OBV.rolling(60).min(); hi=x.OBV.rolling(60).max()
    x['OBV_norm']=(100*(x.OBV-lo)/(hi-lo).replace(0,np.nan)).where(hi!=lo,50.)
    tp=(h+l+c)/3; flow=tp*v; delta=tp.diff()
    pos=flow.where(delta>0,0.).rolling(14).sum(); neg=flow.where(delta<0,0.).rolling(14).sum()
    x['MFI']=100*pos/(pos+neg).replace(0,np.nan)
    x['MFI']=x.MFI.where(~((pos==0)&(neg==0)),50.)
    return x

def detect_stage2(x):
    r=x.iloc[-1]; m200=r.SMA200 if pd.notna(r.SMA200) else r.SMA50
    checks={'終値 > SMA50': bool(r.Close>r.SMA50), 'SMA50 >= SMA200（不足時代用）':bool(r.SMA50>=m200),
        'SMA20[-1] > SMA20[-5]':bool(len(x)>=5 and x.SMA20.iloc[-5:].notna().all() and r.SMA20>x.SMA20.iloc[-5]),
        'SMA50[-1] > SMA50[-10]':bool(len(x)>=10 and x.SMA50.iloc[-10:].notna().all() and r.SMA50>x.SMA50.iloc[-10])}
    return {'is_stage2':all(checks.values()),'stage_checks':checks,'sma200_fallback':bool(pd.isna(r.SMA200))}

def detect_rebound_sign(x):
    r,p=x.iloc[-1],x.iloc[-2]; width=r.High-r.Low
    checks={'長い下ヒゲ':bool(width>0 and (min(r.Open,r.Close)-r.Low)/width>=0.35 and r.Close>=r.Low),
        '前日超え陽線':bool(r.Close>r.Open and r.Close>p.Close),'前日高値突破':bool(r.Close>p.High)}
    return {'has_rebound':any(checks.values()),'rebound_checks':checks}

def get_box(x,s):
    b=x.iloc[:-1].tail(s.box_lookback) if s.previous_box else x.tail(s.box_lookback)
    if len(b)<s.box_lookback: raise ValueError('ボックス期間のデータ不足')
    return {'valley':float(b.Low.min()),'box_high':float(b.High.max()),'poc':float(b.loc[b.Volume.idxmax(),'Close']), 'poc_date':str(b.Volume.idxmax().date())}

def analyze_high_zone_and_distribution(x, box_high, s=Settings()):
    r=x.iloc[-1]; c=r.Close; vol20=float(x.Volume.tail(20).mean()); vol5=float(x.Volume.tail(5).mean())
    high_zone=bool((box_high-c)/box_high*100<=s.high_zone_pct)
    range5=float((x.High.tail(5).max()-x.Low.tail(5).min())/c*100)
    squeeze=bool(high_zone and range5<=s.squeeze_range_pct and vol5<=vol20*1.05)
    bars=x.tail(10); body=(bars.Close-bars.Open).abs(); upper=bars.High-bars[['Open','Close']].max(axis=1)
    near=(box_high-bars.High)/box_high*100<=s.high_zone_pct
    wick=near & (bars.Close<bars.Open) & (upper>body.clip(lower=1e-6)*3.0)
    heavy=wick & (bars.Volume>=vol20*1.5) & (vol20>0)
    light=wick & ~heavy
    nh,nl=int(heavy.sum()),int(light.sum())
    cmf=float(r.CMF); cmf_delta=float(cmf-x.CMF.iloc[-11]) if len(x)>=11 else np.nan
    cmf_bad=bool(cmf<-.05 or (high_zone and cmf_delta<-.12 and cmf<.02))
    # t-15 through t-5 inclusive, compared with t-4 through t.
    a=x.OBV_norm.iloc[-16:-5]; b=x.OBV_norm.tail(5)
    obv_known=bool(len(a)==11 and a.notna().all() and len(b)==5 and b.notna().all())
    obv_drop=float(a.max()-b.max()) if obv_known else np.nan
    obv_bad=bool(high_zone and obv_known and obv_drop>18.)
    danger=bool(nh>=s.upper_wick_count_th or (nh>=1 and (cmf_bad or obv_bad)) or (cmf_bad and obv_bad))
    reasons=[]; notes=[]
    if nh>=s.upper_wick_count_th: reasons.append('出来高急増・長い上ヒゲ陰線が複数')
    if nh>=1 and (cmf_bad or obv_bad): reasons.append('上ヒゲ陰線と需給悪化の一致')
    if cmf_bad and obv_bad: reasons.append('CMFとOBVの同時悪化')
    if nh==1: notes.append('出来高急増上ヒゲ陰線1本（単独ではDANGERにしない）')
    if nl>=2 and not squeeze: notes.append('出来高急増なしの上ヒゲ陰線が複数（利確消化の可能性）')
    if squeeze and not danger: notes.append('高値圏圧縮・経過観察')
    return dict(in_high_zone=high_zone,is_high_squeeze=squeeze,range5_pct=range5,vol5=vol5,vol20=vol20,
        heavy_dist_bars=nh,light_upper_wicks=nl,cmf_deteriorating=cmf_bad,cmf_delta10=cmf_delta,
        obv_deteriorating=obv_bad,obv_peak_drop=obv_drop,obv_comparison_known=obv_known,
        is_confirmed_danger=danger,danger_reasons=reasons,minor_notes=notes)

def analyze_rs_vs_benchmark(x, benchmark, s=Settings()):
    z=pd.concat([x.Close.rename('stock'),benchmark.Close.rename('bench')],axis=1,join='inner').dropna()
    # Even if benchmark includes future values, inner join only uses x dates.
    rs=z.stock/z.bench*100
    known=len(rs)>=max(s.rs_period+5,10)
    result=dict(rs_known=bool(known),rs_last_date=str(rs.index[-1].date()) if len(rs) else 'なし',
        rs_change_pct=np.nan,rs_now=np.nan,rs_ma10=np.nan,rs_rebound_pct=np.nan,is_strong=False,is_rebounding=False)
    if known:
        now=float(rs.iloc[-1]); ma=float(rs.tail(10).mean()); change=(now/rs.iloc[-1-s.rs_period]-1)*100; rebound=(now/rs.tail(10).min()-1)*100
        result.update(rs_now=now,rs_ma10=ma,rs_change_pct=float(change),rs_rebound_pct=float(rebound),
                      is_strong=bool(change>0 and now>=ma),is_rebounding=bool(rebound>=s.rs_rebound_min_pct and now>rs.iloc[-2]))
    return result

def evaluate_pullback(x, benchmark, s=Settings()):
    if len(x)<max(60,s.box_lookback+int(s.previous_box)): raise ValueError('有効日足60本以上が必要です。')
    r=x.iloc[-1]; b=get_box(x,s); stage=detect_stage2(x); reb=detect_rebound_sign(x)
    dist=analyze_high_zone_and_distribution(x,b['box_high'],s); rs=analyze_rs_vs_benchmark(x,benchmark,s)
    gap=(r.Close-b['valley'])/b['valley']*100; broken=bool(r.Close<b['valley']); mid=bool(gap>s.valley_tolerance_pct)
    reasons=[]
    if broken: reasons.append('谷線割れ')
    if dist['is_confirmed_danger']: reasons+=dist['danger_reasons']
    if reasons: signal='DANGER'
    else:
        if not stage['is_stage2']: reasons.append('第2ステージ未定着')
        if mid: reasons.append('谷線からの乖離超過')
        if not reb['has_rebound']: reasons.append('反発サインなし')
        signal='WAIT' if reasons else 'GO'
        if not reasons: reasons=['指定したGO条件成立']
    points={'第2ステージ':25 if stage['is_stage2'] else 0,
        '20日線':15 if r.Close>=r.SMA20 and r.SMA20>x.SMA20.iloc[-5] else 0,
        '谷線乖離':20 if 0<=gap<=s.valley_tolerance_pct else 10 if s.valley_tolerance_pct<gap<=2*s.valley_tolerance_pct else 0,
        '反発':15 if reb['has_rebound'] else 0,
        'CMF・OBV':10 if r.CMF>=.05 and r.OBV_norm>=40 else 0,
        'MFI':5 if 35<=r.MFI<=70 else 0,
        'RS':10 if rs['is_strong'] or rs['is_rebounding'] else 0,
        '減点':-25 if dist['is_confirmed_danger'] else -5 if dist['minor_notes'] and not dist['is_high_squeeze'] else 0}
    return dict(date=str(x.index[-1].date()),close=float(r.Close),sma20=float(r.SMA20),sma50=float(r.SMA50),sma200=float(r.SMA200),
        cmf=float(r.CMF),obv_norm=float(r.OBV_norm),mfi=float(r.MFI),**b,**stage,**reb,**dist,**rs,
        valley_gap_pct=float(gap),stop=float(b['valley']*(1-s.stop_buffer_pct/100)),broken_valley=broken,in_mid_air=mid,
        signal=signal,reasons=reasons,score=int(np.clip(sum(points.values()),0,100)),score_parts=points)

def signal_history(x, benchmark, s=Settings(), start=None):
    rows=[]
    for i in range(max(60,s.box_lookback+int(s.previous_box))-1,len(x)):
        if start is not None and x.index[i]<pd.Timestamp(start): continue
        r=evaluate_pullback(x.iloc[:i+1],benchmark,s)
        rows.append({k:v for k,v in r.items() if not isinstance(v,(dict,list))}|{'i':i,'理由':' / '.join(r['reasons'])})
    return pd.DataFrame(rows)

def study_events(x, hist, horizons=(5,10,20), cost_bp=10., adverse_pct=3., transitions_only=False):
    """Independent hypothetical next-open entries; events may overlap. No portfolio."""
    rows=[]; fee=cost_bp/10000; ratio=(1-fee)/(1+fee)
    prior=None; prior_i=None
    for r in hist.itertuples(index=False):
        i=int(r.i); sig=r.signal
        new=prior!=sig and prior is not None and prior_i==i-1
        prior=sig; prior_i=i
        if transitions_only and not new: continue
        for h in horizons:
            if i+h>=len(x): continue
            path=x.iloc[i+1:i+h+1]; entry=float(path.Open.iloc[0]); exit_=float(path.Close.iloc[-1]); stop=float(r.stop)
            mae=(float(path.Low.min())/entry-1)*100; early=(float(path.Low.head(5).min())/entry-1)*100
            hit=False; stop_exit=exit_; valid_stop=bool(sig=='GO' and 0<stop<entry); stop_day=''
            if valid_stop:
                for dt,bar in path.iterrows():
                    if bar.Open<=stop or bar.Low<=stop:
                        stop_exit=float(bar.Open if bar.Open<=stop else stop); hit=True; stop_day=str(dt.date()); break
            rows.append(dict(date=r.date,signal=sig,score=r.score,horizon=h,entry_date=str(path.index[0].date()),entry=entry,
                exit_date=str(path.index[-1].date()),exit=exit_,return_pct=(exit_/entry*ratio-1)*100,mae_pct=mae,
                early_mae_pct=early,early_bad=early<=-adverse_pct,stop=stop,stop_valid=valid_stop,
                stop_hit=hit if valid_stop else np.nan,stop_day=stop_day,stop_return_pct=(stop_exit/entry*ratio-1)*100 if valid_stop else np.nan))
    return pd.DataFrame(rows)

def summarize_events(e):
    rows=[]
    if e.empty:return pd.DataFrame()
    for (sig,h),g in e.groupby(['signal','horizon'],sort=False):
        v=g[g.stop_valid]; rows.append({'判定':sig,'保有本数':h,'件数':len(g),'平均損益%':g.return_pct.mean(),
            '中央値%':g.return_pct.median(),'利益割合%':100*(g.return_pct>0).mean(),'5本内逆行率%':100*g.early_bad.mean(),
            '平均最大逆行%':g.mae_pct.mean(),'最悪逆行%':g.mae_pct.min(),'Stop評価件数':len(v),
            'Stop到達率%':100*v.stop_hit.astype(float).mean() if len(v) else np.nan,
            '同一件Stopなし平均%':v.return_pct.mean(),'Stopあり平均%':v.stop_return_pct.mean()})
    return pd.DataFrame(rows)

def download_data(ticker, period='1y', start=None, end=None):
    import yfinance as yf
    args={'auto_adjust':True,'interval':'1d','progress':False,'threads':False}
    if start is None: args['period']=period
    else: args.update(start=str(start),end=str(end))
    raw=yf.download(ticker,**args)
    if raw.empty: raise ValueError(f'{ticker}: 価格データを取得できません。')
    return normalize_data(raw,ticker)

def fmt(v):
    if isinstance(v,(float,np.floating)): return f'{v:.3f}' if np.isfinite(v) else '不足'
    return str(v)

def display_result(st, x, benchmark, r, ticker, bench):
    st.subheader(f'{ticker} / {r["date"]}　{r["signal"]}　{r["score"]}点')
    st.write('第2ステージ【上昇定着・押し目待ちゾーン】' if r['is_stage2'] else '第2ステージ外（様子見・要確認）')
    st.write('判定理由：'+' / '.join(r['reasons']))
    if r['sma200_fallback']: st.warning('SMA200不足：指定どおりSMA50で代用しています。')
    if not r['rs_known'] or not r['obv_comparison_known'] or not np.isfinite(r['cmf']): st.warning('一部の需給・RSが未判定。原仕様ではGOを妨げないため、追加確認が必要です。')
    a,b,c=st.columns(3); a.metric('終値',fmt(r['close'])); b.metric('谷線乖離%',fmt(r['valley_gap_pct'])); c.metric('逆指値目安',fmt(r['stop']))
    st.dataframe(pd.DataFrame([{'項目':k,'成立':v} for k,v in (r['stage_checks']|r['rebound_checks']).items()]),hide_index=True)
    st.dataframe(pd.DataFrame([{'項目':k,'点数':v} for k,v in r['score_parts'].items()]),hide_index=True)
    st.write('需給・RS（原仕様の警戒フラグを含む）：', {k:fmt(r[k]) for k in ['in_high_zone','is_high_squeeze','heavy_dist_bars','light_upper_wicks','cmf','cmf_delta10','obv_norm','obv_peak_drop','mfi','rs_change_pct','rs_rebound_pct','is_strong','is_rebounding','is_confirmed_danger']})
    if 'warning_level' in r: st.write('警戒段階：'+r['warning_level']); st.caption('スコアの需給減点は原仕様を維持しています。')
    if r['minor_notes']: st.write('経過観察：'+' / '.join(r['minor_notes']))
    if r['rs_last_date']!=r['date']: st.warning('RSは共通日付の最終値です。銘柄の最終日とは異なります。')
    st.caption('POCは出来高最大日の終値であり、価格帯別出来高のPOCではありません。')
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    d=x.tail(180); fig=make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.64,.17,.19],vertical_spacing=.04)
    fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name=ticker,increasing_line_color='#dc2626',decreasing_line_color='#15803d'),row=1,col=1)
    for n,color in [(20,'#d97706'),(50,'#2563eb'),(200,'#7c3aed')]:fig.add_trace(go.Scatter(x=d.index,y=d[f'SMA{n}'],name=f'SMA{n}',line={'color':color,'width':1.4}),row=1,col=1)
    for k,n,color in [('valley','谷線','#15803d'),('box_high','山線','#dc2626'),('poc','POC','#64748b'),('stop','逆指値目安','#ea580c')]:
        fig.add_hline(y=r[k],line_dash='dot',line_color=color,annotation_text=n,row=1,col=1)
    fig.add_trace(go.Bar(x=d.index,y=d.Volume,name='出来高',marker_color=np.where(d.Close>=d.Open,'#dc2626','#15803d')),row=2,col=1)
    rr=pd.concat([d.Close.rename('c'),benchmark.Close.rename('b')],axis=1,join='inner').dropna(); rs=100*rr.c/rr.b
    fig.add_trace(go.Scatter(x=rs.index,y=rs,name=f'RS対{bench}'),row=3,col=1)
    fig.add_trace(go.Scatter(x=rs.index,y=rs.rolling(10).mean(),name='RS10日平均'),row=3,col=1)
    fig.update_layout(template='plotly_white',height=760,xaxis_rangeslider_visible=False,margin=dict(l=20,r=20,t=25,b=25),legend=dict(orientation='h',y=-.08),font=dict(color='black'))
    st.plotly_chart(fig,use_container_width=True)
    st.caption('水平線は選択日の値。過去の日々の判定線ではありません。')

# v2: all comparisons use the same information available at the signal close.
MODES = ('A 原仕様','B 前日までの35本谷線','C 確定押し安値','D 警戒段階化','E 確定押し安値＋警戒段階化')

def prior_supports(x, s=Settings()):
    """Support known before today's bar; latest pivot, never select based on today's close."""
    b=x.iloc[:-1].tail(s.box_lookback)
    if len(b)<s.box_lookback: raise ValueError('前日までのボックス不足')
    floor=float(b.Low.min()); floor_date=str(b.Low.idxmin().date())
    lows=b.Low.to_numpy(); piv=[]
    for j in range(2,len(b)-2):
        if lows[j]<min(lows[j-2:j]) and lows[j]<min(lows[j+1:j+3]):
            piv.append(j)
    j=piv[-1] if piv else None
    return dict(prior_floor=floor,prior_floor_date=floor_date,
        pivot=float(lows[j]) if j is not None else floor,
        pivot_date=str(b.index[j].date()) if j is not None else floor_date,
        pivot_confirm_date=str(b.index[j+2].date()) if j is not None else 'なし',
        pivot_kind='確定押し安値（左右2本）' if j is not None else '前日までの最安値（代用）')

def evaluate_v2(x, benchmark, s=Settings(), base=None):
    # For reproducible A, use original inclusive box in all comparisons.
    from dataclasses import replace
    s=replace(s,previous_box=False)
    a=evaluate_pullback(x,benchmark,s) if base is None else base
    p=prior_supports(x,s); close=a['close']; floor=p['prior_floor']; pivot=p['pivot']
    prior5=float(x.Close.iloc[-6:-1].min())
    below20=bool(close<a['sma20']); below5=bool(close<prior5)
    price_confirm=below20 and below5
    floor_break=close<floor
    raw=a['is_confirmed_danger']
    # Keep all original confirmed warnings as no-buy, even when price confirmation is absent.
    common=dict(**p,prior5_close_low=prior5,below20=below20,below_prior5=below5,
        price_confirm=price_confirm,floor_break=floor_break,raw_danger=raw,
        raw_danger_reason=' / '.join(a['danger_reasons']) or 'なし')
    out={}
    for j,mode in enumerate(MODES):
        r=dict(a); r.update(common); r['mode']=mode
        support=a['valley'] if j in (0,3) else floor if j==1 else pivot
        source='当日含む最安値' if j in (0,3) else '前日までの最安値' if j==1 else p['pivot_kind']
        gap=(close-support)/support*100; cap=support*(1+s.valley_tolerance_pct/100)
        r.update(valley=support,support_source=source,valley_gap_pct=gap,buy_cap=cap,
                 stop=support*(1-s.stop_buffer_pct/100),broken_valley=close<support,
                 in_mid_air=gap>s.valley_tolerance_pct,
                 price_range_conflict=cap<=a['sma50'])
        if j==0:
            level='原仕様DANGER' if a['signal']=='DANGER' else '原仕様警戒なし'
        else:
            # B/C isolate the support change. D/E require structural evidence for DANGER.
            structural=(j==4 and (floor_break or (close<pivot and close<a['sma50'])))
            if j in (1,2):
                danger=raw or close<support; watch=False
                level='原仕様需給警戒／支持割れ' if danger else '警戒なし'
            else:
                danger=structural or (raw and price_confirm)
                watch=not danger and (raw or (j==4 and close<pivot))
                level='支持構造崩れ' if structural else '需給悪化＋価格確認' if danger else '需給・支持警戒（購入待機）' if watch else '軽度観察' if a['minor_notes'] else '警戒なし'
            reasons=[]
            if danger: reasons.append(level)
            else:
                if watch: reasons.append(level)
                if not a['is_stage2']: reasons.append('第2ステージ未定着')
                if close<support: reasons.append('選択支持線割れ')
                if gap>s.valley_tolerance_pct: reasons.append('支持線からの乖離超過')
                if not a['has_rebound']: reasons.append('反発サインなし')
                if r['price_range_conflict']: reasons.append('現在の支持線上限と50日線が両立しない')
            r['signal']='DANGER' if danger else 'WAIT' if reasons else 'GO'
            r['reasons']=reasons or ['研究用GO条件成立']
            # Original score remains comparable; recompute support points only. Raw demand penalty retained.
            pts=dict(a['score_parts']); pts['谷線乖離']=20 if 0<=gap<=s.valley_tolerance_pct else 10 if s.valley_tolerance_pct<gap<=2*s.valley_tolerance_pct else 0
            r['score_parts']=pts; r['score']=int(np.clip(sum(pts.values()),0,100))
        r['warning_level']=level; out[mode]=r
    return out

def history_v2(x, benchmark, s, start):
    rows=[]
    for i in range(max(60,s.box_lookback+1)-1,len(x)):
        if x.index[i]<pd.Timestamp(start): continue
        for mode,r in evaluate_v2(x.iloc[:i+1],benchmark,s).items():
            rows.append({k:v for k,v in r.items() if not isinstance(v,(list,dict))}|{'i':i,'理由':' / '.join(r['reasons'])})
    return pd.DataFrame(rows)

def events_v2(x, hist, cost=10., adverse=3., transitions=False):
    if hist.empty: return pd.DataFrame()
    items=[]
    for mode,g in hist.groupby('mode',sort=False):
        e=study_events(x,g,cost_bp=cost,adverse_pct=adverse,transitions_only=transitions)
        if e.empty: continue
        cols=['date','warning_level','raw_danger','raw_danger_reason','floor_break','price_confirm','support_source','buy_cap','valley','sma50']
        e=e.merge(g[cols],on='date',validate='many_to_one'); e['mode']=mode
        # Only a fixed price range from the signal date; no same-day high/low used for entry.
        e['open_eligible']=(e.signal.eq('GO') & (e.entry>=e.valley) & (e.entry<=e.buy_cap) & (e.entry>e.sma50) & (e.entry>e.stop))
        items.append(e)
    return pd.concat(items,ignore_index=True) if items else pd.DataFrame()

def compact_stats(g):
    return {'件数':len(g),'平均損益%':g.return_pct.mean(),'利益割合%':100*g.return_pct.gt(0).mean(),
            '5本内逆行率%':100*g.early_bad.mean(),'平均最大逆行%':g.mae_pct.mean(),'最悪逆行%':g.mae_pct.min()}

def diagnostics_v2(hist,e):
    if hist.empty or e.empty: return {k:pd.DataFrame() for k in ['判定別','GO始値確認','警戒原因','新旧GO比較','Stop明細','スコア別']}
    summary=[]; guard=[]; warnings=[]; compare=[]; scores=[]
    for (m,h),g in e.groupby(['mode','horizon'],sort=False):
        for sig in ['GO','WAIT','DANGER']:
            gg=g[g.signal==sig]; vv=gg[gg.stop_valid]
            summary.append({'方式':m,'保有本数':h,'判定':sig,**compact_stats(gg),'Stop評価件数':len(vv),'Stop到達率%':100*vv.stop_hit.astype(float).mean(),'Stopなし同一件平均%':vv.return_pct.mean(),'Stopあり平均%':vv.stop_return_pct.mean()})
        go=g[g.signal=='GO']
        for label,gg in [('全GO（比較用）',go),('翌始値条件成立',go[go.open_eligible]),('翌始値見送り',go[~go.open_eligible])]:
            guard.append({'方式':m,'保有本数':h,'区分':label,**compact_stats(gg)})
        if h==20:
            # Disjoint exact cause combinations; same date may appear in different modes.
            w=g[g.raw_danger | g.signal.eq('DANGER')]
            for (level,cause),gg in w.groupby(['warning_level','raw_danger_reason']):
                warnings.append({'方式':m,'警戒段階':level,'元の需給警戒理由':cause,**compact_stats(gg)})
            for band,gg in g.groupby(pd.cut(g.score,[-1,39,59,79,100],labels=['0–39','40–59','60–79','80–100']),observed=True):
                scores.append({'方式':m,'点数':str(band),**compact_stats(gg)})
    # Matched days use all daily signals, even if transition-only event mode omits a mode's day.
    # Caller supplies full daily events for paired comparisons; no filtering by future performance.
    wide=hist.pivot(index='date',columns='mode',values='signal')
    base=e[(e['mode']==MODES[0]) & (e.horizon==20)].set_index('date')
    for m in [k for k in wide.columns if k!=MODES[0]]:
        for label,mask in [('共通GO',(wide[MODES[0]]=='GO')&(wide[m]=='GO')),('新方式だけGO',(wide[MODES[0]]!='GO')&(wide[m]=='GO')),('原仕様だけGO',(wide[MODES[0]]=='GO')&(wide[m]!='GO')),('両方非GO',(wide[MODES[0]]!='GO')&(wide[m]!='GO'))]:
            gg=base.loc[base.index.intersection(wide.index[mask])]; compare.append({'方式':m,'区分':label,**compact_stats(gg)})
    stop=e[(e.horizon==20)&e.stop_valid&e.stop_hit.eq(True)].copy()
    stop['Stopによる損益差pt']=stop.stop_return_pct-stop.return_pct
    return {'判定別':pd.DataFrame(summary),'GO始値確認':pd.DataFrame(guard),'警戒原因':pd.DataFrame(warnings),'新旧GO比較':pd.DataFrame(compare),'Stop明細':stop[['mode','date','entry','stop','stop_day','return_pct','stop_return_pct','Stopによる損益差pt']], 'スコア別':pd.DataFrame(scores)}

def nonoverlap_go(x,hist,cost,adverse):
    """Fixed 20-bar nonoverlapping GO events, no stop, next-open guard required."""
    rows=[]
    for mode,g in hist.groupby('mode',sort=False):
        selected=[]; end=-1
        for r in g.itertuples(index=False):
            i=int(r.i)
            if r.signal!='GO' or i<end or i+20>=len(x): continue
            op=float(x.Open.iloc[i+1])
            if not (r.valley<=op<=r.buy_cap and op>r.sma50 and op>r.stop): continue
            selected.append(i); end=i+20
        ev=study_events(x,g[g.i.isin(selected)],horizons=(20,),cost_bp=cost,adverse_pct=adverse)
        if ev.empty: ev=pd.DataFrame(columns=['return_pct','early_bad','mae_pct'])
        rows.append({'方式':mode,**compact_stats(ev)})
    return pd.DataFrame(rows)


# v3: separate evidence, entry and warning. A–E remain unchanged.
MODES_V3 = MODES + ('F 前日谷線＋3段階警戒','G F＋週足確認','H 重要押し安値＋週足確認','I G＋日足雲','J H＋日足雲')

def cloud_bounds(d):
    mid=lambda n:(d.High.rolling(n).max()+d.Low.rolling(n).min())/2
    a=((mid(9)+mid(26))/2).shift(26); b=mid(52).shift(26)
    return pd.DataFrame({'cloud_top':pd.concat([a,b],axis=1).max(axis=1,skipna=False),'cloud_bottom':pd.concat([a,b],axis=1).min(axis=1,skipna=False)},index=d.index)

def weekly_evidence(x):
    # Friday-labelled bars only become visible on Friday close (holiday weeks delayed).
    w=x.resample('W-FRI').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna(subset=['Close'])
    if len(w) and x.index[0].weekday()!=0: w=w.iloc[1:]
    w=w.loc[:x.index[-1]].copy()
    w['ma30']=w.Close.rolling(30).mean(); w['slope1']=w.ma30.diff(); w['slope4']=w.ma30.diff(4)
    w['above4']=(w.Close>w.ma30).where(w.ma30.notna()).rolling(4).sum()
    w=w.join(cloud_bounds(w))
    return w

def important_support(x,s=Settings()):
    # Qualify using information available on confirmation day, select latest BEFORE today's bar.
    # No searching for another support after today's price breaks it.
    p=x.iloc[:-1]; low=p.Low.to_numpy(); high=p.High.to_numpy(); close=p.Close.to_numpy()
    tr=pd.concat([p.High-p.Low,(p.High-p.Close.shift()).abs(),(p.Low-p.Close.shift()).abs()],axis=1).max(axis=1)
    atr=tr.rolling(14).mean().to_numpy(); candidates=[]; prior=None; details=[]
    for j in range(max(2,len(p)-s.box_lookback-12),len(p)-2):
        if not (low[j]<min(low[j-2:j]) and low[j]<min(low[j+1:j+3])): continue
        if j>=max(10,len(p)-s.box_lookback) and prior is not None and np.isfinite(atr[j]) and atr[j]>0:
            depth=(max(high[j-10:j])-low[j])/atr[j]
            bounce=(max(close[j+1:j+3])-low[j])/atr[j]
            near=[]
            for n in (20,50):
                ma=p[f'SMA{n}'].iloc[j]; earlier=p[f'SMA{n}'].iloc[j-5]
                if np.isfinite(ma) and np.isfinite(earlier) and ma>earlier and abs(low[j]-ma)<=atr[j]: near.append(n)
            checks={'安値切り上げ':bool(low[j]>prior),'押しの深さ1.5ATR':bool(depth>=1.5),'確定時反発1ATR':bool(bounce>=1),'上向きMAから1ATR以内':bool(near)}
            details.append((j,checks,depth,bounce,near))
            if all(checks.values()): candidates.append(details[-1])
        prior=low[j]
    if not candidates:
        return dict(important=np.nan,important_date='なし',important_confirm='なし',important_detail='重要押し安値なし',important_depth=np.nan,important_bounce=np.nan,important_intact=False)
    j,checks,depth,bounce,near=candidates[-1]
    intact=bool((close[j+3:]>=low[j]).all())
    return dict(important=float(low[j]),important_date=str(p.index[j].date()),important_confirm=str(p.index[j+2].date()),important_detail=' / '.join(map(str,near))+'日線付近・安値切り上げ'+('・維持' if intact else '・確定後に終値割れあり'),important_depth=float(depth),important_bounce=float(bounce),important_intact=intact)

def evaluate_v3(x,benchmark,s=Settings(),weekly=None,daily_cloud=None):
    v=evaluate_v2(x,benchmark,s); a=v[MODES[0]]; base=v[MODES[1]]; p=important_support(x,s)
    w=weekly_evidence(x) if weekly is None else weekly.loc[:x.index[-1]]
    d=cloud_bounds(x) if daily_cloud is None else daily_cloud.loc[:x.index[-1]]
    wr=w.iloc[-1] if len(w) else pd.Series(dtype=float); dr=d.iloc[-1]
    def val(k):return float(wr.get(k,np.nan))
    wc,ma,top,bottom=map(val,['Close','ma30','cloud_top','cloud_bottom'])
    wk_known=all(np.isfinite(val(k)) for k in ['Close','ma30','slope1','slope4','above4','cloud_top','cloud_bottom'])
    wk_stage=bool(wk_known and val('above4')==4 and val('slope1')>0 and val('slope4')>0)
    wk_cloud=bool(wk_known and wc>top)
    dc_top=float(dr.cloud_top); dc_known=bool(np.isfinite(dc_top)); dc_ok=bool(dc_known and a['close']>dc_top)
    c=a['close']; raw=a['is_confirmed_danger']; short=raw and base['price_confirm']
    # Structural warning is a rule, not a forecast of irreversible decline.
    weekly_break=bool(wk_known and wc<ma and (val('slope4')<=0 or wc<bottom))
    structural=bool((base['floor_break'] and c<a['sma50']) or weekly_break)
    supply=bool(raw or base['floor_break'] or a['cmf_deteriorating'] or a['obv_deteriorating'] or a['heavy_dist_bars']>=1)
    common=dict(**p,week_date=str(w.index[-1].date()) if len(w) else 'なし',week_close=wc,week_ma30=ma,week_cloud_top=top,week_cloud_bottom=bottom,week_known=wk_known,week_stage=wk_stage,week_cloud_ok=wk_cloud,day_cloud_top=dc_top,day_cloud_known=dc_known,day_cloud_ok=dc_ok,weekly_break=weekly_break,structure_warning=structural,short_warning=bool(short),supply_warning=supply)
    for m,r in v.items():
        r.update(common,open_lower=max(r['valley'],a['sma50']),strict_lower=a['sma50'],risk_pct=(1-r['stop']/c)*100)
    for m in MODES_V3[5:]:
        pivot=m.startswith(('H','J')); need_week=not m.startswith('F'); need_day=m.startswith(('I','J'))
        support=p['important'] if pivot else base['prior_floor']; known=bool(np.isfinite(support)); cap=support*(1+s.valley_tolerance_pct/100); stop=support*(1-s.stop_buffer_pct/100)
        gap=(c/support-1)*100 if known else np.nan; r=dict(base); r.update(common)
        # 3 warning levels plus ordinary observation. All confirmed original dangers still block GO.
        broken=known and c<support
        structural_m=bool((base['floor_break'] and c<a['sma50']) or (need_week and weekly_break) or (broken and c<a['sma50']))
        watch=bool(supply or broken or (pivot and known and not p['important_intact']))
        level='上昇構造崩壊警戒' if structural_m else '短期下落警戒' if short else '需給・支持警戒' if watch else '軽度観察' if a['minor_notes'] else '警戒なし'
        reasons=[]
        if structural_m or short or watch: reasons.append(level)
        if not a['is_stage2'] or a['sma200_fallback']:reasons.append('日足第2ステージ未成立・不足')
        if need_week and not (wk_stage and wk_cloud):reasons.append('週足第2ステージ・雲未成立' if wk_known else '週足データ不足')
        if need_day and not dc_ok:reasons.append('日足雲未成立' if dc_known else '日足雲データ不足')
        if not known:reasons.append('重要押し安値なし')
        elif gap<0 or gap>s.valley_tolerance_pct:reasons.append('支持線価格範囲外')
        if not a['has_rebound']:reasons.append('反発なし')
        if not (np.isfinite(a['cmf']) and a['obv_comparison_known']):reasons.append('需給データ不足')
        if need_week and wk_known and c<=top:reasons.append('現在値が週足雲以下')
        strict=max([a['sma50']]+([top] if need_week and wk_known else [])+([dc_top] if need_day and dc_known else []))
        if known and cap<=strict:reasons.append('購入価格範囲矛盾')
        pts=dict(a['score_parts']);pts['谷線乖離']=20 if 0<=gap<=s.valley_tolerance_pct else 10 if s.valley_tolerance_pct<gap<=2*s.valley_tolerance_pct else 0
        r.update(mode=m,valley=support,support_source='重要押し安値' if pivot else '前日までの谷線',buy_cap=cap,stop=stop,valley_gap_pct=gap,broken_valley=broken,in_mid_air=bool(gap>s.valley_tolerance_pct),warning_level=level,signal='DANGER' if structural_m or short else 'WAIT' if reasons else 'GO',reasons=reasons or ['研究用GO・翌始値確認待ち'],score_parts=pts,score=int(np.clip(sum(pts.values()),0,100)),open_lower=max(support,strict) if known else np.nan,strict_lower=strict,risk_pct=(1-stop/c)*100 if known else np.nan,price_range_conflict=bool(known and cap<=strict))
        v[m]=r
    return v

def history_v3(x,benchmark,s,start):
    w=weekly_evidence(x); d=cloud_bounds(x); rows=[]
    for i in range(max(60,s.box_lookback+1)-1,len(x)):
        if x.index[i]<pd.Timestamp(start):continue
        for m,r in evaluate_v3(x.iloc[:i+1],benchmark,s,w,d).items():
            rows.append({k:v for k,v in r.items() if not isinstance(v,(list,dict))}|{'i':i,'理由':' / '.join(r['reasons'])})
    return pd.DataFrame(rows)

def events_v3(x,hist,cost=10.,adverse=3.,transitions=False):
    e=events_v2(x,hist,cost,adverse,transitions)
    if e.empty:return e
    cols=['mode','date','strict_lower','week_known','week_stage','week_cloud_ok','day_cloud_ok','risk_pct']
    e=e.merge(hist[cols],on=['mode','date'],validate='many_to_one')
    e['open_eligible'] &= e.entry>e.strict_lower
    e['open_risk_pct']=(1-e.stop/e.entry)*100
    e['open_risk5_eligible']=e.open_eligible & (e.open_risk_pct<=5)
    e['open_reason']=np.select([e.signal.ne('GO'),e.entry>e.buy_cap,(e.entry<e.valley)|(e.entry<=e.strict_lower)|(e.entry<=e.stop)],['非GO','上限超過','下限・支持・雲等未成立'],default='価格成立')
    return e

def nonoverlap_v3(e):
    rows=[]
    for m,g in e[e.horizon==20].groupby('mode',sort=False):
        for label,col in [('始値確認','open_eligible'),('始値＋想定損失5%以内','open_risk5_eligible')]:
            last=''; ids=[]
            for idx,r in g[g[col]].sort_values('date').iterrows():
                if r.date<last:continue
                ids.append(idx);last=r.exit_date
            q=g.loc[ids]; vv=q[q.stop_valid]
            rows.append({'方式':m,'区分':label,**compact_stats(q),'Stop評価数':len(vv),'Stop到達率%':100*vv.stop_hit.astype(float).mean(),'Stopあり平均%':vv.stop_return_pct.mean()})
    return pd.DataFrame(rows)

def warning_audit(e):
    rows=[]
    for (m,h),g in e.groupby(['mode','horizon'],sort=False):
        if h not in (5,20):continue
        for level,q in g.groupby('warning_level'):
            hits=int(q.early_bad.sum()); total=int(g.early_bad.sum())
            rows.append({'方式':m,'保有本数':h,'警戒':level,**compact_stats(q),'逆行件数':hits,'全逆行捕捉%':100*hits/total if total else np.nan})
    return pd.DataFrame(rows)


def app():
    import streamlit as st
    st.set_page_config(page_title=VERSION,layout='wide'); st.title('第2ステージ・谷線押し目判定')
    st.caption(VERSION+'｜独立研究用・既存の第16版とは別')
    with st.sidebar:
        ticker=st.text_input('銘柄', 'WMT').strip().upper(); manual=st.text_input('ベンチマーク（空欄なら自動）',''); bench=resolve_benchmark_auto(ticker,manual)
        st.caption('ベンチマーク：'+bench)
        mode=st.radio('画面',['現在の判定（1年）','過去検証（1・3・5年）'])
        asof=st.date_input('分析日（確定日足のみ）',date.today()-timedelta(days=1),max_value=date.today())
        years=st.selectbox('検証年数',[1,3,5],index=2) if mode.startswith('過去') else 1
        with st.expander('指定条件の設定'):
            box=st.number_input('ボックス本数',min_value=10,max_value=200,value=35)
            high=st.number_input('高値圏%',min_value=0.1,value=5.0)
            sq=st.number_input('圧縮値幅%',min_value=0.1,value=4.5)
            wick=st.number_input('警戒上ヒゲ本数',min_value=1,value=2)
            rp=st.number_input('RS比較本数',min_value=5,max_value=120,value=20)
            rb=st.number_input('RS反発%',min_value=0.0,value=1.0)
            buf=st.number_input('Stop余裕%',min_value=0.0,max_value=20.0,value=1.5)
            tol=st.number_input('谷線許容乖離%',min_value=0.1,value=5.0)
            prev=False
            st.caption('Aは原仕様（当日含む）。B〜Jは自動比較します。')
        selected=st.selectbox('チャート表示方式',MODES_V3,index=8)
        cost=st.number_input('片道コスト bp',min_value=0.0,max_value=100.0,value=10.0)
        adverse=st.number_input('5本内逆行の基準%',min_value=0.1,value=3.0)
        transitions=st.checkbox('判定が変わった日だけ事後評価',value=False)
    s=Settings(int(box),float(high),float(sq),int(wick),int(rp),float(rb),float(buf),float(tol),prev)
    st.info('A〜Eは旧方式。F〜Jは3段階警戒、週足・重要押し安値・日足雲を比較。GOは研究用候補であり購入指示ではありません。セクター・決算は未反映。')
    if not prev: st.warning('当日を含む谷線は当日の終値を下回るか同値です。正常OHLCでは谷線割れDANGERは成立しません。')
    st.caption('日付は各市場の現地日付。分析日の日足が確定済みであることを確認してください。短縮取引・取引時間差・為替補正なし。')
    if not ticker: st.stop()
    if not st.button('データ取得・判定を実行',type='primary'):return
    try:
        begin=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date()
        # Historical warmup gives complete SMA200 and OBV peak windows where available.
        fetch_start=begin-timedelta(days=850)
        end=asof+timedelta(days=1)
        with st.spinner('データ取得・計算中'):
            stock=download_data(ticker,start=fetch_start,end=end); stock=stock.loc[:pd.Timestamp(asof)]
            try:
                bench_data=download_data(bench,start=fetch_start,end=end); bench_data=bench_data.loc[:pd.Timestamp(asof)]
            except Exception as ex:
                st.warning(f'ベンチマーク取得不可：{ex}。RS加点なしで判定します。')
                bench_data=pd.DataFrame({'Close':pd.Series(dtype=float)},index=pd.DatetimeIndex([]))
            x=prepare_indicators(stock); r=evaluate_pullback(x,bench_data,s)
        st.write(f'有効データ {len(x)}本／最終日 {r["date"]}／ベンチマーク共通最終日 {r["rs_last_date"]}')
        variants=evaluate_v3(x,bench_data,s)
        st.subheader('現在の新旧比較（すべて研究用）')
        st.dataframe(pd.DataFrame([{'方式':m,'判定':v['signal'],'支持線':v['valley'],'支持線種類':v['support_source'],'乖離%':v['valley_gap_pct'],'買値上限':v['buy_cap'],'Stop':v['stop'],'警戒':v['warning_level'],'価格範囲矛盾':v['price_range_conflict'],'理由':' / '.join(v['reasons'])} for m,v in variants.items()]),hide_index=True,use_container_width=True)
        st.caption('C/Eは旧押し安値。H/Jは重要押し安値。割れた支持線を当日の値で選び直しません。山線・POCは原仕様を維持。F〜Jは単独のCMF・OBV悪化や出来高急増上ヒゲも需給警戒として購入待機。')
        st.write('前日までの谷線',fmt(variants[MODES[4]]['prior_floor']),'確定押し安値',fmt(variants[MODES[4]]['pivot']),'確定日',variants[MODES[4]]['pivot_confirm_date'])
        v=variants[selected]
        st.subheader('週足・重要支持線の確認')
        st.write({k:fmt(v[k]) for k in ['week_date','week_close','week_ma30','week_cloud_top','week_known','week_stage','week_cloud_ok','day_cloud_top','day_cloud_ok','important','important_date','important_confirm','important_detail','important_depth','important_bounce','open_lower','strict_lower','risk_pct']})
        st.caption('週足は金曜終了の確定週のみ（祝日週は保守的に次の営業日に反映）。重要押し安値は前日までに確定、切り上げ・1.5ATRの深さ・1ATRの反発・上向きMA付近が必須。旧方式は従来どおり。')
        st.dataframe(pd.DataFrame([{'確認項目':k,'結果':t} for k,t in [('日足第2ステージ','成立' if v['is_stage2'] and not v['sma200_fallback'] else '未成立・不足'),('週足30週線','不足' if not v['week_known'] else '成立' if v['week_stage'] else '未成立'),('週足雲','不足' if not v['week_known'] else '成立' if v['week_cloud_ok'] else '未成立'),('日足雲','不足' if not v['day_cloud_known'] else '成立' if v['day_cloud_ok'] else '未成立'),('重要押し安値',v['important_detail']),('反発','成立' if v['has_rebound'] else '未成立'),('警戒',v['warning_level'])]]),hide_index=True)
        st.write('翌始値の条件：支持線以上、50日線等の下限より上、買値上限以下。G〜Jは週足雲、I/Jは日足雲も上回ること。')
        w=weekly_evidence(x).tail(100)
        if len(w):
            import plotly.graph_objects as go
            fig=go.Figure(go.Candlestick(x=w.index,open=w.Open,high=w.High,low=w.Low,close=w.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name='週足'))
            fig.add_scatter(x=w.index,y=w.ma30,name='30週線',line=dict(color='#2563eb'))
            fig.add_scatter(x=w.index,y=w.cloud_bottom,name='雲下限',line=dict(color='#a78bfa'))
            fig.add_scatter(x=w.index,y=w.cloud_top,name='雲上限',fill='tonexty',fillcolor='rgba(167,139,250,0.2)',line=dict(color='#a78bfa'))
            fig.update_layout(template='plotly_white',height=470,xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=20,b=20))
            st.plotly_chart(fig,use_container_width=True)
        # No meaningful horizontal support line when important support is missing.
        if np.isfinite(v['valley']): display_result(st,x,bench_data,v,ticker,bench)
        else: st.warning('重要押し安値なし。価格・Stopを推測しません。')
        report=f'【{VERSION}】{ticker}／{bench}／{r["date"]}\n設定 {s}\n'+ '\n'.join(f'{k}: {fmt(v)}' for k,v in r.items())
        report+='\n【現在の方式別判定】\n'+ '\n'.join(f"{m}: {v['signal']} / 支持線 {v['valley']:.3f} / 上限 {v['buy_cap']:.3f} / {v['warning_level']} / {' / '.join(v['reasons'])}" for m,v in variants.items())
        report+='\n【週足・重要支持線】\n'+str({k:fmt(v[k]) for k in ['week_date','week_close','week_ma30','week_cloud_top','week_known','week_stage','week_cloud_ok','day_cloud_ok','important','important_date','important_confirm','important_detail']})
        if mode.startswith('過去'):
            with st.spinner('過去の各日を時点別に検証中'):
                hist=history_v3(x,bench_data,s,begin)
                ev=events_v3(x,hist,cost,adverse)
                if ev.empty: raise ValueError('事後評価できる日足が不足しています。')
                tables=diagnostics_v2(hist,ev)
                counts=pd.crosstab(hist['mode'],hist.signal).reindex(index=MODES_V3,columns=['GO','WAIT','DANGER'],fill_value=0)
                nonoverlap=nonoverlap_v3(ev)
                warning=warning_audit(ev)
            st.subheader('10方式の判定日数'); st.dataframe(counts)
            st.caption('全営業日の同一日比較。翌始値から5・10・20本後の終値、片道費用込み。重複あり。')
            report+=f'\n【過去検証】{begin}〜{asof}／片道{cost}bp／5本内逆行{adverse}%\n'+counts.to_string()
            for name,tab in tables.items():
                with st.expander(name,expanded=name=='GO始値確認'):
                    st.dataframe(tab.round(3),hide_index=True,use_container_width=True)
                if name=='新旧GO比較':
                    report+='\n【新旧GO比較】\n'+tab.round(3).to_string(index=False,na_rep='不足')
                if name in ('判定別','GO始値確認'):
                    summary=tab[tab['保有本数'].eq(20)]
                    report+='\n【'+name+'・20本】\n'+summary.round(3).to_string(index=False,na_rep='不足')
            st.subheader('警戒段階別・逆行捕捉');st.dataframe(warning.round(3),hide_index=True)
            report+='\n【警戒段階別・5本】\n'+warning[warning['保有本数']==5].round(3).to_string(index=False,na_rep='不足')
            st.download_button('警戒分析CSV',warning.to_csv(index=False).encode('utf-8-sig'),'warning_v3.csv','text/csv')
            st.subheader('重複しないGO・20本固定保有（翌始値確認と想定損失5%比較）'); st.dataframe(nonoverlap.round(3),hide_index=True)
            report+='\n【重複なしGO】\n'+nonoverlap.round(3).to_string(index=False,na_rep='不足')
            if transitions:
                tr=events_v3(x,hist,cost,adverse,True)
                st.subheader('補足：判定転換日のみ'); ts=diagnostics_v2(hist,tr)['判定別']; st.dataframe(ts.round(3),hide_index=True)
                report+='\n【転換日のみ】\n'+ts.round(3).to_string(index=False,na_rep='不足')
            st.caption('F〜Jは需給警戒ならWAIT、旧需給DANGERと短期価格悪化の一致または支持構造崩れならDANGER。G〜Jでは週足崩れも警戒。Stop明細は始値制限前の研究。5%想定損失は費用・窓開けを含まない追加比較であり、損失の保証ではありません。')
            st.download_button('日別判定CSV',hist.to_csv(index=False).encode('utf-8-sig'),'signals_v2.csv','text/csv')
            st.download_button('事後検証CSV',ev.to_csv(index=False).encode('utf-8-sig'),'events_v2.csv','text/csv')
            report+='\n研究用。週足はG〜J、日足雲はI/Jのみ。所属業種・決算未反映。重複なしは20本固定、始値条件・5%想定損失の比較。資産運用・実約定・税為替なし。'
        st.subheader('ChatGPT相談用レポート'); st.code(report,language=None); st.download_button('レポート保存',report,'report.txt')
    except Exception as e:
        st.error(f'実行できませんでした：{e}'); st.caption('銘柄コード、データ取得先、分析日を確認してください。')

if __name__=='__main__': app()
