"""指定条件再現版 v1.0 / Streamlit. Research, not automatic orders."""
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import pandas as pd

VERSION = '指定条件改善版 v2.0'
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
    for m in MODES[1:]:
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
            st.caption('Aは原仕様（当日含む）。B〜Eは自動比較します。')
        selected=st.selectbox('チャート表示方式',MODES,index=4)
        cost=st.number_input('片道コスト bp',min_value=0.0,max_value=100.0,value=10.0)
        adverse=st.number_input('5本内逆行の基準%',min_value=0.1,value=3.0)
        transitions=st.checkbox('判定が変わった日だけ事後評価',value=False)
    s=Settings(int(box),float(high),float(sq),int(wick),int(rp),float(rb),float(buf),float(tol),prev)
    st.info('原仕様のGOをAとして保存し、支持線と警戒段階をB〜Eで比較。日足のみの研究で、週足・雲・セクター・決算は未反映。GOは購入指示ではありません。')
    if not prev: st.warning('当日を含む谷線は当日の終値を下回るか同値です。正常OHLCでは谷線割れDANGERは成立しません。')
    st.caption('日付は各市場の現地日付。分析日の日足が確定済みであることを確認してください。短縮取引・取引時間差・為替補正なし。')
    if not ticker: st.stop()
    if not st.button('データ取得・判定を実行',type='primary'):return
    try:
        begin=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date()
        # Historical warmup gives complete SMA200 and OBV peak windows where available.
        fetch_start=begin-timedelta(days=450) if mode.startswith('過去') else begin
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
        variants=evaluate_v2(x,bench_data,s,base=r)
        st.subheader('現在の新旧比較（すべて研究用）')
        st.dataframe(pd.DataFrame([{'方式':m,'判定':v['signal'],'支持線':v['valley'],'支持線種類':v['support_source'],'乖離%':v['valley_gap_pct'],'買値上限':v['buy_cap'],'Stop':v['stop'],'警戒':v['warning_level'],'価格範囲矛盾':v['price_range_conflict'],'理由':' / '.join(v['reasons'])} for m,v in variants.items()]),hide_index=True,use_container_width=True)
        st.caption('確定押し安値は前日までの範囲で左右2本を使い、最新のものを採用。割れた支持線を当日の値で選び直しません。山線・POCは全方式で原仕様（当日含む）を維持します。')
        st.write('前日までの谷線',fmt(variants[MODES[4]]['prior_floor']),'確定押し安値',fmt(variants[MODES[4]]['pivot']),'確定日',variants[MODES[4]]['pivot_confirm_date'])
        display_result(st,x,bench_data,variants[selected],ticker,bench)
        report=f'【{VERSION}】{ticker}／{bench}／{r["date"]}\n設定 {s}\n'+ '\n'.join(f'{k}: {fmt(v)}' for k,v in r.items())
        report+='\n【現在の方式別判定】\n'+ '\n'.join(f"{m}: {v['signal']} / 支持線 {v['valley']:.3f} / 上限 {v['buy_cap']:.3f} / {v['warning_level']} / {' / '.join(v['reasons'])}" for m,v in variants.items())
        if mode.startswith('過去'):
            with st.spinner('過去の各日を時点別に検証中'):
                hist=history_v2(x,bench_data,s,begin)
                ev=events_v2(x,hist,cost,adverse)
                tables=diagnostics_v2(hist,ev)
                counts=pd.crosstab(hist['mode'],hist.signal).reindex(index=MODES,columns=['GO','WAIT','DANGER'],fill_value=0)
                nonoverlap=nonoverlap_go(x,hist,cost,adverse)
            st.subheader('5方式の判定日数'); st.dataframe(counts)
            st.caption('全営業日の同一日比較。翌始値から5・10・20本後の終値、片道費用込み。重複あり。')
            report+=f'\n【過去検証】{begin}〜{asof}／片道{cost}bp／5本内逆行{adverse}%\n'+counts.to_string()
            for name,tab in tables.items():
                st.subheader(name); st.dataframe(tab.round(3),hide_index=True,use_container_width=True)
                report+='\n【'+name+'】\n'+(tab.round(3).to_string(index=False,na_rep='不足') if len(tab) else '該当なし')
            st.subheader('重複しないGO・20本固定保有（翌始値条件成立のみ）'); st.dataframe(nonoverlap.round(3),hide_index=True)
            report+='\n【重複なしGO】\n'+nonoverlap.round(3).to_string(index=False,na_rep='不足')
            if transitions:
                tr=events_v2(x,hist,cost,adverse,True)
                st.subheader('補足：判定転換日のみ'); ts=diagnostics_v2(hist,tr)['判定別']; st.dataframe(ts.round(3),hide_index=True)
                report+='\n【転換日のみ】\n'+ts.round(3).to_string(index=False,na_rep='不足')
            st.caption('警戒段階化では旧需給DANGERが価格未確認ならWAIT。買付は許可しません。価格確認は20日線未満かつ直前5本の最低終値未満。Eは前日までのボックス割れ、または押し安値と50日線の同時割れもDANGER。Stop明細はGOのうち有効なStop到達例、翌始値制限前の研究です。')
            st.download_button('日別判定CSV',hist.to_csv(index=False).encode('utf-8-sig'),'signals_v2.csv','text/csv')
            st.download_button('事後検証CSV',ev.to_csv(index=False).encode('utf-8-sig'),'events_v2.csv','text/csv')
            report+='\n研究用。週足・所属業種・決算未反映。候補重複あり、重複なしは別集計。資産運用・実約定・税為替なし。'
        st.subheader('ChatGPT相談用レポート'); st.code(report,language=None); st.download_button('レポート保存',report,'report.txt')
    except Exception as e:
        st.error(f'実行できませんでした：{e}'); st.caption('銘柄コード、データ取得先、分析日を確認してください。')

if __name__=='__main__': app()
