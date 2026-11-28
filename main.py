"""指定条件再現版 v1.0 / Streamlit. Research, not automatic orders."""
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import pandas as pd

VERSION = '先人の売買法研究版 v4.0（v3.0併設）'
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


def legacy_app():
    VERSION = "指定条件改善版 v3.0"
    import streamlit as st
    st.title('第2ステージ・谷線押し目判定')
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



# v4: published numerical rules and explicitly labelled research proxies.
MASTER_METHODS = ('原仕様A・谷線', 'v3 I・厳選谷線', 'ミネルヴィニ・VCP近似', 'ミネルヴィニ・VCP＋RS評価入力', 'オニール・フラットベース近似', 'オニール・カップ近似', 'オニール・CAN SLIM入力併用')
MASTER_INPUTS = ['known_date','rs_rating','eps_q_yoy_pct','eps_annual_cagr3_pct','annual_eps_rising','new_catalyst','institutional_support']

def master_snapshots(index, raw=None):
    """Complete dated snapshots, not forward-filled field by field. Strictly after known_date."""
    out=pd.DataFrame(index=index,columns=MASTER_INPUTS[1:],dtype=float)
    if raw is None or raw.empty:return out
    if not set(MASTER_INPUTS).issubset(raw.columns):raise ValueError('CSVの列が不足しています。テンプレートを使用してください。')
    raw=raw[MASTER_INPUTS].copy()
    raw['known_date']=pd.to_datetime(raw.known_date,format='%Y-%m-%d',errors='raise')
    if raw.known_date.isna().any() or raw.known_date.duplicated().any():raise ValueError('known_dateは重複・欠損不可')
    for k in MASTER_INPUTS[1:]:
        raw[k]=pd.to_numeric(raw[k],errors='raise')
        if np.isinf(raw[k]).any():raise ValueError('CSVに無限大は使用できません')
    for k in ['annual_eps_rising','new_catalyst','institutional_support']:
        if not raw[k].dropna().isin([0,1]).all():raise ValueError(k+' は0/1/空欄')
    if not raw.rs_rating.dropna().between(1,99).all():raise ValueError('RS評価は1〜99')
    z=pd.merge_asof(pd.DataFrame({'session':index}),raw.sort_values('known_date'),left_on='session',right_on='known_date',direction='backward',allow_exact_matches=False).set_index('session')
    age=(z.index.to_series()-z.known_date).dt.days
    for k in MASTER_INPUTS[1:]:out[k]=z[k].where(age.le(7 if k=='rs_rating' else 120))
    return out

def master_features(x, benchmark, snapshots=None, low_threshold=30):
    c,h,l,v=x.Close,x.High,x.Low,x.Volume
    f=pd.DataFrame(index=x.index)
    for n in (50,150,200):f[f'ma{n}']=c.rolling(n).mean()
    f['low52']=l.rolling(252).min();f['high52']=h.rolling(252).max()
    f['off_low']=(c/f.low52-1)*100;f['off_high']=(1-c/f.high52)*100
    f['tt_known']=f[['ma50','ma150','ma200','low52','high52']].notna().all(axis=1)&f.ma200.shift(21).notna()
    f['T1']= (c>f.ma150)&(c>f.ma200);f['T2']=f.ma150>f.ma200;f['T3']=f.ma200>f.ma200.shift(21)
    f['T4']=(f.ma50>f.ma150)&(f.ma50>f.ma200);f['T5']=c>f.ma50;f['T6']=f.off_low>=low_threshold;f['T7']=f.off_high<=25
    f['tt7']=f.tt_known&f[[f'T{i}' for i in range(1,8)]].all(axis=1)
    # same-calendar common observations; absent same-day market data never passes.
    bc=benchmark.Close.sort_index(); bma50=bc.rolling(50).mean();bma200=bc.rolling(200).mean()
    f['market_known']= (bc.notna()&bma50.notna()&bma200.notna()&bc.shift(20).notna()).reindex(x.index,fill_value=False)
    f['market_up']=((bc>bma50)&(bc>bma200)&(bc>bc.shift(20))).reindex(x.index,fill_value=False)
    rs=(c/bc.reindex(x.index)).dropna();f['rs_change252']=(rs/rs.shift(252)-1)*100
    f['rs_proxy']=((rs>rs.shift(252))&(rs>=rs.rolling(10).mean())).reindex(x.index,fill_value=False)
    f['rs_proxy_known']=f.rs_change252.notna()
    sn=master_snapshots(x.index,snapshots);f=f.join(sn)
    f['T8_known']=f.rs_rating.notna();f['T8']=f.rs_rating.ge(70);f['tt8']=f.tt7&f.T8
    f['volume_ratio']=v/v.shift(1).rolling(50).mean().replace(0,np.nan)
    f['new_high']=c>h.shift(1).rolling(252).max()
    # Three fixed, non-overlapping windows before the signal: a contraction proxy, NOT a swing VCP recognizer.
    def width(n,shift):
        hi=h.shift(shift).rolling(n).max();lo=l.shift(shift).rolling(n).min();return (1-lo/hi)*100
    f['vcp_w1']=width(20,16);f['vcp_w2']=width(10,6);f['vcp_w3']=width(5,1)
    f['vcp_dry']=v.shift(1).rolling(5).mean()/v.shift(6).rolling(30).mean().replace(0,np.nan)
    f['vcp_shape']=(f.vcp_w1>=5)&(f.vcp_w1<=35)&(f.vcp_w2<=.8*f.vcp_w1)&(f.vcp_w3<=.8*f.vcp_w2)&(f.vcp_w3<=8)&(f.vcp_dry<=.8)
    f['vcp_pivot']=h.shift(1).rolling(5).max();f['vcp_stop']=l.shift(1).rolling(5).min()*.995
    f['vcp_break']=f.vcp_shape&(c>f.vcp_pivot)&(c<=f.vcp_pivot*1.02)&(f.volume_ratio>=1.4)&(c> x.Open)
    # Flat base: 25 prior sessions, prior advance measured before base, not after breakout.
    f['flat_depth']=width(25,1);f['flat_pivot']=h.shift(1).rolling(25).max()
    f['flat_prior_run']=(c.shift(26)/l.shift(26).rolling(60).min()-1)*100
    f['flat_shape']=(f.flat_depth<=15)&(f.flat_prior_run>=30)
    f['flat_break']=f.flat_shape&(c>f.flat_pivot)&(c<=f.flat_pivot*1.05)&(f.volume_ratio>=1.4)&(c>x.Open)
    # Cup-and-handle proxy: fixed 40-bar cup + 5-bar handle; left/right rims and middle low.
    left=h.shift(36).rolling(10).max();middle=l.shift(16).rolling(20).min();right=h.shift(6).rolling(10).max()
    handle_hi=h.shift(1).rolling(5).max();handle_lo=l.shift(1).rolling(5).min()
    f['cup_depth']=(1-middle/left)*100;f['handle_depth']=(1-handle_lo/handle_hi)*100
    f['cup_pivot']=handle_hi;f['cup_prior_run']=(c.shift(46)/l.shift(46).rolling(60).min()-1)*100
    f['cup_shape']=f.cup_depth.between(12,33)&(right>=left*.95)&(right<=left*1.03)&(handle_hi>=left*.90)&(handle_hi<=right*1.02)&(handle_lo>=(left+middle)/2)&(f.handle_depth<=12)&(f.cup_prior_run>=30)
    f['cup_break']=f.cup_shape&(c>f.cup_pivot)&(c<=f.cup_pivot*1.05)&(f.volume_ratio>=1.4)&(c>x.Open)
    f['C']=f.eps_q_yoy_pct.ge(25);f['A']=f.eps_annual_cagr3_pct.ge(25)&f.annual_eps_rising.eq(1)
    f['N']=f.new_high|f.new_catalyst.eq(1);f['S']=f.volume_ratio.ge(1.4);f['L']=f.T8;f['I']=f.institutional_support.eq(1);f['M']=f.market_up
    f['can_known']=f[['eps_q_yoy_pct','eps_annual_cagr3_pct','annual_eps_rising','rs_rating','institutional_support']].notna().all(axis=1)&(f.new_high|f.new_catalyst.notna())&f.market_known&f.volume_ratio.notna()
    f['can_pass']=f.can_known&f[list('CANSLIM')].all(axis=1)
    return f

def master_candidates(x,b,s=Settings(),start=None,snapshots=None,low_threshold=30,legacy=True):
    f=master_features(x,b,snapshots,low_threshold);rows=[]
    first=pd.Timestamp(start) if start is not None else x.index[-1]
    w=weekly_evidence(x);d=cloud_bounds(x)
    for i,dt in enumerate(x.index):
        if dt<first or i<max(60,s.box_lookback+1)-1:continue
        r=f.iloc[i];c=float(x.Close.iloc[i]);v=evaluate_v3(x.iloc[:i+1],b,s,w,d) if legacy else None
        if v:
            for name,key in zip(MASTER_METHODS[:2],[MODES_V3[0],MODES_V3[8]]):
                a=v[key];rows.append(dict(mode=name,i=i,date=dt,signal=a['signal'],pivot=a['valley'],cap=a['buy_cap'],lower=a['strict_lower'],stop=a['stop'],reason=' / '.join(a['reasons'])))
        specs=[(MASTER_METHODS[2],bool(r.tt7 and r.rs_proxy and r.market_up),bool(r.vcp_break),r.vcp_pivot,2.,r.vcp_stop,'TT7・RS代理・市場・VCP近似'),(MASTER_METHODS[3],bool(r.tt8 and r.market_up),bool(r.vcp_break),r.vcp_pivot,2.,r.vcp_stop,'TT8入力・市場・VCP近似'),(MASTER_METHODS[4],bool(r.market_up and r.rs_proxy and c>r.ma50),bool(r.flat_break),r.flat_pivot,5.,np.nan,'市場・RS代理・フラットベース近似'),(MASTER_METHODS[5],bool(r.market_up and r.rs_proxy and c>r.ma50),bool(r.cup_break),r.cup_pivot,5.,np.nan,'市場・RS代理・カップ近似')]
        # Predetermined priority: flat before cup; selection at close, not next open.
        pivot=r.flat_pivot if r.flat_break else r.cup_pivot
        specs.append((MASTER_METHODS[6],bool(r.can_pass),bool(r.flat_break or r.cup_break),pivot,5.,np.nan,'CAN SLIM入力併用・ベース近似'))
        for name,gate,shape,pivot,cap_pct,stop,desc in specs:
            cap=pivot*(1+cap_pct/100); valid=bool(np.isfinite(pivot) and (not np.isfinite(stop) or 0<stop<c))
            rows.append(dict(mode=name,i=i,date=dt,signal='GO' if gate and shape and valid else 'WAIT',pivot=pivot,cap=cap,lower=pivot,stop=stop,reason=desc+'／'+('選別成立' if gate else '選別未成立・不足')+'／'+('突破成立' if shape else '形状・突破未成立')))
    return f,pd.DataFrame(rows)

def master_backtest(x,hist,cost=10.,adverse=3.):
    """Only GO entries; fixed 5/10/20 bars. Non-overlap selection independent of outcome."""
    rows=[];fee=cost/10000;ratio=(1-fee)/(1+fee)
    if hist.empty:return pd.DataFrame()
    for r in hist[hist.signal=='GO'].itertuples(index=False):
        for h in (5,10,20):
            if r.i+h>=len(x):continue
            path=x.iloc[r.i+1:r.i+h+1];entry=float(path.Open.iloc[0]);exit_=float(path.Close.iloc[-1]);stop=float(r.stop) if np.isfinite(r.stop) else entry*.93
            ok=bool(entry>=r.pivot and entry>r.lower and entry<=r.cap and entry>stop)
            loss=(1-stop/entry)*100
            valid=0<stop<entry; hit=False;stop_exit=exit_
            if valid:
                for bar in path.itertuples():
                    if bar.Open<=stop or bar.Low<=stop:
                        hit=True;stop_exit=min(float(bar.Open),stop);break
            # Optional O'Neil-inspired simple exit: fixed 7% stop and +20% from pivot.
            # Ambiguous intraday ordering uses stop first; gap opening price is known first.
            target_return=np.nan
            if r.mode.startswith('オニール') and valid and ok:
                target=r.pivot*1.20; target_exit=exit_
                for bar in path.itertuples():
                    if bar.Open<=stop:target_exit=float(bar.Open);break
                    if bar.Open>=target:target_exit=float(bar.Open);break
                    if bar.Low<=stop:target_exit=stop;break
                    if bar.High>=target:target_exit=target;break
                target_return=(target_exit/entry*ratio-1)*100
            rows.append(dict(mode=r.mode,date=r.date,i=r.i,horizon=h,entry_date=path.index[0],exit_date=path.index[-1],entry=entry,stop=stop,open_ok=ok,risk_pct=loss,risk5_ok=ok and loss<=5,return_pct=(exit_/entry*ratio-1)*100,early_bad=path.Low.head(5).min()/entry-1<=-adverse/100,mae_pct=(path.Low.min()/entry-1)*100,stop_valid=valid,stop_hit=hit if valid else np.nan,stop_return_pct=(stop_exit/entry*ratio-1)*100 if valid else np.nan,target_return_pct=target_return))
    return pd.DataFrame(rows)

def master_summary(e):
    rows=[]
    for m in MASTER_METHODS:
        for h in (5,10,20):
            g=e[(e['mode']==m)&(e.horizon==h)] if not e.empty else e
            for label in ('全GO','始値確認','始値確認・重複なし','始値＋損失5%・重複なし'):
                q=g.copy()
                if not q.empty and label!='全GO':q=q[q.risk5_ok if label.startswith('始値＋') else q.open_ok]
                if not q.empty and '重複なし' in label:
                    ids=[];last=-1
                    for idx,r in q.sort_values('i').iterrows():
                        if r.i<last:continue
                        ids.append(idx);last=r.i+h
                    q=q.loc[ids]
                if q.empty:stats={'件数':0,'平均損益%':np.nan,'利益割合%':np.nan,'5日逆行率%':np.nan,'最悪逆行%':np.nan,'Stopあり平均%':np.nan,'7%Stop＋20%利確平均%':np.nan}
                else:stats={'件数':len(q),'平均損益%':q.return_pct.mean(),'利益割合%':100*(q.return_pct>0).mean(),'5日逆行率%':100*q.early_bad.mean(),'最悪逆行%':q.mae_pct.min(),'Stopあり平均%':q.stop_return_pct.mean(),'7%Stop＋20%利確平均%':q.target_return_pct.mean()}
                rows.append({'方式':m,'保有本数':h,'区分':label,**stats})
    return pd.DataFrame(rows)

def masters_app(st):
    st.title('先人の売買法研究：ミネルヴィニ・オニール')
    st.warning('非公式の研究実装。RS代理はIBD RS Ratingではなく、VCP・カップ・市場判断は独自の数値近似。自動売買ではありません。')
    with st.sidebar:
        ticker=st.text_input('銘柄','WMT').strip().upper();bench=resolve_benchmark_auto(ticker,st.text_input('市場指数（空欄で自動）',''))
        asof=st.date_input('分析日（確定足）',date.today()-timedelta(days=1),max_value=date.today());years=st.selectbox('過去検証年数',[1,3,5],index=2)
        low_threshold=st.radio('52週安値からの上昇基準（書籍の版による）',[30,25]);cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.)
        run_history=st.checkbox('過去検証も実行',True)
    st.caption('ミネルヴィニ：50/150/200日線と52週高安、200日線21本前比、RS評価70以上。オニール：CAN SLIM、25本フラットベース、カップ近似。')
    st.write('決算・RS Rating・機関保有などは価格から推定して合格にしません。当時公表済みの数値をCSVで入力できる場合だけ追加判定します。')
    st.download_button('過去情報入力CSVテンプレート',','.join(MASTER_INPUTS)+'\n','known_factors.csv','text/csv')
    upload=st.file_uploader('この銘柄の時点別情報CSV（任意）',type=['csv']);verified=st.checkbox('公表済み情報のみ、当時の値で記録したことを確認')
    st.caption('known_date=情報を知った日（YYYY-MM-DD）、eps_q_yoy_pct=前年同四半期EPS成長率、eps_annual_cagr3_pct=3年EPS年率、annual_eps_rising/new_catalyst/institutional_support=1成立/0未成立/空欄不明。各行は全項目のスナップショット。翌日以降のみ使用、RSは7暦日・他は120暦日で失効。')
    if not st.button('先人の売買法を検証',type='primary'):return
    try:
        if upload is not None and not verified:raise ValueError('CSVの時点情報確認が必要です。')
        raw=pd.read_csv(upload) if upload is not None else None
        begin=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();start=begin-timedelta(days=850);end=asof+timedelta(days=1)
        x=prepare_indicators(download_data(ticker,start=start,end=end).loc[:pd.Timestamp(asof)])
        b=download_data(bench,start=start,end=end).loc[:pd.Timestamp(asof)]
        if len(x)<60:raise ValueError('60本以上必要')
        with st.spinner('時点別判定・事後検証中'):
            f,hist=master_candidates(x,b,start=begin if run_history else x.index[-1],snapshots=raw,low_threshold=low_threshold)
            e=master_backtest(x,hist,cost,adverse);summary=master_summary(e)
        r=f.iloc[-1];latest=hist[hist.date==x.index[-1]]
        st.subheader(f'{ticker} / {x.index[-1].date()}：トレンドテンプレート')
        labels=['株価 > 150・200日線','150日線 > 200日線','200日線が21本前より上','50日線 > 150・200日線','株価 > 50日線',f'52週安値から{low_threshold}%以上','52週高値から25%以内','RS Rating 70以上（入力）']
        checks=pd.DataFrame({'条件':labels,'判定':['不足' if not (r.tt_known if j<8 else r.T8_known) else '成立' if r[f'T{j}'] else '未成立' for j in range(1,9)]})
        st.dataframe(checks,hide_index=True);st.write('52週安値からの上昇%',fmt(r.off_low),'52週高値からの下落%',fmt(r.off_high),'RS代理（252本変化%）',fmt(r.rs_change252))
        st.write('VCP近似の値幅%（古→新）',[fmt(r[k]) for k in ('vcp_w1','vcp_w2','vcp_w3')],'出来高収縮比',fmt(r.vcp_dry),'突破出来高比',fmt(r.volume_ratio))
        st.subheader('CAN SLIM（入力と近似のチェック）')
        cl={'C':'四半期EPS前年比25%以上','A':'3年EPS年率25%以上＋毎年増加','N':'新高値または新材料（入力）','S':'突破出来高1.4倍以上（需給代理）','L':'RS Rating 70以上（入力）','I':'機関投資家の支持（入力）','M':'市場の50/200日線・20日上昇（代理）'}
        known={'C':pd.notna(r.eps_q_yoy_pct),'A':pd.notna(r.eps_annual_cagr3_pct) and pd.notna(r.annual_eps_rising),'N':bool(r.new_high or pd.notna(r.new_catalyst)),'S':pd.notna(r.volume_ratio),'L':r.T8_known,'I':pd.notna(r.institutional_support),'M':r.market_known}
        ct=pd.DataFrame([{'項目':k+' '+v,'判定':'不足' if not known[k] else '成立' if r[k] else '未成立'} for k,v in cl.items()]);st.dataframe(ct,hide_index=True)
        st.subheader('現在の方式別判断（GOは翌日始値確認待ち）');st.dataframe(latest[['mode','signal','pivot','cap','stop','reason']],hide_index=True)
        st.caption('オニールの固定Stopは購入価格の7%下を仮定するため、購入前は不足表示。価格は調整後。ピボットは高値そのもの、10セント加算は非適用。')
        import plotly.graph_objects as go
        q=x.tail(180);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=ticker))
        for n,col in [(50,'#2563eb'),(150,'#d97706'),(200,'#7c3aed')]:fig.add_scatter(x=q.index,y=f[f'ma{n}'].reindex(q.index),name=f'{n}日線',line=dict(color=col))
        for key,label in [('vcp_pivot','VCP近似ピボット'),('flat_pivot','フラット近似ピボット'),('cup_pivot','カップ近似ピボット')]:
            if np.isfinite(r[key]):fig.add_hline(y=r[key],annotation_text=label,line_dash='dot')
        fig.update_layout(template='plotly_white',font=dict(color='black'),height=550,xaxis_rangeslider_visible=False);st.plotly_chart(fig,use_container_width=True)
        counts=pd.crosstab(hist['mode'],hist.signal).reindex(index=MASTER_METHODS,columns=['GO','WAIT','DANGER'],fill_value=0)
        report=f'【先人の売買法研究 v4.0】{ticker}／{bench}／{x.index[-1].date()}／{begin if run_history else "現在のみ"}／安値基準{low_threshold}%／片道{cost}bp／逆行{adverse}%\n'+checks.to_string(index=False)+'\n'+ct.to_string(index=False)+'\n'+latest[['mode','signal','pivot','cap','stop','reason']].to_string(index=False)
        if run_history:
            st.subheader('方式別の判定日数');st.dataframe(counts)
            st.subheader('20営業日・翌始値確認・重複なし');tab=summary[(summary.保有本数==20)&summary.区分.str.contains('重複なし')];st.dataframe(tab.round(3),hide_index=True)
            with st.expander('5・10・20日 全比較'):st.dataframe(summary.round(3),hide_index=True)
            st.download_button('全事後検証CSV',e.to_csv(index=False).encode('utf-8-sig'),'masters_events.csv');st.download_button('日別条件CSV',f.to_csv().encode('utf-8-sig'),'masters_features.csv')
            report+='\n【判定数】\n'+counts.to_string()+'\n【20日重複なし】\n'+tab.round(3).to_string(index=False,na_rep='不足')
        st.caption('固定保有期間の共通検証。オニールのみ7%Stop＋ピボット20%利確の簡易比較（8週保有例外なし）。オニールの7%Stopは想定損失5%枠では必ず見送り。原著のその他の売却・買い増し・8週保有例外・フォロースルー日・決算前手仕舞い・業種確認・実約定は未実装。始値を見て同値で約定する仮定、手数料以外の滑り・税・為替なし。')
        st.subheader('ChatGPT相談用レポート');st.code(report,language=None);st.download_button('レポート保存',report,'masters_report.txt')
    except Exception as exc:st.error(f'実行できません：{exc}')

def app():
    import streamlit as st
    st.set_page_config(page_title=VERSION,layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if choice.startswith('先人'):masters_app(st)
    else:legacy_app()


# v5 independent research layer. All old pages/functions preserved.
FIVE_METHODS = ('原仕様A・谷線','v3 I・厳選谷線','W ワインスタイン押し目','Y ワイコフSpring再確認','O オニール可変フラット','M ミネルヴィニ波VCP','U 統合厳選谷線','P 統合上抜け')

def five_stage(x):
    w=weekly_evidence(x); out=[]; last_trend=None
    for r in w.itertuples():
        if not all(np.isfinite(z) for z in (r.ma30,r.slope4,r.slope1,r.above4)): stage='不足'
        elif r.Close>r.ma30 and r.slope4/r.ma30>0.005 and r.slope1>0 and r.above4==4: stage='2 上昇';last_trend=2
        elif r.Close<r.ma30 and r.slope4/r.ma30<-.005: stage='4 下落';last_trend=4
        elif abs(r.slope4/r.ma30)<=.005 and abs(r.Close/r.ma30-1)<=.10 and last_trend is not None: stage='3 天井候補' if last_trend==2 else '1 底練り候補'
        else:stage='移行・不明'
        out.append(stage)
    w['stage']=out; w['stage_end']=(w.stage.shift()=='2 上昇')&(w.stage!='2 上昇')
    return w

def five_waves(p):
    # Confirmed swing pairs in prior 90 sessions, never use current bar.
    p=p.tail(90); H=p.High.to_numpy(); L=p.Low.to_numpy(); V=p.Volume.to_numpy(); piv=[]
    for j in range(2,len(p)-2):
        hi=H[j]>max(H[j-2:j]) and H[j]>max(H[j+1:j+3]);lo=L[j]<min(L[j-2:j]) and L[j]<min(L[j+1:j+3])
        if hi==lo:continue # ambiguous outside bar: no invented order
        kind='H' if hi else 'L'; price=H[j] if hi else L[j]
        if piv and piv[-1][0]==kind:
            if (kind=='H' and price>piv[-1][2]) or (kind=='L' and price<piv[-1][2]):piv[-1]=(kind,j,price)
        else:piv.append((kind,j,price))
    pairs=[]
    for a,b in zip(piv,piv[1:]):
        if a[0]=='H' and b[0]=='L':pairs.append((a,b,(1-b[2]/a[2])*100,float(np.mean(V[a[1]:b[1]+1]))))
    # Latest two to four complete contractions; do not choose by subsequent performance.
    chosen=[]
    for n in (4,3,2):
        q=pairs[-n:]
        if len(q)!=n:continue
        widths=[r[2] for r in q];vols=[r[3] for r in q];lows=[r[1][2] for r in q]
        if 5<=widths[0]<=35 and 0<widths[-1]<=8 and all(0<b<=.8*a for a,b in zip(widths,widths[1:])) and all(b>a for a,b in zip(lows,lows[1:])) and all(0<b<=a for a,b in zip(vols,vols[1:])) and vols[-1]<=.8*vols[0]:
            chosen=q;break
    last=chosen[-1] if chosen else (pairs[-1] if pairs else None)
    pivot=float(last[0][2]) if last else np.nan; stop=float(last[1][2]*.995) if last else np.nan
    # Do not accept already broken pivot or a support broken since the final low.
    valid=bool(chosen and (p.Close.iloc[last[1][1]:]<=pivot).all() and (p.Low.iloc[last[1][1]+1:]>=last[1][2]).all() and len(p)-1-last[1][1]<=15)
    return dict(wave_shape=valid,wave_count=len(chosen),wave_widths=','.join(f'{z[2]:.2f}' for z in chosen),wave_pivot=pivot,wave_stop=stop)

def five_flat(p):
    # Prior 25..50 days, shortest qualifying length selected before breakout.
    for n in (25,30,35,40,45,50):
        if len(p)<n+60:continue
        q=p.iloc[-n:];hi=q.High.max();lo=q.Low.min();pre=p.iloc[-n-60:-n]
        if (1-lo/hi)<=.15 and pre.Close.iloc[-1]/pre.Low.min()-1>=.30 and q.High.iloc[:max(5,n//3)].max()>=hi*.98:
            return n,float(hi),float(lo*.995)
    return 0,np.nan,np.nan

def five_distribution(b,index):
    # IBD-inspired basic down-day count, not proprietary stalling/expiration rules.
    v=b.Volume; c=b.Close; valid=(v>0)&(v.shift()>0)&c.shift().notna()
    hit=(c.pct_change() < -.002)&(v>v.shift())
    count=hit.where(valid).rolling(25,min_periods=25).sum()
    return count.reindex(index)

def five_features(x,b,volume_b=None,s=Settings(),snapshots=None,low_threshold=30):
    f=master_features(x,b,snapshots,low_threshold);c=x.Close;h=x.High;l=x.Low;v=x.Volume
    f['dist25']=five_distribution(volume_b if volume_b is not None else b,x.index)
    f['market_dist_ok']=f.dist25.notna()&f.dist25.lt(5)
    f['stock_dist25']=five_distribution(x,x.index) # observation only, not an IBD index count
    w=five_stage(x); d=cloud_bounds(x); wk=w.reindex(x.index,method='ffill')
    f['stage']=wk.stage.fillna('不足')
    # Weekly transition fires only once at first available session.
    labels=pd.Series(w.index,index=w.index).reindex(x.index,method='ffill');f['week_end_event']=wk.stage_end.eq(True)&labels.ne(labels.shift())
    f['week30']=wk.ma30;f['week_cloud']=wk.cloud_top;f['day_cloud']=d.cloud_top
    f['week_ok']=f.stage.eq('2 上昇')&(wk.Close>wk.cloud_top)&(c>wk.cloud_top)
    f['day_cloud_ok']=c>d.cloud_top
    f['prior_floor']=l.shift().rolling(s.box_lookback).min();f['prior_ceiling']=h.shift().rolling(s.box_lookback).max()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1);atr=tr.rolling(14).mean().shift();f['atr']=atr
    vr=v/v.shift().rolling(20).mean().replace(0,np.nan);f['vr20']=vr
    pos=(c-l)/(h-l).replace(0,np.nan)
    f['spring']=(l<f.prior_floor)&(c>f.prior_floor)&(pos>=.6)&(vr.notna())
    f['upthrust']=(h>f.prior_ceiling)&(c<f.prior_ceiling)&(pos<=.4)&(vr>=1.2)
    f['effort_no_result']=(c>=h.shift().rolling(35).max()*.95)&(vr>=1.5)&(pos<=.4)&(c<=c.shift()*1.005)
    f['supply_count']=(f.upthrust|f.effort_no_result).rolling(10).sum()
    f['dry_pullback']=v.shift().rolling(3).mean()<=.8*v.shift(4).rolling(20).mean()
    f['rebound_vol']=(c>x.Open)&(c>c.shift())&(vr>=1.2)&(pos>=.6)
    f['short_weak']=(c<x.SMA20)&(c<c.shift().rolling(5).min())
    f['risk_known']=f[['dist25','supply_count','vr20','atr']].notna().all(axis=1)&wk.cloud_top.notna()&d.cloud_top.notna()
    f['warning']=np.select([f.week_end_event, f.stage.eq('4 下落'),f.short_weak&(f.supply_count>=1),f.supply_count>=1,~f.stage.eq('2 上昇')],['週足上昇条件終了','長期下落条件','短期下落警戒','需給警戒','長期上昇条件外'],default='警戒なし')
    f.loc[~f.risk_known & f.warning.eq('警戒なし'),'warning']='判定材料不足'
    return f

def five_candidates(x,b,volume_b=None,start=None,s=Settings(),snapshots=None,low_threshold=30):
    f=five_features(x,b,volume_b,s,snapshots,low_threshold);f['wave_widths']='';f['legacy_safe']=False;rows=[];diag=[]
    w=weekly_evidence(x);d=cloud_bounds(x)
    for i,dt in enumerate(x.index):
        if dt<pd.Timestamp(start if start is not None else x.index[-1]) or i<60:continue
        r=f.iloc[i];p=x.iloc[:i];bar=x.iloc[i];c=float(bar.Close); prior=float(p.Close.iloc[-1]);stage=bool(r.week_ok);cloud=bool(r.day_cloud_ok);market=bool(r.market_up);dist=bool(r.market_dist_ok);rs=bool(r.rs_proxy)
        v3=evaluate_v3(x.iloc[:i+1],b,s,w,d);a=v3[MODES_V3[0]];g=v3[MODES_V3[8]]
        for name,key in zip(FIVE_METHODS[:2],[MODES_V3[0],MODES_V3[8]]):
            z=v3[key];rows.append(dict(mode=name,i=i,date=dt,signal=z['signal'],pivot=z['valley'],cap=z['buy_cap'],lower=z['strict_lower'],stop=z['stop'],reason=' / '.join(z['reasons'])))
        safe=bool(r.risk_known and r.warning=='警戒なし' and np.isfinite(a['cmf']) and a['obv_comparison_known'] and not a['is_confirmed_danger'] and not a['cmf_deteriorating'] and not a['obv_deteriorating'])
        f.loc[dt,'legacy_safe']=bool(np.isfinite(a['cmf']) and a['obv_comparison_known'] and not a['is_confirmed_danger'] and not a['cmf_deteriorating'] and not a['obv_deteriorating'])
        if not f.loc[dt,'legacy_safe'] and r.warning=='警戒なし':f.loc[dt,'warning']='需給警戒・不足（旧指標）'
        wave=five_waves(p);n,flat,flatstop=five_flat(p)
        # Spring anchor chosen from previous 1..10 sessions, latest; no next-day lookahead.
        spring_i=np.flatnonzero(f.spring.iloc[max(0,i-10):i].to_numpy());spr=np.nan;spstop=np.nan;test=False
        if len(spring_i):
            j=max(0,i-10)+int(spring_i[-1]);spr=float(f.prior_floor.iloc[j]);sl=float(x.Low.iloc[j]);spstop=sl*.995
            test=bool(x.Low.iloc[j+1:i+1].min()>=sl and x.Close.iloc[j+1:i+1].min()>=spr and sl<=bar.Low<=spr*1.02 and 0<bar.Volume<=.8*x.Volume.iloc[j] and c>bar.Open and c>prior)
        # Weinstein: confirmed rising MA, near support during prior 3 sessions, low-volume pullback then rebound.
        support=np.nan
        for nma in (20,50):
            ma=p[f'SMA{nma}'].iloc[-1]
            if np.isfinite(ma) and ma>p[f'SMA{nma}'].iloc[-6] and any(abs(p.Low.iloc[k]/p[f'SMA{nma}'].iloc[k]-1)<=.01 for k in (-3,-2,-1)) and c>=ma:
                support=float(ma);break
        wstop=float(p.Low.tail(3).min()*.995); wshape=bool(np.isfinite(support) and r.dry_pullback and r.rebound_vol)
        # VCP and flat shape, then price crossing and volume, then cap. Independent flags aid diagnosis.
        wp=wave['wave_pivot']; wb=bool(wave['wave_shape'] and prior<=wp<c and r.volume_ratio>=1.4 and c>bar.Open)
        fb=bool(n and prior<=flat<c and r.volume_ratio>=1.4 and c>bar.Open)
        base_checks={'週足':stage,'日足雲':cloud,'市場':market,'市場売り抜け':dist,'RS代理':rs,'需給警戒なし':safe}
        setups=[(FIVE_METHODS[2],support,wstop,2.,wshape,dict(base_checks),False),(FIVE_METHODS[3],spr,spstop,5.,test,dict(base_checks),False),(FIVE_METHODS[4],flat,flatstop,5.,fb,{'市場':market,'RS代理':rs,'株価50日線上':bool(c>r.ma50)},True),(FIVE_METHODS[5],wp,wave['wave_stop'],2.,wb,{'TT7':bool(r.tt7),'RS代理':rs,'市場':market},True),(FIVE_METHODS[6],g['valley'],g['stop'],s.valley_tolerance_pct,g['signal']=='GO',dict(base_checks),False)]
        # Integrated breakout: VCP first if shape/break confirmed; otherwise flat. Choice at close.
        use_wave=wb; pp=wp if use_wave else flat; ps=wave['wave_stop'] if use_wave else flatstop
        setups.append((FIVE_METHODS[7],pp,ps,2.,wb or fb,dict(base_checks,TT7=bool(r.tt7)),True))
        for name,pivot,stop,pct,trigger,checks,breakout in setups:
            cap=pivot*(1+pct/100);lower=max([pivot,r.ma50]+([r.week_cloud,r.day_cloud,r.week30] if name in (FIVE_METHODS[2],FIVE_METHODS[3],FIVE_METHODS[6],FIVE_METHODS[7]) else [])) if np.isfinite(pivot) else np.nan
            # Retain exact I upper/lower for integrated valley, add risk/market gates only.
            if name==FIVE_METHODS[6]:lower=max(lower,g['strict_lower'])
            price=bool(np.isfinite(lower) and np.isfinite(stop) and 0<stop<c and c>=pivot and c>lower and c<=cap)
            if name==FIVE_METHODS[4]:checks.update({'フラット形状':bool(n),'終値で高値突破':bool(prior<=flat<c),'出来高1.4倍':bool(r.volume_ratio>=1.4)})
            if name==FIVE_METHODS[5]:checks.update({'波VCP形状':wave['wave_shape'],'終値で高値突破':bool(prior<=wp<c),'出来高1.4倍':bool(r.volume_ratio>=1.4)})
            checks.update({'形状・反発/突破':bool(trigger),'価格範囲':price})
            passed=all(checks.values());reason=' / '.join(k for k,z in checks.items() if not z) or '終値条件成立・翌始値待ち'
            rows.append(dict(mode=name,i=i,date=dt,signal='GO' if passed else 'WAIT',pivot=pivot,cap=cap,lower=lower,stop=stop,reason=reason))
            diag.extend(dict(date=dt,mode=name,condition=k,passed=bool(z)) for k,z in checks.items())
        f.loc[dt,'wave_count']=wave['wave_count'];f.loc[dt,'wave_widths']=wave['wave_widths'];f.loc[dt,'wave_shape']=float(wave['wave_shape']);f.loc[dt,'wave_break']=float(wb);f.loc[dt,'flat_length']=n;f.loc[dt,'flat_break_variable']=float(fb);f.loc[dt,'spring_test']=float(test)
    return f,pd.DataFrame(rows),pd.DataFrame(diag)

def five_summary(e):
    rows=[]
    for m in FIVE_METHODS:
        for h in (5,10,20):
            g=e[(e['mode']==m)&(e.horizon==h)] if not e.empty else e
            for label in ('全GO','始値確認','始値確認・重複なし','始値＋損失5%・重複なし'):
                q=g.copy()
                if len(q) and label!='全GO':q=q[q.risk5_ok if label.startswith('始値＋') else q.open_ok]
                if len(q) and '重複なし' in label:
                    ids=[];last=-1
                    for idx,r in q.sort_values('i').iterrows():
                        if r.i<last:continue
                        ids.append(idx);last=r.i+h
                    q=q.loc[ids]
                rows.append(dict(方式=m,保有本数=h,区分=label,件数=len(q),**{'平均損益%':q.return_pct.mean() if len(q) else np.nan,'利益割合%':100*q.return_pct.gt(0).mean() if len(q) else np.nan,'5日逆行率%':100*q.early_bad.mean() if len(q) else np.nan,'最悪逆行%':q.mae_pct.min() if len(q) else np.nan,'Stopあり平均%':q.stop_return_pct.mean() if len(q) else np.nan}))
    return pd.DataFrame(rows)

def five_warning_study(x,f,start,adverse=3,cost=10):
    rows=[];fee=cost/10000
    for i in range(len(x)-5):
        if x.index[i]<pd.Timestamp(start):continue
        entry=x.Open.iloc[i+1];p=x.iloc[i+1:i+6]
        rows.append(dict(warning=f.warning.iloc[i],bad=p.Low.min()/entry-1<=-adverse/100,ret=(p.Close.iloc[-1]/entry*(1-fee)/(1+fee)-1)*100))
    q=pd.DataFrame(rows);out=[]
    if len(q):
        total=q.bad.sum()
        for name,g in q.groupby('warning'):
            out.append(dict(警戒=name,件数=len(g),**{'5日逆行率%':100*g.bad.mean(),'全逆行捕捉%':100*g.bad.sum()/total if total else np.nan,'5日平均損益%':g.ret.mean()}))
    return pd.DataFrame(out)

def five_tranches(x,f,i,stop,cap,cost=10,staged=True,h=20):
    # Matched initial signals. Fixed 20-session window, fixed original stop; no averaging down.
    # Each fraction is cash budget inclusive of commission. No leverage.
    fee=cost/10000;cash=1.;qty=0.;fills=[];entry=float(x.Open.iloc[i+1]);exit_reason='期間終了';exit_price=float(x.Close.iloc[i+h]);pending=False
    if not (0<stop<entry<=cap):return None
    def buy(px,amount):
        nonlocal cash,qty
        amount=min(amount,cash);cash-=amount;qty+=amount/(px*(1+fee));fills.append(px)
    buy(entry,.5 if staged else 1.)
    for j in range(i+1,i+h+1):
        r=x.iloc[j];op=float(r.Open)
        if op<=stop:exit_price=op;exit_reason='Stop窓開け';break
        if staged and pending and len(fills)<3:
            # Previous close is the signal. Opening price must be above every earlier purchase,
            # within 1% of that close and within 5% of the fixed stop.
            ref=float(x.Close.iloc[j-1]);threshold=entry*(1+.02*len(fills))
            if op>max(fills)*(1+fee)/(1-fee) and op>=threshold and ref<=op<=ref*1.01 and (1-stop/op)<=.05:
                buy(op,.3 if len(fills)==1 else .2)
        if r.Low<=stop:exit_price=stop;exit_reason='Stop';break
        pending=False
        if staged and len(fills)<3 and j<i+h:
            threshold=entry*(1+.02*len(fills));z=f.iloc[j]
            pending=bool(r.Close>=threshold and r.Close>max(fills)*(1+fee)/(1-fee) and r.Close>x.High.iloc[max(0,j-5):j].max() and z.week_ok and z.day_cloud_ok and z.market_up and z.market_dist_ok and z.warning=='警戒なし' and z.risk_known and z.legacy_safe)
    value=cash+qty*exit_price*(1-fee)
    return dict(return_pct=(value-1)*100,adds=len(fills)-1,exit_reason=exit_reason,invested_pct=(1-cash)*100,fill_prices=' / '.join(f'{p:.3f}' for p in fills))

def five_livermore(x,f,e,cost=10):
    rows=[]
    if e.empty:return pd.DataFrame(),pd.DataFrame()
    for mode in (FIVE_METHODS[1],FIVE_METHODS[6],FIVE_METHODS[7]):
        q=e[(e['mode']==mode)&(e.horizon==20)&e.open_ok];last=-1
        for r in q.sort_values('i').itertuples():
            if r.i<last:continue
            # 5% initial risk filter for both compared methods, separately from old statistics.
            if not r.risk5_ok:continue
            last=r.i+20
            for staged in (False,True):
                a=five_tranches(x,f,r.i,r.stop,float(r.entry),cost,staged)
                if a:rows.append(dict(mode=mode,date=r.date,method='試し玉50/30/20' if staged else '一括100%',**a))
    q=pd.DataFrame(rows);out=[]
    if len(q):
        for (m,k),g in q.groupby(['mode','method']):out.append(dict(方式=m,購入=k,件数=len(g),**{'平均資金損益%':g.return_pct.mean(),'最悪資金損益%':g.return_pct.min(),'追加購入件数':int(g.adds.gt(0).sum()),'平均投入率%':g.invested_pct.mean()}))
    return pd.DataFrame(out),q

def five_app(st):
    st.title('先人5人の売買法・統合研究 v5.0')
    st.caption('公式・認定ソフトではありません。公開された原則に基づく独自近似。実際の機関投資家の意図は観測できません。')
    with st.sidebar:
        ticker=st.text_input('銘柄','WMT').strip().upper();bench=resolve_benchmark_auto(ticker,st.text_input('市場指数（空欄で自動）',''))
        vb=st.text_input('市場出来高用指数/ETF（米国はSPY）','SPY' if bench=='^GSPC' else bench).strip().upper() or bench
        asof=st.date_input('分析日（確定足）',date.today()-timedelta(days=1),max_value=date.today());years=st.selectbox('過去検証年数',[1,3,5],index=2)
        cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.);low_threshold=st.radio('TT安値上昇基準',[30,25]);run_history=st.checkbox('過去検証も実行',True)
    st.markdown('**比較基準A/Iを維持。** W=週足押し目、Y=Spring再確認、O=可変フラット、M=波VCP、U=統合谷線、P=統合上抜け。オニールのCAN SLIM入力版は旧v4画面に維持。')
    st.write('市場出来高はSPY等の代理を使用。25本内の前日比−0.2%超の下落かつ出来高増を数え、5回以上を研究用警戒とします。IBDの全ルールではありません。')
    if not st.button('5人の売買法を検証',type='primary'):return
    try:
        begin=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();start=begin-timedelta(days=850);end=asof+timedelta(days=1)
        x=prepare_indicators(download_data(ticker,start=start,end=end).loc[:pd.Timestamp(asof)]);b=download_data(bench,start=start,end=end).loc[:pd.Timestamp(asof)];vol=b if vb==bench else download_data(vb,start=start,end=end).loc[:pd.Timestamp(asof)]
        if len(x)<60:raise ValueError('有効日足60本以上必要です')
        first=begin if run_history else x.index[-1]
        with st.spinner('時点別判定・過去検証中'):
            f,hist,diag=five_candidates(x,b,vol,first,low_threshold=low_threshold);e=master_backtest(x,hist,cost,adverse);summary=five_summary(e)
            ls,ld=five_livermore(x,f,e,cost)
        r=f.iloc[-1];latest=hist[hist.date==x.index[-1]][['mode','signal','pivot','cap','lower','stop','reason']]
        st.subheader('現在の判断（GOは翌始値確認待ち）');st.dataframe(latest,hide_index=True)
        evidence={k:r[k] for k in ['stage','warning','week30','week_cloud','day_cloud','dist25','stock_dist25','market_up','rs_proxy','spring','spring_test','upthrust','effort_no_result','supply_count','dry_pullback','rebound_vol','wave_count','wave_widths','wave_shape','wave_break','flat_length','flat_break_variable']}
        st.write(evidence)
        import plotly.graph_objects as go
        q=x.tail(180);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=ticker))
        for k,label,col in [('SMA20','20日線','#d97706'),('SMA50','50日線','#2563eb'),('SMA200','200日線','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=label,line=dict(color=col))
        for k,label,col in [('prior_floor','前日35日谷線','#15803d'),('prior_ceiling','前日35日山線','#dc2626'),('week_cloud','週足雲上限','#64748b')]:fig.add_scatter(x=q.index,y=f[k].reindex(q.index),name=label,line=dict(color=col,dash='dot'))
        fig.update_layout(template='plotly_white',font=dict(color='black'),height=530,xaxis_rangeslider_visible=False,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
        rs=(x.Close/b.Close.reindex(x.index)).dropna();st.line_chart(pd.DataFrame({'RS（比率×100）':rs.tail(180)*100,'RS10日線':rs.rolling(10).mean().tail(180)*100}))
        report=f'【先人5人統合研究 v5.0】{ticker}／{bench}／出来高代理{vb}／{x.index[-1].date()}／{first}／片道{cost}bp／逆行{adverse}%\n'+str(evidence)+'\n'+latest.to_string(index=False)
        if run_history:
            counts=pd.crosstab(hist['mode'],hist.signal).reindex(index=FIVE_METHODS,columns=['GO','WAIT','DANGER'],fill_value=0)
            checks=diag.groupby(['mode','condition'],sort=False).passed.agg(['sum','count']).reset_index();checks['未通過（不足含む）']=checks['count']-checks['sum']
            steps=[]
            for mode,g in diag.groupby('mode',sort=False):
                z=g.pivot(index='date',columns='condition',values='passed');active=pd.Series(True,index=z.index)
                for key in g.condition.unique():active &= z[key];steps.append(dict(方式=mode,追加条件=key,残存日数=int(active.sum())))
            funnel=pd.DataFrame(steps);tab=summary[(summary.保有本数==20)&summary.区分.str.contains('重複なし')];warn=five_warning_study(x,f,first,adverse,cost)
            for title,t in [('判定数',counts),('条件別成立日数（不足も未通過）',checks),('段階別残存日数',funnel),('20日・重複なし',tab),('警戒別5日逆行',warn),('リバモア式・同じ初回購入日の比較（損失5%以内）',ls)]:
                st.subheader(title);st.dataframe(t.round(3));report+='\n【'+title+'】\n'+(t.round(3).to_string(index=title=='判定数',na_rep='不足') if len(t) else '評価可能な候補なし')
            with st.expander('5・10・20日の全成績'):st.dataframe(summary.round(3),hide_index=True)
            for name,data in [('日別判断',hist),('条件明細',diag),('事後成績',e),('試し玉明細',ld),('指標',f.loc[pd.Timestamp(first):])]:st.download_button(name+'CSV',data.to_csv(index=name=='指標').encode('utf-8-sig'),name+'.csv')
        st.caption('新方式の警戒は独立表示し、購入判定はGO/WAITのみ（DANGER件数は旧方式のみ）。正式RS Rating・決算・業種・実約定未反映。価格は調整後。未確定週は除外（祝日週は保守的に遅延）。出来高代理が不足なら統合方式は待機。翌始値観測後に同値で約定する仮定。試し玉は固定20日・共通Stop・初回同一候補、追加は利益時のみ。資産全体の複利運用ではない。')
        st.subheader('ChatGPT相談用レポート');st.code(report,language=None);st.download_button('レポート保存',report,'five_report.txt')
    except Exception as exc:st.error(f'実行できません：{exc}')

def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人統合研究 v5.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if choice.startswith('先人5人'):five_app(st)
    elif choice.startswith('先人'):masters_app(st)
    else:legacy_app()


# v6: prospective daily state machine. Older screens remain unchanged.
PROCESS_METHODS=('W6 移動平均押し目','Y6 Spring再確認','O6 フラット追跡','M6 波VCP追跡')
PROCESS_VARIANTS=('形状・価格のみ（研究）','上昇環境','上昇環境＋追加警戒')

def process6_distribution(b):
    """Research: expire after 25 sessions or a subsequent close >= event close * 1.05."""
    c=b.Close.to_numpy(float);v=b.Volume.to_numpy(float);active=[];rows=[];valid=[]
    for i in range(len(b)):
        ok=i>0 and np.isfinite([c[i],c[i-1],v[i],v[i-1]]).all() and min(c[i],c[i-1],v[i],v[i-1])>0
        valid.append(ok);aged=recovered=0;keep=[]
        for j,p in active:
            if i-j>=25:aged+=1
            elif np.isfinite(c[i]) and c[i]>=p*1.05:recovered+=1
            else:keep.append((j,p))
        active=keep
        hit=bool(ok and c[i]/c[i-1]-1<-.002 and v[i]>v[i-1])
        if hit:active.append((i,c[i]))
        known=len(valid)>=25 and all(valid[-25:])
        rows.append((len(active) if known else np.nan,aged,recovered,hit))
    return pd.DataFrame(rows,index=b.index,columns=['dist_active','dist_aged','dist_recovered','dist_hit'])

def process6_features(x,b,vol):
    f=five_features(x,b,vol);w=weekly_evidence(x);wk=w.reindex(x.index,method='ffill');c=x.Close
    f['weekly_known']=wk[['ma30','slope1','slope4','above4','cloud_top']].notna().all(axis=1)
    f['slope4_pct']=100*wk.slope4/(wk.ma30-wk.slope4)
    f['week_basic']=f.weekly_known&(wk.above4==4)&(wk.slope1>0)&(wk.slope4>0)&(wk.Close>wk.ma30)&(c>wk.ma30)
    f['week_confirm']=f.week_basic&(wk.Close>wk.cloud_top)&(c>wk.cloud_top)
    f['stage6']=np.select([~f.weekly_known,f.week_basic&(f.slope4_pct>.5),f.week_basic,(wk.Close>wk.ma30)&(wk.slope4>0),(wk.Close<wk.ma30)&(wk.slope4<0)],['不足','上昇定着・傾き大','上昇定着・傾き小','形成・移行候補','長期下落条件'],default='長期上昇条件外')
    f=f.join(process6_distribution(vol).reindex(x.index))
    rs=(c/b.Close.reindex(x.index)).dropna();f['rs_line']=rs*100
    for n in (20,60,252):f[f'rs{n}']=(rs/rs.shift(n)-1)*100
    f['rs20_ok']=(f.rs20>0)&(rs>=rs.rolling(10).mean()).reindex(x.index,fill_value=False)
    # Independent price/volume warnings. No inference of institutional intent.
    f['support_break']=c<f.prior_floor
    f['rs_weak']=f.rs20<0
    f['short_supply']=f.short_weak&(f.supply_count>=1)
    f['supply_known']=f[['vr20','supply_count','prior_floor','atr']].notna().all(axis=1)&(x.Volume.gt(0).rolling(21).sum()==21)
    return f

def process6_proposals(x,f,i):
    """Known at this close, available for decisions starting NEXT session."""
    q=x.iloc[:i+1];r=f.iloc[i];bar=q.iloc[-1];out={}
    def make(method,pivot,support,stop,pct,kind,key,detail,life):
        if np.isfinite([pivot,support,stop]).all() and 0<stop<support<=pivot:
            out[method]=dict(pivot=float(pivot),support=float(support),stop=float(stop),cap=float(pivot*(1+pct/100)),kind=kind,key=key,detail=detail,life=life)
    for n in (20,50):
        ma=q[f'SMA{n}'].iloc[-2];old=q[f'SMA{n}'].iloc[-7]
        if np.isfinite([ma,old,r.vr20]).all() and ma>old and abs(bar.Low/ma-1)<=.01 and bar.Close>=ma and r.vr20<=.8:
            # Stop below actual touch and known MA; frozen at formation.
            make(PROCESS_METHODS[0],ma,ma,min(ma,bar.Low)*.995,2,'pull',str(q.index[-1]),f'{n}日線接近・出来高0.8倍以下',5);break
    if r.spring and np.isfinite(r.prior_floor) and bar.Volume>0:
        make(PROCESS_METHODS[1],r.prior_floor,r.prior_floor,bar.Low*.995,5,'spring',str(q.index[-1]),'35日谷線を一時下抜け、終値で回復',10)
        if PROCESS_METHODS[1] in out:out[PROCESS_METHODS[1]].update(spring_low=float(bar.Low),spring_vol=float(bar.Volume))
    n,p,stop=five_flat(q)
    if n and bar.Close<=p:
        make(PROCESS_METHODS[2],p,stop/.995,stop,5,'break',f'{p:.8f}/{stop:.8f}',f'{n}本ベース確定',20)
    z=five_waves(q)
    if z['wave_shape'] and bar.Close<=z['wave_pivot']:
        p=z['wave_pivot'];stop=z['wave_stop'];make(PROCESS_METHODS[3],p,stop/.995,stop,2,'break',f'{p:.8f}/{stop:.8f}',f'収縮{z["wave_count"]}回：{z["wave_widths"]}%',15)
    return out

def process6_gates(x,f,b,i,s=Settings(),base=None):
    r=f.iloc[i];c=x.Close.iloc[i];a=base if base is not None else evaluate_pullback(x.iloc[:i+1],b,s)
    def tri(known,passed):return bool(passed) if known else None
    return {
        '週足上昇・雲':tri(r.weekly_known,r.week_confirm),
        '日足雲':tri(np.isfinite(r.day_cloud),r.day_cloud_ok),
        '50日線上':tri(np.isfinite(r.ma50),c>r.ma50),
        '市場上昇':tri(r.market_known,r.market_up),
        '市場売り圧力・単純':tri(np.isfinite(r.dist25),r.dist25<5),
        '市場売り圧力・失効考慮':tri(np.isfinite(r.dist_active),r.dist_active<5),
        'RS20日':tri(np.isfinite(r.rs20),r.rs20_ok),
        'RS60日':tri(np.isfinite(r.rs60),r.rs60>0),
        'RS252日':tri(r.rs_proxy_known,r.rs_proxy),
        'TT7':tri(r.tt_known,r.tt7),
        '突破失敗なし':tri(r.supply_known,not r.upthrust),
        '短期価格悪化なし':tri(r.supply_known,not r.short_supply),
        '需給警戒なし':tri(r.supply_known,r.supply_count==0),
        '旧需給警戒なし':tri(np.isfinite(a['cmf']) and a['obv_comparison_known'],not(a['is_confirmed_danger'] or a['cmf_deteriorating'] or a['obv_deteriorating']))}

PROCESS_CORE=('週足上昇・雲','日足雲','50日線上','市場上昇','突破失敗なし','短期価格悪化なし')
PROCESS_EXTRA=('市場売り圧力・失効考慮','RS20日','需給警戒なし','旧需給警戒なし')

def process6_track(x,f,b,start,s=Settings(),proposal_fn=None,gate_fn=None):
    """Frozen setup state. No future prices, even for identifying an expired setup.
    Raw confirmation is independent of environment; variants share same signal date.
    A terminal signal consumes setup, including a rejected next open.
    """
    proposal_fn=proposal_fn or process6_proposals;gate_fn=gate_fn or process6_gates
    first=int(x.index.searchsorted(pd.Timestamp(start)));begin=max(60,first-120)
    active={};seen={m:set() for m in PROCESS_METHODS};serial=0;log=[];daily=[];candidates=[];checks=[]
    for i in range(begin,len(x)):
        dt=x.index[i];bar=x.iloc[i];prev=x.iloc[i-1];r=f.iloc[i];proposal=proposal_fn(x,f,i)
        def note(m,a,state,reason):
            log.append(dict(date=dt,i=i,method=m,setup_id=a['id'],state=state,reason=reason,formed=x.index[a['born']],pivot=a['pivot'],support=a['support'],stop=a['stop'],cap=a['cap']))
            a['state']=state;a['reason']=reason
        for m in PROCESS_METHODS:
            a=active.get(m);terminal=False;trigger=False
            if a is None:
                z=proposal.get(m)
                if z and z['key'] not in seen[m]:
                    serial+=1;a=dict(z,id=f'{m[:2]}-{serial}',born=i,state='形成確定',reason=z['detail']);seen[m].add(z['key']);active[m]=a
                    note(m,a,'形成確定',z['detail']+'／価格固定・次の足から確認')
                else:
                    if i>=first:daily.append(dict(date=dt,i=i,method=m,setup_id='',state='形成待ち',reason='新しい確定形状を待つ',pivot=np.nan,support=np.nan,stop=np.nan,cap=np.nan))
                    continue
            else:
                age=i-a['born'];p=a['pivot'];sup=a['support'];stop=a['stop'];kind=a['kind'];c=bar.Close
                invalid=(bar.Low<=stop or c<sup or (kind=='spring' and bar.Low<a['spring_low']))
                if invalid:
                    note(m,a,'監視終了・支持割れ','支持線終値割れ／Stop水準到達');terminal=True
                elif age>a['life'] or (a['state'] in ('突破後再確認待ち','再確認成立') and kind=='break' and i-a['break_i']>5):
                    note(m,a,'監視終了・期限','追跡期限経過');terminal=True
                elif kind=='break':
                    if a['state']=='再確認成立' and c<p:
                        note(m,a,'監視終了・突破失敗','再確認後に固定ピボットを終値で割った');terminal=True
                    elif a['state']=='再確認成立':
                        if c>prev.High and c>bar.Open and r.vr20>=1.2 and c>p:
                            trigger=True
                    elif a['state']=='突破後再確認待ち':
                        if c<p:note(m,a,'監視終了・突破失敗','終値が固定ピボット未満');terminal=True
                        elif p*.99<=bar.Low<=p*1.01 and c>=p and r.vr20<=.8:
                            note(m,a,'再確認成立','低出来高でピボット付近を再確認・次足反発待ち')
                    elif prev.Close<=p<c:
                        if r.volume_ratio>=1.4 and c>bar.Open and c<=a['cap']:trigger=True
                        else:
                            a['break_i']=i;note(m,a,'突破後再確認待ち','突破したが出来高・陽線・価格条件不足／飛びつかない')
                    elif bar.High>p and c<p:
                        note(m,a,'監視終了・突破失敗','日中上抜け後、終値で固定ピボット未満');terminal=True
                    elif a['state']=='形成確定':note(m,a,'突破待ち','固定ピボットの終値突破を待つ')
                elif kind=='spring':
                    if a['state']=='再確認成立':
                        if c>prev.High and c>bar.Open and r.vr20>=1.2:trigger=True
                    elif a['spring_low']<=bar.Low<=sup*1.02 and 0<bar.Volume<=a['spring_vol']*.8 and c>=sup:
                        note(m,a,'再確認成立','Spring安値維持・出来高減少／次足反発待ち')
                    elif a['state']=='形成確定':note(m,a,'再確認待ち','Spring後の低出来高テストを待つ')
                else:
                    if c>prev.High and c>bar.Open and r.rebound_vol:trigger=True
                    elif a['state']=='形成確定':note(m,a,'反発待ち','安値・支持維持、出来高を伴う反発待ち')
                if trigger:
                    g=gate_fn(x,f,b,i,s);core=all(g[k] is True for k in PROCESS_CORE);extra_keys=PROCESS_EXTRA+(('TT7',) if m==PROCESS_METHODS[3] else ());extra=all(g[k] is True for k in extra_keys)
                    lower=max(p,r.ma50,r.week30,r.week_cloud,r.day_cloud) if np.isfinite([r.ma50,r.week30,r.week_cloud,r.day_cloud]).all() else np.nan
                    # Raw reference does not require week/cloud data; it is NOT a purchase recommendation.
                    raw_price=bool(0<stop<c and p<c<=a['cap']);env_price=bool(raw_price and np.isfinite(lower) and c>lower)
                    candidate=dict(method=m,setup_id=a['id'],date=dt,i=i,formed=x.index[a['born']],pivot=p,support=sup,stop=stop,cap=a['cap'],lower=lower,raw_price=raw_price,env_price=env_price,core=core,extra=extra,**{f'gate_{k}':v for k,v in g.items()})
                    candidates.append(candidate)
                    for k,v in g.items():checks.append(dict(date=dt,method=m,setup_id=a['id'],condition=k,result='不足' if v is None else '成立' if v else '未成立'))
                    fail=[k+('不足' if g[k] is None else '未成立') for k in PROCESS_CORE+extra_keys if g[k] is not True]
                    state='厳選GO・翌始値待ち' if env_price and core and extra else '確認成立・購入見送り'
                    reason=(' / '.join(fail) or '追加条件成立')+(' / 価格範囲外' if not env_price else '')
                    note(m,a,state,reason);terminal=True
            if i>=first:daily.append(dict(date=dt,i=i,method=m,setup_id=a['id'],state=a['state'],reason=a['reason'],pivot=a['pivot'],support=a['support'],stop=a['stop'],cap=a['cap']))
            if terminal:active.pop(m,None)
    cols=['method','setup_id','date','i','formed','pivot','support','stop','cap','lower','raw_price','env_price','core','extra']
    return pd.DataFrame(daily),pd.DataFrame(log,columns=['date','i','method','setup_id','state','reason','formed','pivot','support','stop','cap']),pd.DataFrame(candidates) if candidates else pd.DataFrame(columns=cols),pd.DataFrame(checks,columns=['date','method','setup_id','condition','result'])

def process6_legacy(x,b,f,start,s=Settings()):
    w=weekly_evidence(x);d=cloud_bounds(x);rows=[];gates=[]
    for i in range(max(60,int(x.index.searchsorted(pd.Timestamp(start)))),len(x)):
        dt=x.index[i];v=evaluate_v3(x.iloc[:i+1],b,s,w,d)
        for name,key in zip(FIVE_METHODS[:2],[MODES_V3[0],MODES_V3[8]]):
            z=v[key];rows.append(dict(mode=name,i=i,date=dt,signal=z['signal'],pivot=z['valley'],cap=z['buy_cap'],lower=z['strict_lower'],stop=z['stop'],reason=' / '.join(z['reasons'])))
        if v[MODES_V3[8]]['signal']=='GO':
            gates.append(dict(date=dt,i=i,**process6_gates(x,f,b,i,s,v[MODES_V3[0]])))
    return pd.DataFrame(rows),pd.DataFrame(gates)

def process6_evaluate(x,candidates,legacy,start,cost=10.,adverse=3.):
    """Independent candidate cohorts; opening checks stored separately from close decisions."""
    rows=[];opening=[]
    for r in candidates.itertuples(index=False):
        if r.date<pd.Timestamp(start):continue
        for label,ok,lower in zip(PROCESS_VARIANTS,(r.raw_price,r.env_price and r.core,r.env_price and r.core and r.extra),(r.pivot,r.lower,r.lower)):
            mode=r.method+'／'+label
            if not ok:continue
            rows.append(dict(mode=mode,i=r.i,date=r.date,signal='GO',pivot=r.pivot,cap=r.cap,lower=lower,stop=r.stop,reason='終値確認'))
    new=pd.DataFrame(rows,columns=['mode','i','date','signal','pivot','cap','lower','stop','reason']);hist=pd.concat([legacy,new],ignore_index=True) if len(legacy) and len(new) else (legacy.copy() if len(legacy) else new.copy())
    for r in hist[hist.signal=='GO'].itertuples(index=False):
        if r.i+1>=len(x):state='翌始値未確定';op=np.nan;loss=np.nan;day=pd.NaT
        else:
            op=float(x.Open.iloc[r.i+1]);day=x.index[r.i+1];loss=(1-r.stop/op)*100
            reason=[]
            if op<r.pivot or op<=r.lower:reason.append('価格下限')
            if op>r.cap:reason.append('高値追い')
            if not 0<r.stop<op:reason.append('Stop矛盾')
            state='始値見送り：'+'・'.join(reason) if reason else '始値成立・仮想約定'
        opening.append(dict(mode=r.mode,signal_date=r.date,open_date=day,open=op,cap=r.cap,lower=r.lower,stop=r.stop,risk_pct=loss,state=state))
    e=master_backtest(x,hist,cost,adverse);stats=[]
    for mode in FIVE_METHODS[:2]+tuple(m+'／'+k for m in PROCESS_METHODS for k in PROCESS_VARIANTS):
        for h in (5,10,20):
            q=e[(e['mode']==mode)&(e.horizon==h)] if len(e) else e
            for label in ('全GO','始値確認','始値確認・重複なし','始値＋損失5%・重複なし'):
                g=q.copy()
                if len(g) and label!='全GO':g=g[g.risk5_ok if label.startswith('始値＋') else g.open_ok]
                if len(g) and '重複なし' in label:
                    ids=[];last=-1
                    for idx,r in g.sort_values('i').iterrows():
                        if r.i>=last:ids.append(idx);last=r.i+h
                    g=g.loc[ids]
                stats.append(dict(方式=mode,保有本数=h,区分=label,件数=len(g),**{'平均損益%':g.return_pct.mean() if len(g) else np.nan,'利益割合%':100*g.return_pct.gt(0).mean() if len(g) else np.nan,'5日逆行率%':100*g.early_bad.mean() if len(g) else np.nan,'最悪逆行%':g.mae_pct.min() if len(g) else np.nan,'Stopあり平均%':g.stop_return_pct.mean() if len(g) else np.nan}))
    return hist,e,pd.DataFrame(stats),pd.DataFrame(opening)

def process6_iaudit(gates,e):
    """Same original I candidates, one added gate at a time; not cumulative."""
    if gates.empty:return pd.DataFrame()
    q=e[(e['mode']==FIVE_METHODS[1])&(e.horizon==20)] if len(e) else pd.DataFrame(columns=['date','return_pct','early_bad','mae_pct']);j=gates.merge(q[['date','return_pct','early_bad','mae_pct']],on='date',how='left');rows=[]
    for k in gates.columns[2:]:
        for label,mask in [('成立',j[k].eq(True)),('未成立',j[k].eq(False)),('不足',j[k].isna())]:
            g=j[mask];q=g[g.return_pct.notna()];rows.append(dict(追加条件=k,区分=label,候補=len(g),評価=len(q),**{'20日平均%':q.return_pct.mean(),'5日逆行率%':100*q.early_bad.mean() if len(q) else np.nan,'最悪逆行%':q.mae_pct.min()}))
    return pd.DataFrame(rows)

def process6_warning_audit(x,f,start,cost=10.,adverse=3.):
    # Evaluate each warning on the same eligible days, not mutually exclusive priority labels.
    idx=x.index;end=x.Close.shift(-5);op=x.Open.shift(-1)
    low=pd.concat([x.Low.shift(-j) for j in range(1,6)],axis=1).min(axis=1,skipna=False)
    eligible=(idx>=pd.Timestamp(start))&end.notna()&op.notna()&low.notna()
    bad=low/op-1<=-adverse/100;ret=(end/op*(1-cost/10000)/(1+cost/10000)-1)*100
    rows=[]
    for label,known,hit in [('上抜け失敗',f.supply_known,f.upthrust),('努力と結果の不一致',f.supply_known,f.effort_no_result),('10日内需給警戒足',f.supply_known,f.supply_count>=1),('需給＋短期価格悪化',f.supply_known,f.short_supply),('前日35日谷線割れ',f.prior_floor.notna(),f.support_break),('RS20日マイナス',f.rs20.notna(),f.rs_weak),('市場単純5回以上',f.dist25.notna(),f.dist25>=5),('市場失効考慮5回以上',f.dist_active.notna(),f.dist_active>=5)]:
        for name,mask in [('警戒あり',known&hit),('警戒なし',known&~hit),('不足',~known)]:
            m=eligible&mask;n=int(m.sum());num=int((m&bad).sum());total=int((eligible&bad).sum());rows.append(dict(警戒材料=label,区分=name,件数=n,逆行件数=num,**{'5日逆行率%':100*num/n if n else np.nan,'全逆行捕捉%':100*num/total if total else np.nan,'5日平均%':ret[m].mean()}))
    return pd.DataFrame(rows)

def process6_position(x,f,b,i,stop,cost=10.,style='一括固定',h=20,gate_fn=None):
    """Matched 20-session budget simulation. Raise stops only AFTER a confirmed low."""
    gate_fn=gate_fn or process6_gates
    if i+h>=len(x):return None,[]
    entry=float(x.Open.iloc[i+1]);fee=cost/10000
    if not (0<stop<entry and 1-stop/entry<=.05+1e-12):return None,[]
    staged=style!='一括固定';trail=style=='試し玉＋Stop引上げ';cash=1.;qty=0.;fills=[];events=[];pending=False
    def record(j,kind,price,reason):events.append(dict(date=x.index[j],event=kind,price=price,stop=stop,投入率=100*(1-cash),reason=reason))
    def buy(j,price,amount):
        nonlocal cash,qty
        amount=min(amount,cash);cash-=amount;qty+=amount/(price*(1+fee));fills.append(price);record(j,'初回購入' if len(fills)==1 else '追加購入',price,'資金枠内・含み損で追加しない')
    buy(i+1,entry,.5 if staged else 1.)
    exit_price=float(x.Close.iloc[i+h]);exit_reason='20本終了';exit_i=i+h
    for j in range(i+1,i+h+1):
        bar=x.iloc[j];op=float(bar.Open)
        if op<=stop:exit_price=op;exit_reason='Stop窓開け';exit_i=j;break
        if staged and pending and len(fills)<3:
            ref=float(x.Close.iloc[j-1]);threshold=entry*(1+.02*len(fills))
            if op>max(fills)*(1+fee)/(1-fee) and op>=threshold and ref<=op<=ref*1.01 and (1-stop/op)<=.05+1e-12:
                buy(j,op,.3 if len(fills)==1 else .2)
            else:record(j,'追加見送り',op,'翌始値の価格・利益・Stop損失幅を再確認')
        if bar.Low<=stop:exit_price=stop;exit_reason='Stop';exit_i=j;break
        pending=False
        if j>=i+h:continue
        # j-2 pivot becomes known only at j close. New stop applies from j+1 open.
        if trail and j-2>=i+1:
            ll=x.Low.iloc[j-4:j+1].to_numpy(float)
            if len(ll)==5 and ll[2]<min(ll[0],ll[1],ll[3],ll[4]):
                level=float(ll[2]*.995)
                if stop<level<bar.Close:
                    stop=level;record(j,'Stop引上げ',stop,'左右2本確定した押し安値の0.5%下・翌営業日から有効')
        if staged and len(fills)<3:
            threshold=entry*(1+.02*len(fills))
            if bar.Close>=threshold and bar.Close>max(fills)*(1+fee)/(1-fee) and bar.Close>x.High.iloc[max(0,j-5):j].max():
                g=gate_fn(x,f,b,j);pending=all(g[k] is True for k in PROCESS_CORE+PROCESS_EXTRA)
                if pending:record(j,'追加候補',float(bar.Close),'利益・直前5本高値突破・上昇環境成立／翌始値確認')
    record(exit_i,'決済',exit_price,exit_reason);value=cash+qty*exit_price*(1-fee)
    return dict(return_pct=(value-1)*100,adds=len(fills)-1,invested_pct=(1-cash)*100,exit_date=x.index[exit_i],exit_reason=exit_reason,final_stop=stop),events

def process6_positions(x,f,b,e,cost):
    rows=[];logs=[]
    if len(e):
        modes=[FIVE_METHODS[1]]+[m+'／'+PROCESS_VARIANTS[2] for m in PROCESS_METHODS]
        for mode in modes:
            q=e[(e['mode']==mode)&(e.horizon==20)&e.risk5_ok];last=-1
            for r in q.sort_values('i').itertuples(index=False):
                if r.i<last:continue
                last=r.i+20
                for style in ('一括固定','試し玉固定','試し玉＋Stop引上げ'):
                    result,events=process6_position(x,f,b,r.i,r.stop,cost,style)
                    if result is not None:
                        rows.append(dict(mode=mode,signal_date=r.date,style=style,**result));logs.extend(dict(mode=mode,signal_date=r.date,style=style,**z) for z in events)
    detail=pd.DataFrame(rows);out=[]
    if len(detail):
        for (m,k),g in detail.groupby(['mode','style'],sort=False):out.append(dict(方式=m,購入管理=k,件数=len(g),**{'平均資金損益%':g.return_pct.mean(),'最悪資金損益%':g.return_pct.min(),'追加あり件数':int(g.adds.gt(0).sum()),'平均投入率%':g.invested_pct.mean()}))
    return pd.DataFrame(out),detail,pd.DataFrame(logs)

def process6_environment_log(f,start):
    series={'週足ステージ':f.stage6,'週足・雲':f.week_confirm.where(f.weekly_known),'市場上昇':f.market_up.where(f.market_known),'市場売り圧力':f.dist_active.ge(5).where(f.dist_active.notna()),'RS20日':f.rs20_ok.where(f.rs20.notna()),'需給＋短期悪化':f.short_supply.where(f.supply_known)}
    rows=[]
    for k,v in series.items():
        z=v.map(lambda a:'不足' if pd.isna(a) else str(a) if isinstance(a,str) else '成立' if bool(a) else '未成立');prev=z.shift()
        for dt in z.index[(z!=prev)&prev.notna()&(z.index>=pd.Timestamp(start))]:rows.append(dict(date=dt,項目=k,変更前=prev.loc[dt],変更後=z.loc[dt]))
    return pd.DataFrame(rows,columns=['date','項目','変更前','変更後']).sort_values(['date','項目']).reset_index(drop=True)

def process6_app(st):
    st.title('先人5人・売買過程の追跡研究 v6.0')
    st.caption('本人の公式・認定ソフトではありません。公開された考え方を参考にした独自研究条件。注文は行いません。')
    with st.sidebar:
        ticker=st.text_input('銘柄','WMT').strip().upper();bench=resolve_benchmark_auto(ticker,st.text_input('市場指数（空欄で自動）',''))
        vb=st.text_input('市場出来高代理','SPY' if bench=='^GSPC' else bench).strip().upper() or bench
        asof=st.date_input('分析日（確定した日足）',date.today()-timedelta(days=1),max_value=date.today());years=st.selectbox('過去検証年数',[1,3,5],index=2)
        cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.)
        selected=st.selectbox('チャートに表示する追跡方式',PROCESS_METHODS,index=0)
    st.markdown('**まず形状を記録 → 次の足を待つ → 反発・突破を確認 → 上昇環境を点検 → 翌始値を確認。**')
    st.write('A/Iは旧条件のまま。新4方式の「形状・価格のみ」は研究対照であり、購入許可ではありません。厳選GOは週足・日足・市場・追加警戒すべてが成立した時の翌始値待ちです。')
    if not st.button('売買過程を追跡・検証',type='primary'):return
    try:
        begin=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();start=begin-timedelta(days=850);end=asof+timedelta(days=1)
        x=prepare_indicators(download_data(ticker,start=start,end=end).loc[:pd.Timestamp(asof)]);b=download_data(bench,start=start,end=end).loc[:pd.Timestamp(asof)];vol=b if vb==bench else download_data(vb,start=start,end=end).loc[:pd.Timestamp(asof)]
        if len(x)<61 or x.index[-1]<pd.Timestamp(begin):raise ValueError('分析期間内の有効日足が不足しています。')
        with st.spinner('確定足だけで監視過程を再現・集計中'):
            f=process6_features(x,b,vol);daily,log,cand,checks=process6_track(x,f,b,begin);legacy,gates=process6_legacy(x,b,f,begin)
            hist,e,summary,opening=process6_evaluate(x,cand,legacy,begin,cost,adverse);audit=process6_iaudit(gates,e);warn=process6_warning_audit(x,f,begin,cost,adverse);pos,pdetail,plog=process6_positions(x,f,b,e,cost);envlog=process6_environment_log(f,begin)
        now=f.iloc[-1];latest=daily[daily.date==x.index[-1]][['method','state','reason','pivot','support','cap','stop']];old=legacy[legacy.date==x.index[-1]][['mode','signal','reason','pivot','cap','stop']]
        evidence={k:fmt(now[k]) for k in ['stage6','slope4_pct','week30','week_cloud','day_cloud','week_confirm','market_up','dist25','dist_active','dist_recovered','rs20','rs60','rs252','upthrust','effort_no_result','short_supply']}
        st.subheader('① 現在の上昇環境');st.write(evidence)
        st.caption('市場売り圧力：単純25日集計と、発生日終値から5%回復または25営業日経過で失効する研究用集計を比較。週足は確定週のみ。')
        st.subheader('② 現在何を待っているか');st.dataframe(latest,hide_index=True);st.dataframe(old,hide_index=True)
        import plotly.graph_objects as go
        q=x.tail(180);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=ticker))
        for k,label,col in [('SMA20','20日線','#d97706'),('SMA50','50日線','#2563eb'),('SMA200','200日線','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=label,line=dict(color=col))
        z=daily[daily.method==selected].set_index('date').reindex(q.index)
        for k,label,col in [('pivot','固定ピボット','#dc2626'),('support','固定支持線','#15803d'),('cap','買値上限','#d97706'),('stop','Stop','#64748b')]:fig.add_scatter(x=q.index,y=z[k],name=label,line=dict(color=col,dash='dot'),connectgaps=False)
        zlog=log[(log.method==selected)&(log.date>=q.index[0])];fig.add_scatter(x=zlog.date,y=x.Close.reindex(zlog.date).to_numpy(),mode='markers',marker=dict(size=8,color='#2563eb'),text=zlog.state+'：'+zlog.reason,hovertemplate='%{x|%Y-%m-%d}<br>%{text}<extra></extra>',name='判断変更')
        fig.update_layout(template='plotly_white',font=dict(color='black'),height=540,xaxis_rangeslider_visible=False,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
        st.subheader('③ 判断変更の履歴');st.markdown('**上昇環境・警戒の変化**');st.dataframe(envlog.tail(20),hide_index=True);st.markdown('**選択した購入方式の監視履歴**');st.dataframe(log[log.method==selected].tail(40).round(3),hide_index=True)
        recent=log[log.date>=pd.Timestamp(begin)];states=recent.groupby(['method','state']).size().rename('回数').reset_index();st.dataframe(states,hide_index=True)
        st.caption('一つの形状には識別番号を付け、監視中は支持線・ピボット・Stopを固定。終了した形状は同じ価格組では再開しません。別形状は新規候補。過去データから毎回再構築し、常時監視や通知は行いません。')
        st.subheader('④ 翌営業日の始値確認');st.dataframe(opening.tail(40).round(3),hide_index=True)
        if len(opening):opening_counts=opening.groupby(['mode','state']).size().rename('件数').reset_index()
        else:opening_counts=pd.DataFrame()
        # Candidate funnel uses same dates and frozen prices, not independent daily flags.
        candidate_counts=[]
        for m in PROCESS_METHODS:
            g=cand[(cand.method==m)&(cand.date>=pd.Timestamp(begin))]
            candidate_counts.append(dict(方式=m,反発突破確認=len(g),価格成立=int(g.raw_price.sum()),上昇環境成立=int((g.env_price&g.core).sum()),追加警戒も成立=int((g.env_price&g.core&g.extra).sum())))
        cc=pd.DataFrame(candidate_counts)
        st.subheader('⑤ どこで候補が減ったか');st.dataframe(cc,hide_index=True)
        if len(checks):st.dataframe(checks[checks.date>=pd.Timestamp(begin)].groupby(['method','condition','result']).size().rename('件数').reset_index(),hide_index=True)
        tab=summary[(summary.保有本数==20)&summary.区分.str.contains('重複なし')]
        st.subheader('⑥ 20営業日・重複なしの比較');st.dataframe(tab.round(3),hide_index=True)
        st.caption('各方式内で20営業日の固定保有区間の重複を除外。始値＋損失5%は別研究。Stopによる実損失は窓開けや費用で超えることがあります。')
        st.subheader('⑦ 原仕様Iの同じGO候補に、条件を一つずつ追加');st.dataframe(audit.round(3),hide_index=True);st.caption('各条件を独立に追加した場合の成立・見送り・不足を集計。条件の組み合わせを最適化していません。')
        st.subheader('⑧ 騙し・需給警戒の個別検証');st.dataframe(warn.round(3),hide_index=True)
        st.subheader('⑨ 購入後の過程：試し玉・Stop引上げ');st.dataframe(pos.round(3),hide_index=True);st.dataframe(plog.tail(30).round(3),hide_index=True)
        st.caption('同じ初回購入日、想定損失5%以内。50/30/20の資金配分、利益時のみ追加、確定押し安値に合わせてStopを上げる比較。Stopを下げない。固定20日枠で資金を比較し、口座全体の複利運用ではありません。')
        with st.expander('5・10・20日 全成績'):st.dataframe(summary.round(3),hide_index=True)
        report=f'【先人5人・売買過程追跡 v6.0】{ticker}／{bench}／出来高代理{vb}／{x.index[-1].date()}／{begin}／片道{cost}bp／逆行{adverse}%\n'+str(evidence)
        for title,t in [('現在の追跡',latest),('原仕様A/I',old),('判断変更回数',states),('候補段階',cc),('始値結果',opening_counts),('20日重複なし',tab),('Iの個別条件',audit),('警戒個別',warn),('購入後管理',pos),('直近の環境変更',envlog.tail(12)),('直近の判断変更',log.tail(16))]:
            report+='\n【'+title+'】\n'+(t.round(3).to_string(index=False,na_rep='不足') if len(t) else '候補・データなし')
        st.caption('研究用：数値基準・追跡期限は独自設定。週足は金曜確定（祝日週は保守的遅延）、調整後日足、欠損行除外。翌始値を観測して同値で仮想約定。決算・所属業種・税為替・実約定・口座運用は未反映。')
        st.subheader('ChatGPT相談用レポート');st.code(report,language=None);st.download_button('レポート保存',report,'process6_report.txt')
        for name,t in [('日別監視',daily),('判断変更',log),('環境変更',envlog),('候補と個別条件',cand),('条件明細',checks),('翌始値',opening),('事後検証',e),('旧Iの追加条件',gates),('購入後管理明細',pdetail),('購入後判断履歴',plog),('指標',f)]:st.download_button(name+'CSV',t.to_csv(index=name=='指標').encode('utf-8-sig'),name+'.csv')
    except Exception as exc:st.error(f'実行できません：{exc}')

def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・売買過程追跡 v6.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if choice.startswith('売買過程'):process6_app(st)
    elif choice.startswith('先人5人'):five_app(st)
    elif choice.startswith('先人'):masters_app(st)
    else:legacy_app()


# v7: frozen original geometry, separate confirmed retest geometry, independent research gates.
V7_SECTORS={'WMT':'XLP','COST':'XLP','NVDA':'XLK','MSFT':'XLK','GOOG':'XLC','GOOGL':'XLC','AMZN':'XLY','JPM':'XLF','XOM':'XLE'}
V7_ETFS=('XLB','XLC','XLE','XLF','XLI','XLK','XLP','XLRE','XLU','XLV','XLY')
V7_VARIANTS=('形状価格・固定Stop','形状価格・再確認Stop','上昇環境・再確認Stop','厳選・市場警戒参考','厳選・市場警戒必須','厳選・RS60必須','厳選・固定Stop対照')
V7_CORE=('週足上昇・雲','日足雲','50日線上','市場上昇','突破失敗なし','短期価格悪化なし')
V7_STRICT=V7_CORE+('業種上昇','努力結果警戒なし','旧需給警戒なし')

def process7_features(x,b,vol,sector=None):
    f=process6_features(x,b,vol)
    # Same relative-return formula and same endpoint for each horizon; no forward filling.
    rs=(x.Close/b.Close.reindex(x.index)).dropna()
    for n in (20,60,252):f[f'rs{n}_same']=(rs/rs.shift(n)-1)*100
    f['rs_recover5']=(rs/rs.shift(5)-1)*100
    f['rs_above10']=(rs>=rs.rolling(10).mean()).reindex(x.index).where(rs.rolling(10).mean().reindex(x.index).notna())
    f['sector_known']=False;f['sector_up']=False;f['sector_rs20']=np.nan;f['sector_ret20']=np.nan;f['sector_cmf']=np.nan
    if sector is not None and len(sector):
        z=prepare_indicators(sector);c=z.Close;ma=z.SMA50;ret=(c/c.shift(20)-1)*100
        rat=(c/b.Close.reindex(c.index)).dropna();sr=(rat/rat.shift(20)-1)*100
        known=ma.notna()&ma.shift(5).notna()&ret.notna()&z.CMF.notna()
        f['sector_known']=known.reindex(x.index,fill_value=False)
        f['sector_up']=((c>ma)&(ma>ma.shift(5))&(ret>0)&(z.CMF>=-.05)).reindex(x.index,fill_value=False)
        f['sector_rs20']=sr.reindex(x.index);f['sector_ret20']=ret.reindex(x.index);f['sector_cmf']=z.CMF.reindex(x.index)
    return f

def process7_gates(x,f,b,i,s=Settings(),base=None):
    g=process6_gates(x,f,b,i,s,base);r=f.iloc[i]
    for n in (20,60,252):
        v=r[f'rs{n}_same'];g[f'RS{n}統一']=bool(v>0) if np.isfinite(v) else None
    g['RS短期回復']=bool(r.rs_recover5>0 and r.rs_above10) if np.isfinite(r.rs_recover5) and pd.notna(r.rs_above10) else None
    g['業種上昇']=bool(r.sector_up) if r.sector_known else None
    g['業種RS20']=bool(r.sector_rs20>0) if np.isfinite(r.sector_rs20) else None
    g['努力結果警戒なし']=bool(not r.effort_no_result) if r.supply_known else None
    return g

def process7_range(p,cap,stop,floor=None,risk=5.):
    # Strict lower bound, inclusive upper; risk excludes costs/gaps.
    if not np.isfinite([p,cap,stop]).all() or not (0<stop and 0<p<=cap) or not 0<risk<100:return (np.nan,np.nan,False)
    lower=max(p,stop,float(floor)) if floor is not None and np.isfinite(floor) else max(p,stop)
    upper=min(cap,stop/(1-risk/100))
    return lower,upper,bool(upper>lower)

def process7_track(x,f,b,start,s=Settings(),proposal_fn=None,gate_fn=None):
    """Chronological close decisions. Original geometry never mutated. Retest low known at right+2 close.
    Track to fixed deadline or strict hypothetical opening fill. Research variants independently take first eligible opening per setup.
    """
    proposal_fn=proposal_fn or process6_proposals;gate_fn=gate_fn or process7_gates
    first=int(x.index.searchsorted(pd.Timestamp(start)));begin=max(60,first-120)
    active={};seen={m:set() for m in PROCESS_METHODS};serial=0;daily=[];log=[];candidates=[];opens=[]
    for i in range(begin,len(x)):
        dt=x.index[i];bar=x.iloc[i];prev=x.iloc[i-1];r=f.iloc[i];c=float(bar.Close);proposals=proposal_fn(x,f,i)
        def snapshot(m,a):
            vals=[r.ma50,r.week30,r.week_cloud,r.day_cloud];floor=max(vals) if np.isfinite(vals).all() else np.nan
            lo,up,ok=process7_range(a['pivot'],a['cap'],a['live_stop'],floor)
            if not np.isfinite(floor):lo=up=np.nan;ok=False
            return dict(date=dt,i=i,method=m,setup_id=a['id'],formed=x.index[a['born']],state=a['state'],reason=a['reason'],pivot=a['pivot'],support=a['support'],original_stop=a['stop'],new_support=a.get('new_support',np.nan),support_date=a.get('support_date',pd.NaT),confirmed_date=a.get('confirmed_date',pd.NaT),stop=a['live_stop'],cap=a['cap'],lower=lo,risk_cap=up,range_ok=ok)
        def note(m,a,state,reason):
            a['state']=state;a['reason']=reason;log.append(snapshot(m,a))
        for m in PROCESS_METHODS:
            a=active.get(m);terminal=False;trigger=False
            if a is None:
                z=proposals.get(m)
                if not z or z['key'] in seen[m]:
                    if i>=first:daily.append(dict(date=dt,i=i,method=m,setup_id='',state='形成待ち',reason='新しい確定形状を待つ'))
                    continue
                serial+=1;a=dict(z,id=f'7-{m[:2]}-{serial}',born=i,life=max(z['life'],10 if z['kind']=='pull' else 15 if z['kind']=='spring' else z['life']),live_stop=z['stop'],phase='initial',pending=None,filled=set(),last_trigger=-1);seen[m].add(z['key']);active[m]=a
                _,_,ok=process7_range(a['pivot'],a['cap'],a['stop'])
                note(m,a,'形成確定' if ok else '形成確定・損失幅矛盾',z['detail']+'／元の価格を固定・次足以降に確認')
            else:
                p=a['pivot'];sup=a['support'];kind=a['kind']
                # Pending order from PREVIOUS close: observed open only, not current high/low/close.
                pending=a['pending'];a['pending']=None
                if pending is not None:
                    for v,(lower,upper,stop) in pending.items():
                        op=float(bar.Open);ok=bool(lower<op<=upper and 0<stop<op)
                        why='仮想約定' if ok else '上限超過' if op>upper else '下限未成立／Stop矛盾'
                        opens.append(dict(date=dt,signal_date=x.index[i-1],method=m,setup_id=a['id'],variant=v,open=op,lower=lower,upper=upper,stop=stop,result=why))
                        if ok:a['filled'].add(v)
                    # Only the primary strict branch ends monitoring; other variants are independent comparisons.
                    if V7_VARIANTS[3] in a['filled']:
                        note(m,a,'厳選・翌始値成立','前日条件と始値価格を満たした仮想約定');terminal=True
                    elif pending and V7_VARIANTS[3] in pending:note(m,a,'始値見送り・再待機','翌始値が許容範囲外。期限内の再確認を待つ')
                if not terminal:
                    if bar.Low<=a['live_stop'] or c<max(sup,a.get('new_support',sup)) or (kind=='spring' and bar.Low<a['spring_low']):
                        note(m,a,'監視終了・支持割れ','有効Stop到達または元の支持線終値割れ');terminal=True
                    elif i-a['born']>a['life']:
                        note(m,a,'監視終了・期限','元の形成日からの期限。延長しない');terminal=True
                    elif kind=='break' and a['phase']!='initial' and c<p*.99:
                        note(m,a,'監視終了・突破失敗','終値が固定ピボットの1%下を割る');terminal=True
                    else:
                        # A retest is recognized only two sessions AFTER the low, never on that low date.
                        j=i-2
                        if a['phase']=='retest' and j>max(a['born'],a['last_trigger'],a.get('break_i',-1)) and j>=2:
                            lows=x.Low.iloc[j-2:j+3].to_numpy(float);z=x.iloc[j];vr=f.vr20.iloc[j]
                            band=.02 if kind!='break' else .01
                            dry=bool(np.isfinite(vr) and vr<=.8)
                            if kind=='spring':dry=bool(0<z.Volume<=a['spring_vol']*.8)
                            if len(lows)==5 and lows[2]<min(lows[0],lows[1],lows[3],lows[4]) and p*(1-band)<=z.Low<=p*(1+band) and z.Close>=p and dry and z.Low>=sup and z.Low*.995<c:
                                a.update(new_support=float(z.Low),support_date=x.index[j],confirmed_date=dt,live_stop=max(a['live_stop'],float(z.Low*.995)),phase='confirmed',confirm_i=i)
                                note(m,a,'新支持線確定','低出来高の再確認安値を左右2本で確定。元支持線と元Stopは保存・Stopを下げず次足から適用')
                        if a['phase']=='confirmed' and i>a['confirm_i']:
                            trigger=bool(c>p and c>prev.High and c>bar.Open and r.vr20>=1.2)
                        elif a['phase']=='initial':
                            if kind=='break':
                                if prev.Close<=p<c:
                                    a['break_i']=i
                                    trigger=bool(r.volume_ratio>=1.4 and c>bar.Open)
                                    if not trigger:
                                        a['phase']='retest';note(m,a,'突破後再確認待ち','終値突破・出来高または陽線不足。新しい支持線を待つ')
                                elif bar.High>p and c<p:
                                    note(m,a,'監視終了・突破失敗','日中突破したが終値は固定ピボット未満');terminal=True
                            elif kind=='spring':
                                if a['spring_low']<=bar.Low<=p*1.02 and 0<bar.Volume<=a['spring_vol']*.8 and c>=p:
                                    a['phase']='spring_test';a['confirm_i']=i;note(m,a,'Springテスト成立','低出来高・安値維持、次足反発待ち')
                            else:trigger=bool(c>prev.High and c>bar.Open and r.rebound_vol)
                        elif a['phase']=='spring_test' and i>a['confirm_i']:
                            trigger=bool(c>prev.High and c>bar.Open and r.vr20>=1.2)
                        if trigger and not terminal:
                            g=gate_fn(x,f,b,i,s);core=all(g.get(k) is True for k in V7_CORE);strict=all(g.get(k) is True for k in V7_STRICT)
                            vals=[r.ma50,r.week30,r.week_cloud,r.day_cloud];floor=max(vals) if np.isfinite(vals).all() else np.nan
                            pending={};variants=[]
                            for v in V7_VARIANTS:
                                fixed=v in (V7_VARIANTS[0],V7_VARIANTS[6]);stop=a['stop'] if fixed else a['live_stop'];raw=v in V7_VARIANTS[:2];risk=v in V7_VARIANTS[3:]
                                lo=max(p,stop,floor) if not raw and np.isfinite(floor) else max(p,stop) if raw else np.nan
                                upper=min(a['cap'],stop/.95) if risk else a['cap']
                                gate=raw or (core if v==V7_VARIANTS[2] else strict)
                                if v==V7_VARIANTS[4]:gate=gate and g.get('市場売り圧力・失効考慮') is True
                                if v==V7_VARIANTS[5]:gate=gate and g.get('RS60統一') is True
                                if not raw and kind=='break' and m==PROCESS_METHODS[3]:gate=gate and g.get('TT7') is True
                                price=bool(np.isfinite(lo) and lo<c<=upper and 0<stop<c)
                                accepted=bool(gate and price and v not in a['filled'])
                                candidates.append(dict(method=m,setup_id=a['id'],date=dt,i=i,variant=v,pivot=p,lower=lo,cap=upper,stop=stop,original_stop=a['stop'],new_support=a.get('new_support',np.nan),range_ok=bool(np.isfinite(lo) and upper>lo),price_ok=price,gate_ok=bool(gate),accepted=accepted,**{f'gate_{k}':val for k,val in g.items()}))
                                if accepted:pending[v]=(lo,upper,stop);variants.append(v)
                            a['pending']=pending or None;a['last_trigger']=i;a['phase']='retest'
                            fail=[k+('不足' if g.get(k) is None else '未成立') for k in V7_STRICT if g.get(k) is not True]
                            if m==PROCESS_METHODS[3] and g.get('TT7') is not True:fail.append('TT7未成立・不足')
                            _,upper,possible=process7_range(p,a['cap'],a['live_stop'],floor)
                            if not possible or not np.isfinite(floor):fail.append('価格範囲矛盾・不足')
                            elif c>upper:fail.append('買値上限超過')
                            elif c<=max(p,floor,a['live_stop']):fail.append('価格下限未成立')
                            note(m,a,'厳選GO・翌始値待ち' if V7_VARIANTS[3] in pending else '確認成立・再待機','／'.join(fail) or '確認成立。翌始値を確認' )
                        elif not terminal and a['state'].startswith('形成確定'):
                            note(m,a,'反発・突破待ち','形成時の価格を維持し、次の確認を待つ')
            if i>=first:daily.append(snapshot(m,a))
            if terminal:active.pop(m,None)
    cols=['date','i','method','setup_id','formed','state','reason','pivot','support','original_stop','new_support','support_date','confirmed_date','stop','cap','lower','risk_cap','range_ok']
    return pd.DataFrame(daily).reindex(columns=cols),pd.DataFrame(log).reindex(columns=cols),pd.DataFrame(candidates),pd.DataFrame(opens)

def process7_results(x,cand,legacy,start,split,cost=10.,adverse=3.):
    """Separate chronological periods, each fixed 20-session horizon fully inside period. No parameter fitting."""
    rows=[]
    if len(cand):
        for r in cand[cand.accepted].itertuples(index=False):
            rows.append(dict(mode=r.method+'／'+r.variant,date=r.date,i=r.i,signal='GO',pivot=r.pivot,lower=r.lower,cap=r.cap,stop=r.stop,reason='v7',setup_id=r.setup_id))
    old=legacy.copy();old['setup_id']='';hist=pd.concat([old,pd.DataFrame(rows)],ignore_index=True) if rows else old
    e=master_backtest(x,hist,cost,adverse);out=[];chosen=[]
    modes=list(FIVE_METHODS[:2])+[m+'／損失5%以内' for m in FIVE_METHODS[:2]]+[m+'／'+v for m in PROCESS_METHODS for v in V7_VARIANTS]
    for label,lo,hi in [('全期間',pd.Timestamp(start),x.index[-1]),('前半・研究',pd.Timestamp(start),pd.Timestamp(split)-pd.Timedelta(days=1)),('後半・時系列比較',pd.Timestamp(split),x.index[-1])]:
        for mode in modes:
            baseline_risk=mode.endswith('／損失5%以内');base_mode=mode.removesuffix('／損失5%以内') if baseline_risk else mode
            q=e[(e['mode']==base_mode)&(e.horizon==20)&e.open_ok&(e.date>=lo)&(e.exit_date<=hi)].sort_values('i') if len(e) else e
            if baseline_risk and len(q):q=q[q.risk5_ok].copy();q['mode']=mode
            # First actual eligible fill per setup is enforced by tracker; no overlapping fixed 20-day intervals.
            ids=[];last=-1
            for idx,r in q.iterrows():
                if r.i>=last:ids.append(idx);last=r.i+20
            q=q.loc[ids];n=len(q)
            if label=='全期間' and n:chosen.append(q)
            out.append(dict(期間=label,方式=mode,件数=n,**{'20日平均%':q.return_pct.mean() if n else np.nan,'利益割合%':100*q.return_pct.gt(0).mean() if n else np.nan,'5日逆行率%':100*q.early_bad.mean() if n else np.nan,'最悪逆行%':q.mae_pct.min() if n else np.nan,'Stopあり平均%':q.stop_return_pct.mean() if n else np.nan}))
    return e,pd.DataFrame(out),pd.concat(chosen,ignore_index=True) if chosen else pd.DataFrame()

def process7_run(x,b,vol,sector,start,split,cost=10.,adverse=3.):
    f=process7_features(x,b,vol,sector);d,l,c,o=process7_track(x,f,b,start);legacy,g=process6_legacy(x,b,f,start)
    # Same I candidates, unified RS/sector and other independent gates.
    gates=pd.DataFrame([dict(date=r.date,i=r.i,**process7_gates(x,f,b,r.i)) for r in g.itertuples(index=False)])
    e,summary,chosen=process7_results(x,c,legacy,start,split,cost,adverse);audit=process6_iaudit(gates,e)
    warn=process6_warning_audit(x,f,start,cost,adverse)
    # Matched first entries, risk 5% only. Same prior-day strict gates for additional tranches.
    pos=[];plog=[]
    def addgate(x,f,b,i,*args):
        gg=process7_gates(x,f,b,i);ok=all(gg.get(k) is True for k in V7_STRICT)
        return {k:ok for k in PROCESS_CORE+PROCESS_EXTRA}
    if len(chosen):
        for r in chosen[chosen.risk5_ok & (chosen['mode'].eq(FIVE_METHODS[1]+'／損失5%以内')|chosen['mode'].str.endswith('／'+V7_VARIANTS[3]))].itertuples(index=False):
            for style in ('一括固定','試し玉固定','試し玉＋Stop引上げ'):
                z,events=process6_position(x,f,b,r.i,r.stop,cost,style,gate_fn=addgate)
                if z is not None:pos.append(dict(mode=r.mode,date=r.date,style=style,**z));plog.extend(dict(mode=r.mode,signal_date=r.date,style=style,**v) for v in events)
    detail=pd.DataFrame(pos);ps=[]
    if len(detail):
        for (m,k),q in detail.groupby(['mode','style']):ps.append(dict(方式=m,管理=k,件数=len(q),**{'平均資金損益%':q.return_pct.mean(),'最悪資金損益%':q.return_pct.min(),'追加あり件数':int(q.adds.gt(0).sum()),'平均投入率%':q.invested_pct.mean()}))
    return dict(f=f,daily=d,log=l,candidates=c,opening=o,legacy=legacy,summary=summary,events=e,audit=audit,warning=warn,positions=pd.DataFrame(ps),position_log=pd.DataFrame(plog))

def process7_report(ticker,sector_name,r,start,split,cost,adverse):
    f=r['f'];now=f.iloc[-1];latest=r['daily'][r['daily'].date==f.index[-1]];log=r['log'];cand=r['candidates'];opening=r['opening']
    recent=log[pd.to_datetime(log.date)>=pd.Timestamp(start)];states=recent.groupby(['method','state']).size().rename('回数').reset_index()
    if len(cand):
        z=cand[cand.date>=pd.Timestamp(start)];counts=z.groupby(['method','variant']).agg(確認回数=('accepted','size'),価格範囲成立=('range_ok','sum'),終値価格成立=('price_ok','sum'),環境成立=('gate_ok','sum'),翌始値待ち=('accepted','sum')).reset_index()
    else:counts=pd.DataFrame()
    oc=opening[opening.signal_date>=pd.Timestamp(start)].groupby(['method','variant','result']).size().rename('件数').reset_index() if len(opening) else pd.DataFrame()
    evidence={k:fmt(now[k]) for k in ['stage6','slope4_pct','week30','week_cloud','day_cloud','market_up','dist25','dist_active','rs20_same','rs60_same','rs252_same','rs_recover5','sector_known','sector_up','sector_ret20','sector_rs20','sector_cmf','effort_no_result']}
    old=r['legacy'][r['legacy'].date==f.index[-1]]
    tables={'現在の監視':latest.drop(columns=['i'],errors='ignore'),'旧A/I':old,'判断変更回数':states,'候補別条件':counts,'翌始値結果':oc,'20日重複なし・期間別':r['summary'],'Iの個別条件':r['audit'],'警戒個別':r['warning'],'購入後管理':r['positions'],'直近の判断変更':recent.tail(20).drop(columns=['i'],errors='ignore')}
    report=f'【先人5人・売買過程追跡 v7.0】{ticker}／業種{sector_name or "不足"}／{f.index[-1].date()}／開始{start}／後半開始{split}／片道{cost}bp／逆行{adverse}%\n'+str(evidence)
    for title,t in tables.items():report+='\n【'+title+'】\n'+(t.round(3).to_string(index=False,na_rep='不足') if len(t) else '候補・データなし')
    report+='\n研究用。後半は時系列比較（過去に閲覧済みの期間を真の未使用と呼ばない）。市場・業種上昇必須、ディストリビューション・RSは主方式では参考。厳選の損失幅5%は費用・窓開け除外。主方式の始値成立で共通監視終了（他方式も同じ監視窓の条件比較）。決算・実約定・税為替・口座全体運用未反映。'
    return evidence,tables,report

def process7_app(st):
    st.title('先人5人・売買過程追跡 v7.0')
    st.caption('価格の矛盾検出・再確認支持線・個別条件比較。研究用の近似であり、先人本人の公式や売買保証ではありません。')
    with st.sidebar:
        tickers=st.text_input('米国株（カンマで複数指定）','WMT');asof=st.date_input('分析日（確定日足）',date.today()-timedelta(days=1),max_value=date.today())
        years=st.selectbox('過去検証年数',[3,5,8],index=1);hold=st.selectbox('後半の時系列比較年数',[1,2],index=1)
        bench=st.text_input('市場指数','^GSPC').strip().upper();vb=st.text_input('市場出来高代理','SPY').strip().upper()
        mapping=st.text_input('業種ETFの指定・修正（例 WMT:XLP,NVDA:XLK）','')
        cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.)
    st.write('元の価格を固定して待つ → 反発・突破 → 価格矛盾を確認 → 低出来高の再確認 → 新しい安値の確定 → 翌日始値。')
    st.info('主方式は市場・業種・日足週足の上昇を必須とし、市場売り圧力とRSは参考表示。比較方式で必須にした効果を調べます。形状価格のみは研究用です。')
    if st.button('v7.0 追跡・比較検証',type='primary'):
        try:
            names=list(dict.fromkeys(t.strip().upper() for t in tickers.split(',') if t.strip()))
            if not 1<=len(names)<=8 or any('.' in t or '^' in t or t.endswith('-USD') for t in names):raise ValueError('米国株を1〜8銘柄指定してください。')
            smap=V7_SECTORS.copy()
            for pair in mapping.split(','):
                if not pair.strip():continue
                t,etf=map(lambda a:a.strip().upper(),pair.split(':',1))
                if etf not in V7_ETFS:raise ValueError('業種はXLシリーズ11 ETFのいずれかを指定してください。')
                smap[t]=etf
            if not bench or not vb:raise ValueError('市場指数と出来高代理を指定してください。')
            start=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();split=(pd.Timestamp(asof)-pd.DateOffset(years=hold)).date();fetch=start-timedelta(days=850);end=asof+timedelta(days=1)
            store={};errors=[];cache={}
            def get(t):
                if t not in cache:cache[t]=download_data(t,start=fetch,end=end).loc[:pd.Timestamp(asof)]
                return cache[t]
            b=get(bench);vol=get(vb)
            for t in names:
                try:
                    with st.spinner(t+'：監視履歴・個別条件・期間別検証を計算中'):
                        x=prepare_indicators(get(t));etf=smap.get(t);sector=None
                        if etf:
                            try:sector=get(etf)
                            except Exception as exc:errors.append(t+' 業種データ不足：'+str(exc))
                        if len(x)<61 or x.index[-1]<pd.Timestamp(start):raise ValueError('分析期間の有効日足が不足')
                        r=process7_run(x,b,vol,sector,start,split,cost,adverse);evidence,tables,report=process7_report(t,etf,r,start,split,cost,adverse)
                        store[t]=dict(x=x,r=r,etf=etf,evidence=evidence,tables=tables,report=report)
                except Exception as exc:errors.append(t+'：'+str(exc))
            st.session_state['process7_output']=(store,errors,start,split,asof)
        except Exception as exc:st.error(str(exc));return
    if 'process7_output' not in st.session_state:return
    store,errors,start,split,asof=st.session_state['process7_output']
    for err in errors:st.warning(err)
    if not store:return
    st.caption(f'表示中の実行結果：{start}〜{asof}／後半開始 {split}。設定を変更した場合は再実行してください。')
    st.caption('業種は事前登録または手動指定。過去の所属変更は未反映。未知の銘柄は業種不足で厳選不可。')
    multi=pd.concat([v['r']['summary'].assign(銘柄=t) for t,v in store.items()],ignore_index=True)
    st.subheader('複数銘柄・同じ条件の比較');st.dataframe(multi[(multi.期間=='全期間')&(multi.方式.isin(FIVE_METHODS[:2])|multi.方式.str.endswith('／損失5%以内')|multi.方式.str.endswith('／'+V7_VARIANTS[3]))].round(3),hide_index=True)
    t=st.selectbox('詳細表示する銘柄',list(store));z=store[t];r=z['r'];x=z['x'];f=r['f'];method=st.selectbox('追跡チャートの方式',PROCESS_METHODS,index=3)
    st.subheader('① 現在の環境');st.write(z['evidence']);st.caption('RS20・60・252は全て対市場比率の期間騰落率。業種は50日線上、50日線上向き、20日騰落プラス、CMF≧−0.05を確認。RSは別項目。')
    st.subheader('② 何を待っているか・価格矛盾');st.dataframe(z['tables']['現在の監視'].round(3),hide_index=True);st.dataframe(z['tables']['旧A/I'].round(3),hide_index=True)
    now=z['tables']['現在の監視'];a=now[now.method==method]
    if len(a) and a.iloc[0].setup_id:
        q=a.iloc[0];st.write(f"{method}：{q.state} ／ {q.reason}")
        if pd.notna(q.range_ok) and not bool(q.range_ok):st.warning('現在のピボット・上昇環境の下限と、Stopから計算した5%損失上限が両立しないか、必要情報が不足しています。無理に購入せず再確認を待ちます。')
    import plotly.graph_objects as go
    q=x.tail(180);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
    for k,lab,col in [('SMA20','20日線','#d97706'),('SMA50','50日線','#2563eb'),('SMA200','200日線','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=lab,line=dict(color=col))
    d=r['daily'][r['daily'].method==method].set_index('date').reindex(q.index)
    for k,lab,col in [('pivot','固定ピボット','#dc2626'),('support','元支持線','#15803d'),('new_support','新支持線','#0891b2'),('original_stop','元Stop','#9ca3af'),('stop','有効Stop','#374151'),('risk_cap','5%損失上限','#d97706')]:fig.add_scatter(x=q.index,y=d[k],name=lab,line=dict(color=col,dash='dot'),connectgaps=False)
    l=r['log'][(r['log'].method==method)&(r['log'].date>=q.index[0])];fig.add_scatter(x=l.date,y=x.Close.reindex(l.date).to_numpy(),mode='markers',text=l.state.astype(str)+'：'+l.reason.astype(str),hovertemplate='%{x|%Y-%m-%d}<br>%{text}<extra></extra>',name='判断変更')
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=540,xaxis_rangeslider_visible=False,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
    for title,table in z['tables'].items():
        if title in ('現在の監視','旧A/I'):continue
        st.subheader(title);st.dataframe(table.round(3),hide_index=True)
    st.caption('後半は条件を変えず時系列で比較。既に見たデータは真の未使用期間ではありません。20日保有の重複を方式内で除外。厳選の5%は価格差のみ、実際の損失を保証しません。')
    st.subheader('相談用レポート');st.code(z['report'],language=None);st.download_button('レポート保存',z['report'],t+'_v7_report.txt')
    st.download_button('全銘柄の比較CSV',multi.to_csv(index=False).encode('utf-8-sig'),'v7_multi.csv')
    for key in ('daily','log','candidates','opening','events','position_log'):
        st.download_button(key+' CSV',r[key].to_csv(index=False).encode('utf-8-sig'),t+'_'+key+'.csv')
    st.caption('決算前手仕舞い、実注文、税・為替、口座資産全体の運用は未実装。過去データから再構築する研究であり、常時監視ではありません。')

def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・売買過程追跡 v7.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['売買過程追跡 v7.0','売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if 'v7.0' in choice:process7_app(st)
    elif 'v6.0' in choice:process6_app(st)
    elif 'v5.0' in choice:five_app(st)
    elif 'v4.0' in choice:masters_app(st)
    else:legacy_app()


# v8: independent monitoring branches, causal confirmation/open separation,
# and matched retrospective diagnostics. All numerical thresholds are research proxies.
V8_POLICIES=('同日価格確認','翌始値のみ価格確認','既存支持線・再接近','新支持線・再確認')
V8_CONTEXTS=('形状のみ・研究','厳選環境')
V8_MODES=tuple(m+'／'+p+'／'+k for m in PROCESS_METHODS for p in V8_POLICIES for k in V8_CONTEXTS)
V8_RISK=.05

def process8_earnings(raw,ticker,index):
    """Optional point-in-time schedule: ticker, known_date, earnings_date.
    A date-only publication is usable on the following calendar day, conservatively.
    Latest snapshot is the next scheduled announcement as known then; historical actuals
    entered after the event are NOT valid advance information. No inference from absence.
    """
    out=pd.DataFrame(index=index,columns=['earn_known','earn_date','earn_days','earn_near','earn_recent'],dtype=object)
    out['earn_known']=False;out['earn_near']=None;out['earn_recent']=None
    if raw is None or not len(raw):return out
    need={'ticker','known_date','earnings_date'}
    if not need.issubset(raw.columns):raise ValueError('決算CSVには ticker,known_date,earnings_date が必要です')
    z=raw.copy();z['ticker']=z.ticker.astype(str).str.strip().str.upper();z=z[z.ticker==ticker.upper()].copy()
    for k in ('known_date','earnings_date'):z[k]=pd.to_datetime(z[k],errors='raise').dt.normalize()
    if z[['known_date','earnings_date']].isna().any().any() or (z.known_date>z.earnings_date).any():raise ValueError('決算日・公表日が不正（事後公表データは使用不可）')
    if z.duplicated('known_date').any():raise ValueError('同一銘柄・公表日の決算予定が重複しています')
    z=z.sort_values('known_date');rows=list(z.itertuples());j=0;last=None
    for dt in index:
        while j<len(rows) and rows[j].known_date<dt:last=rows[j];j+=1
        if last is None:continue
        days=(last.earnings_date-dt).days
        # A stale past schedule is not evidence of a safe upcoming interval.
        if days< -2:continue
        out.loc[dt]=[True,last.earnings_date,days,0<=days<=5,-2<=days<0]
    return out

def process8_features(x,b,vol,sector=None,earnings=None,ticker=''):
    f=process7_features(x,b,vol,sector);w=weekly_evidence(x)
    ok=(w.above4==4)&(w.slope1>0)&(w.slope4>0)&(w.Close>w.ma30)
    known=w[['above4','slope1','slope4','ma30']].notna().all(axis=1)
    # Consecutive completed weeks meeting the structural rule, not a prediction of a top.
    age=ok.groupby((~ok).cumsum()).cumsum().where(known)
    f['stage_weeks']=age.reindex(x.index,method='ffill').where(f.week_basic)
    f['stage_age_label']=np.select([~f.weekly_known,~f.week_basic,f.stage_weeks<=8,f.stage_weeks<=26],['不足','上昇定着外','初期（1〜8週）','中期（9〜26週）'],default='長期継続（27週〜）')
    f['atr_pct']=100*f.atr/x.Close
    f['ma20_gap_pct']=100*(x.Close/x.SMA20-1);f['ma50_gap_pct']=100*(x.Close/x.SMA50-1)
    f['ret5_pct']=100*x.Close.pct_change(5);f['ret20_pct']=100*x.Close.pct_change(20)
    f['cmf_signal']=x.CMF;f['obv_signal']=x.OBV_norm
    return f.join(process8_earnings(earnings,ticker,x.index))

V8_FEATURES=('stage_age_label','stage_weeks','slope4_pct','atr_pct','ma20_gap_pct','ma50_gap_pct','ret5_pct','ret20_pct','vr20','volume_ratio','cmf_signal','obv_signal','rs20_same','rs60_same','rs252_same','rs_recover5','sector_ret20','sector_rs20','sector_cmf','dist_active','dist25','market_up','sector_up','effort_no_result','upthrust','short_supply','tt7','earn_known','earn_days','earn_near','earn_recent')

def process8_bounds(a,r,strict):
    vals=[r.ma50,r.week30,r.week_cloud,r.day_cloud]
    floor=max(vals) if np.isfinite(vals).all() else np.nan
    lo,hi,ok=process7_range(a['pivot'],a['cap'],a['live_stop'],floor if strict else None)
    if strict and not np.isfinite(floor):return np.nan,np.nan,False
    return lo,hi,ok

def process8_price_reason(lo,hi,ok,c):
    if not np.isfinite([lo,hi,c]).all():return '価格材料不足'
    if not ok:return '購入範囲矛盾'
    if c<=lo:return '価格下限未成立'
    if c>hi:return '買値上限超過'
    return '価格成立'

def process8_track(x,f,b,start,s=Settings(),proposal_fn=None,gate_fn=None,policies=V8_POLICIES,contexts=V8_CONTEXTS):
    """Every method/policy/context has its own setup, pending order, deadline and termination.
    Setup geometry is known at formation close. Opening eligibility uses prior close data
    plus opening price ONLY. No close/high/low of the opening session enters that decision.
    """
    proposal_fn=proposal_fn or process6_proposals;gate_fn=gate_fn or process7_gates
    first=int(x.index.searchsorted(pd.Timestamp(start)));begin=max(60,first-120)
    branches=[(m,p,k) for m in PROCESS_METHODS for p in policies for k in contexts]
    active={};seen={q:set() for q in branches};daily=[];logs=[];candidates=[];opens=[];updates=[]
    for i in range(begin,len(x)):
        dt=x.index[i];bar=x.iloc[i];prev=x.iloc[i-1];r=f.iloc[i];c=float(bar.Close);proposals=proposal_fn(x,f,i);gcache=None
        def gates():
            nonlocal gcache
            if gcache is None:gcache=gate_fn(x,f,b,i,s)
            return gcache
        for q in branches:
            m,policy,context=q;mode='／'.join(q);strict=context==V8_CONTEXTS[1];a=active.get(q);terminal=False;trigger=False
            def snap(a):
                lo,hi,ok=process8_bounds(a,r,strict)
                return dict(date=dt,i=i,mode=mode,method=m,policy=policy,context=context,setup_id=a['id'],formed=x.index[a['born']],state=a['state'],reason=a['reason'],pivot=a['pivot'],support=a['support'],original_stop=a['stop'],new_support=a.get('new_support',np.nan),support_date=a.get('support_date',pd.NaT),confirmed_date=a.get('confirmed_date',pd.NaT),stop=a['live_stop'],cap=a['cap'],lower=lo,risk_cap=hi,range_ok=ok,first_confirm=x.index[a['first_confirm']] if 'first_confirm' in a else pd.NaT,deadline_bars=a['life'],remaining=max(0,a['life']-(i-a['born'])))
            def note(a,state,reason):
                if a.get('state')!=state or a.get('reason')!=reason:
                    a.update(state=state,reason=reason);logs.append(snap(a))
            if a is None:
                z=proposals.get(m)
                if z and z['key'] not in seen[q]:
                    seen[q].add(z['key']);a=dict(z,id=f'{m[:2]}-{i}',born=i,life=max(z['life'],10 if z['kind']=='pull' else 15 if z['kind']=='spring' else z['life']),live_stop=z['stop'],phase='initial',pending=None);active[q]=a
                    lo,hi,ok=process8_bounds(a,r,strict);note(a,'形成確定' if ok else '形成確定・価格矛盾/不足',z['detail']+'／次足から監視')
                else:
                    if i>=first:daily.append(dict(date=dt,i=i,mode=mode,method=m,policy=policy,context=context,setup_id='',state='形成待ち',reason='新しい確定形状を待つ'))
                    continue
            else:
                p=a['pivot'];sup=a['support'];kind=a['kind'];pending=a['pending'];a['pending']=None
                if pending:
                    op=float(bar.Open);lo,hi,stop,si=pending;ok=bool(np.isfinite(op) and lo<op<=hi and 0<stop<op)
                    why='仮想約定' if ok else process8_price_reason(lo,hi,hi>lo,op)
                    opens.append(dict(mode=mode,method=m,policy=policy,context=context,setup_id=a['id'],i=si,signal_date=x.index[si],date=dt,open=op,lower=lo,upper=hi,stop=stop,result=why,first_confirm=x.index[a['first_confirm']]))
                    if ok:note(a,'翌始値成立・仮想約定','前日確認＋当日始値が範囲内');terminal=True
                    else:note(a,'翌始値見送り・再待機',why);a['phase']='wait'
                if not terminal:
                    if bar.Low<=a['live_stop'] or c<max(sup,a.get('new_support',sup)) or (kind=='spring' and bar.Low<a['spring_low']):
                        note(a,'監視終了・支持割れ','有効Stop到達または支持線終値割れ');terminal=True
                    elif i-a['born']>a['life']:
                        note(a,'監視終了・期限','形成日から固定期限');terminal=True
                    elif kind=='break' and a['phase']!='initial' and c<p*.99:
                        note(a,'監視終了・突破失敗','終値が固定ピボットの1%下を割る');terminal=True
                    else:
                        if a['phase']=='initial':
                            if kind=='break':
                                if prev.Close<=p<c:
                                    a['break_i']=i
                                    if r.volume_ratio>=1.4 and c>bar.Open:trigger=True
                                    else:a['phase']='wait';a['wait_i']=i;note(a,'突破後再確認待ち','突破出来高または陽線不足。再確認を待つ')
                                elif bar.High>p and c<p:note(a,'監視終了・突破失敗','日中突破後に終値でピボット未満');terminal=True
                            elif kind=='spring':
                                if a['spring_low']<=bar.Low<=p*1.02 and 0<bar.Volume<=a['spring_vol']*.8 and c>=p:
                                    a['phase']='spring_test';a['test_i']=i;note(a,'Springテスト成立','低出来高・安値維持、次足反発待ち')
                            else:trigger=bool(c>prev.High and c>bar.Open and r.rebound_vol)
                        elif a['phase']=='spring_test':trigger=bool(i>a['test_i'] and c>p and c>prev.High and c>bar.Open and r.vr20>=1.2)
                        elif a['phase']=='wait':
                            # Reapproach: old support stays; low-volume touch near executable range,
                            # followed by a later bullish rebound. No new pivot is needed.
                            lo,hi,possible=process8_bounds(a,r,strict)
                            if policy==V8_POLICIES[2] and i>a.get('wait_i',a['born']) and possible and np.isfinite(r.vr20) and r.vr20<=.8 and lo*.99<=bar.Low<=hi and c>=p:
                                a['phase']='touch';a['touch_i']=i;note(a,'適正価格へ再接近','既存支持線維持・低出来高／次足以降の再反発待ち')
                            # New-support branch: right+2 confirmation, no retroactive stop changes.
                            if policy==V8_POLICIES[3]:
                                j=i-2
                                if j>=2 and j>max(a['born'],a.get('wait_i',-1)):
                                    lows=x.Low.iloc[j-2:j+3].to_numpy(float);z=x.iloc[j];vr=f.vr20.iloc[j];band=.01 if kind=='break' else .02
                                    dry=np.isfinite(vr) and vr<=.8 if kind!='spring' else 0<z.Volume<=a['spring_vol']*.8
                                    new=float(z.Low*.995)
                                    if lows[2]<min(lows[0],lows[1],lows[3],lows[4]) and p*(1-band)<=z.Low<=p*(1+band) and z.Close>=p and dry and z.Low>=sup and a['live_stop']<new<c:
                                        old=a['live_stop'];before=process8_bounds(a,r,strict)[2]
                                        a.update(new_support=float(z.Low),support_date=x.index[j],confirmed_date=dt,live_stop=new,phase='new_support',confirm_i=i)
                                        after=process8_bounds(a,r,strict)[2];updates.append(dict(mode=mode,setup_id=a['id'],date=dt,low_date=x.index[j],old_stop=old,new_stop=new,old_risk_at_pivot_pct=100*(1-old/p),new_risk_at_pivot_pct=100*(1-new/p),range_before=before,range_after=after))
                                        note(a,'新支持線確定','左右2本確定・Stopを引き上げ、次足以降の反発待ち')
                        elif a['phase'] in ('touch','new_support'):
                            trigger=bool(i>a.get('touch_i',a.get('confirm_i',i)) and c>p and c>prev.High and c>bar.Open and r.vr20>=1.2)
                        if trigger and not terminal:
                            a.setdefault('first_confirm',i);lo,hi,possible=process8_bounds(a,r,strict);g=gates();required=V7_STRICT+ (('TT7',) if m==PROCESS_METHODS[3] else ()) if strict else ()
                            failures=[k+('不足' if g.get(k) is None else '未成立') for k in required if g.get(k) is not True]
                            price=process8_price_reason(lo,hi,possible,c);price_ok=price=='価格成立'
                            # Next-open policy may disregard *only* the upper breach on confirmation day.
                            # It never disregards a lower-floor breach or a nonexistent risk range.
                            eligible=possible and not failures and (price_ok or (policy==V8_POLICIES[1] and price=='買値上限超過')) and i-a['born']<a['life']
                            row=dict(mode=mode,method=m,policy=policy,context=context,setup_id=a['id'],date=dt,i=i,first_confirm=i==a['first_confirm'],formed=x.index[a['born']],pivot=p,cap=a['cap'],lower=lo,upper=hi,stop=a['live_stop'],original_stop=a['stop'],support=sup,close=c,range_ok=possible,price_reason=price,gate_ok=not failures,gate_reason='／'.join(failures),accepted=eligible,**{f'gate_{k}':v for k,v in g.items()})
                            row.update({k:r.get(k,np.nan) for k in V8_FEATURES});candidates.append(row)
                            if eligible:a['pending']=(lo,hi,a['live_stop'],i);note(a,'確認成立・翌始値待ち','翌始値のみで買値・損失範囲を再検査')
                            else:note(a,'確認成立・購入見送り','／'.join(failures+[price]+(['期限最終日'] if i-a['born']>=a['life'] else [])))
                            a['phase']='wait';a['wait_i']=i
                            # Single-shot comparison branches do not retry following a missed confirmation/open.
                            # Other branches retain independent monitoring to the original deadline.
                            if not eligible and policy in V8_POLICIES[:2]:terminal=True
                        elif not terminal and a['state'].startswith('形成確定'):note(a,'反発・突破待ち','元の価格を維持し確認を待つ')
                    # A single-shot branch with a rejected open is finished; no future retry.
                    if pending and not terminal and policy in V8_POLICIES[:2]:terminal=True
            if i>=first:daily.append(snap(a))
            if terminal:active.pop(q,None)
    cols=['date','i','mode','method','policy','context','setup_id','formed','state','reason','pivot','support','original_stop','new_support','support_date','confirmed_date','stop','cap','lower','risk_cap','range_ok','first_confirm','deadline_bars','remaining']
    return pd.DataFrame(daily).reindex(columns=cols),pd.DataFrame(logs).reindex(columns=cols),pd.DataFrame(candidates),pd.DataFrame(opens),pd.DataFrame(updates)

def process8_outcome(x,f,i,stop,cost=10.,adverse=3.,h=20):
    """Counterfactual next-open entry, fixed horizon, plus separate stop simulation.
    ATR uses only signal-day known data (prior 14-bar average TR). MAE/MFE without stop
    are deliberately separate from stopped path; gap exits at opening price.
    """
    if i+1>=len(x):return dict(evaluated=False,entry_date=pd.NaT,entry=np.nan)
    entry=float(x.Open.iloc[i+1]);base=dict(evaluated=False,entry_date=x.index[i+1],entry=entry)
    if i+h>=len(x) or not np.isfinite(entry) or entry<=0:return base
    path=x.iloc[i+1:i+h+1];ratio=(1-cost/10000)/(1+cost/10000);atr=f.iloc[i].get('atr',np.nan)
    valid=bool(np.isfinite(stop) and 0<stop<entry);exit_=float(path.Close.iloc[-1]);exit_date=path.index[-1];exit_kind='20日終了';minprice=entry;gap=False
    if valid:
        for dt,bar in path.iterrows():
            if bar.Open<=stop:
                exit_=float(bar.Open);minprice=min(minprice,exit_);exit_date=dt;exit_kind='Stop窓開け';gap=bool(bar.Open<stop);break
            if bar.Low<=stop:
                exit_=float(stop);minprice=min(minprice,exit_);exit_date=dt;exit_kind='Stop';break
            minprice=min(minprice,float(bar.Low))
    mae=100*(path.Low.min()/entry-1);early=100*(path.Low.iloc[:5].min()/entry-1)
    ret=100*(path.Close.iloc[-1]/entry*ratio-1);mfe=100*(path.High.max()/entry-1)
    risk=100*(1-stop/entry) if valid else np.nan
    return dict(**{**base,'evaluated':True},exit_date=path.index[-1],return_pct=ret,early_bad=bool(early<=-adverse),early_mae_pct=early,mae_pct=mae,mfe_pct=mfe,atr_adverse=bool(path.Low.iloc[:5].min()<=entry-atr) if np.isfinite(atr) and atr>0 else None,mae_atr=(path.Low.min()-entry)/atr if np.isfinite(atr) and atr>0 else np.nan,risk_pct=risk,stop_valid=valid,stop_return_pct=100*(exit_/entry*ratio-1) if valid else np.nan,stop_mae_pct=100*(minprice/entry-1) if valid else np.nan,stop_exit_date=exit_date if valid else pd.NaT,stop_exit_reason=exit_kind if valid else 'Stop不足・無効',stop_gap=gap if valid else None,stop_price_loss_over5=bool(exit_kind.startswith('Stop') and 1-exit_/entry>.05) if valid else None)


def process8_collect(x,f,candidates,opening,legacy,start,split,cost=10.,adverse=3.):
    """Opening table is authoritative for new entries, not a re-evaluation of close gates.
    Fixed 20-session nonoverlap chosen once across full period. Split by SIGNAL date,
    including explicit crossing bucket; no independently reselected period trades.
    """
    start=pd.Timestamp(start);split=pd.Timestamp(split);trades=[];audit=[]
    def enrich(row):
        i=int(row['i']);row.update({k:f.iloc[i].get(k,np.nan) for k in V8_FEATURES});row.update(process8_outcome(x,f,i,row['stop'],cost,adverse));return row
    # Preserve A/I entry definitions; risk variants choose their own nonoverlap subsets.
    for r in legacy[legacy.signal=='GO'].itertuples(index=False):
        if r.date<start:continue
        z=enrich(dict(mode=r.mode,i=r.i,date=r.date,setup_id='',stop=r.stop,lower=r.lower,upper=r.cap,pivot=r.pivot,cap=r.cap,price_reason='旧GO',gate_reason=''))
        op=z['entry'];ok=bool(np.isfinite(op) and op>=r.pivot and op>r.lower and op<=r.cap and op>r.stop)
        z['decision']='始値成立' if ok else '始値未確定' if not np.isfinite(op) else '始値見送り'
        audit.append(z.copy())
        if ok and z['evaluated']:
            trades.append(z.copy())
            if z['risk_pct']<=5:trades.append(dict(z,mode=r.mode+'／損失5%以内'))
    if len(candidates):
        cs=candidates[candidates.date>=start].copy();opmap={}
        for r in opening.itertuples(index=False):opmap[(r.mode,r.setup_id,r.i)]=r
        for _,r in cs.iterrows():
            z=enrich(r.to_dict());o=opmap.get((r['mode'],r.setup_id,r.i));ok=o is not None and o.result=='仮想約定'
            z['decision']='始値成立' if ok else ('始値見送り：'+o.result if o is not None else '始値未確定' if r.accepted else '終値見送り')
            if ok and z['evaluated']:trades.append(z.copy())
            if r.first_confirm:audit.append(z.copy())
    columns=['mode','i','date','setup_id','evaluated','entry','entry_date','exit_date','return_pct','early_bad','atr_adverse','mae_pct','mfe_pct','stop_return_pct','stop_mae_pct','stop_gap','stop_price_loss_over5','decision']
    t=pd.DataFrame(trades) if trades else pd.DataFrame(columns=columns);a=pd.DataFrame(audit) if audit else pd.DataFrame(columns=columns)
    for col in columns:
        if col not in a:a[col]=np.nan
        if col not in t:t[col]=np.nan
    chosen=[];modes=list(FIVE_METHODS[:2])+[m+'／損失5%以内' for m in FIVE_METHODS[:2]]+list(V8_MODES)
    for m in modes:
        q=t[t['mode']==m].sort_values('i');last=-1
        for _,z in q.iterrows():
            if z.i>=last:chosen.append(z.to_dict());last=z.i+20
    selected=pd.DataFrame(chosen) if chosen else pd.DataFrame(columns=columns)
    if len(selected):selected['period']=np.where(selected.date>=split,'後半・時系列比較',np.where(selected.exit_date>=split,'境界またぎ','前半・研究'))
    else:selected['period']=pd.Series(dtype=str)
    def stats(q):
        n=len(q);valid=q.stop_return_pct.dropna();atr=q.atr_adverse.dropna()
        return dict(件数=n,**{'20日平均%':q.return_pct.mean() if n else np.nan,'利益割合%':100*q.return_pct.gt(0).mean() if n else np.nan,'5日逆行率%':100*q.early_bad.astype(float).mean() if n else np.nan,'5日1ATR逆行率%':100*atr.astype(float).mean() if len(atr) else np.nan,'最悪逆行%':q.mae_pct.min() if n else np.nan,'Stopあり平均%':valid.mean(),'Stopあり最悪損益%':valid.min(),'Stopまで最悪逆行%':q.stop_mae_pct.min() if n else np.nan,'窓開けStop件数':int(q.stop_gap.eq(True).sum()),'Stop価格損失5%超件数':int(q.stop_price_loss_over5.eq(True).sum())})
    summary=[]
    for label in ('全期間','前半・研究','境界またぎ','後半・時系列比較'):
        for m in modes:
            q=selected[selected['mode']==m];q=q if label=='全期間' else q[q.period==label]
            summary.append(dict(期間=label,方式=m,**stats(q)))
    # First confirmation only per branch/setup, later actual fills distinguished from the initial rejection.
    if len(a):
        later={(r.mode,r.setup_id):r.i for r in opening.itertuples(index=False) if r.result=='仮想約定'} if len(opening) else {}
        a['later_fill']=[bool(sid and later.get((m,sid),-1)>i) for m,sid,i in zip(a['mode'],a.setup_id,a.i)]
        a['later_fill_delay']=[later[(m,sid)]-i if sid and later.get((m,sid),-1)>i else np.nan for m,sid,i in zip(a['mode'],a.setup_id,a.i)]
    return selected,a,pd.DataFrame(summary)


def process8_review(a,selected):
    rows=[];features=[]
    for m,q in a.groupby('mode'):
        for dec,g in q.groupby('decision'):
            z=g[g.evaluated.eq(True)];n=len(z);ret=z.return_pct
            rows.append(dict(方式=m,初回判断=dec,候補=len(g),評価=n,**{'仮想20日平均%':ret.mean(),'見送り後下落件数':int(ret.lt(0).sum()) if '見送り' in dec else 0,'見送り後上昇件数':int(ret.gt(0).sum()) if '見送り' in dec else 0,'仮想回避損失平均%':-ret[ret<0].mean() if '見送り' in dec else np.nan,'仮想逸失利益平均%':ret[ret>0].mean() if '見送り' in dec else np.nan,'仮想5日逆行率%':100*z.early_bad.astype(float).mean() if n else np.nan,'最大上昇%':z.mfe_pct.max(),'最大下落%':z.mae_pct.min(),'後日仮想約定のある候補':int(g.later_fill.sum()) if 'later_fill' in g else 0,'後日約定まで平均日数':g.later_fill_delay.mean() if 'later_fill_delay' in g else np.nan}))
    # Before-entry characteristics, grouped by actual simulated stop-aware results.
    for m,q in selected.groupby('mode'):
        for label,z in [('Stop後利益',q[q.stop_return_pct>0]),('Stop後損失',q[q.stop_return_pct<=0]),('5日逆行あり',q[q.early_bad.eq(True)]),('5日逆行なし',q[q.early_bad.eq(False)])]:
            for key in V8_FEATURES:
                if key not in z:continue
                if key=='stage_age_label':
                    for age,n in z[key].value_counts().items():features.append(dict(方式=m,結果=label,特徴='週足継続：'+str(age),候補=len(z),有効=len(z),平均=n,中央値=np.nan))
                    continue
                vals=pd.to_numeric(z[key],errors='coerce').dropna();features.append(dict(方式=m,結果=label,特徴=key,候補=len(z),有効=len(vals),平均=vals.mean(),中央値=vals.median()))
    return pd.DataFrame(rows),pd.DataFrame(features)


def process8_run(x,b,vol,sector,start,split,cost=10.,adverse=3.,earnings=None,ticker=''):
    f=process8_features(x,b,vol,sector,earnings,ticker);d,l,c,o,u=process8_track(x,f,b,start);legacy,g=process6_legacy(x,b,f,start)
    selected,a,summary=process8_collect(x,f,c,o,legacy,start,split,cost,adverse)
    # Original I baseline gate audit, with v7 unified measures, only as of the candidate close.
    for ix,row in a[a['mode']==FIVE_METHODS[1]].iterrows():
        for k,v in process7_gates(x,f,b,int(row.i)).items():
            col='gate_'+k
            if col not in a:a[col]=pd.Series(None,index=a.index,dtype=object)
            if a[col].dtype!=object:a[col]=a[col].astype(object)
            a.at[ix,col]=v
    review,features=process8_review(a,selected)
    gate_rows=[]
    if len(c):
        for m,q in c[c.date>=pd.Timestamp(start)].groupby('mode'):
            for k in ['price_reason','gate_reason']:
                for reason,z in q.groupby(k):gate_rows.append(dict(方式=m,項目=k,理由=reason or '全成立',確認回数=len(z),初回確認数=int(z.first_confirm.sum())))
    # Matched budget comparison, with the same strict environment for future additions.
    pos=[];plog=[]
    def addgate(x,f,b,i,*args):
        gg=process7_gates(x,f,b,i);ok=all(gg.get(k) is True for k in V7_STRICT);return {k:ok for k in PROCESS_CORE+PROCESS_EXTRA}
    if len(selected):
        for r in selected[(selected.risk_pct<=5)&(selected['mode'].eq(FIVE_METHODS[1]+'／損失5%以内')|selected['mode'].str.endswith('／厳選環境'))].itertuples(index=False):
            for style in ('一括固定','試し玉固定','試し玉＋Stop引上げ'):
                z,events=process6_position(x,f,b,r.i,r.stop,cost,style,gate_fn=addgate)
                if z is not None:pos.append(dict(mode=r.mode,date=r.date,style=style,**z));plog.extend(dict(mode=r.mode,signal_date=r.date,style=style,**v) for v in events)
    # Earnings is observational only; absence never means safe. Known-at-close only.
    earn=[]
    if len(selected):
        z=selected.copy();z['決算状況']=np.select([~z.earn_known.eq(True),z.earn_near.eq(True),z.earn_recent.eq(True)],['不足','5暦日以内','発表後2暦日以内'],default='既知予定・5日より先')
        for (m,k),q in z.groupby(['mode','決算状況']):earn.append(dict(方式=m,決算状況=k,件数=len(q),**{'Stopあり平均%':q.stop_return_pct.mean(),'5日逆行率%':100*q.early_bad.astype(float).mean()}))
    return dict(f=f,daily=d,log=l,candidates=c,opening=o,updates=u,legacy=legacy,selected=selected,first_audit=a,summary=summary,review=review,features=features,reasons=pd.DataFrame(gate_rows),positions=pd.DataFrame(pos),position_log=pd.DataFrame(plog),earnings=pd.DataFrame(earn))


def process8_pool(store):
    """Per-mode pooled trades, not sum of overlapping modes or a portfolio return."""
    frames=[v['r']['selected'].assign(銘柄=t) for t,v in store.items()];z=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame();rows=[]
    for m in list(FIVE_METHODS[:2])+[m+'／損失5%以内' for m in FIVE_METHODS[:2]]+list(V8_MODES):
        q=z[z['mode']==m] if len(z) else z;n=len(q)
        rows.append(dict(方式=m,銘柄数=q.銘柄.nunique() if n else 0,取引件数=n,**{'20日平均%':q.return_pct.mean() if n else np.nan,'利益割合%':100*q.return_pct.gt(0).mean() if n else np.nan,'5日逆行率%':100*q.early_bad.astype(float).mean() if n else np.nan,'最悪逆行%':q.mae_pct.min() if n else np.nan,'Stopあり平均%':q.stop_return_pct.mean() if n else np.nan,'Stopあり最悪%':q.stop_return_pct.min() if n else np.nan}))
    return pd.DataFrame(rows)


def process8_report(ticker,etf,r,start,split,cost,adverse):
    f=r['f'];now=f.iloc[-1];cur=r['daily'][r['daily'].date==f.index[-1]];cur=cur[cur.context=='厳選環境'];cols=['method','policy','state','reason','pivot','support','original_stop','new_support','stop','lower','risk_cap','range_ok','remaining']
    ev={k:fmt(now[k]) for k in ('stage6','stage_age_label','stage_weeks','slope4_pct','atr_pct','market_up','sector_known','sector_up','rs20_same','rs60_same','rs252_same','dist_active','earn_known','earn_days')}
    l=r['log'];a=r['first_audit'];sel=r['selected'];u=r['updates'];c=r['candidates'];first=a[a.evaluated.eq(True)]
    recent=l[pd.to_datetime(l.date)>=pd.Timestamp(start)];states=recent.groupby(['mode','state']).size().rename('回数').reset_index()
    # Show up to 20 actual worst cases; full details in CSV.
    detail=['mode','date','entry_date','entry','stop','risk_pct','return_pct','stop_return_pct','stop_exit_reason','mae_pct','mfe_pct','atr_pct','rs20_same','rs60_same','stage_age_label','market_up','sector_up','earn_days']
    bad=sel.sort_values('stop_return_pct').head(20).reindex(columns=detail) if len(sel) else pd.DataFrame(columns=detail)
    tables={'現在の厳選監視':cur.reindex(columns=cols),'旧A/I':r['legacy'][r['legacy'].date==f.index[-1]],'20日重複なし・期間別':r['summary'],'初回確認・見送り事後評価':r['review'],'価格・環境の見送り理由':r['reasons'],'新支持線・Stop更新':u[u.date>=pd.Timestamp(start)] if len(u) else u,'損失事例（Stop損益順）':bad,'決算予定別（参考）':r['earnings'],'Iの個別条件':process8_gate_review(a).loc[lambda q:q['方式'].eq(FIVE_METHODS[1])] if len(process8_gate_review(a)) else pd.DataFrame(),'判断変更回数':states,'直近の判断変更':recent.tail(24).reindex(columns=['date','mode','setup_id','state','reason','pivot','stop','lower','risk_cap'])}
    txt=f'【先人5人・売買過程追跡 v8.0】{ticker}／業種{etf or "不足"}／{f.index[-1].date()}／開始{start}／後半開始{split}／片道{cost}bp／逆行{adverse}%\n'+str(ev)
    for title,t in tables.items():
        # Avoid bloating phone report with all empty modes; full table exported separately.
        q=t
        if title=='20日重複なし・期間別':q=t[(t.件数>0)|((t.期間=='全期間')&t.方式.str.endswith('／厳選環境'))]
        txt+='\n【'+title+'】\n'+(q.round(3).to_string(index=False,na_rep='不足') if len(q) else '候補・データなし')
    txt+='\n研究用。形状のみは購入許可ではない。新4方式×2環境×4形状は各々独立。新方式の想定損失5%は費用・窓開け除外。翌始値確認の同値約定は仮定。見送り事後評価は仮想次日始値・20日固定、実際の損益や約定可能性ではない。全期間の重複除外取引をシグナル日で区分し境界またぎを別集計。決算は公表日付き入力のみの参考（未入力は不足）、決算前手仕舞いなし。過去の業種変更・実注文・口座運用未反映。'
    return ev,tables,txt


def process8_gate_review(a):
    """One first confirmation per method/setup in raw same-day branch; original I separately.
    Associations, not proof of predictive causality. Include missing-data category.
    """
    out=[];cols=[k for k in a if k.startswith('gate_') and k not in ('gate_reason','gate_ok')]
    if not len(a):return pd.DataFrame()
    q=a[a['mode'].str.endswith('／同日価格確認／形状のみ・研究')|a['mode'].eq(FIVE_METHODS[1])]
    for m,g in q.groupby('mode'):
        for k in cols:
            for label,mask in [('成立',g[k].eq(True)),('未成立',g[k].eq(False)),('不足',g[k].isna())]:
                z=g[mask];e=z[z.evaluated.eq(True)];out.append(dict(方式=m,条件=k[5:],区分=label,候補=len(z),評価=len(e),**{'仮想20日平均%':e.return_pct.mean(),'5日逆行率%':100*e.early_bad.astype(float).mean() if len(e) else np.nan}))
    return pd.DataFrame(out)


def process8_app(st):
    st.title('先人5人・売買過程追跡 v8.0')
    st.caption('反発確認と買値の分離・見送り事後評価・成功失敗比較。研究用で自動注文ではありません。')
    with st.sidebar:
        tickers=st.text_input('米国株（最大8銘柄、カンマ区切り）','WMT')
        asof=st.date_input('分析日（確定日足）',date.today()-timedelta(days=1),max_value=date.today())
        years=st.selectbox('過去検証年数',[3,5,8],index=1);hold=st.selectbox('後半の時系列比較年数',[1,2],index=1)
        bench=st.text_input('市場指数','^GSPC').strip().upper();vb=st.text_input('市場出来高代理','SPY').strip().upper()
        mapping=st.text_input('業種ETF指定・修正（例 WMT:XLP,NVDA:XLK）','')
        cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.)
        calendar=st.file_uploader('決算予定の公表日付きCSV（任意）',type=['csv'])
        st.caption('列：ticker, known_date, earnings_date。未入力は不足。決算日は参考検証のみ。')
    st.info('厳選環境：週足・日足・市場・業種・需給を確認。想定損失5%を維持。形状のみの方式は比較研究用で購入推奨ではありません。')
    st.write('反発確認 → 価格矛盾の確認 → 翌始値または再接近 → 下げ止まり・再反発 → 価格と上昇環境の再確認。')
    if st.button('v8.0 追跡・成功失敗比較',type='primary'):
        try:
            names=list(dict.fromkeys(t.strip().upper() for t in tickers.split(',') if t.strip()))
            if not 1<=len(names)<=8 or any('.' in t or '^' in t or t.endswith('-USD') for t in names):raise ValueError('米国株を1〜8銘柄指定してください。')
            smap=V7_SECTORS.copy()
            for pair in mapping.split(','):
                if not pair.strip():continue
                t,etf=map(lambda a:a.strip().upper(),pair.split(':',1))
                if etf not in V7_ETFS:raise ValueError('業種はXLシリーズ11 ETFを指定してください。')
                smap[t]=etf
            if not bench or not vb:raise ValueError('市場指数と出来高代理を指定してください。')
            start=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();split=(pd.Timestamp(asof)-pd.DateOffset(years=hold)).date();fetch=start-timedelta(days=850);end=asof+timedelta(days=1)
            raw=pd.read_csv(calendar) if calendar is not None else None
            cache={};store={};errors=[]
            def get(t):
                if t not in cache:cache[t]=download_data(t,start=fetch,end=end).loc[:pd.Timestamp(asof)]
                return cache[t]
            b=get(bench);vol=get(vb)
            for t in names:
                try:
                    with st.spinner(t+'：独立監視・購入と見送り・成功失敗を計算中'):
                        x=prepare_indicators(get(t));etf=smap.get(t);sector=None
                        if etf:
                            try:sector=get(etf)
                            except Exception as exc:errors.append(t+' 業種不足：'+str(exc))
                        if len(x)<61 or x.index[-1]<pd.Timestamp(start):raise ValueError('分析期間の日足不足')
                        r=process8_run(x,b,vol,sector,start,split,cost,adverse,raw,t);ev,tables,report=process8_report(t,etf,r,start,split,cost,adverse)
                        store[t]=dict(x=x,r=r,etf=etf,ev=ev,tables=tables,report=report)
                except Exception as exc:errors.append(t+'：'+str(exc))
            st.session_state['process8_output']=(store,errors,start,split,asof,cost,adverse)
        except Exception as exc:st.error(str(exc));return
    if 'process8_output' not in st.session_state:return
    store,errors,start,split,asof,cost,adverse=st.session_state['process8_output']
    for err in errors:st.warning(err)
    if not store:return
    st.caption(f'実行済み：{start}〜{asof}／後半開始 {split}／片道 {cost}bp。設定変更後は再実行。銘柄数 {len(store)}。')
    pool=process8_pool(store);multi=pd.concat([z['r']['summary'].assign(銘柄=t) for t,z in store.items()],ignore_index=True)
    st.subheader('① 全銘柄集計（同方式の取引件数で重み付け）')
    st.caption('異なる銘柄の取引時期は重なる可能性があります。複利・口座全体の運用成績ではありません。0件の損益は不足。')
    st.dataframe(pool.round(3),hide_index=True)
    st.subheader('② 銘柄ごとの結果');st.dataframe(multi[(multi.期間=='全期間') & (multi.件数>0)].round(3),hide_index=True)
    t=st.selectbox('詳細を表示する銘柄',list(store));z=store[t];r=z['r'];x=z['x'];f=r['f'];now=f.iloc[-1]
    method=st.selectbox('形状・監視方法',PROCESS_METHODS,index=3);policy=st.selectbox('購入方法',V8_POLICIES,index=2);context=st.selectbox('比較環境',V8_CONTEXTS,index=1);mode='／'.join((method,policy,context))
    st.subheader('③ 現在の判断・何を待つか');st.write(z['ev'])
    st.caption('初期・中期・長期継続は条件成立週数による研究上の分類。ATRは通常値幅（前日までの14本TR平均）で、5%の資金管理条件とは別です。')
    cur=r['daily'][(r['daily'].date==x.index[-1])&(r['daily']['mode']==mode)]
    if len(cur):
        a=cur.iloc[0];st.write(f'{a.state}：{a.reason}')
        if a.setup_id:
            st.write(f'ピボット {fmt(a.pivot)}／元の支持線 {fmt(a.support)}／有効Stop {fmt(a.stop)}／購入下限（超）{fmt(a.lower)}／上限 {fmt(a.risk_cap)}／残り {fmt(a.remaining)} 営業日')
            if not bool(a.range_ok):st.warning('価格範囲が両立しないか材料が不足。購入せず待機。')
    st.dataframe(z['tables']['現在の厳選監視'].round(3),hide_index=True)
    import plotly.graph_objects as go
    q=x.tail(180);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
    for k,lab,col in [('SMA20','20日線','#d97706'),('SMA50','50日線','#2563eb'),('SMA200','200日線','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=lab,line=dict(color=col))
    d=r['daily'][r['daily']['mode']==mode].set_index('date').reindex(q.index)
    for k,lab,col in [('pivot','ピボット','#dc2626'),('support','元支持線','#15803d'),('new_support','新支持線','#0891b2'),('stop','Stop','#374151'),('risk_cap','購入上限','#d97706')]:fig.add_scatter(x=q.index,y=d[k],name=lab,line=dict(color=col,dash='dot'),connectgaps=False)
    l=r['log'][(r['log']['mode']==mode)&(pd.to_datetime(r['log'].date)>=q.index[0])];fig.add_scatter(x=l.date,y=x.Close.reindex(l.date).to_numpy(),mode='markers',text=l.state.astype(str)+'：'+l.reason.astype(str),hovertemplate='%{x|%Y-%m-%d}<br>%{text}<extra></extra>',name='判断変更')
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=540,xaxis_rangeslider_visible=False,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
    st.subheader('④ 初回確認と購入見送りの事後評価')
    st.caption('各方式・各形状の最初の確認日を基準に、仮に翌始値で買った場合の20日損益を評価。後日実際に買えた候補と区別。仮想逸失利益・回避損失は実現損益ではありません。')
    st.dataframe(r['review'].round(3),hide_index=True);st.dataframe(r['reasons'].round(3),hide_index=True)
    st.subheader('⑤ 成功と失敗の購入前の特徴')
    a=r['selected'];case=a[a['mode']==mode] if len(a) else a
    if case.empty:st.info('選択方式の20日評価済み取引はありません。原仕様A/Iまたは別の方式を下で比較してください。')
    if len(a):
        cm=st.selectbox('事例比較の方式',list(a['mode'].unique()));cases=a[a['mode']==cm].sort_values('stop_return_pct');st.dataframe(cases.reindex(columns=['date','entry_date','entry','stop','risk_pct','return_pct','stop_return_pct','mae_pct','stop_mae_pct','stop_exit_reason','stage_age_label','atr_pct','rs20_same','rs60_same','vr20','market_up','sector_up','earn_days']).round(3),hide_index=True)
        st.dataframe(r['features'][r['features'].方式==cm].round(3),hide_index=True)
        dates=list(cases.date.dt.strftime('%Y-%m-%d'));pick=st.selectbox('事例チャートの日付（事後確認）',dates);ci=int(cases[cases.date.dt.strftime('%Y-%m-%d')==pick].iloc[0].i)
        w=x.iloc[max(0,ci-60):ci+21];fig2=go.Figure(go.Candlestick(x=w.index,open=w.Open,high=w.High,low=w.Low,close=w.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
        for k,col in [('SMA20','#d97706'),('SMA50','#2563eb'),('SMA200','#7c3aed')]:fig2.add_scatter(x=w.index,y=w[k],name=k,line=dict(color=col))
        for dt,lab in [(x.index[ci],'判断日'),(x.index[ci+1],'仮想購入日')]:fig2.add_vline(x=dt.timestamp()*1000,line_dash='dot',line_color='#64748b')
        fig2.update_layout(template='plotly_white',font=dict(color='black'),height=470,xaxis_rangeslider_visible=False,title='事後確認：判断日 '+pick+'（右側は当時未知のデータ）');st.plotly_chart(fig2,use_container_width=True)
    st.subheader('⑥ 条件個別比較（最初の形状確認・研究用）');ga=process8_gate_review(r['first_audit']);st.dataframe(ga.round(3),hide_index=True)
    for title in ('新支持線・Stop更新','決算予定別（参考）','20日重複なし・期間別','直近の判断変更'):
        st.subheader(title);st.dataframe(z['tables'][title].round(3),hide_index=True)
    st.subheader('⑦ 試し玉・購入後管理');st.dataframe(r['positions'].round(3),hide_index=True)
    st.caption('決算予定は前日以前の公表情報を入力した場合のみ使用。決算前手仕舞いの自動化・実注文・税為替・口座全体の運用は未対応。')
    st.subheader('相談用レポート');st.code(z['report'],language=None);st.download_button('銘柄レポート保存',z['report'],t+'_v8_report.txt')
    summary_text='【先人5人・v8.0 全銘柄比較】\n'+pool.round(3).to_string(index=False,na_rep='不足')+'\n'+multi[(multi.期間=='全期間')&(multi.件数>0)].round(3).to_string(index=False,na_rep='不足')+'\n対象：'+','.join(store)+'\n取得エラー：'+'／'.join(errors)
    st.code(summary_text,language=None);st.download_button('全銘柄相談レポート保存',summary_text,'v8_multi_report.txt')
    st.download_button('全銘柄の期間別比較CSV',multi.to_csv(index=False).encode('utf-8-sig'),'v8_multi.csv');st.download_button('全銘柄の総合集計CSV',pool.to_csv(index=False).encode('utf-8-sig'),'v8_pool.csv')
    for key in ('selected','first_audit','review','reasons','updates','opening','candidates','log','position_log'):
        data=pd.concat([v['r'][key].assign(銘柄=k) for k,v in store.items()],ignore_index=True)
        st.download_button('全銘柄 '+key+' CSV',data.to_csv(index=False).encode('utf-8-sig'),'v8_'+key+'.csv',key='v8dl_'+key)


def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・売買過程追跡 v8.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['売買過程追跡 v8.0','売買過程追跡 v7.0','売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if 'v8.0' in choice:process8_app(st)
    elif 'v7.0' in choice:process7_app(st)
    elif 'v6.0' in choice:process6_app(st)
    elif 'v5.0' in choice:five_app(st)
    elif 'v4.0' in choice:masters_app(st)
    else:legacy_app()


# v9: matched confirmation-event research. v8 remains unchanged and selectable.
V9_STOP_RULES=('従来Stop','支持線-0.5ATR','支持線-1ATR','従来Stop・1ATR以上','従来Stop・5%制限なし（研究）')
V9_RISK=.05

def process9_geometry(anchor,original,atr,rule):
    if not np.isfinite([anchor,original,atr]).all() or not 0<original<anchor or atr<=0:return np.nan
    if rule==V9_STOP_RULES[1]:return min(original,anchor-.5*atr)
    if rule==V9_STOP_RULES[2]:return min(original,anchor-atr)
    return original


def process9_support(x,i,anchor,atr):
    """Only completed bars and confirmed left/right 2 pivots. No future data."""
    if not np.isfinite([anchor,atr]).all() or atr<=0:return dict(touches=np.nan,pivot_lows=0,higher_low=None,support_age=np.nan)
    q=x.iloc[max(0,i-59):i+1];l=q.Low.to_numpy(float);c=q.Close.to_numpy(float)
    ids=[j for j in range(2,len(q)-2) if l[j]<min(l[j-2],l[j-1],l[j+1],l[j+2])]
    near=(np.abs(l-anchor)<=.5*atr)&(c>=anchor)
    # Count separate touch episodes, not individual consecutive bars.
    touches=int(np.sum(near & ~np.r_[False,near[:-1]]))
    return dict(touches=touches,pivot_lows=len(ids),higher_low=bool(l[ids[-1]]>l[ids[-2]]) if len(ids)>=2 else None,support_age=len(q)-1-ids[-1] if ids else np.nan)


def process9_sources(x,f,b,r,start):
    """Compare on the same observed confirmations, not a fresh full strategy replay.
    Use representative next-open branch (first confirmation per setup), and A/I GO days.
    Original branch selection is frozen; wider stops do not alter its prior history.
    """
    rows=[];start=pd.Timestamp(start);cache={}
    def add(z,strict,old=False):
        i=int(z['i']);v=f.iloc[i];stop=float(z['stop']);anchor=stop/(.985 if old else .995)
        if i not in cache:cache[i]=process7_gates(x,f,b,i)
        g=cache[i];req=V7_STRICT+ (('TT7',) if z.get('method')==PROCESS_METHODS[3] else ()) if strict else ()
        # A/I is a historical comparison, not a new strict purchase permission.
        if old: req=V7_STRICT
        fails=[k+('不足' if g.get(k) is None else '未成立') for k in req if g.get(k) is not True]
        floor=max([v.ma50,v.week30,v.week_cloud,v.day_cloud]) if np.isfinite([v.ma50,v.week30,v.week_cloud,v.day_cloud]).all() else np.nan
        lower=max(float(z['pivot']),floor) if (strict or old) and np.isfinite(floor) else float(z['pivot'])
        if (strict or old) and not np.isfinite(floor):lower=np.nan
        if old:lower=max(lower,float(z['lower'])) if np.isfinite(lower) else np.nan
        zz=dict(source=z['mode'],method=z.get('method',z['mode']),setup_id=z.get('setup_id','') or f'old-{i}',i=i,date=x.index[i],pivot=float(z['pivot']),cap=float(z['cap']),anchor=anchor,original_stop=stop,lower=lower,close=float(x.Close.iloc[i]),atr=float(v.atr),gate_ok=not fails,gate_reason='／'.join(fails),strict=bool(strict or old),old=old)
        zz.update({k:v.get(k,np.nan) for k in V8_FEATURES});zz.update(process9_support(x,i,anchor,zz['atr']));rows.append(zz)
    for z in r['legacy'].loc[lambda q:(q.signal=='GO')&(q.date>=start)].to_dict('records'):add(z,True,True)
    c=r['candidates']
    if len(c):
        for z in c[(c.date>=start)&c.first_confirm.eq(True)&c.policy.eq(V8_POLICIES[1])].to_dict('records'):add(z,z['context']==V8_CONTEXTS[1])
    return pd.DataFrame(rows)


def process9_check(z,stop,rule,op):
    """Frozen previous-close price limits; open alone may determine entry price.
    A minimum ATR distance is a lower bound, not an excuse to move a stop.
    """
    atr=z['atr'];lo=z['lower'];cap=z['cap'];risk_limited=rule!=V9_STOP_RULES[-1]
    if not np.isfinite([lo,cap,stop,atr]).all() or stop<=0 or atr<=0:return np.nan,np.nan,'価格・ATR不足'
    lo=max(lo,stop);hi=min(cap,stop/(1-V9_RISK)) if risk_limited else cap
    if rule==V9_STOP_RULES[3]:lo=max(lo,stop+atr)
    if hi<=lo:return lo,hi,'価格・損失幅矛盾'
    if not z['gate_ok']:return lo,hi,'環境未成立・不足'
    if z['close']<=z['lower']:return lo,hi,'確認日下限未成立'
    if not np.isfinite(op):return lo,hi,'翌始値未確定'
    if op<=lo:return lo,hi,'翌始値下限未成立'
    if op>hi:return lo,hi,'翌始値上限超過'
    return lo,hi,'仮想約定'


def process9_recovery(x,f,b,z,cost=10.,adverse=3.,gate_fn=None):
    """Observe post-stop recovery and at most one separately reported reentry.
    Reentry uses a NEW confirmed higher low after stop; previous close only gates;
    same original cap, 5% max initial risk, within original 20-bar observation window.
    No averaging down: initial position is already closed. No account simulation.
    """
    gate_fn=gate_fn or process7_gates;i=int(z['i']);end=min(i+20,len(x)-1)
    if not str(z.get('stop_exit_reason','')).startswith('Stop') or pd.isna(z.get('stop_exit_date',pd.NaT)):return {}
    exit_i=int(x.index.get_loc(z['stop_exit_date']));entry=z['entry'];stop=z['stop'];anchor=z['anchor'];p=z['pivot'];cap=z['cap'];after=x.iloc[exit_i+1:end+1]
    recovery=after.Close.ge(entry);out=dict(recovery_sessions=len(after),recovered_entry=bool(recovery.any()) if len(after) else None,recovery_days=int(np.flatnonzero(recovery.to_numpy())[0]+1) if recovery.any() else np.nan,post_stop_high_pct=100*(after.High.max()/entry-1) if len(after) else np.nan,post_stop_low_pct=100*(after.Low.min()/entry-1) if len(after) else np.nan,reentry_result='再購入なし',reentry_date=pd.NaT,reentry_return_pct=np.nan)
    if not z['strict'] or z['rule']==V9_STOP_RULES[-1]:return out
    for j in range(exit_i+3,min(exit_i+10,end-1)+1):
        # Confirmed pivot at j-2, then wait for a later bullish confirmation.
        k=j-2
        if k<=exit_i or k<2:continue
        lows=x.Low.iloc[k-2:k+3].to_numpy(float);v=f.iloc[k];low=lows[2]
        if not (low<min(lows[0],lows[1],lows[3],lows[4]) and low>=anchor and np.isfinite(v.vr20) and v.vr20<=.8):continue
        for t in range(j+1,min(exit_i+10,end-1)+1):
            bar=x.iloc[t];prev=x.iloc[t-1];rr=f.iloc[t]
            new=low*.995
            if z['rule']==V9_STOP_RULES[1]:new=min(new,low-.5*rr.atr)
            if z['rule']==V9_STOP_RULES[2]:new=min(new,low-rr.atr)
            if x.Low.iloc[k+1:t+1].min()<low or new<=stop:break
            if not (bar.Close>max(p,prev.High,bar.Open) and rr.vr20>=1.2):continue
            g=gate_fn(x,f,b,t);req=V7_STRICT+(('TT7',) if z['method']==PROCESS_METHODS[3] else ())
            vals=[rr.ma50,rr.week30,rr.week_cloud,rr.day_cloud];floor=max(vals) if np.isfinite(vals).all() else np.nan
            zz=dict(z,lower=max(p,floor) if np.isfinite(floor) else np.nan,close=bar.Close,atr=rr.atr,gate_ok=all(g.get(key) is True for key in req))
            _,_,why=process9_check(zz,new,z['rule'],float(x.Open.iloc[t+1]))
            if why!='仮想約定':continue
            a=process8_outcome(x,f,t,new,cost,adverse,h=end-t)
            if not a.get('evaluated'):continue
            return dict(out,reentry_result='再購入・仮想約定',reentry_date=a['entry_date'],reentry_signal=x.index[t],reentry_low_date=x.index[k],reentry_confirm_date=x.index[j],reentry_stop=new,reentry_return_pct=a['stop_return_pct'],combined_return_pct=100*((1+z['stop_return_pct']/100)*(1+a['stop_return_pct']/100)-1))
    return out


def process9_earn_exit(x,f,z,cost=10.):
    """Matched early exit, conservative date-only schedule, no future publication.
    Deadline is earnings date minus 3 calendar days; exit at first next open
    when that open would be at/after deadline. If schedule arrived late, flag.
    Unknown intervals are never called safe; compare only as research.
    """
    i=int(z['i']);end=i+20;entry=z['entry'];stop=z['stop'];ratio=(1-cost/10000)/(1+cost/10000)
    if end>=len(x):return {}
    known0=f.iloc[i].get('earn_known',False)==True;d0=f.iloc[i].get('earn_days',np.nan)
    unknown=0
    if not known0:return dict(earn_action='購入時予定不足',earn_return_pct=np.nan)
    if not np.isfinite(d0) or d0<=5:return dict(earn_action='決算接近・購入見送り（研究）',earn_return_pct=np.nan)
    for j in range(i+1,end+1):
        bar=x.iloc[j];r=f.iloc[j-1];dt=x.index[j];known=r.get('earn_known',False)==True;ed=r.get('earn_date',pd.NaT)
        if not known or pd.isna(ed):unknown+=1
        # Known schedule only; exit at open before inspecting intraday data.
        if bar.Open<=stop:return dict(earn_action='Stop窓開け',earn_return_pct=100*(bar.Open/entry*ratio-1),earn_unknown_days=unknown)
        if known and pd.notna(ed) and dt>=pd.Timestamp(ed)-pd.Timedelta(days=3):
            return dict(earn_action='決算前手仕舞い' if dt<pd.Timestamp(ed) else '決算前に間に合わず',earn_return_pct=100*(bar.Open/entry*ratio-1),earn_unknown_days=unknown)
        if bar.Low<=stop:return dict(earn_action='Stop',earn_return_pct=100*(stop/entry*ratio-1),earn_unknown_days=unknown)
    return dict(earn_action='20日終了' if not unknown else '20日終了・途中予定不足',earn_return_pct=100*(x.Close.iloc[end]/entry*ratio-1),earn_unknown_days=unknown)


def process9_run(x,b,vol,sector,start,split,cost=10.,adverse=3.,earnings=None,ticker='',base=None):
    r=base if base is not None else process8_run(x,b,vol,sector,start,split,cost,adverse,earnings,ticker);f=r['f'];sources=process9_sources(x,f,b,r,start);rows=[]
    for z in sources.to_dict('records'):
        i=z['i'];op=float(x.Open.iloc[i+1]) if i+1<len(x) else np.nan
        for rule in V9_STOP_RULES:
            stop=process9_geometry(z['anchor'],z['original_stop'],z['atr'],rule);lo,hi,why=process9_check(z,stop,rule,op)
            a=process8_outcome(x,f,i,stop,cost,adverse)
            row=dict(z,rule=rule,stop=stop,buy_lower=lo,buy_upper=hi,decision=why,**a)
            row['stop_atr']=(op-stop)/z['atr'] if np.isfinite([op,stop,z['atr']]).all() and z['atr']>0 else np.nan
            row['period']='後半・時系列比較' if z['date']>=pd.Timestamp(split) else '境界またぎ' if a.get('evaluated') and a.get('exit_date',pd.NaT)>=pd.Timestamp(split) else '前半・研究'
            row['stop_distance_group']='不足' if not np.isfinite(row['stop_atr']) else '1ATR未満' if row['stop_atr']<1 else '1〜2ATR未満' if row['stop_atr']<2 else '2ATR以上'
            rows.append(row)
    audit=pd.DataFrame(rows);selected=[]
    for k in ('return_pct','stop_return_pct','early_bad','atr_adverse','mae_pct','risk_pct'):
        if k not in audit:audit[k]=np.nan
    if len(audit):
        for _,q in audit[(audit.decision=='仮想約定')&audit.evaluated.eq(True)].groupby(['source','rule']):
            last=-1
            for z in q.sort_values('i').to_dict('records'):
                if z['i']<last:continue
                last=z['i']+20;z.update(process9_recovery(x,f,b,z,cost,adverse));z.update(process9_earn_exit(x,f,z,cost));selected.append(z)
    sel=pd.DataFrame(selected)
    # Original v8 actual trades: matched descriptive stop-distance and recovery, no eligibility changes.
    baseline=[]
    for z in r['selected'].to_dict('records'):
        i=int(z['i']);atr=f.iloc[i].atr;stop=z.get('stop',np.nan);op=z['entry'];d=(op-stop)/atr if np.isfinite([op,stop,atr]).all() and atr>0 else np.nan
        zz=dict(z,source=z['mode'],rule='v8約定・実績対照',anchor=stop/(.985 if z['mode'].startswith(tuple(FIVE_METHODS[:2])) else .995),atr=atr,stop_atr=d,strict=False,stop_distance_group='不足' if not np.isfinite(d) else '1ATR未満' if d<1 else '1〜2ATR未満' if d<2 else '2ATR以上')
        zz.update(process9_support(x,i,zz['anchor'],atr));zz.update(process9_recovery(x,f,b,zz,cost,adverse));baseline.append(zz)
    return dict(base=r,sources=sources,audit=audit,selected=sel,baseline=pd.DataFrame(baseline))


def process9_summary(audit,sel):
    rows=[]
    if audit.empty:return pd.DataFrame()
    for (src,rule),g in audit.groupby(['source','rule'],sort=False):
        q=sel[(sel.source==src)&(sel.rule==rule)] if len(sel) else sel;n=len(q)
        ret=q.get('stop_return_pct',pd.Series(dtype=float));fixed=q.get('return_pct',pd.Series(dtype=float));stopped=q.get('stop_exit_reason',pd.Series(dtype=str)).str.startswith('Stop');rec=q.get('recovered_entry',pd.Series(dtype=object));rev=q.get('reentry_result',pd.Series(dtype=str));risk=q.get('risk_pct',pd.Series(dtype=float))
        rows.append(dict(方式=src,Stop方式=rule,確認候補=len(g),始値成立=int(g.decision.eq('仮想約定').sum()),評価取引=n,**{'20日平均%':fixed.mean(),'Stop平均%':ret.mean(),'Stop最悪%':ret.min(),'Stop利益割合%':100*ret.gt(0).mean() if n else np.nan,'5日設定幅逆行率%':100*q.early_bad.astype(float).mean() if n else np.nan,'5日1ATR逆行率%':100*q.atr_adverse.dropna().astype(float).mean() if n else np.nan,'平均Stop距離ATR':q.stop_atr.mean() if n else np.nan,'Stop到達':int(stopped.sum()),'Stop後買値回復':int(rec.eq(True).sum()),'再購入':int(rev.eq('再購入・仮想約定').sum()),'想定損失5%超':int(risk.gt(5+1e-8).sum())}))
    return pd.DataFrame(rows)


def process9_groups(z):
    rows=[]
    if z.empty:return pd.DataFrame()
    for (m,d),q in z.groupby(['source','stop_distance_group']):
        stopped=q.stop_exit_reason.str.startswith('Stop');rec=q.get('recovered_entry',pd.Series(False,index=q.index)).eq(True)
        rows.append(dict(方式=m,距離=d,件数=len(q),**{'20日平均%':q.return_pct.mean(),'Stop平均%':q.stop_return_pct.mean(),'Stop最悪%':q.stop_return_pct.min(),'5日逆行率%':100*q.early_bad.astype(float).mean(),'Stop到達数':int(stopped.sum()),'Stop後買値回復数':int(rec.sum()),'支持線接触回数平均':q.touches.mean()}))
    return pd.DataFrame(rows)


def process9_explain(z):
    if not z.get('evaluated',False):return '20日評価未確定'
    ret=z.get('stop_return_pct',np.nan);full=z.get('return_pct',np.nan);d=z.get('stop_atr',np.nan);notes=[]
    if np.isfinite(d) and d<1:notes.append('Stop距離1ATR未満（通常値幅に対し近い）')
    if z.get('early_bad')==True:notes.append('5日以内に設定逆行幅へ到達')
    if z.get('atr_adverse')==True:notes.append('5日以内1ATR以上逆行')
    if str(z.get('stop_exit_reason','')).startswith('Stop'):
        if z.get('recovered_entry')==True:notes.append('Stop後に終値が買値を回復')
        if full>0 and ret<0:notes.append('20日保有は利益・Stop適用は損失')
        if full<ret:notes.append('Stop適用損益が20日保有を上回った')
    if z.get('higher_low')==False:notes.append('直近確定安値の切り上げなし')
    if z.get('market_up')==False:notes.append('市場上昇未成立')
    if z.get('sector_up')==False:notes.append('業種上昇未成立または不足')
    if z.get('effort_no_result')==True:notes.append('努力と結果の不一致')
    return '／'.join(notes) or '特記条件なし（安全の保証ではない）'


def process9_paired(audit):
    """Same confirmation day and opening price; overlapping event sample, not portfolio."""
    rows=[]
    if audit.empty:return pd.DataFrame()
    for src,g in audit.groupby('source'):
        keys=['銘柄','i','setup_id'];base=g[g.rule==V9_STOP_RULES[0]].set_index(keys)
        for rule in V9_STOP_RULES[1:]:
            alt=g[g.rule==rule].set_index(keys);q=base[['decision','evaluated','stop_return_pct']].join(alt[['decision','evaluated','stop_return_pct']],lsuffix='_old',rsuffix='_new',how='inner')
            a=q.decision_old.eq('仮想約定')&q.evaluated_old.eq(True);b=q.decision_new.eq('仮想約定')&q.evaluated_new.eq(True);both=q[a&b]
            diff=both.stop_return_pct_new-both.stop_return_pct_old
            rows.append(dict(方式=src,比較Stop=rule,共通確認=len(q),両方評価約定=len(both),従来のみ=int((a&~b).sum()),比較のみ=int((b&~a).sum()),**{'同日従来Stop平均%':both.stop_return_pct_old.mean(),'同日比較Stop平均%':both.stop_return_pct_new.mean(),'差（pp）':diff.mean(),'改善件数':int(diff.gt(1e-9).sum()),'悪化件数':int(diff.lt(-1e-9).sum())}))
    return pd.DataFrame(rows)


def process9_tables(store):
    def concat(k):return pd.concat([r[k].assign(銘柄=t) for t,r in store.items()],ignore_index=True) if store else pd.DataFrame()
    audit,sel,base=[concat(k) for k in ('audit','selected','baseline')]
    reasons=[];missed=[];factors=[];earn=[]
    if len(audit):
        for (m,k,d),q in audit.groupby(['source','rule','decision']):
            reasons.append(dict(方式=m,Stop方式=k,理由=d,候補数=len(q)))
            z=q[q.evaluated.eq(True)]
            if d!='仮想約定':missed.append(dict(方式=m,Stop方式=k,理由=d,評価件数=len(z),**{'仮想20日平均%':z.return_pct.mean(),'下落件数':int(z.return_pct.lt(0).sum()),'上昇件数':int(z.return_pct.gt(0).sum()),'5日逆行率%':100*z.early_bad.astype(float).mean()}))
    for q in (base,sel):
        if len(q):q['説明']=q.apply(lambda z:process9_explain(z.to_dict()),axis=1)
    if len(base):
        for m,g in base.groupby('source'):
            for label,q in [('Stop利益',g[g.stop_return_pct>0]),('Stop損失・ゼロ',g[g.stop_return_pct<=0]),('5日逆行あり',g[g.early_bad.eq(True)]),('5日逆行なし',g[g.early_bad.eq(False)])]:
                for k in ('stop_atr','risk_pct','touches','higher_low','stage_weeks','atr_pct','vr20','rs20_same','rs60_same','rs252_same','sector_ret20','sector_rs20','sector_cmf','cmf_signal','obv_signal','dist_active','market_up','sector_up','effort_no_result','upthrust','earn_near'):
                    if k not in q:continue
                    v=pd.to_numeric(q[k],errors='coerce').dropna();factors.append(dict(方式=m,結果=label,材料=k,件数=len(q),有効=len(v),平均=v.mean(),中央値=v.median()))
    if len(sel) and 'earn_action' in sel:
        for (m,k,a),q in sel.groupby(['source','rule','earn_action']):
            matched=q[q.earn_return_pct.notna()];earn.append(dict(方式=m,Stop方式=k,決算対応=a,件数=len(q),比較可能=len(matched),**{'通常Stop平均%':matched.stop_return_pct.mean(),'決算対応平均%':matched.earn_return_pct.mean()}))
    return dict(summary=process9_summary(audit,sel),paired=process9_paired(audit),baseline=base,selected=sel,audit=audit,groups=process9_groups(base),factors=pd.DataFrame(factors),reasons=pd.DataFrame(reasons),missed=pd.DataFrame(missed),earnings=pd.DataFrame(earn))


def process9_report(tb,store,errors):
    text='【先人5人・v9.0 Stop・騙し回避比較】\n対象：'+','.join(store)+'\n取得エラー：'+'／'.join(errors)
    for k,title in [('summary','同じ確認候補からのStop比較'),('paired','同一判断日・両方約定した比較（重複あり）'),('groups','v8約定・Stop距離別'),('reasons','見送り理由'),('missed','見送り後の仮想成績'),('earnings','決算予定を利用した参考比較')]:
        q=tb[k];text+='\n【'+title+'】\n'+(q.round(3).to_string(index=False,na_rep='不足') if len(q) else '候補・データなし')
    cols=['銘柄','source','rule','date','entry','stop','stop_atr','risk_pct','return_pct','stop_return_pct','stop_exit_reason','recovered_entry','recovery_days','reentry_result','reentry_return_pct','combined_return_pct','説明']
    for k,title in [('baseline','v8約定の事例'),('selected','v9比較約定の事例')]:
        q=tb[k];q=q.sort_values('stop_return_pct').head(30) if len(q) else q;text+='\n【'+title+'】\n'+(q.reindex(columns=cols).round(3).to_string(index=False,na_rep='不足') if len(q) else '候補・データなし')
    return text+'\n同じv8確認候補を固定した比較。Stop別に形成過程を再実行するものではない。旧A/Iに厳選環境を追加して比較。5%制限なしは研究専用。始値同値約定仮定、費用片道設定、滑り・税為替なし。回復はStop翌足から元の20日終了まで。再購入は同じ期間内の別仮想取引、資産全体成績ではない。決算CSVは公表翌日以降に利用、欠損は不足。決算退出は3暦日前を目安とする次始値、休場等で遅れる可能性あり。'


def process9_app(st):
    st.title('先人5人・騙し回避と適正Stop研究 v9.0')
    st.caption('購入後の方向・購入時期・損失管理を分離。v8の確認候補を共通の起点として比較する研究用プログラム。')
    with st.sidebar:
        names=st.text_input('米国株（最大8銘柄、カンマ区切り）','WMT')
        asof=st.date_input('分析日（確定日足）',date.today()-timedelta(days=1),max_value=date.today())
        years=st.selectbox('過去検証年数',[3,5,8],index=1);hold=st.selectbox('後半の時系列比較年数',[1,2],index=1)
        bench=st.text_input('市場指数','^GSPC').strip().upper();vb=st.text_input('市場出来高代理','SPY').strip().upper()
        mapping=st.text_input('業種ETF指定・修正（例 WMT:XLP,NVDA:XLK）','')
        cost=st.number_input('片道コスト bp',0.,100.,10.);adverse=st.number_input('5日内逆行基準%',.1,20.,3.)
        calendar=st.file_uploader('決算予定の公表日付きCSV（任意）',type=['csv'])
    st.info('厳選方式では価格・週足・日足・市場・業種等の条件と想定損失5%以内を維持。5%制限なし・形状のみは参考研究。')
    if st.button('v9.0 Stop・騙し回避を比較',type='primary'):
        try:
            tickers=list(dict.fromkeys(t.strip().upper() for t in names.split(',') if t.strip()))
            if not 1<=len(tickers)<=8 or any('.' in t or '^' in t or t.endswith('-USD') for t in tickers):raise ValueError('米国株を1〜8銘柄指定してください。')
            smap=V7_SECTORS.copy()
            for pair in mapping.split(','):
                if not pair.strip():continue
                t,etf=map(lambda a:a.strip().upper(),pair.split(':',1))
                if etf not in V7_ETFS:raise ValueError('業種はXLシリーズ11 ETFを指定してください。')
                smap[t]=etf
            if not bench or not vb:raise ValueError('市場指数と出来高代理を指定してください。')
            start=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();split=(pd.Timestamp(asof)-pd.DateOffset(years=hold)).date();fetch=start-timedelta(days=850);end=asof+timedelta(days=1)
            raw=pd.read_csv(calendar) if calendar is not None else None;cache={};store={};errors=[];prices={}
            def get(t):
                if t not in cache:cache[t]=download_data(t,start=fetch,end=end).loc[:pd.Timestamp(asof)]
                return cache[t]
            b=get(bench);vol=get(vb)
            for t in tickers:
                try:
                    with st.spinner(t+'：v8監視・Stop比較・再購入を計算中'):
                        x=prepare_indicators(get(t));etf=smap.get(t);sector=None
                        if etf:
                            try:sector=get(etf)
                            except Exception as exc:errors.append(t+' 業種不足：'+str(exc))
                        if len(x)<61 or x.index[-1]<pd.Timestamp(start):raise ValueError('日足不足')
                        store[t]=process9_run(x,b,vol,sector,start,split,cost,adverse,raw,t);prices[t]=x
                except Exception as exc:errors.append(t+'：'+str(exc))
            st.session_state['v9_results']=(store,prices,errors,start,asof,cost,adverse)
        except Exception as exc:st.error(str(exc));return
    if 'v9_results' not in st.session_state:return
    store,prices,errors,start,asof,cost,adverse=st.session_state['v9_results']
    for err in errors:st.warning(err)
    if not store:return
    st.caption(f'実行済み {start}〜{asof}・片道{cost}bp・逆行{adverse}%／設定変更後は再実行。対象 {len(store)}銘柄。')
    tb=process9_tables(store)
    st.subheader('① 従来v8.0の成績（対照）');st.dataframe(process8_pool({t:{'r':v['base']} for t,v in store.items()}).round(3),hide_index=True)
    st.subheader('② 同じ確認候補に対するStop比較')
    st.caption('比較対象はv8の翌始値方式の初回確認と旧A/IのGO。旧A/Iにも厳選環境を追加。支持線-ATR方式では元のStopより狭くしない。各方式の20日重複除外を独立計算。確認候補0件の方式は表に出ません。')
    st.dataframe(tb['summary'].round(3),hide_index=True)
    st.caption('同一日に両方約定した候補でStop差を確認（候補が重なるため独立取引ではない）。')
    st.dataframe(tb['paired'].round(3),hide_index=True)
    st.subheader('③ 通常値幅とStop距離・回復');st.dataframe(tb['groups'].round(3),hide_index=True)
    t=st.selectbox('詳細銘柄',list(store));r=store[t];x=prices[t];f=r['base']['f'];now=f.iloc[-1]
    st.subheader('④ 現在の監視・購入可能範囲')
    st.write(f'分析最終日 {x.index[-1].date()}／終値 {fmt(x.Close.iloc[-1])}／ATR {fmt(now.atr)}／週足 {now.stage6}／市場上昇 {fmt(now.market_up)}／業種上昇 {fmt(now.sector_up)}')
    cur=r['base']['daily'];cur=cur[(cur.date==x.index[-1])&(cur.context==V8_CONTEXTS[1])&(cur.policy==V8_POLICIES[3])]
    st.dataframe(cur.reindex(columns=['method','state','reason','pivot','support','new_support','stop','lower','risk_cap','remaining']).round(3),hide_index=True)
    levels=[]
    for z in cur.to_dict('records'):
        stop=z['stop'];anchor=stop/.995 if np.isfinite(stop) else np.nan
        for rule in V9_STOP_RULES[:-1]:
            s=process9_geometry(anchor,stop,now.atr,rule);lo=z['lower'];cap=z['cap'];hi=min(cap,s/.95) if np.isfinite([cap,s]).all() else np.nan
            if rule==V9_STOP_RULES[3] and np.isfinite([lo,s,now.atr]).all():lo=max(lo,s+now.atr)
            levels.append(dict(方式=z['method'],Stop方式=rule,支持安値代理=anchor,Stop=s,下限=lo,上限=hi,範囲成立=bool(np.isfinite([lo,hi]).all() and hi>lo),**{'現在値からStopのATR距離':(x.Close.iloc[-1]-s)/now.atr if np.isfinite([s,now.atr]).all() and now.atr>0 else np.nan}))
    st.caption('監視中の価格診断のみ。反発確認・環境成立・翌始値確認が別途必要です。');st.dataframe(pd.DataFrame(levels).round(3),hide_index=True)
    st.subheader('⑤ 購入前の特徴・失敗事例の説明');st.dataframe(tb['factors'].round(3),hide_index=True)
    which=st.radio('事例の種類',['v8約定対照','v9比較約定'],horizontal=True);cases=tb['baseline' if which=='v8約定対照' else 'selected'];cases=cases[cases.銘柄==t] if len(cases) else cases
    if len(cases):
        cols=['source','rule','date','entry','stop','stop_atr','risk_pct','return_pct','stop_return_pct','recovered_entry','reentry_result','reentry_return_pct','説明']
        st.dataframe(cases.reindex(columns=cols).round(3),hide_index=True)
        cases=cases.reset_index(drop=True);pick=st.selectbox('事例チャート（事後確認）',list(cases.index),format_func=lambda k:str(cases.loc[k,'date'].date())+' '+cases.loc[k,'source']+' '+cases.loc[k,'rule']);z=cases.loc[pick];i=int(z.i);q=x.iloc[max(0,i-60):i+21]
        import plotly.graph_objects as go
        fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
        for k,col in [('SMA20','#d97706'),('SMA50','#2563eb'),('SMA200','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=k,line=dict(color=col))
        for k,col in [('entry','#2563eb'),('stop','#15803d'),('anchor','#64748b')]:
            if np.isfinite(z.get(k,np.nan)):fig.add_scatter(x=q.index,y=[z[k]]*len(q),name=k,line=dict(color=col,dash='dot'))
        for k,col in [('entry_date','#dc2626'),('stop_exit_date','#15803d'),('reentry_date','#d97706')]:
            if pd.notna(z.get(k,pd.NaT)):fig.add_vline(x=pd.Timestamp(z[k]).timestamp()*1000,line_color=col,line_dash='dot')
        fig.update_layout(template='plotly_white',font=dict(color='black'),height=520,xaxis_rangeslider_visible=False,title='事後確認・判断日以降の情報は当時未知');st.plotly_chart(fig,use_container_width=True);st.write(z['説明'])
    else:st.info('この銘柄に評価済み事例はありません。')
    st.subheader('⑥ 見送り判断・事後評価');st.dataframe(tb['reasons'],hide_index=True);st.dataframe(tb['missed'].round(3),hide_index=True)
    st.subheader('⑦ 決算前利益保護（公表日付きCSV・参考）');st.dataframe(tb['earnings'].round(3),hide_index=True)
    st.caption('再購入はStop翌日以降の新しい確定安値と再反発を待つ。同じ元の20日窓内で最大1回、独立した仮想比較。決算前退出は3暦日前を目安とした次始値で、予定不足・遅れは別記録。実注文・口座運用なし。')
    report=process9_report(tb,store,errors);st.subheader('相談用レポート');st.code(report,language=None);st.download_button('v9相談レポート保存',report,'v9_report.txt')
    for k,q in tb.items():st.download_button('全銘柄 '+k+' CSV',q.to_csv(index=False).encode('utf-8-sig'),'v9_'+k+'.csv',key='v9dl_'+k)


def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・騙し回避と適正Stop研究 v9.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['騙し回避・適正Stop研究 v9.0','売買過程追跡 v8.0','売買過程追跡 v7.0','売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if 'v9.0' in choice:process9_app(st)
    elif 'v8.0' in choice:process8_app(st)
    elif 'v7.0' in choice:process7_app(st)
    elif 'v6.0' in choice:process6_app(st)
    elif 'v5.0' in choice:five_app(st)
    elif 'v4.0' in choice:masters_app(st)
    else:legacy_app()

# v10: independent pullback timing research. Previous versions unchanged.
V10_STAGES=('初期反発','中間反発','確定反発','再接近反発')
V10_CAPS=('固定上限','移動平均連動')
V10_ATRS=(0.,1.,1.5,2.)
V10_CONTEXTS=V8_CONTEXTS
V10_BRANCHES=tuple((s,c,a,e) for s in V10_STAGES for c in V10_CAPS for a in V10_ATRS for e in V10_CONTEXTS)
V10_OLD_BRANCHES=tuple((m,a,e) for m in FIVE_METHODS[:2] for a in V10_ATRS for e in ('旧条件のみ','厳選環境追加'))

def v10_name(stage,cap,atr,context):
    return f'W10／{stage}／{cap}／{atr:g}ATR／{context}'

def v10_old_name(m,a,e):return f'{m}／{a:g}ATR／{e}'

V10_MODES=tuple(v10_name(*q) for q in V10_BRANCHES)+tuple(v10_old_name(*q) for q in V10_OLD_BRANCHES)

def process10_proposal(x,f,i):
    """Same W6 formation as earlier versions; only the pullback tracker is new."""
    if i<60:return None
    r=f.iloc[i];bar=x.iloc[i]
    for n in (20,50):
        ma=x[f'SMA{n}'].iloc[i-1];old=x[f'SMA{n}'].iloc[i-6]
        if np.isfinite([ma,old,r.vr20,r.atr]).all() and ma>old>0 and r.atr>0 and abs(bar.Low/ma-1)<=.01 and bar.Close>=ma and 0<r.vr20<=.8:
            return dict(born=i,pivot=float(ma),support=float(ma),anchor=float(min(ma,bar.Low)),stop=float(min(ma,bar.Low)*.995),cap=float(ma*1.02),formation_atr=float(r.atr),ma=n,life=15)
    return None

def process10_structure(x,f,i):
    """Confirmed extrema (right two bars) and price/volume observations as of close."""
    q=x.iloc[max(0,i-59):i+1];l=q.Low.to_numpy(float);h=q.High.to_numpy(float)
    lows=[j for j in range(2,len(q)-2) if l[j]<min(l[j-2],l[j-1],l[j+1],l[j+2])]
    highs=[j for j in range(2,len(q)-2) if h[j]>max(h[j-2],h[j-1],h[j+1],h[j+2])]
    bar=x.iloc[i];p=x.iloc[i-1];r=f.iloc[i];width=bar.High-bar.Low
    pos=(bar.Close-bar.Low)/width if width>0 else np.nan
    wick=(min(bar.Open,bar.Close)-bar.Low)/width if width>0 else np.nan
    early=bool(np.isfinite(pos) and pos>=.5 and (wick>=.35 or (bar.Close>bar.Open and bar.Close>p.Close)))
    middle=bool(bar.Low>p.Low and bar.Close>max(p.Close,bar.Open))
    confirmed=bool(bar.Close>max(p.High,bar.Open) and np.isfinite(r.vr20) and r.vr20>=1.2 and pos>=.6)
    before=x.iloc[max(0,i-5):i];down=before.Volume[before.Close< x.Close.shift().reindex(before.index)]
    prior=x.Volume.iloc[max(0,i-25):max(0,i-5)]
    dry=float(down.mean()/prior.mean()) if len(down) and len(prior)==20 and prior.mean()>0 else np.nan
    return dict(early=early,middle=middle,confirmed=confirmed,higher_low=bool(l[lows[-1]]>l[lows[-2]]) if len(lows)>=2 else None,higher_high=bool(h[highs[-1]]>h[highs[-2]]) if len(highs)>=2 else None,last_low=float(l[lows[-1]]) if lows else np.nan,last_high=float(h[highs[-1]]) if highs else np.nan,last_low_date=q.index[lows[-1]] if lows else pd.NaT,last_high_date=q.index[highs[-1]] if highs else pd.NaT,down_volume_ratio=dry,rebound_volume_ratio=float(r.vr20),rs_recovery=bool(r.rs_recover5>0) if np.isfinite(r.get('rs_recover5',np.nan)) else None)

def process10_bounds(a,x,f,i,cap_kind,atr_min,strict):
    r=f.iloc[i];p=a['pivot'];cap=a['cap'];stop=a['stop'];atr=r.atr;lower=p;reasons=[]
    if cap_kind==V10_CAPS[1]:
        ma=x[f'SMA{a["ma"]}'].iloc[i];old=x[f'SMA{a["ma"]}'].iloc[i-5]
        if np.isfinite([ma,old]).all() and ma>old>0:
            lower=max(p,float(ma));cap=min(float(ma*1.02),a['cap']+a['formation_atr'])
        else:reasons.append('移動平均上向き未成立・不足')
    if strict:
        floor=[r.ma50,r.week30,r.week_cloud,r.day_cloud]
        if np.isfinite(floor).all():lower=max(lower,*floor)
        else:reasons.append('日足週足価格下限不足');lower=np.nan
    if not np.isfinite([lower,cap,stop,atr]).all() or min(stop,atr)<=0:return np.nan,np.nan,cap,reasons+['価格・ATR不足']
    lower=max(lower,stop+atr_min*atr);upper=min(cap,stop/.95)
    if upper<=lower:reasons.append('価格範囲矛盾')
    if cap<=lower:reasons.append('買値上限と下限の矛盾')
    if stop/.95<=lower:reasons.append('損失5%と下限の矛盾')
    return lower,upper,cap,reasons

def process10_open(lo,hi,stop,op,atr,atr_min):
    reasons=[]
    if not np.isfinite([lo,hi,stop,op,atr]).all() or min(stop,op,atr)<=0:return ['翌始値・価格材料不足']
    if op<=lo:reasons.append('翌始値下限未成立')
    if op>hi:reasons.append('翌始値上限超過')
    if op<=stop:reasons.append('翌始値Stop以下')
    if 1-stop/op>.05+1e-10:reasons.append('翌始値想定損失5%超')
    if (op-stop)/atr<atr_min-1e-10:reasons.append('翌始値ATR距離不足')
    return reasons

def process10_track(x,f,b,start,branches=V10_BRANCHES,proposal_fn=None,gate_fn=None):
    proposal_fn=proposal_fn or process10_proposal;gate_fn=gate_fn or process7_gates
    first=max(60,int(x.index.searchsorted(pd.Timestamp(start))));begin=max(60,first-20)
    active={};rows=[];events=[];current=[];formations=[]
    for i in range(begin,len(x)):
        dt=x.index[i];bar=x.iloc[i];r=f.iloc[i];proposal=proposal_fn(x,f,i);structure=None;g=None
        for q in branches:
            stage,cap_kind,atr_min,context=q;mode=v10_name(*q);strict=context==V10_CONTEXTS[1];a=active.get(q)
            if a is None:
                if proposal:
                    a=dict(proposal,setup_id=f'W10-{i}',pending=None,confirmed_i=None,touch_i=None,state='形成確定');active[q]=a
                    if i>=first:formations.append(dict(mode=mode,date=dt,setup_id=a['setup_id'],**{k:a[k] for k in ('pivot','support','anchor','stop','cap','ma')}))
                    if i>=first:events.append(dict(mode=mode,date=dt,setup_id=a['setup_id'],state='形成確定',reason='低出来高・上向き移動平均接近'))
                continue
            def note(state,reason):
                if a['state']!=state or a.get('reason')!=reason:
                    a.update(state=state,reason=reason)
                    if i>=first:events.append(dict(mode=mode,date=dt,setup_id=a['setup_id'],state=state,reason=reason))
            pending=a.pop('pending',None)
            if pending is not None:
                rr=rows[pending];why=process10_open(rr['lower'],rr['upper'],rr['stop'],float(bar.Open),rr['atr'],atr_min)
                rr.update(decision='仮想約定' if not why else '翌始値見送り',open_reasons='／'.join(why),open_date=dt,open=float(bar.Open))
                if not why:
                    note('仮想約定','前日確定条件＋翌始値成立');active.pop(q);continue
                note('再待機','／'.join(why))
            if bar.Low<=a['stop'] or bar.Close<a['support']:
                note('監視終了・支持割れ','元の支持線またはStopを割った');active.pop(q);continue
            if i-a['born']>a['life']:
                note('監視終了・期限','形成から15営業日（延長なし）');active.pop(q);continue
            if structure is None:structure=process10_structure(x,f,i)
            lo,hi,cap,geometry=process10_bounds(a,x,f,i,cap_kind,atr_min,strict)
            if structure['confirmed'] and a['confirmed_i'] is None:
                a['confirmed_i']=i
                if stage==V10_STAGES[3]:note('再接近待ち','確定反発済み・適正範囲に戻るまで待つ')
            if stage==V10_STAGES[3] and a['confirmed_i'] is not None and i>a['confirmed_i']:
                if not geometry and np.isfinite(r.vr20) and 0<r.vr20<=.8 and lo<=bar.Low<=hi and bar.Close>=a['support']:
                    a['touch_i']=i;note('再接近成立','元の支持維持・低出来高で価格帯へ戻る')
            trigger=structure[('early','middle','confirmed')[V10_STAGES.index(stage)]] if stage!=V10_STAGES[3] else bool(a['touch_i'] is not None and i>a['touch_i'] and structure['middle'] and r.vr20>=1.0)
            if not trigger:
                if a['state']=='形成確定':note('反発待ち','選択した反発条件を待つ')
                continue
            if g is None:g=gate_fn(x,f,b,i)
            failures=[k+('不足' if g.get(k) is None else '未成立') for k in V7_STRICT if g.get(k) is not True] if strict else []
            price=[]
            if np.isfinite(lo) and bar.Close<=lo:price.append('確認日下限未成立')
            # Upper breach at close is observed, not fatal: next open must be in frozen range.
            upper_breach=bool(np.isfinite(hi) and bar.Close>hi)
            reasons=geometry+failures+price+(['翌日が期限外'] if i-a['born']>=a['life'] else [])
            z=dict(mode=mode,stage=stage,cap_kind=cap_kind,atr_min=atr_min,context=context,strict=strict,setup_id=a['setup_id'],formed=x.index[a['born']],date=dt,i=i,pivot=a['pivot'],support=a['support'],anchor=a['anchor'],stop=a['stop'],original_cap=a['cap'],cap=cap,lower=lo,upper=hi,atr=float(r.atr),close=float(bar.Close),decision='確認日見送り' if reasons else '翌始値待ち',close_reasons='／'.join(reasons),open_reasons='',upper_breach=upper_breach,open_date=pd.NaT,open=np.nan,**structure)
            z.update({k:r.get(k,np.nan) for k in V8_FEATURES});z.update({'gate_'+k:g.get(k) for k in g})
            if i>=first:
                rows.append(z)
                if not reasons:a['pending']=len(rows)-1
            # Warm-up setup may survive into analysis, but no pre-period purchase simulated.
            note('確認成立・再待機' if reasons else '翌始値待ち','／'.join(reasons) if reasons else '終値上限超過・翌始値のみ判定' if upper_breach else '反発確認・翌始値判定')
        if i==len(x)-1:
            for q in branches:
                a=active.get(q);mode=v10_name(*q)
                if a is None:current.append(dict(mode=mode,state='形成待ち',reason='新しい押し目を待つ'));continue
                lo,hi,cap,why=process10_bounds(a,x,f,i,q[1],q[2],q[3]==V10_CONTEXTS[1]);current.append(dict(mode=mode,setup_id=a['setup_id'],state=a['state'],reason=a.get('reason',''),formed=x.index[a['born']],pivot=a['pivot'],stop=a['stop'],cap=cap,lower=lo,upper=hi,geometry='／'.join(why),remaining=max(0,a['life']-(i-a['born']))))
    return pd.DataFrame(rows),pd.DataFrame(events),pd.DataFrame(current),pd.DataFrame(formations)

def process10_legacy(x,f,b,legacy):
    """Preserve A/I source GO and its price geometry; add strict context separately."""
    rows=[];cache={}
    for z in legacy[legacy.signal=='GO'].to_dict('records'):
        i=int(z['i']);r=f.iloc[i];stop=z['stop'];atr=r.atr
        if i not in cache:cache[i]=(process7_gates(x,f,b,i),process10_structure(x,f,i))
        g,structure=cache[i]
        for a in V10_ATRS:
            for e in ('旧条件のみ','厳選環境追加'):
                strict=e=='厳選環境追加';lo=max(z['pivot'],z['lower'],stop+a*atr);hi=min(z['cap'],stop/.95);reasons=[]
                if strict:
                    floor=[r.ma50,r.week30,r.week_cloud,r.day_cloud]
                    if np.isfinite(floor).all():lo=max(lo,*floor)
                    else:reasons.append('日足週足価格下限不足')
                    reasons.extend(k+('不足' if g.get(k) is None else '未成立') for k in V7_STRICT if g.get(k) is not True)
                if not np.isfinite([lo,hi,stop,atr,z['lower'],z['pivot'],z['cap']]).all() or min(stop,atr)<=0:reasons.append('価格・ATR不足')
                elif hi<=lo:reasons.append('価格範囲矛盾')
                op=float(x.Open.iloc[i+1]) if i+1<len(x) else np.nan;opwhy=process10_open(lo,hi,stop,op,atr,a) if np.isfinite(op) else []
                if strict and x.Close.iloc[i]<=lo:reasons.append('確認日下限未成立')
                decision='確認日見送り' if reasons else '翌始値待ち' if not np.isfinite(op) else '翌始値見送り' if opwhy else '仮想約定'
                row=dict(mode=v10_old_name(z['mode'],a,e),stage=z['mode'],cap_kind='旧上限',atr_min=a,context=e,strict=strict,setup_id=f'old-{i}',date=x.index[i],i=i,pivot=z['pivot'],support=z['pivot'],anchor=stop/.985,stop=stop,original_cap=z['cap'],cap=z['cap'],lower=lo,upper=hi,atr=atr,close=x.Close.iloc[i],decision=decision,close_reasons='／'.join(reasons),open_reasons='／'.join(opwhy),upper_breach=bool(x.Close.iloc[i]>hi),open_date=x.index[i+1] if i+1<len(x) else pd.NaT,open=op,**structure)
                row.update({k:r.get(k,np.nan) for k in V8_FEATURES});row.update({'gate_'+k:g.get(k) for k in g});rows.append(row)
    return pd.DataFrame(rows)

def process10_evaluate(x,f,audit,split,cost=10.,adverse=3.):
    rows=[];sel=[]
    for z in audit.to_dict('records'):
        a=process8_outcome(x,f,int(z['i']),z['stop'],cost,adverse);z.update(a)
        z['period']='後半' if z['date']>=pd.Timestamp(split) else '境界またぎ' if a.get('evaluated') and a['exit_date']>=pd.Timestamp(split) else '前半'
        z['stop_atr']=(a['entry']-z['stop'])/z['atr'] if np.isfinite([a['entry'],z['stop'],z['atr']]).all() and z['atr']>0 else np.nan
        rows.append(z)
    audit=pd.DataFrame(rows)
    if len(audit):
        for _,g in audit[audit.decision.eq('仮想約定')&audit.evaluated.eq(True)].groupby('mode'):
            last=-1
            for z in g.sort_values('i').to_dict('records'):
                if z['i']<last:continue
                last=z['i']+20;z.update(process9_earn_exit(x,f,z,cost));sel.append(z)
    return audit,pd.DataFrame(sel)

def process10_recovery(x,f,b,z,window,cost=10.,adverse=3.,gate_fn=None):
    """Separate recovery window, one reentry at most. Observation can be censored.
    No future price is used to trigger reentry. New holding period is 20 sessions.
    """
    gate_fn=gate_fn or process7_gates
    exit_dt=z.get('stop_exit_date',pd.NaT)
    if not str(z.get('stop_exit_reason','')).startswith('Stop') or pd.isna(exit_dt):return None
    exit_i=x.index.get_loc(exit_dt);end=min(exit_i+window,len(x)-1);p=z['pivot'];cap=z['cap'];oldstop=z['stop'];entry=z['entry']
    after=x.iloc[exit_i+1:end+1];hits=np.flatnonzero(after.Close.to_numpy()>=entry)
    row=dict(signal_date=z['date'],mode=z['mode'],stop_date=exit_dt,entry=entry,stop=oldstop,window=window,observed=len(after),recovery_days=int(hits[0]+1) if len(hits) else np.nan,recovered=bool(len(hits)),status='監視期限終了' if len(after)==window else '監視中・期間不足',new_low_date=pd.NaT,confirm_date=pd.NaT,reentry_date=pd.NaT,reentry_return_pct=np.nan,combined_return_pct=np.nan,reason='新しい切上げ安値・反発待ち')
    prevlow=None;candidate=None;pending=None
    for t in range(exit_i+1,end+1):
        bar=x.iloc[t];r=f.iloc[t]
        if pending is not None:
            si,lo,hi,stop,atr,ld,cd=pending;pending=None
            why=process10_open(lo,hi,stop,float(bar.Open),atr,0.)
            if not why:
                o=process8_outcome(x,f,si,stop,cost,adverse,h=20)
                row.update(status='再購入・評価済み' if o['evaluated'] else '再購入・評価期間不足',reason='厳選環境・始値成立',new_low_date=ld,confirm_date=cd,reentry_date=x.index[t],reentry_stop=stop,reentry_entry=float(bar.Open),reentry_return_pct=o.get('stop_return_pct',np.nan))
                if o['evaluated']:row['combined_return_pct']=100*((1+z['stop_return_pct']/100)*(1+o['stop_return_pct']/100)-1)
                return row
            row['reason']='／'.join(why)
        if candidate is not None and bar.Low<candidate[0]:candidate=None
        k=t-2
        if k>exit_i and k>=2:
            lows=x.Low.iloc[k-2:k+3].to_numpy();low=lows[2]
            if low<min(lows[0],lows[1],lows[3],lows[4]):
                vr=f.vr20.iloc[k]
                if prevlow is not None and low>prevlow and np.isfinite(vr) and 0<vr<=.8 and low*.995>oldstop:
                    candidate=(float(low),t,x.index[k]);row.update(new_low_date=x.index[k],confirm_date=x.index[t],reason='新しい切上げ安値確定・反発待ち')
                prevlow=low
        if candidate is None or t<=candidate[1] or t>=exit_i+window:continue
        if not (bar.Close>max(bar.Open,x.High.iloc[t-1],p) and r.vr20>=1.2):continue
        g=gate_fn(x,f,b,t);fails=[k+('不足' if g.get(k) is None else '未成立') for k in V7_STRICT if g.get(k) is not True]
        floor=[r.ma50,r.week30,r.week_cloud,r.day_cloud];new=candidate[0]*.995
        if not np.isfinite([*floor,r.atr,p,cap,new]).all() or r.atr<=0:row['reason']='価格材料不足';continue
        lo=max(p,new,*floor);hi=min(cap,new/.95)
        if hi<=lo:fails.append('価格範囲矛盾')
        if bar.Close<=lo:fails.append('確認日下限未成立')
        if fails:row['reason']='／'.join(fails);continue
        pending=(t,lo,hi,new,r.atr,candidate[2],x.index[candidate[1]]);row['reason']='翌始値待ち'
    return row


def process10_run(x,b,vol,sector,start,split,cost=10.,adverse=3.,earnings=None,ticker=''):
    f=process8_features(x,b,vol,sector,earnings,ticker)
    a,events,cur,formations=process10_track(x,f,b,start)
    legacy,_=process6_legacy(x,b,f,start)
    a=pd.concat([a,process10_legacy(x,f,b,legacy)],ignore_index=True)
    a,sel=process10_evaluate(x,f,a,split,cost,adverse)
    rec=[];positions=[]
    if len(sel):
        # Identical initial price geometry across modes is one recovery experiment.
        eligible=sel[(sel.strict.eq(True))&sel.stop_exit_reason.str.startswith('Stop')].drop_duplicates(['i','entry','stop','pivot','cap'])
        for z in eligible.to_dict('records'):
            for w in (20,40):
                y=process10_recovery(x,f,b,z,w,cost,adverse)
                if y:rec.append(y)
        # Same initial date/stop, one trial-size comparison, not summed across strategies.
        def addgate(x,f,b,i,*args):
            gg=process7_gates(x,f,b,i);ok=all(gg.get(k) is True for k in V7_STRICT);return {k:ok for k in PROCESS_CORE+PROCESS_EXTRA}
        for z in sel[sel.strict.eq(True)].drop_duplicates(['i','entry','stop']).to_dict('records'):
            for style in ('一括固定','試し玉固定','試し玉＋Stop引上げ'):
                val,_=process6_position(x,f,b,int(z['i']),z['stop'],cost,style,gate_fn=addgate)
                if val is not None:positions.append(dict(mode=z['mode'],date=z['date'],style=style,**val))
    return dict(f=f,audit=a,selected=sel,events=events,current=cur,formations=formations,recovery=pd.DataFrame(rec),positions=pd.DataFrame(positions))


def process10_tables(store):
    tb={}
    for k in ('audit','selected','events','current','formations','recovery','positions'):
        tb[k]=pd.concat([r[k].assign(銘柄=t) for t,r in store.items() if len(r[k])],ignore_index=True) if any(len(r[k]) for r in store.values()) else pd.DataFrame()
    a=tb['audit'];s=tb['selected'];summary=[];period=[];reason=[];miss=[];features=[];unique=pd.DataFrame();pairs=[]
    def group_mode(q,m):return q[q['mode']==m] if len(q) else q
    def stats(q):
        n=len(q);return {'件数':n,'20日平均%':q.return_pct.mean() if n else np.nan,'Stop平均%':q.stop_return_pct.mean() if n else np.nan,'Stop最悪%':q.stop_return_pct.min() if n else np.nan,'Stop利益割合%':100*q.stop_return_pct.gt(0).mean() if n else np.nan,'5日逆行率%':100*q.early_bad.astype(float).mean() if n else np.nan,'5日1ATR逆行率%':100*q.atr_adverse.dropna().astype(float).mean() if n else np.nan,'Stop距離ATR':q.stop_atr.mean() if n else np.nan,'窓開けStop数':int(q.stop_gap.eq(True).sum()) if n else 0}
    for m in V10_MODES:
        g=group_mode(a,m);q=group_mode(s,m);summary.append(dict(方式=m,確認回数=len(g),候補数=g[['銘柄','setup_id']].drop_duplicates().shape[0] if len(g) else 0,始値成立=int(g.decision.eq('仮想約定').sum()) if len(g) else 0,**stats(q)))
        for p in ('前半','後半','境界またぎ'):
            period.append(dict(方式=m,期間=p,**stats(q[q.period==p] if len(q) else q)))
        if not len(g):continue
        for col in ('close_reasons','open_reasons'):
            z=g[g.decision.ne('仮想約定')].copy()
            if col=='open_reasons':z=z[z.decision.eq('翌始値見送り')]
            z=z.assign(理由=z[col].str.split('／')).explode('理由');z=z[z.理由.ne('')]
            for k,v in z.groupby('理由'):reason.append(dict(方式=m,時点=col,理由=k,件数=len(v)))
        # First confirmation per setup to avoid repeated daily weighting. Not an executable strategy.
        z=g.sort_values('i').drop_duplicates(['銘柄','setup_id']);z=z[z.decision.isin(['確認日見送り','翌始値見送り']) & z.evaluated.eq(True)]
        if len(z):
            later=g[g.decision.eq('仮想約定')].groupby(['銘柄','setup_id']).i.min().rename('later_i')
            z=z.join(later,on=['銘柄','setup_id']);delay=z.later_i-z.i;valid=delay.gt(0)
            miss.append(dict(方式=m,初回見送り評価=len(z),**{'仮想20日平均%':z.return_pct.mean(),'上昇数':int(z.return_pct.gt(0).sum()),'下落数':int(z.return_pct.lt(0).sum()),'5日逆行率%':100*z.early_bad.astype(float).mean(),'最大上昇平均%':z.mfe_pct.mean(),'最大下落平均%':z.mae_pct.mean(),'後日始値成立数':int(valid.sum()),'後日成立まで平均営業日':delay[valid].mean()}))
    if len(s):
        # Describe unique ticker/signal day, avoid arbitrarily choosing one Stop outcome across differing geometry.
        unique=s.sort_values(['銘柄','date','mode']).groupby(['銘柄','date'],as_index=False).agg(方式数=('mode','nunique'),entry=('entry','first'),return_pct=('return_pct','first'),early_bad=('early_bad','first'),Stop最小損益=('stop_return_pct','min'),Stop最大損益=('stop_return_pct','max'),higher_low=('higher_low','first'),higher_high=('higher_high','first'),rs_recovery=('rs_recovery','first'),down_volume_ratio=('down_volume_ratio','first'),rebound_volume_ratio=('rebound_volume_ratio','first'),market_up=('market_up','first'),sector_up=('sector_up','first'))
        unique['dry_down']=unique.down_volume_ratio.le(.8).where(unique.down_volume_ratio.notna());unique['strong_rebound_volume']=unique.rebound_volume_ratio.ge(1.2).where(unique.rebound_volume_ratio.notna())
        for k in ('higher_low','higher_high','rs_recovery','market_up','sector_up','dry_down','strong_rebound_volume'):
            for label,mask in [('成立',unique[k].eq(True)),('未成立',unique[k].eq(False)),('不足',unique[k].isna())]:
                v=unique[mask];features.append(dict(判断材料=k,区分=label,件数=len(v),**{'20日平均%':v.return_pct.mean(),'5日逆行率%':100*v.early_bad.astype(float).mean() if len(v) else np.nan,'Stop最小損益平均%':v.Stop最小損益.mean()}))
    # Match fixed and MA-linked branch on ticker and signal date. May differ in setup and entry eligibility.
    if len(a):
        for stage in V10_STAGES:
            for atr in V10_ATRS:
                for context in V10_CONTEXTS:
                    m1=v10_name(stage,V10_CAPS[0],atr,context);m2=v10_name(stage,V10_CAPS[1],atr,context)
                    u=a[(a['mode']==m1)&a.decision.eq('仮想約定')&a.evaluated.eq(True)];v=a[(a['mode']==m2)&a.decision.eq('仮想約定')&a.evaluated.eq(True)]
                    if not len(u) and not len(v):continue
                    uu=u.drop_duplicates(['銘柄','date']);vv=v.drop_duplicates(['銘柄','date']);match=uu.merge(vv,on=['銘柄','date'],suffixes=('_f','_d'));pairs.append(dict(反発=stage,ATR=atr,環境=context,固定評価=len(uu),連動評価=len(vv),共通日=len(match),**{'固定のみ':len(uu)-len(match),'連動のみ':len(vv)-len(match),'共通固定Stop平均%':match.stop_return_pct_f.mean(),'共通連動Stop平均%':match.stop_return_pct_d.mean()}))
    tb.update(summary=pd.DataFrame(summary),period=pd.DataFrame(period),reasons=pd.DataFrame(reason),missed=pd.DataFrame(miss),unique=unique,features=pd.DataFrame(features),paired=pd.DataFrame(pairs))
    if len(tb['recovery']):tb['recovery_summary']=tb['recovery'].groupby(['window','status'],as_index=False).agg(件数=('status','size'),買値回復数=('recovered','sum'),再購入平均=('reentry_return_pct','mean'),合算平均=('combined_return_pct','mean'))
    else:tb['recovery_summary']=pd.DataFrame()
    if len(s):
        ss=s.assign(earn_matched=s.stop_return_pct.where(s.earn_return_pct.notna()));tb['earnings']=ss.groupby(['mode','earn_action'],as_index=False).agg(件数=('mode','size'),比較可能=('earn_return_pct','count'),通常Stop平均=('earn_matched','mean'),決算対応平均=('earn_return_pct','mean'))
    else:tb['earnings']=pd.DataFrame()
    return tb


def process10_report(tb,store,errors):
    def show(k,nonempty=False):
        q=tb[k]
        if nonempty and len(q):q=q[q.確認回数>0]
        return q.round(3).to_string(index=False,na_rep='不足') if len(q) else '評価材料なし'
    a=tb['audit'];z=tb['summary'];base=z[(z.方式.str.contains('0ATR／',regex=False)) & z.方式.str.endswith('厳選環境')]
    parts=['【先人5人・v10.0 反発段階・購入位置比較】','対象：'+','.join(store),'取得エラー：'+'／'.join(errors),'【厳選・ATR追加なし】',base.round(3).to_string(index=False,na_rep='不足'),'【全方式比較】',show('summary',True),'【固定と連動・同日比較】',show('paired'),'【見送り後の仮想成績】',show('missed'),'【厳選・ATR追加なしの見送り理由】',tb['reasons'][tb['reasons'].方式.isin(base.方式)].to_string(index=False) if len(tb['reasons']) else '材料なし','【重複整理・購入前特徴】',show('features'),'【Stop後20/40日監視】',show('recovery_summary'),'【決算対応】',show('earnings')]
    if len(tb['unique']):parts+=['【重複整理事例・最大30件】',tb['unique'].head(30).round(3).to_string(index=False,na_rep='不足')]
    parts+=['W10は移動平均押し目に限定。旧A/Iは5%制限を共通に旧条件のみと厳選追加を比較。VCP・Spring・フラットは旧版で検証。反発段階は独立条件で同日成立し得る。固定Stop、連動上限は形成時上限＋1ATRを超えない。監視期限15日、終値で確認し翌始値だけで約定判断。日足終値による市場・業種確認は前日情報。見送りは翌始値仮想20日保有、実行可能性・Stopとは別。候補は重複し得る。再購入は別の20日保有で当初の20日窓を越えることがある。実約定・税為替・滑り・口座全体運用なし。決算予定不足は安全と判定しない。']
    return '\n'.join(parts)


def process10_app(st):
    st.title('先人5人統合研究 v10.0｜反発段階・購入位置の精度検証')
    st.caption('W10 移動平均押し目を重点比較。旧A/IのStopを固定してATR選別を独立評価。VCP等は旧版メニューで利用可能。')
    with st.sidebar:
        names=st.text_input('米国株（最大8銘柄、カンマ区切り）','WMT',key='v10_tickers')
        asof=st.date_input('分析日（確定日足）',date.today()-timedelta(days=1),max_value=date.today(),key='v10_asof')
        years=st.selectbox('過去検証年数',[3,5,8],index=1,key='v10_years');hold=st.selectbox('後半比較年数',[1,2],index=1,key='v10_hold')
        bench=st.text_input('市場指数','^GSPC',key='v10_b').strip().upper();vb=st.text_input('市場出来高代理','SPY',key='v10_v').strip().upper()
        mapping=st.text_input('業種ETF指定・修正（例 WMT:XLP,NVDA:XLK）','',key='v10_map')
        cost=st.number_input('片道コスト bp',0.,100.,10.,key='v10_cost');adverse=st.number_input('5日逆行基準%',.1,20.,3.,key='v10_adv')
        calendar=st.file_uploader('決算予定の公表日付きCSV（任意）',type=['csv'],key='v10_earn')
    st.info('全方式の想定損失5%以内（費用・窓開け除く）。厳選環境では週足・日足・市場・業種・需給条件を維持。研究用の仮想約定です。')
    if st.button('v10.0 反発段階・購入位置を検証',type='primary'):
        try:
            tickers=list(dict.fromkeys(t.strip().upper() for t in names.split(',') if t.strip()))
            if not 1<=len(tickers)<=8 or any('.' in t or '^' in t or t.endswith('-USD') for t in tickers):raise ValueError('米国株を1〜8銘柄指定してください。')
            smap=V7_SECTORS.copy()
            for pair in mapping.split(','):
                if not pair.strip():continue
                t,etf=map(lambda a:a.strip().upper(),pair.split(':',1))
                if etf not in V7_ETFS:raise ValueError('業種はXLシリーズ11 ETFを指定してください。')
                smap[t]=etf
            if not bench or not vb:raise ValueError('市場指数と出来高代理を指定してください。')
            start=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();split=(pd.Timestamp(asof)-pd.DateOffset(years=hold)).date();fetch=start-timedelta(days=850);end=asof+timedelta(days=1)
            raw=pd.read_csv(calendar) if calendar is not None else None;cache={};store={};errors=[];prices={}
            def get(t):
                if t not in cache:cache[t]=download_data(t,start=fetch,end=end).loc[:pd.Timestamp(asof)]
                return cache[t]
            b=get(bench);vol=get(vb)
            for t in tickers:
                try:
                    with st.spinner(t+'：反発段階・独立監視・ATR比較を計算中'):
                        x=prepare_indicators(get(t));etf=smap.get(t);sector=None
                        if etf:
                            try:sector=get(etf)
                            except Exception as exc:errors.append(t+' 業種不足：'+str(exc))
                        if len(x)<61 or x.index[-1]<pd.Timestamp(start):raise ValueError('日足不足')
                        store[t]=process10_run(x,b,vol,sector,start,split,cost,adverse,raw,t);prices[t]=x
                except Exception as exc:errors.append(t+'：'+str(exc))
            st.session_state['v10_results']=(store,prices,errors,start,asof,cost,adverse)
        except Exception as exc:st.error(str(exc));return
    if 'v10_results' not in st.session_state:return
    store,prices,errors,start,asof,cost,adverse=st.session_state['v10_results']
    for err in errors:st.warning(err)
    if not store:return
    tb=process10_tables(store);st.caption(f'実行済み {start}〜{asof}／{len(store)}銘柄・片道{cost}bp・逆行{adverse}%／設定変更後は再実行')
    st.subheader('① 反発段階・購入可能価格の比較')
    st.caption('確認回数は同じ形成で複数回の場合あり。候補数は銘柄・形成ID別。評価取引は各方式・各銘柄で20日重複除外。利益割合はStop適用後。')
    context=st.radio('表示範囲',['厳選環境','形状のみ・研究','全方式'],horizontal=True,key='v10_context');q=tb['summary']
    if context!='全方式':q=q[q.方式.str.endswith(context)]
    st.dataframe(q.round(3),hide_index=True,use_container_width=True)
    st.subheader('② 固定上限と移動平均線連動');st.dataframe(tb['paired'].round(3),hide_index=True)
    st.caption('連動上限=min(現在の移動平均線×1.02,形成時の上限＋形成時ATR)。Stopは固定。両方式の同日比較は重複あり。')
    with st.expander('旧A/I・ATR選別／期間別成績'):
        st.dataframe(tb['summary'][~tb['summary'].方式.str.startswith('W10')].round(3),hide_index=True);st.dataframe(tb['period'].round(3),hide_index=True)
    t=st.selectbox('詳細銘柄',list(store),key='v10_detail');r=store[t];x=prices[t];f=r['f'];now=f.iloc[-1]
    st.subheader('③ 現在の監視状況')
    st.write(f'{x.index[-1].date()} 終値 {fmt(x.Close.iloc[-1])}／週足 {now.stage6}／ATR {fmt(now.atr)}／市場 {fmt(now.market_up)}／業種 {fmt(now.sector_up)}')
    st.dataframe(r['current'].round(3),hide_index=True)
    mode=st.selectbox('チャート・判断履歴の方式',list(r['current']['mode']),key='v10_mode')
    import plotly.graph_objects as go
    q=x.tail(150);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
    for k,col in [('SMA20','#d97706'),('SMA50','#2563eb'),('SMA200','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=k,line=dict(color=col))
    cur=r['current'][r['current']['mode']==mode].iloc[0]
    for k,col in [('pivot','#2563eb'),('stop','#15803d'),('upper','#dc2626'),('lower','#64748b')]:
        v=cur.get(k,np.nan)
        if np.isfinite(v):fig.add_scatter(x=q.index,y=[v]*len(q),name=k,line=dict(color=col,dash='dot'))
    ev=r['events'];ev=ev[ev['mode']==mode] if len(ev) else ev
    if len(ev):
        marks=ev[(ev.date>=q.index[0]) & ev.state.isin(['形成確定','翌始値待ち','仮想約定','再接近成立'])];fig.add_scatter(x=marks.date,y=x.Close.reindex(marks.date).to_numpy(),mode='markers',text=marks.state,marker=dict(size=9,color='#d97706'),name='判断変更')
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=510,xaxis_rangeslider_visible=False,margin=dict(l=20,r=20,t=45,b=45),legend=dict(orientation='h'),title='現在の価格水準（過去の判定線ではない）');st.plotly_chart(fig,use_container_width=True)
    st.dataframe(ev.tail(30),hide_index=True)
    st.subheader('④ 見送り理由・事後評価');st.caption('理由は複数記録。件数の合計は候補数を超え得ます。事後評価は初回確認を翌始値で仮に購入した場合。');st.dataframe(tb['reasons'],hide_index=True);st.dataframe(tb['missed'].round(3),hide_index=True)
    st.subheader('⑤ 成功・失敗事例の重複整理');st.caption('銘柄・判断日を1件に整理。異なるStopの損益は最小〜最大を表示。因果関係は証明しない。');st.dataframe(tb['features'].round(3),hide_index=True);st.dataframe(tb['unique'].round(3),hide_index=True)
    st.subheader('⑥ Stop後20/40日・再購入監視');st.dataframe(tb['recovery_summary'].round(3),hide_index=True);st.dataframe(tb['recovery'].round(3),hide_index=True)
    st.subheader('⑦ 決算前手仕舞い・試し玉（参考）');st.dataframe(tb['earnings'].round(3),hide_index=True);st.dataframe(tb['positions'].round(3),hide_index=True)
    st.caption('決算予定CSVは公表翌日以降に利用。予定不足は不明。決算3暦日前を目安とした次始値退出は休場などで遅れる可能性。再購入と決算対応・試し玉は独立研究で、口座全体の運用ではありません。')
    report=process10_report(tb,store,errors);st.subheader('相談用レポート');st.code(report,language=None);st.download_button('v10相談レポート保存',report,'v10_report.txt')
    for k,q in tb.items():st.download_button('全銘柄 '+k+' CSV',q.to_csv(index=False).encode('utf-8-sig'),'v10_'+k+'.csv',key='v10dl_'+k)


def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・反発段階・購入位置研究 v10.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['反発段階・購入位置研究 v10.0','騙し回避・適正Stop研究 v9.0','売買過程追跡 v8.0','売買過程追跡 v7.0','売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if 'v10.0' in choice:process10_app(st)
    elif 'v9.0' in choice:process9_app(st)
    elif 'v8.0' in choice:process8_app(st)
    elif 'v7.0' in choice:process7_app(st)
    elif 'v6.0' in choice:process6_app(st)
    elif 'v5.0' in choice:five_app(st)
    elif 'v4.0' in choice:masters_app(st)
    else:legacy_app()


# v11: common formation cohorts, context transition and recovery research.
V11_STATES=('下落継続','下落鈍化','回復初期','上昇定着','上昇鈍化','移行・不明','不足')
V11_CONTEXTS=('従来厳選','市場のみ参考','業種のみ参考','市場業種参考','回復許容','従来厳選＋RS回復')
V11_BRANCHES=tuple((s,c,a,e) for s in V10_STAGES[:2] for c in V10_CAPS for a in (0.,1.5) for e in V11_CONTEXTS)
V11_MODES=tuple('W11／%s／%s／%gATR／%s'%q for q in V11_BRANCHES)
V11_CORE=tuple(k for k in V7_STRICT if k not in ('市場上昇','業種上昇'))


def process11_regime(raw,b=None):
    """Price/volume proxies only. No forward fill; explicit unknown states."""
    c=raw.Close.astype(float);m20=c.rolling(20).mean();m50=c.rolling(50).mean();m200=c.rolling(200).mean()
    r5=c.pct_change(5,fill_method=None)*100;r20=c.pct_change(20,fill_method=None)*100;acc=r5-r5.shift(5)
    slope=m50.pct_change(5,fill_method=None)*100
    known=pd.concat([c,m20,m50,m200,r5,r20,acc,slope],axis=1).notna().all(axis=1)
    up=(c>m50)&(c>m200)&(r20>0)&(slope>0)
    slow=up&(r5<0)&(acc<0);recover=(~up)&(c>m20)&(r5>0)&(acc>0)
    down=(c<m50)&(r20<0)&(r5<0)&(acc<=0)
    ease=(~up)&(~recover)&(r20<0)&(acc>0)
    state=pd.Series(np.select([~known,slow,up,recover,down,ease],['不足','上昇鈍化','上昇定着','回復初期','下落継続','下落鈍化'],default='移行・不明'),index=c.index)
    cmf=prepare_indicators(raw).CMF
    out=pd.DataFrame(dict(close=c,ma20=m20,ma50=m50,ma200=m200,ret5=r5,ret20=r20,acc5=acc,ma50_slope=slope,cmf=cmf,cmf_change5=cmf-cmf.shift(5),state=state))
    if b is not None:out=out.join(process11_rs(raw,b).add_prefix('rs_'))
    return out


def process11_rs(x,b):
    aligned=pd.concat([x.Close.rename('stock'),b.Close.rename('bench')],axis=1,join='inner').dropna();aligned=aligned[(aligned.stock>0)&(aligned.bench>0)]
    r=aligned.stock/aligned.bench;m10=r.rolling(10).mean();m50=r.rolling(50).mean();s=m10.pct_change(5,fill_method=None)*100;ret5=r.pct_change(5,fill_method=None)*100
    known=pd.concat([r,m10,m50,s,ret5],axis=1).notna().all(axis=1)
    strong=(r>=m10)&(m10>=m50)&(s>0);recovery=(r>=m10)&(s>0)&(ret5>0)&(~strong)
    state=np.select([~known,strong,recovery,(r<m10)&(s<0)],['不足','強さ定着','回復初期','弱化'],default='移行・不明')
    return pd.DataFrame(dict(line=r,ma10=m10,ma50=m50,slope10_5=s,ret5=ret5,ret20=r.pct_change(20,fill_method=None)*100,state=state),index=r.index).reindex(x.index)


def process11_sectors(sectors,b):
    panels={k:process11_regime(v,b) for k,v in sectors.items() if v is not None and len(v)}
    if not panels:return panels,pd.DataFrame([dict(ETF=k,状態='不足',比較可能数=0) for k in V7_ETFS]),pd.DataFrame()
    wide=pd.concat({k:v.rs_ret20 for k,v in panels.items()},axis=1).reindex(columns=V7_ETFS)
    ranks=wide.rank(axis=1,ascending=False,method='min');coverage=wide.notna().sum(axis=1)
    rows=[]
    for k in V7_ETFS:
        q=panels.get(k)
        if q is None:rows.append(dict(ETF=k,状態='不足'));continue
        dt=b.index[-1];r=q.reindex([dt]).iloc[0];rows.append({'ETF':k,'日付':dt,'状態':r.state if pd.notna(r.state) else '不足','5日%':r.ret5,'20日%':r.ret20,'RS20%':r.rs_ret20,'RS順位':ranks.reindex([dt])[k].iloc[0],'比較可能数':coverage.reindex([dt]).iloc[0],'CMF':r.cmf,'CMF変化5日':r.cmf_change5,'RS状態':r.rs_state})
    return panels,pd.DataFrame(rows),ranks


def process11_features(x,b,vol,sector,earnings=None,ticker=''):
    f=process8_features(x,b,vol,sector,earnings,ticker)
    market=process11_regime(b);f['market_state']=market.state.reindex(x.index).fillna('不足')
    f['sector_state']=process11_regime(sector).state.reindex(x.index).fillna('不足') if sector is not None and len(sector) else '不足'
    rs=process11_rs(x,b);return f.join(rs.add_prefix('v11_rs_'))


def process11_gates(g,r,context):
    out={k:g.get(k) for k in V11_CORE}
    if context not in ('市場のみ参考','市場業種参考'):
        v=g.get('市場上昇');s=r.get('market_state','不足')
        out['市場上昇・回復' if context=='回復許容' else '市場上昇']= (True if v is True or s=='回復初期' else None if v is None or s=='不足' else False) if context=='回復許容' else v
    if context not in ('業種のみ参考','市場業種参考'):
        v=g.get('業種上昇');s=r.get('sector_state','不足')
        out['業種上昇・回復' if context=='回復許容' else '業種上昇']= (True if v is True or s=='回復初期' else None if v is None or s=='不足' else False) if context=='回復許容' else v
    if context=='従来厳選＋RS回復':
        s=r.get('v11_rs_state','不足');out['RS移動平均回復']=None if pd.isna(s) or s=='不足' else bool(s in ('回復初期','強さ定着'))
    return out


def process11_track(x,f,b,start,branches=V11_BRANCHES,proposal_fn=None,gate_fn=None):
    """One canonical non-overlapping formation window regardless of branch fills.
    Every branch independently uses first eligible opening, no hindsight ranking.
    """
    proposal_fn=proposal_fn or process10_proposal;gate_fn=gate_fn or process7_gates
    first=max(60,int(x.index.searchsorted(pd.Timestamp(start))));a=None;done=set();pending={};rows=[];forms=[];events=[]
    for i in range(max(60,first-20),len(x)):
        dt=x.index[i];bar=x.iloc[i];r=f.iloc[i]
        if a is not None:
            for q,j in list(pending.items()):
                z=rows[j];why=process10_open(z['lower'],z['upper'],z['stop'],float(bar.Open),z['atr'],q[2]);z.update(decision='翌始値見送り' if why else '仮想約定',open_reasons='／'.join(why),open_date=dt,open=float(bar.Open));del pending[q]
                if not why:done.add(q)
                events.append(dict(date=dt,setup_id=a['setup_id'],mode=z['mode'],state=z['decision'],reason=z['open_reasons']))
            if bar.Low<=a['stop'] or bar.Close<a['support'] or i-a['born']>a['life']:
                if i>=first:events.append(dict(date=dt,setup_id=a['setup_id'],mode='共通',state='監視終了',reason='支持割れ' if bar.Low<=a['stop'] or bar.Close<a['support'] else '期限'))
                a=None;done=set()
                continue
        if a is None:
            p=proposal_fn(x,f,i)
            if p:
                a=dict(p,setup_id=f'W11-{i}');done=set()
                if i>=first:forms.append(dict(date=dt,**a));events.append(dict(date=dt,setup_id=a['setup_id'],mode='共通',state='形成確定',reason='共通押し目'))
            continue
        if i<first:continue
        st=process10_structure(x,f,i)
        if not (st['early'] or st['middle']):continue
        g=gate_fn(x,f,b,i);bounds={}
        for q in branches:
            stage,cap_kind,amin,context=q
            if q in done or not st['early' if stage==V10_STAGES[0] else 'middle']:continue
            mode='W11／%s／%s／%gATR／%s'%q
            if (cap_kind,amin) not in bounds:bounds[cap_kind,amin]=process10_bounds(a,x,f,i,cap_kind,amin,True)
            lo,hi,cap,geom=bounds[cap_kind,amin];gg=process11_gates(g,r,context)
            reasons=geom+[k+('不足' if v is None else '未成立') for k,v in gg.items() if v is not True]
            if np.isfinite(lo) and bar.Close<=lo:reasons.append('確認日下限未成立')
            if i-a['born']>=a['life']:reasons.append('翌日が期限外')
            z=dict(mode=mode,stage=stage,cap_kind=cap_kind,atr_min=amin,context=context,strict=True,setup_id=a['setup_id'],formed=x.index[a['born']],date=dt,i=i,pivot=a['pivot'],support=a['support'],anchor=a['anchor'],stop=a['stop'],cap=cap,lower=lo,upper=hi,atr=float(r.atr),close=float(bar.Close),decision='確認日見送り' if reasons else '翌始値待ち',close_reasons='／'.join(reasons),open_reasons='',open_date=pd.NaT,open=np.nan,market_state=r.get('market_state','不足'),sector_state=r.get('sector_state','不足'),rs_state=r.get('v11_rs_state','不足'),**st)
            rows.append(z)
            if not reasons:pending[q]=len(rows)-1
    cur=pd.DataFrame([dict(mode='W11／%s／%s／%gATR／%s'%q,setup_id=a['setup_id'] if a else '',state='形成待ち' if a is None else '仮想約定済み' if q in done else '翌始値待ち' if q in pending else '反発・環境・価格待ち',**({k:rows[pending[q]][k] for k in ('lower','upper','stop','date')} if q in pending else {})) for q in branches])
    return pd.DataFrame(rows),pd.DataFrame(forms),pd.DataFrame(events),cur


def process11_recovery(x,f,b,z,window,style,cost=10.,adverse=3.,gate_fn=None):
    """Old vs new price geometry; identical higher-low and confirmation rules."""
    gate_fn=gate_fn or process7_gates;exit_i=x.index.get_loc(z['stop_exit_date']);end=min(exit_i+window,len(x)-1)
    r=dict(mode=z['mode'],signal_date=z['date'],stop_date=z['stop_exit_date'],window=window,style=style,observed=end-exit_i,status='監視期限終了' if end-exit_i==window else '監視中・期間不足',recovered=bool((x.Close.iloc[exit_i+1:end+1]>=z['entry']).any()),pivot_count=0,higher_low_count=0,dry_count=0,confirm_count=0,environment_count=0,range_count=0,open_count=0,reentry_return_pct=np.nan,combined_return_pct=np.nan,reason='新安値待ち')
    prev=None;candidate=None;pending=None;reasons={}
    def fail(k):reasons[k]=reasons.get(k,0)+1;r['reason']=k
    for t in range(exit_i+1,end+1):
        bar=x.iloc[t];fr=f.iloc[t]
        if pending is not None:
            si,lo,hi,stop,atr,p,cap,ld,cd=pending;pending=None;r['open_count']+=1
            why=process10_open(lo,hi,stop,float(bar.Open),atr,0.)
            if not why:
                o=process8_outcome(x,f,si,stop,cost,adverse);r.update(status='再購入・評価済み' if o['evaluated'] else '再購入・評価不足',reason='翌始値成立',reentry_date=x.index[t],reentry_entry=float(bar.Open),reentry_stop=stop,new_pivot=p,new_cap=cap,new_low_date=ld,confirm_date=cd,reentry_return_pct=o.get('stop_return_pct',np.nan))
                if o['evaluated']:r['combined_return_pct']=100*((1+z['stop_return_pct']/100)*(1+o['stop_return_pct']/100)-1)
                break
            for k in why:fail(k)
        if candidate is not None and bar.Low<candidate[0]:candidate=None;fail('新支持線割れ')
        k=t-2
        if k>exit_i and k>=2:
            lows=x.Low.iloc[k-2:k+3].to_numpy();low=lows[2]
            if low<min(lows[0],lows[1],lows[3],lows[4]):
                r['pivot_count']+=1;vr=f.vr20.iloc[k]
                if prev is not None and low>prev:
                    r['higher_low_count']+=1
                    if np.isfinite(vr) and 0<vr<=.8 and low*.995>z['stop']:
                        r['dry_count']+=1;candidate=(float(low),t,x.index[k],float(x.High.iloc[k:t+1].max()));r.update(new_low_date=x.index[k],confirm_date=x.index[t]);fail('再反発待ち')
                    else:fail('低出来高または新Stop未成立')
                else:fail('切上げ安値待ち')
                prev=low
        if candidate is None or t<=candidate[1] or t>=exit_i+window:continue
        # Confirmation rule independent of old/new cap; only geometry changes.
        if not (bar.Close>max(bar.Open,x.High.iloc[t-1]) and fr.vr20>=1.2):continue
        r['confirm_count']+=1;g=gate_fn(x,f,b,t);bad=[k for k in V7_STRICT if g.get(k) is not True]
        if bad:
            for k in bad:fail(k+'未成立・不足')
            continue
        r['environment_count']+=1;stop=candidate[0]*.995;p=z['pivot'] if style=='旧価格維持' else candidate[3];cap=z['cap'] if style=='旧価格維持' else p*1.02
        floor=[fr.ma50,fr.week30,fr.week_cloud,fr.day_cloud]
        if not np.isfinite([*floor,fr.atr,p,cap,stop]).all() or fr.atr<=0:fail('価格不足');continue
        lo=max(p,stop,*floor);hi=min(cap,stop/.95)
        if hi<=lo:fail('価格範囲矛盾');continue
        if bar.Close<=lo:fail('確認日下限未成立');continue
        r['range_count']+=1;pending=(t,lo,hi,stop,fr.atr,p,cap,candidate[2],x.index[candidate[1]]);r['reason']='翌始値待ち'
    r['failure_counts']='／'.join(f'{k}:{v}' for k,v in sorted(reasons.items()));return r


def process11_size(entry,stop,capital,risk_pct,cost):
    """Whole shares, cash cap, planned fee-inclusive loss budget (not a guarantee)."""
    if not np.isfinite([entry,stop,capital,risk_pct,cost]).all() or not 0<stop<entry or capital<=0 or risk_pct<=0:return 0,0.,0.
    fee=cost/10000;per=entry*(1+fee)-stop*(1-fee);n=int(min(capital/(entry*(1+fee)),capital*risk_pct/100/per));return n,n*entry*(1+fee),n*per


def process11_run(x,b,vol,sector,start,split,cost=10.,adverse=3.,earnings=None,ticker='',capital=10000.,risk_pct=1.):
    f=process11_features(x,b,vol,sector,earnings,ticker);a,forms,events,cur=process11_track(x,f,b,start)
    if len(a):a,sel=process10_evaluate(x,f,a,split,cost,adverse)
    else:sel=pd.DataFrame()
    rec=[]
    if len(sel):
        # Use predetermined strict context only, collapse exact initial geometry.
        eligible=sel[sel.context.eq('従来厳選')&sel.stop_exit_reason.str.startswith('Stop')].drop_duplicates(['i','entry','stop','pivot','cap'])
        for z in eligible.to_dict('records'):
            for w in (20,40):
                for style in ('旧価格維持','新支持線再計算'):rec.append(process11_recovery(x,f,b,z,w,style,cost,adverse))
        sizes=[process11_size(z.entry,z.stop,capital,risk_pct,cost) for z in sel.itertuples()]
        sel[['shares','invested_usd','planned_loss_usd']]=pd.DataFrame(sizes,index=sel.index)
        sel['modeled_pnl_usd']=sel.invested_usd*sel.stop_return_pct/100
        sel['account_return_pct']=100*sel.modeled_pnl_usd/capital
        sel['loss_budget_exceeded']=sel.modeled_pnl_usd<-(capital*risk_pct/100)
    return dict(f=f,audit=a,selected=sel,formations=forms,events=events,current=cur,recovery=pd.DataFrame(rec))


def process11_tables(store):
    tb={}
    for k in ('audit','selected','formations','events','current','recovery'):
        arr=[r[k].assign(銘柄=t) for t,r in store.items() if len(r[k])];tb[k]=pd.concat(arr,ignore_index=True) if arr else pd.DataFrame()
    a=tb['audit'];s=tb['selected'];summary=[];per=[];by_ticker=[];pairs=[];reason=[]
    def stats(q):
        n=len(q);return {'件数':n,'Stop平均%':q.stop_return_pct.mean() if n else np.nan,'Stop最悪%':q.stop_return_pct.min() if n else np.nan,'Stop利益割合%':100*q.stop_return_pct.gt(0).mean() if n else np.nan,'5日逆行率%':100*q.early_bad.astype(float).mean() if n else np.nan,'20日平均%':q.return_pct.mean() if n else np.nan,'資金損益平均%':q.account_return_pct.mean() if n else np.nan,'予算超過件数':int(q.loss_budget_exceeded.sum()) if n else 0,'株数0件':int(q.shares.eq(0).sum()) if n else 0,'決算比較可能':int(q.earn_return_pct.notna().sum()) if n else 0}
    def mode(q,m):return q[q['mode']==m] if len(q) else q
    for m in V11_MODES:
        g=mode(a,m);q=mode(s,m);summary.append(dict(方式=m,確認回数=len(g),共通形成中確認候補=g[['銘柄','setup_id']].drop_duplicates().shape[0] if len(g) else 0,始値成立=int(g.decision.eq('仮想約定').sum()) if len(g) else 0,**stats(q)))
        for p in ('前半','後半','境界またぎ'):per.append(dict(方式=m,期間=p,**stats(q[q.period==p] if len(q) else q)))
        for t in store:by_ticker.append(dict(方式=m,銘柄=t,**stats(q[q.銘柄==t] if len(q) else q)))
        if len(g):
            for col in ('close_reasons','open_reasons'):
                u=g[g.decision.ne('仮想約定')].copy();u=u.assign(理由=u[col].str.split('／')).explode('理由');u=u[u.理由.ne('')]
                for k,v in u.groupby('理由'):reason.append(dict(方式=m,時点=col,理由=k,件数=len(v)))
    # Common formation comparisons use all evaluated branch fills, prior to 20-day dedup.
    if len(a):
        e=a[a.decision.eq('仮想約定')&a.evaluated.eq(True)].drop_duplicates(['銘柄','setup_id','mode'])
        def compare(m1,m2,kind):
            u=mode(e,m1);v=mode(e,m2);j=u.merge(v,on=['銘柄','setup_id'],suffixes=('_a','_b'))
            pairs.append({'比較':kind,'基準':m1,'対照':m2,'基準評価':len(u),'対照評価':len(v),'共通押し目':len(j),'基準のみ':len(u)-len(j),'対照のみ':len(v)-len(j),'共通基準Stop平均%':j.stop_return_pct_a.mean() if len(j) else np.nan,'共通対照Stop平均%':j.stop_return_pct_b.mean() if len(j) else np.nan,'対照－基準pp':(j.stop_return_pct_b-j.stop_return_pct_a).mean() if len(j) else np.nan,'購入日の差営業日':(j.i_b-j.i_a).mean() if len(j) else np.nan})
        for stage in V10_STAGES[:2]:
            for cap in V10_CAPS:
                for amin in (0.,1.5):
                    for ctx in V11_CONTEXTS[1:]:compare('W11／%s／%s／%gATR／%s'%(stage,cap,amin,V11_CONTEXTS[0]),'W11／%s／%s／%gATR／%s'%(stage,cap,amin,ctx),'環境個別比較')
        for cap in V10_CAPS:
            for amin in (0.,1.5):
                for ctx in V11_CONTEXTS:compare('W11／%s／%s／%gATR／%s'%(V10_STAGES[0],cap,amin,ctx),'W11／%s／%s／%gATR／%s'%(V10_STAGES[1],cap,amin,ctx),'初期対中間')
        for stage in V10_STAGES[:2]:
            for amin in (0.,1.5):
                for ctx in V11_CONTEXTS:compare('W11／%s／%s／%gATR／%s'%(stage,V10_CAPS[0],amin,ctx),'W11／%s／%s／%gATR／%s'%(stage,V10_CAPS[1],amin,ctx),'固定対連動')
    tb.update(summary=pd.DataFrame(summary),period=pd.DataFrame(per),ticker=pd.DataFrame(by_ticker),paired=pd.DataFrame(pairs),reasons=pd.DataFrame(reason))
    r=tb['recovery'];rec=[]
    if len(r):
        for (w,style),q in r.groupby(['window','style']):
            rec.append(dict(監視日数=w,方式=style,監視数=len(q),期間不足=int(q.status.eq('監視中・期間不足').sum()),買値回復=int(q.recovered.sum()),新安値あり=int(q.pivot_count.gt(0).sum()),切上げあり=int(q.higher_low_count.gt(0).sum()),低出来高成立=int(q.dry_count.gt(0).sum()),反発成立=int(q.confirm_count.gt(0).sum()),環境成立=int(q.environment_count.gt(0).sum()),範囲成立=int(q.range_count.gt(0).sum()),始値確認=int(q.open_count.gt(0).sum()),再購入=int(q.status.str.startswith('再購入').sum()),評価済み=int(q.reentry_return_pct.notna().sum()),再購入平均=q.reentry_return_pct.mean(),合算平均=q.combined_return_pct.mean()))
    tb['recovery_summary']=pd.DataFrame(rec)
    return tb


def process11_report(tb,store,errors,sector_table,settings):
    def show(q):return q.round(3).to_string(index=False,na_rep='不足') if len(q) else '評価材料なし'
    z=tb['summary'];r=tb['recovery'];p=tb['paired'];return '\n'.join(['【先人5人・v11.0 上昇転換・回復過程比較】','対象：'+','.join(store),'設定：'+settings,'取得エラー：'+'／'.join(errors),'【現在の市場・個別銘柄・RS状態】',show(pd.DataFrame([dict(銘柄=t,日付=v['f'].index[-1],市場=v['f'].market_state.iloc[-1],業種=v['f'].sector_state.iloc[-1],RS=v['f'].v11_rs_state.iloc[-1],週足=v['f'].stage6.iloc[-1]) for t,v in store.items() if 'f' in v and len(v['f'])])),'【11セクター・市場相対】',show(sector_table),'【全48方式・0件含む】',show(z),'【共通押し目・環境比較】',show(p),'【期間別】',show(tb['period']),'【再購入監視】',show(tb['recovery_summary']),'【再購入不成立理由・最大40件】',show(r[['銘柄','stop_date','window','style','status','failure_counts']].head(40)) if len(r) else '評価材料なし','【銘柄別】',show(tb['ticker']),'研究専用。W11は移動平均押し目の初期・中間反発に限定。従来条件を参考化する方式は対照研究のみ。共通形成は約定と独立、形成から15営業日・支持割れで終了。各方式最初の成立始値、20日重複除外は方式・銘柄別。共通押し目比較は重複あり。前半後半は既知期間なら真の未使用でない。価格・RS・CMFは資金流入の代理。5%価格リスクは費用窓開け別、資金損益は固定資本で単独取引、口座運用ではない。決算未入力は安全でない。'])


def process11_app(st):
    import plotly.graph_objects as go
    st.title('先人5人統合研究 v11.0｜上昇転換・回復過程')
    st.caption('移動平均押し目・初期／中間反発を共通の形成から比較。以前の全方式は旧版メニューに保存。')
    with st.sidebar:
        names=st.text_input('米国株（最大8銘柄）','WMT',key='v11_names');asof=st.date_input('分析日（確定日足）',date.today()-timedelta(days=1),max_value=date.today(),key='v11_date')
        years=st.selectbox('過去検証年数',[3,5,8],index=1,key='v11_years');hold=st.selectbox('後半比較年数',[1,2],index=1,key='v11_hold');bench=st.text_input('市場指数','^GSPC',key='v11_b').strip().upper();vb=st.text_input('市場出来高代理','SPY',key='v11_v').strip().upper();mapping=st.text_input('所属セクター指定（例 WMT:XLP）','',key='v11_map');cost=st.number_input('片道コスト bp',0.,100.,10.,key='v11_cost');adverse=st.number_input('5日逆行基準%',.1,20.,3.,key='v11_adv');capital=st.number_input('単独取引の基準資金 USD',100.,10000000.,10000.,key='v11_capital');risk=st.number_input('資金の想定損失予算 %',.1,5.,1.,key='v11_risk');calendar=st.file_uploader('公表日付き決算予定CSV（任意）',type=['csv'],key='v11_earn')
    st.info('全方式で個別銘柄の週足・日足・需給条件、価格リスク5%以内を維持。市場・業種の参考化は研究用。実売買を推奨する機能ではありません。')
    if st.button('v11.0 回復・上昇転換を比較',type='primary'):
        try:
            tickers=list(dict.fromkeys(t.strip().upper() for t in names.split(',') if t.strip()))
            if not 1<=len(tickers)<=8 or any('.' in t or '^' in t or t.endswith('-USD') for t in tickers):raise ValueError('米国株1〜8銘柄を指定')
            smap=V7_SECTORS.copy()
            for pair in mapping.split(','):
                if not pair.strip():continue
                t,etf=map(lambda s:s.strip().upper(),pair.split(':',1))
                if etf not in V7_ETFS:raise ValueError('XLシリーズ11 ETFから指定')
                smap[t]=etf
            start=(pd.Timestamp(asof)-pd.DateOffset(years=years)).date();split=(pd.Timestamp(asof)-pd.DateOffset(years=hold)).date();fetch=start-timedelta(days=850);end=asof+timedelta(days=1);raw=pd.read_csv(calendar) if calendar is not None else None
            cache={};errors=[];store={};prices={};sectors={}
            def get(t):
                if t not in cache:cache[t]=download_data(t,start=fetch,end=end).loc[:pd.Timestamp(asof)]
                return cache[t]
            b=get(bench);vol=get(vb)
            for etf in V7_ETFS:
                try:sectors[etf]=get(etf)
                except Exception as exc:errors.append(etf+'：'+str(exc))
            panels,sector_table,ranks=process11_sectors(sectors,b)
            for t in tickers:
                try:
                    with st.spinner(t+' 共通押し目・回復過程を計算中'):
                        x=prepare_indicators(get(t));sector=sectors.get(smap.get(t))
                        if sector is None:errors.append(t+'：所属業種未指定または取得不足')
                        if len(x)<61 or x.index[-1]<pd.Timestamp(start):raise ValueError('日足不足')
                        store[t]=process11_run(x,b,vol,sector,start,split,cost,adverse,raw,t,capital,risk);prices[t]=x
                except Exception as exc:errors.append(t+'：'+str(exc))
            settings=f'{start}〜{asof}／後半開始 {split}／市場 {bench}／出来高 {vb}／片道 {cost}bp／逆行 {adverse}%／基準資金 ${capital:,.0f}／損失予算 {risk}%'
            st.session_state['v11_results']=(store,prices,errors,settings,panels,sector_table,ranks,process11_regime(b),smap)
        except Exception as exc:st.error(str(exc));return
    if 'v11_results' not in st.session_state:return
    store,prices,errors,settings,panels,sector_table,ranks,market,smap=st.session_state['v11_results'];st.caption(settings+'／設定変更後は再実行')
    for err in errors:st.warning(err)
    st.subheader('① 市場の回復・上昇・鈍化');mr=market.iloc[-1];st.write(f'{market.index[-1].date()}：{mr.state}／5日 {fmt(mr.ret5)}%／20日 {fmt(mr.ret20)}%／5日変化の加速 {fmt(mr.acc5)}pt')
    st.caption('回復初期：まだ上昇定着ではなく、20日線上・5日騰落率プラス・その改善が成立。下落鈍化は20日マイナスでも短期騰落率が改善。予測確率ではありません。')
    q=market.tail(120);fig=go.Figure();
    for k,n in [('close','市場終値'),('ma20','20日線'),('ma50','50日線'),('ma200','200日線')]:fig.add_scatter(x=q.index,y=q[k],name=n)
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=400,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
    st.subheader('② 11セクターの相対的な強さ');st.dataframe(sector_table.round(3),hide_index=True,use_container_width=True);st.caption('RS20%は対市場比率の20共通営業日変化。CMFは価格・出来高の代理、実際の資金流入額ではありません。順位は比較可能ETF内。')
    if len(ranks):
        fig=go.Figure(go.Heatmap(z=ranks.tail(60).T.to_numpy(),x=ranks.tail(60).index,y=ranks.columns,colorscale='RdYlGn_r',zmin=1,zmax=11,colorbar=dict(title='順位')));fig.update_layout(template='plotly_white',font=dict(color='black'),height=400,margin=dict(l=40,r=20,t=30,b=40));st.plotly_chart(fig,use_container_width=True)
    if not store:return
    tb=process11_tables(store);t=st.selectbox('詳細銘柄',list(store),key='v11_detail');f=store[t]['f'];x=prices[t];now=f.iloc[-1];st.subheader('③ 個別銘柄のRS移動平均線');st.write(f'{t}／所属セクター {smap.get(t,"不足")}／{x.index[-1].date()}／週足 {now.stage6}／RS {now.v11_rs_state}／市場 {now.market_state}／業種 {now.sector_state}')
    q=f.tail(150);fig=go.Figure();
    for k,n in [('v11_rs_line','RS'),('v11_rs_ma10','RS 10日線'),('v11_rs_ma50','RS 50日線')]:fig.add_scatter(x=q.index,y=q[k]*100,name=n)
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=360,legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
    q=x.tail(150);fig=go.Figure(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#dc2626',decreasing_line_color='#15803d',name=t))
    for k,col in [('SMA20','#d97706'),('SMA50','#2563eb'),('SMA200','#7c3aed')]:fig.add_scatter(x=q.index,y=q[k],name=k,line=dict(color=col))
    fig.update_layout(template='plotly_white',font=dict(color='black'),height=470,xaxis_rangeslider_visible=False,legend=dict(orientation='h'),margin=dict(l=25,r=20,t=30,b=50));st.plotly_chart(fig,use_container_width=True)
    st.dataframe(store[t]['current'].round(3),hide_index=True)
    st.subheader('④ 全48方式と共通押し目比較');st.dataframe(tb['summary'].round(3),hide_index=True);st.caption('評価取引は方式・銘柄別の20日重複除外。共通押し目比較は同じ形成からの最初の成立始値（重複保有を含む）。')
    st.dataframe(tb['paired'].round(3),hide_index=True)
    with st.expander('期間別・銘柄別・見送り理由'):
        st.dataframe(tb['period'].round(3),hide_index=True);st.dataframe(tb['ticker'].round(3),hide_index=True);st.dataframe(tb['reasons'],hide_index=True)
    st.subheader('⑤ 損切り後・新支持線による再購入');st.dataframe(tb['recovery_summary'].round(3),hide_index=True);st.dataframe(tb['recovery'].round(3),hide_index=True);st.caption('従来厳選のStop事例を同一価格条件で整理。旧価格維持／新支持線再計算を独立比較。監視日数20・40。期間不足を区別。')
    st.subheader('⑥ 資金管理と決算予定（参考）');st.caption('1取引を独立して基準資金から計算。手数料込み予定損失予算、整数株、現金上限。窓開けでは予算超過あり。口座全体成績ではない。決算予定未入力は評価不足。')
    if len(tb['selected']):st.dataframe(tb['selected'][['銘柄','mode','date','entry','stop','shares','invested_usd','planned_loss_usd','modeled_pnl_usd','account_return_pct','loss_budget_exceeded','earn_action','earn_return_pct']].round(3),hide_index=True)
    report=process11_report(tb,store,errors,sector_table,settings);st.subheader('相談用レポート');st.code(report,language=None);st.download_button('v11相談レポート保存',report,'v11_report.txt')
    for k,q in tb.items():st.download_button('全銘柄 '+k+' CSV',q.to_csv(index=False).encode('utf-8-sig'),'v11_'+k+'.csv',key='v11dl_'+k)


def app():
    import streamlit as st
    st.set_page_config(page_title='先人5人・上昇転換研究 v11.0',layout='wide')
    choice=st.sidebar.radio('研究プログラム選択',['上昇転換・回復過程研究 v11.0','反発段階・購入位置研究 v10.0','騙し回避・適正Stop研究 v9.0','売買過程追跡 v8.0','売買過程追跡 v7.0','売買過程追跡 v6.0','先人5人統合研究 v5.0','先人の売買法研究 v4.0','従来の谷線押し目 v3.0'])
    if 'v11.0' in choice:process11_app(st)
    elif 'v10.0' in choice:process10_app(st)
    elif 'v9.0' in choice:process9_app(st)
    elif 'v8.0' in choice:process8_app(st)
    elif 'v7.0' in choice:process7_app(st)
    elif 'v6.0' in choice:process6_app(st)
    elif 'v5.0' in choice:five_app(st)
    elif 'v4.0' in choice:masters_app(st)
    else:legacy_app()

if __name__=='__main__':app()
