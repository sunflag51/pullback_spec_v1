import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from main import *


def sample(n=260):
    idx=pd.bdate_range('2024-01-01',periods=n)
    c=np.linspace(100,109,n)
    return pd.DataFrame(dict(Open=c-.04,High=c+.15,Low=c-.2,Close=c,Volume=1000.),index=idx)

class TestSpec(unittest.TestCase):
    def test_benchmarks(self):
        for t,b in [('7203.T','^N225'),('0700.HK','^HSI'),('VOD.L','^FTSE'),('SAP.DE','^GDAXI'),('SHOP.TO','^GSPTSE'),('ETH-USD','BTC-USD'),('WMT','^GSPC')]:self.assertEqual(resolve_benchmark_auto(t),b)
        self.assertEqual(resolve_benchmark_auto('WMT',' SPY '),'SPY')
    def test_normalize(self):
        x=sample(62); x.iloc[0,0]=np.nan; x.iloc[1,1]=0; self.assertEqual(len(normalize_data(x)),60)
        m=sample(); m.columns=pd.MultiIndex.from_product([m.columns,['WMT']]); pd.testing.assert_frame_equal(normalize_data(m,'WMT'),sample())
    def test_stage_and_fallback(self):
        x=prepare_indicators(sample(60)); r=detect_stage2(x); self.assertTrue(r['is_stage2']); self.assertTrue(r['sma200_fallback'])
        x.loc[x.index[-1],'SMA20']=x.SMA20.iloc[-5]; self.assertFalse(detect_stage2(x)['is_stage2'])
    def test_rebound(self):
        x=pd.DataFrame([dict(Open=10,High=11,Low=9,Close=10,Volume=1),dict(Open=10,High=12,Low=8,Close=9.5,Volume=1)])
        self.assertTrue(detect_rebound_sign(x)['rebound_checks']['長い下ヒゲ'])
        x.iloc[-1]=[10,10,10,10,1]; self.assertFalse(detect_rebound_sign(x)['has_rebound'])
    def test_danger_single_double_and_priority(self):
        x=prepare_indicators(sample()); x['CMF']=0.1; x['OBV_norm']=50.
        for j in [-1,-3]:
            x.loc[x.index[j],['Open','High','Low','Close','Volume']]=[108.9,110,108.6,108.8,2000]
        d=analyze_high_zone_and_distribution(x,110); self.assertEqual(d['heavy_dist_bars'],2); self.assertTrue(d['is_confirmed_danger'])
        self.assertEqual(evaluate_pullback(x,sample())['signal'],'DANGER')
        x.loc[x.index[-3],'Volume']=1000; d=analyze_high_zone_and_distribution(x,110);self.assertEqual(d['heavy_dist_bars'],1);self.assertFalse(d['is_confirmed_danger'])
        x.loc[x.index[-1],'CMF']=-.051;self.assertTrue(analyze_high_zone_and_distribution(x,110)['is_confirmed_danger'])
    def test_cmf_obv(self):
        x=prepare_indicators(sample());x['CMF']=.1;x['OBV_norm']=80.;x.loc[x.index[-5:],'OBV_norm']=61.9;x.loc[x.index[-1],'CMF']=-.051
        d=analyze_high_zone_and_distribution(x,110); self.assertTrue(d['obv_deteriorating']);self.assertTrue(d['is_confirmed_danger'])
        x.loc[x.index[-5:],'OBV_norm']=62.;self.assertFalse(analyze_high_zone_and_distribution(x,110)['obv_deteriorating'])
    def test_box_and_go_wait(self):
        x=prepare_indicators(sample()); r=evaluate_pullback(x,sample());self.assertEqual(r['signal'],'GO');self.assertFalse(r['broken_valley']);self.assertTrue(0<=r['score']<=100)
        self.assertEqual(evaluate_pullback(x,sample(),replace(Settings(),valley_tolerance_pct=.01))['signal'],'WAIT')
        y=sample();y.loc[y.index[-1],['Open','High','Low','Close']]=[90,91,89,90]; z=prepare_indicators(y)
        self.assertFalse(evaluate_pullback(z,sample())['broken_valley']); self.assertEqual(evaluate_pullback(z,sample(),replace(Settings(),previous_box=True))['signal'],'DANGER')
    def test_score(self):
        x=prepare_indicators(sample()); x['CMF']=.1;x['MFI']=50.;x['OBV_norm']=80.;b=sample();b['Close']=100.
        r=evaluate_pullback(x,b);self.assertEqual(r['score'],100)
    def test_rs(self):
        x=prepare_indicators(sample());b=sample();b['Close']=100.
        r=analyze_rs_vs_benchmark(x,b);self.assertTrue(r['is_strong']);self.assertAlmostEqual(r['rs_change_pct'],(x.Close.iloc[-1]/x.Close.iloc[-21]-1)*100)
        self.assertFalse(analyze_rs_vs_benchmark(x,b.tail(24))['rs_known'])
    def test_causality(self):
        x=sample(310);b=sample(310);p=prepare_indicators(x)
        for i in [59,74,199,255,300]:
            a=evaluate_pullback(p.iloc[:i+1],b);z=evaluate_pullback(prepare_indicators(x.iloc[:i+1]),b.iloc[:i+1]); self.assertEqual(a['signal'],z['signal']);self.assertEqual(a['score'],z['score']);self.assertAlmostEqual(a['valley'],z['valley'])
            for k in ['cmf','obv_norm','mfi','rs_change_pct']:
                if pd.isna(a[k]): self.assertTrue(pd.isna(z[k]))
                else:self.assertAlmostEqual(a[k],z[k])
    def test_event_stop_gap_and_cost(self):
        x=sample(80); i=60; x.loc[x.index[i+1],['Open','High','Low','Close']]=[100,101,99,100];x.loc[x.index[i+2],['Open','High','Low','Close']]=[93,95,92,94]
        hist=pd.DataFrame([dict(i=i,signal='GO',score=80,date=str(x.index[i].date()),stop=95.)]);ev=study_events(x,hist,horizons=(5,),cost_bp=10);r=ev.iloc[0]
        self.assertTrue(r.stop_hit);self.assertAlmostEqual(r.stop_return_pct,(.93*.999/1.001-1)*100);self.assertEqual(len(summarize_events(ev)),1)
        self.assertTrue(study_events(x,hist,horizons=(20,)).empty)
    def test_synthetic_long(self):
        rng=np.random.default_rng(88); n=1550; x=sample(n); c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n)
        p=prepare_indicators(x);hist=signal_history(p,sample(n),start=x.index[295]);self.assertEqual(len(hist),1255);self.assertTrue(hist.score.between(0,100).all());self.assertFalse(hist.broken_valley.any());ev=study_events(p,hist);self.assertEqual(len(ev),1255*3-35);self.assertFalse(summarize_events(ev).empty);print('\n模擬データ（実相場ではない）:',hist.signal.value_counts().to_dict())

if __name__=='__main__': unittest.main(verbosity=2)
