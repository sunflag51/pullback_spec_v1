import unittest
from main import *
from test_main import sample

class TestMasters(unittest.TestCase):
    def test_no_future_snapshot(self):
        x=sample(300); dt=x.index[260]; raw=pd.DataFrame([[str(dt.date()),80,30,30,1,1,1]],columns=MASTER_INPUTS)
        f=master_snapshots(x.index,raw)
        self.assertTrue(pd.isna(f.loc[dt,'rs_rating']));self.assertEqual(f.iloc[261].rs_rating,80)
        self.assertTrue(pd.isna(f.iloc[280].rs_rating));self.assertEqual(f.iloc[280].eps_q_yoy_pct,30)
    def test_missing_no_full(self):
        x=prepare_indicators(sample(600));f=master_features(x,x)
        self.assertFalse(f.tt8.any());self.assertFalse(f.can_pass.any())
    def test_prefix(self):
        x=prepare_indicators(sample(600));f=master_features(x,x)
        for i in [260,400,599]:
            q=x.iloc[:i+1];g=master_features(q,x)
            pd.testing.assert_series_equal(f.iloc[i],g.iloc[-1])
    def test_template(self):
        x=sample(600);c=100*1.002**np.arange(len(x));x['Close']=c;x['Open']=c*.999;x['High']=c*1.001;x['Low']=c*.998
        b=sample(600);b['Close']=100*1.0005**np.arange(len(b));f=master_features(x,b)
        self.assertTrue(f.iloc[-1].tt7);self.assertTrue(f.iloc[-1].rs_proxy);self.assertFalse(f.iloc[-1].tt8)
        raw=pd.DataFrame([[str(x.index[-2].date()),70,25,25,1,1,1]],columns=MASTER_INPUTS)
        g=master_features(x,b,raw);self.assertTrue(g.iloc[-1].tt8)
    def test_flat_pattern(self):
        x=sample(400);c=np.r_[np.r_[np.linspace(20,55,314),np.linspace(55,100,60)],np.full(25,100.),102.]
        x['Close']=c;x['Open']=c-.1;x['High']=c+.5;x['Low']=c-.5;x['Volume']=1000;x.loc[x.index[-1],'Volume']=1500
        b=sample(400);b['Close']=np.linspace(100,120,400)
        f=master_features(x,b);self.assertTrue(f.iloc[-1].flat_break)
        _,h=master_candidates(prepare_indicators(x),b,legacy=False);self.assertEqual(h.loc[h['mode']==MASTER_METHODS[4],'signal'].iloc[-1],'GO')
    def test_stop_gap_and_cap(self):
        x=sample(40);x[['Open','High','Low','Close']]=[100,103,99,102];x.loc[x.index[2],['Open','High','Low','Close']]=[90,95,89,94]
        h=pd.DataFrame([dict(mode=MASTER_METHODS[4],date=x.index[0],i=0,signal='GO',pivot=98,lower=98,cap=103,stop=np.nan)])
        e=master_backtest(x,h,0);self.assertTrue(e.open_ok.all());self.assertTrue(e.stop_hit.all());self.assertTrue(np.allclose(e.stop_return_pct,-10));self.assertTrue(np.allclose(e.target_return_pct,-10));self.assertFalse(e.risk5_ok.any())
        h['cap']=99;self.assertFalse(master_backtest(x,h).open_ok.any())
    def test_nonoverlap(self):
        x=sample(80);x[['Open','High','Low','Close']]=[100,103,99,102]
        h=pd.DataFrame([dict(mode=MASTER_METHODS[4],date=x.index[i],i=i,signal='GO',pivot=98,lower=98,cap=103,stop=np.nan) for i in [0,1,20,21]])
        t=master_summary(master_backtest(x,h));q=t[(t['方式']==MASTER_METHODS[4])&(t['保有本数']==20)&(t['区分']=='始値確認・重複なし')];self.assertEqual(q.iloc[0]['件数'],2)

if __name__=='__main__':unittest.main()
