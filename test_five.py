import unittest
from main import *
from test_main import sample

class TestFive(unittest.TestCase):
    def test_distribution(self):
        b=sample(40);b['Close']=100*.995**np.arange(40);b['Volume']=1000+np.arange(40)
        self.assertEqual(five_distribution(b,b.index).iloc[-1],25)
        b['Volume']=0;self.assertTrue(pd.isna(five_distribution(b,b.index).iloc[-1]))
    def test_week_prefix(self):
        x=sample(600);w=five_stage(x)
        for i in (400,501,598):
            p=five_stage(x.iloc[:i+1]);pd.testing.assert_frame_equal(w.loc[:x.index[i]],p)
    def test_wave(self):
        prices=[90,95,100,110,107,98,90,94,100,108,106,101,99,101,105,108,107,105,104,105,106,107]
        p=sample(len(prices));p['Close']=prices;p['Open']=p.Close;p['High']=p.Close+.1;p['Low']=p.Close-.1;p['Volume']=np.r_[np.full(8,3000),np.full(7,1800),np.full(7,1000)]
        z=five_waves(p);self.assertTrue(z['wave_shape'],z);self.assertGreaterEqual(z['wave_count'],2)
    def test_flat(self):
        p=sample(100);p['Close']=np.r_[np.linspace(60,100,75),np.full(25,100.)];p['High']=p.Close+.5;p['Low']=p.Close-.5
        n,pivot,stop=five_flat(p);self.assertEqual(n,25);self.assertEqual(pivot,100.5)
    def test_no_add_loss(self):
        x=sample(30);x[['Open','High','Low','Close']]=[100,101,99,100];f=pd.DataFrame({k:True for k in ['week_ok','day_cloud_ok','market_up','market_dist_ok','risk_known','legacy_safe']},index=x.index);f['warning']='警戒なし'
        r=five_tranches(x,f,0,97,101,0,True);self.assertEqual(r['adds'],0);self.assertAlmostEqual(r['invested_pct'],50)
        x.loc[x.index[2],['Open','High','Low','Close']]=[90,95,89,94];r=five_tranches(x,f,0,97,101,0,True);self.assertAlmostEqual(r['return_pct'],-5);self.assertEqual(r['exit_reason'],'Stop窓開け')
    def test_add_profit(self):
        x=sample(30);x[['Open','High','Low','Close']]=[100.,100.1,99.9,100.];f=pd.DataFrame({k:True for k in ['week_ok','day_cloud_ok','market_up','market_dist_ok','risk_known','legacy_safe']},index=x.index);f['warning']='警戒なし'
        x.loc[x.index[2],['Open','High','Low','Close']]=[100,102.2,99.9,102.1];x.loc[x.index[3]:,['Open','High','Low','Close']]=[102.2,103,102,102.5]
        r=five_tranches(x,f,0,98,101,0,True);self.assertEqual(r['adds'],1);self.assertAlmostEqual(r['invested_pct'],80)
    def test_candidates_prefix_and_legacy(self):
        x=prepare_indicators(sample(600));b=sample(600);f,h,d=five_candidates(x,b,b,start=x.index[-8]);self.assertEqual(len(h),64);self.assertEqual(len(h['mode'].unique()),8)
        _,old=master_candidates(x,b,start=x.index[-8]);pd.testing.assert_frame_equal(h[h['mode'].isin(FIVE_METHODS[:2])].reset_index(drop=True),old[old['mode'].isin(FIVE_METHODS[:2])].reset_index(drop=True))
        for i in [594,598]:
            p,g,_=five_candidates(x.iloc[:i+1],b.iloc[:i+1],b.iloc[:i+1]);pd.testing.assert_frame_equal(h[h.i==i].reset_index(drop=True),g.reset_index(drop=True));self.assertEqual(f.warning.iloc[i],p.warning.iloc[-1])
        self.assertEqual(len(five_summary(master_backtest(x,h))),96)
if __name__=='__main__':unittest.main()
