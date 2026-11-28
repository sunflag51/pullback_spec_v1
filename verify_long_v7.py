from main import *
from test_main import sample
rng=np.random.default_rng(88);n=1750
x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n);x=prepare_indicators(x)
b=sample(n);b.Close=100*np.exp(np.cumsum(rng.normal(.0004,.005,n)));b.Open=b.Close*.999;b.High=b.Close*1.004;b.Low=b.Close*.996;b.Volume=rng.integers(1000,5000,n)
sector=b.copy();start=x.index[495];split=x.index[1250]
r=process7_run(x,b,b,sector,start,split)
assert len(r['daily'])==1255*4 and len(r['legacy'])==1255*2 and len(r['summary'])==96 and len(r['warning'])==24
assert not r['events'].empty
_,_,report=process7_report('SYNTH','XLK',r,start,split,10,3)
assert len(report)>5000
print('模擬データのみ','daily',len(r['daily']),'legacy',len(r['legacy']),'log',len(r['log']),'candidate rows',len(r['candidates']),'opening rows',len(r['opening']),'summary rows',len(r['summary']))
print(r['log'][r['log'].date>=start].groupby(['method','state']).size().to_string())
print(r['summary'][(r['summary'].期間=='全期間')&(r['summary'].件数>0)].to_string(index=False))
print('PASS')
