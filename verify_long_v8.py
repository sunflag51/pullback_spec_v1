from main import *
from test_main import sample
rng=np.random.default_rng(88);n=1750
x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n);x=prepare_indicators(x)
b=sample(n);b.Close=100*np.exp(np.cumsum(rng.normal(.0004,.005,n)));b.Open=b.Close*.999;b.High=b.Close*1.004;b.Low=b.Close*.996;b.Volume=rng.integers(1000,5000,n)
start=x.index[495];split=x.index[1250];r=process8_run(x,b,b,b,start,split,ticker='SYNTH')
assert len(r['daily'])==1255*32 and len(r['legacy'])==1255*2 and len(r['summary'])==144
assert len(r['selected'])>0
for _,g in r['summary'].groupby('方式'):assert g[g.期間=='全期間'].件数.iloc[0]==g[g.期間!='全期間'].件数.sum()
_,_,report=process8_report('SYNTH','XLK',r,start,split,10,3);assert len(report)>3000
p=process8_pool({'SYNTH':{'r':r}});assert len(p)==36
print('人工データのみ', {k:v.shape for k,v in r.items()});print(p[p.取引件数>0].to_string(index=False));print('PASS')
