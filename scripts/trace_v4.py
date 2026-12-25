"""Audit one-stream CUPTI traces and held-out kernel-count predictions."""
from scripts.analysis_v4 import *
def analyze_profiles():
    group=shapes+[(640,9),(896,9)]
    rr=[]
    for d,n in group:
        folder=(root/'holdout' if n==9 else root)/'profiles'
        for l,m in itertools.product(lengths,(1,8)):
            case=f'{d}-{n}-{l}-{m}-off'
            r=json.loads((folder/(case+'.json')).read_text())
            with (folder/(case+'.csv')).open() as f:trace=list(csv.DictReader(f))
            assert len(trace)==r['kernels']==len({k['correlation'] for k in trace})
            assert len({k['stream'] for k in trace})==1
            assert all(int(a['relative_ns'])+int(a['duration_ns'])<=int(b['relative_ns']) for a,b in zip(trace,trace[1:]))
            assert all(int(k['duration_ns'])>0 for k in trace)
            assert math.isclose(sum(int(k['duration_ns']) for k in trace)/1e6,r['kernel_sum_ms'])
            assert math.isclose((int(trace[-1]['relative_ns'])+int(trace[-1]['duration_ns']))/1e6,r['span_ms'])
            rr.append(dict(width=d,depth=n,params=d*(13314+n*(12*d+13)),length=l,micro=m,**r))
    for r in rr:
        other=[z for z in rr if z['depth']!=9 and (z['width'],z['depth'])!=(r['width'],r['depth'])]
        for k in ('depth','params','passes'):
            def feature(z):
                return (32//z['micro'])*(1 if k=='passes' else z[k])
            scale=sum(feature(z)*z['kernels'] for z in other)/sum(feature(z)**2 for z in other)
            pred=scale*feature(r)
            r['pred_'+k]=pred
            r['ape_'+k]=100*abs(pred/r['kernels']-1)
    save('kernel_models',rr)
    for extra in (False,True):
        sub=[r for r in rr if (r['depth']==9)==extra]
        print(extra,sum(r['kernels'] for r in sub))
        for k in ('depth','params','passes'):
            print(k,st.mean(r['ape_'+k] for r in sub))
if __name__=='__main__':analyze_profiles()
