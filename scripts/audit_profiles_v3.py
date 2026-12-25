from scripts.analyze_v3 import *
rr=load(root/'replay.csv')
rv=[]
for l,b in GRID:
    def get(k):return [r for r in rr if r['fit']=='refit' and r['rule']==k and int(r['budget'])==b and int(r['length'])==l]
    a=get('D');z=get('P')
    if z[0]['mode']!='off':
        v=dict(length=l,budget=b,d_micro=a[0]['micro'],p_micro=z[0]['micro'],p_mode=z[0]['mode'],**compare(a,z))
        print(l,b,v['d_micro'],v['p_micro'],v['p_mode'],*[round(v[k],2) for k in ['saving','low','high']])
        rv.append(v)
save('checkpoint_vs_d',rv)
for x in load(root/'profiles/summary.csv'):
    data=load(root/('profiles/'+x['case']+'.csv'))
    assert len(data)==int(x['kernels'])==len(set(r['correlation'] for r in data))
    assert math.isclose(total(data,'duration_ns')/1e6,float(x['kernel_sum_ms']))
    print(x['case'],len(set(r['stream'] for r in data)),sum(int(a['relative_ns'])+int(a['duration_ns'])>int(b['relative_ns']) for a,b in zip(data,data[1:])))
