"""Audit raw trials, estimate paired effects and evaluate frozen choices."""
import csv,math,json,statistics as st
from pathlib import Path
from collections import Counter,defaultdict
from scripts.policy import Policy,read,GRID,RULES
from scripts.grid_v3 import design
root=Path('data/rtx3080')
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def stats(x):
    n=len(x);avg=st.mean(x)
    sd=st.stdev(x) if n>1 else None
    h={2:12.7062,3:4.30265,4:3.18245,5:2.77645,6:2.57058}[n]*sd/math.sqrt(n) if n>1 else None
    signs=[v for v in x if v!=0]
    k=min(sum(v>0 for v in signs),sum(v<0 for v in signs))
    p=min(1,2*sum(math.comb(len(signs),i) for i in range(k+1))/2**len(signs))
    return dict(n=n,mean=avg,sd=sd,low=avg-h if h!=None else None,high=avg+h if h!=None else None,minimum=min(x),maximum=max(x),positive=sum(v>0 for v in x),sign_p=p,values=json.dumps(x))
def total(rows,key):return sum(float(r[key]) for r in rows)
def compare(a,b):
    assert len(a)==len(b) and all(x['tokens']==y['tokens'] and x['rep']==y['rep'] for x,y in zip(a,b))
    ja,jb=total(a,'joules'),total(b,'joules')
    ta,tb=total(a,'seconds'),total(b,'seconds')
    return dict(saving=100*(1-jb/ja),time_change=100*(tb/ta-1),power_change=100*(jb/ja*ta/tb-1),peak_change=100*(total(b,'alloc')/total(a,'alloc')-1),**stats([100*(1-float(y['joules'])/float(x['joules'])) for x,y in zip(a,b)]))
def contrasts(rows,name):
    idx={(int(r['length']),int(r['micro']),r['mode'],int(r['rep'])):r for r in rows}
    out=[]
    for l in sorted({k[0] for k in idx}):
        for change,m0,c0,m1,c1 in [('1to8',1,'off',8,'off'),('off_to_all',8,'off',8,'all')]:
            pairs=[(idx[l,m0,c0,i],idx[l,m1,c1,i]) for i in range(6 if name=='focus' else 5)]
            for clear in (0,1):
                use=[(a,b) for a,b in pairs if not clear or not (int(a['mask'])|int(b['mask']))&32]
                if use:out.append(dict(length=l,change=change,clear=clear,rounds=json.dumps([int(x['rep']) for x,y in use]),**compare(*zip(*use))))
    save(name+'_paired',out)
    return out
def audit():
    path=root/'grid'
    rows=load(path/'trials.csv')
    assert len(rows)==810
    for i,(r,key) in enumerate(zip(rows,design(),strict=True)):
        data=json.loads((path/f'{i:03}.json').read_text())
        assert all(str(data.get(k,''))==v for k,v in r.items())
        assert (r['phase'],int(r['rep']),int(r['length']),int(r['micro']),r['mode'])==key
        if r['status']=='oom':
            assert not r['joules']
            continue
        assert r['status']=='ok' and math.isfinite(float(r['loss']))
        assert int(r['steps'])==math.ceil(2048/key[2]) and int(r['tokens'])==32*key[2]*int(r['steps'])
        j=float(r['joules']);t=float(r['seconds'])
        assert j==(int(r['end_mJ'])-int(r['start_mJ']))/1000>0
        assert float(r['reserved'])>=float(r['alloc'])>0 and float(r['cuda_ms'])>0
        for k,v in dict(watts=j/t,tps=int(r['tokens'])/t,mj_token=1000*j/int(r['tokens']),ms_step=1000*t/int(r['steps'])).items(): assert math.isclose(v,float(r[k]))
        mask=data['throttle0']|data['throttle1']
        for sample in data['samples']:mask|=sample[-1]
        assert mask==data['mask'] and bool(mask&32)==data['thermal'] and bool(mask&4)==data['power_cap']
    print(Counter((r['phase'],r['status']) for r in rows))
    return rows
def analyze():
    focus=load(root/'focus/trials.csv')
    assert len(focus)==72
    contrasts(focus,'focus')
    rows=audit()
    val=[r for r in rows if r['phase']=='valid' and r['status']=='ok']
    contrasts(val,'grid')
    fresh=read(root/'grid/trials.csv')
    groups=[]
    for (phase,l,(m,c)),group in sorted(fresh.items()):
        good=[r for r in group if r['status']=='ok']
        assert len(group)==5
        if not good:continue
        for k in ['mj_token','seconds','watts','tps','alloc','reserved','cuda_ms','temp1','mhz1','util1']:
            groups.append(dict(phase=phase,length=l,micro=m,mode=c,metric=k,**stats([float(r[k]) for r in good])))
    for row in groups:
        del row['positive'],row['sign_p']
    save('conditions',groups)
    policies={'frozen':Policy(read()),'refit':Policy(fresh)}
    replay=[];summary=[];by=defaultdict(list);choices=[]
    for label,policy in policies.items():
        for l,b in GRID:
            for rule in RULES:
                m,g,c=policy.choose(l,b,32,rule)
                group=fresh['valid',l,(m,c)]
                choices.append(dict(fit=label,length=l,budget=b,rule=rule,micro=m,accum=g,mode=c))
                assert len(group)==5
                for r in group:
                    assert r['status']=='ok' and float(r['alloc'])<=b,(label,l,b,rule,r)
                    replay.append(dict(fit=label,budget=b,rule=rule,**r))
                    by[label,rule,int(r['rep'])].append(r)
    save('choices',choices);save('replay',replay)
    rounds=[];panel={}
    for label in policies:
        for rule in RULES:
            a=[]
            for i in range(5):
                rr=by[label,rule,i]
                assert len(rr)==25
                a.append(dict(fit=label,rule=rule,rep=i,joules=total(rr,'joules'),seconds=total(rr,'seconds'),tokens=total(rr,'tokens'),alloc=max(float(x['alloc']) for x in rr)))
            rounds+=a;panel[label,rule]=a
    save('rounds',rounds)
    for label,rule in panel:
        a=panel[label,rule];b=panel[label,'P']
        summary.append(dict(fit=label,rule=rule,mj_token=1000*total(a,'joules')/total(a,'tokens'),tokens=total(a,'tokens'),joules=total(a,'joules'),seconds=total(a,'seconds'),**compare(a,b)))
    save('policies',summary)
    save('refit_vs_frozen',[dict(rule=r,**compare(panel['frozen',r],panel['refit',r])) for r in RULES])
    for r in summary:print(r['fit'],r['rule'],round(r['mj_token'],3),round(r['saving'],2),round(r['low'],2),round(r['high'],2))
    # Remove one length at a time, preserving whole round clusters.
    sensitivity=[]
    for label in policies:
        for rule in 'ABCDT':
            for excluded in sorted({l for l,b in GRID}):
                def subset(k):
                    a=[]
                    for i in range(5):
                        rr=[r for r in by[label,k,i] if int(r['length'])!=excluded]
                        a.append(dict(rep=i,joules=total(rr,'joules'),seconds=total(rr,'seconds'),tokens=total(rr,'tokens'),alloc=max(float(x['alloc']) for x in rr)))
                    return a
                sensitivity.append(dict(fit=label,rule=rule,omit=excluded,**compare(subset(rule),subset('P'))))
    save('leave_length_out',sensitivity)
if __name__=='__main__':analyze()
