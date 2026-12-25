"""Round-paired analysis of the locked factorial grid. No GPU dependencies."""
from scripts.scale_v4 import root,design,modes
import math,itertools,csv,json,statistics as st,hashlib
from collections import Counter,defaultdict
from pathlib import Path
shapes=list(itertools.product([512,768,1024],[6,12]))
lengths=(128,512)
rounds=range(8)
def save(name,rows):
    if not rows:return
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
def stats(v):
    n=len(v)
    if not n:return dict(n=0)
    m=st.mean(v);sd=st.stdev(v) if n>1 else None
    h=sd*[0,0,12.7062,4.30265,3.18245,2.77645,2.57058,2.44691,2.364624][n]/math.sqrt(n) if n>1 else None
    signs=[x for x in v if x!=0];k=min(sum(x>0 for x in signs),sum(x<0 for x in signs))
    p=min(1,2*sum(math.comb(len(signs),i) for i in range(k+1))/2**len(signs))
    return dict(n=n,mean=m,sd=sd,low=m-h if n>1 else None,high=m+h if n>1 else None,positive=sum(x>0 for x in v),p_sign=p,values=json.dumps(v))
def audit():
    meta=json.loads((root/'device.json').read_text())
    assert meta['protocol_sha256']==hashlib.sha256(Path('protocol_v4.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    idx={};out=[];position=Counter();pairs=Counter()
    for i,(q,d,n,l,order) in enumerate(design()):
        obj=json.loads((root/f'{i:03}.json').read_text())
        assert obj['key']==[q,d,n,l,list(order)] and len(obj['records'])==4
        for a,b in zip(order,order[1:]):pairs[d,n,l,a,b]+=1
        assert len({r['ac'] for r in obj['records']})==1
        for j,(c,r) in enumerate(zip(order,obj['records'])):
            position[d,n,l,c,j]+=1
            assert [r[k] for k in ('rep','width','depth','length','micro','mode')]==[q,d,n,l,*modes[c]]
            assert r['params']==d*(13314+n*(12*d+13)) and r['seed']==1040+q and r['ac']==r['ac_end']
            idx[d,n,l,c,q]=r
            out.append(dict(block=i,position=j,config=c,**{k:v for k,v in r.items() if k!='samples'}))
            if r['status']=='oom':
                assert 'joules' not in r
                continue
            assert r['status']=='ok' and math.isfinite(r['loss'])
            assert r['tokens']==65536==r['steps']*l*32
            assert r['joules']==(r['end_mJ']-r['start_mJ'])/1000>0
            assert 0<r['alloc']<=r['reserved']<=7168 and r['cuda_ms']>0
            for k,v in [('watts',r['joules']/r['seconds']),('tps',65536/r['seconds']),('mj_token',1000*r['joules']/65536)]:
                assert math.isclose(v,r[k])
            mask=r['throttle0']|r['throttle1']
            for sample in r['samples']:mask|=sample[-1]
            assert mask==r['mask'] and bool(mask&32)==r['thermal']
    assert len(idx)==384 and set(position.values())==set(pairs.values())=={2}
    save('trials',out)
    print('verified',Counter((r['status'],r['ac'],r.get('thermal')) for r in out))
    return idx
def analyze(x):
    estimates=[];effects={};descriptive=[]
    for d,n in shapes:
        for l in lengths:
            for c in range(4):
                rr=[x[d,n,l,c,q] for q in rounds if x[d,n,l,c,q]['status']=='ok']
                if rr:descriptive.append(dict(width=d,depth=n,length=l,config=c,success=len(rr),**{k:st.mean(r[k] for r in rr) for k in ['mj_token','watts','seconds','alloc','reserved','tps','cuda_ms','temp1','mhz1','util1']}))
            for label,a,b in [('1to8',0,1),('8to16',1,2),('checkpoint',1,3)]:
                for screen in ('all','clear','ac','battery'):
                    pairs=[(x[d,n,l,a,q],x[d,n,l,b,q]) for q in rounds]
                    pairs=[(u,v) for u,v in pairs if u['status']==v['status']=='ok' and (screen=='all' or (screen=='clear' and not(u['thermal'] or v['thermal'])) or (screen=='ac' and u['ac']) or (screen=='battery' and not u['ac']))]
                    row=dict(width=d,depth=n,length=l,change=label,screen=screen)
                    estimates.append(row)
                    if not pairs:row.update(n=0);continue
                    def ratio(k):return sum(v[k] for u,v in pairs)/sum(u[k] for u,v in pairs)
                    vals=[100*(1-v['joules']/u['joules']) for u,v in pairs]
                    row.update(saving=100*(1-ratio('joules')),time_pct=100*(ratio('seconds')-1),power_pct=100*(ratio('joules')/ratio('seconds')-1),memory_pct=100*(ratio('alloc')-1),rounds=json.dumps([u['rep'] for u,v in pairs]),**stats(vals))
                    if screen=='all' and label=='1to8':
                        assert len(vals)==8
                        effects[d,n,l]=vals
    save('effects',estimates);save('means',descriptive)
    delta={(d,n):[a-b for a,b in zip(effects[d,n,128],effects[d,n,512])] for d,n in shapes}
    def avg(keys):return [st.mean(delta[k][i] for k in keys) for i in rounds]
    def diff(a,b):return [u-v for u,v in zip(a,b)]
    rows=[dict(test='primary',**stats(avg(shapes)))]
    for s in shapes:rows.append(dict(test=str(s),**stats(delta[s])))
    depth=[avg([(d,n) for d,_ in shapes[::2]]) for n in (6,12)]
    width=[avg([(d,6),(d,12)]) for d in (512,1024)]
    for label,v in [('deep-shallow',diff(depth[1],depth[0])),('wide-narrow',diff(width[1],width[0])),('interaction',diff(diff(delta[1024,12],delta[1024,6]),diff(delta[512,12],delta[512,6]))),('near_size',diff(delta[768,12],delta[1024,6]))]:
        rows.append(dict(test=label,**stats(v)))
    for ac in [0,1]:
        matched=[]
        for q in rounds:
            keys=[s for s in shapes if all(x[*s,l,0,q]['ac']==ac for l in lengths)]
            if keys:matched.append(st.mean(delta[s][q] for s in keys))
        rows.append(dict(test='same_power_'+str(ac),**stats(matched)))
    save('contrasts',rows)
    print(rows[0])
def policies(x):
    valid=lambda s,l,c,q:x[*s,l,c,q]['status']=='ok'
    decisions=[];skipped=[]
    for s,l,budget in itertools.product(shapes,lengths,(4096,7168)):
        eligible=[c for c in range(4) if all(valid(s,l,c,q) and x[*s,l,c,q]['alloc']<=budget for q in rounds)]
        if 1 not in eligible:
            skipped.append([*s,l,budget]);continue
        for q in rounds:
            train=[(z,j) for z in shapes if z!=s for j in rounds if j!=q]
            candidates=[c for c in eligible if all(valid(z,l,c,j) for z,j in train)]
            def rank(k,subset):
                return min(subset,key=lambda c:(st.mean(x[*z,l,c,j][k]/x[*z,l,1,j][k] for z,j in train),c))
            choices=dict(fixed=1,largest=max(c for c in eligible if c!=3),energy=rank('joules',candidates),time=rank('seconds',candidates),off=rank('joules',[c for c in candidates if c!=3]))
            for rule,c in choices.items():
                decisions.append(dict(width=s[0],depth=s[1],length=l,budget=budget,rep=q,rule=rule,config=c,joules=x[*s,l,c,q]['joules']))
    print('excluded',skipped)
    save('replay',decisions)
    table=[]
    for model in [None]+shapes:
        selected=[r for r in decisions if model is None or (r['width'],r['depth'])==model]
        if not selected:continue
        def total(k):return [sum(r['joules'] for r in selected if r['rule']==k and r['rep']==q) for q in rounds]
        for rule in ('fixed','largest','time','off'):
            a=total(rule);b=total('energy')
            table.append(dict(model=str(model),baseline=rule,cells=len(selected)//40,pooled=100*(1-sum(b)/sum(a)),**stats([100*(1-v/u) for u,v in zip(a,b)])))
    save('policy',table)
if __name__=='__main__':
    x=audit();analyze(x);policies(x)
