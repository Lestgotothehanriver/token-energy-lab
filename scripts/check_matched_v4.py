from scripts.analysis_v4 import *
from scripts.matched_v4 import design as order_plan,treatments
def main():
    folder=root/'matched'
    assert json.loads((folder/'device.json').read_text())['protocol_sha256']==hashlib.sha256(Path('matched_v4.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    pos=Counter();pairs=Counter();x={};out=[]
    for i,(q,l,order) in enumerate(order_plan()):
        obj=json.loads((folder/f'{i:03}.json').read_text())
        assert obj['key']==[q,*treatments[order[-1]][:2],l,list(order)] and len(obj['records'])==4
        for a,b in zip(order,order[1:]):pairs[l,a,b]+=1
        for j,(c,r) in enumerate(zip(order,obj['records'])):
            pos[l,c,j]+=1
            d,n,m=treatments[c]
            assert [r[k] for k in ('rep','length','width','depth','micro','mode')]==[q,l,d,n,m,'off']
            assert r['seed']==3040+q and r['params']==d*(13314+n*(12*d+13))
            assert r['ac']==r['ac_end']==1 and r['status']=='ok' and math.isfinite(r['loss'])
            assert r['tokens']==131072==r['steps']*32*l
            assert r['joules']==(r['end_mJ']-r['start_mJ'])/1000>0
            assert 0<r['alloc']<=r['reserved']<=7168 and r['cuda_ms']>0
            assert math.isclose(r['joules'],r['watts']*r['seconds'])
            mask=r['throttle0']|r['throttle1']
            for sample in r['samples']:mask|=sample[-1]
            assert mask==r['mask'] and bool(mask&32)==r['thermal']
            x[q,l,n,m]=r
            out.append(dict(block=i,position=j,**{k:v for k,v in r.items() if k!='samples'}))
    assert len(x)==64 and set(pos.values())==set(pairs.values())=={2}
    save('matched/trials',out)
    effects=[];ratio=[]
    for clear in (0,1):
        delta=defaultdict(list)
        for l in lengths:
            selected=[q for q in rounds if not clear or all(not x[q,l,n,m]['thermal'] for n,m in itertools.product((6,9),(1,8)))]
            for m in [1,8]:
                def pooled(k):return sum(x[q,l,9,m][k] for q in selected)/sum(x[q,l,6,m][k] for q in selected)
                if not selected:continue
                v=[100*(x[q,l,9,m]['joules']/x[q,l,6,m]['joules']-1) for q in selected]
                effects.append(dict(clear=clear,length=l,micro=m,pooled=100*(pooled('joules')-1),time_pct=100*(pooled('seconds')-1),power_pct=100*(pooled('joules')/pooled('seconds')-1),**stats(v)))
            for q in selected:
                def logratio(m):return math.log(x[q,l,9,m]['joules']/x[q,l,6,m]['joules'])
                delta[l].append((q,logratio(1)-logratio(8)))
        both=[(q,st.mean((a,b))) for q,a in delta[128] for j,b in delta[512] if q==j]
        for label,vs in [(128,delta[128]),(512,delta[512]),('both',both)]:
            z=stats([v for q,v in vs])
            ratio.append(dict(clear=clear,length=label,rounds=str([q for q,v in vs]),**z,**{k+'_pct':100*math.expm1(z[k]) for k in ('mean','low','high') if z.get(k)!=None}))
    save('matched/effects',effects);save('matched/contrast',ratio)
    print('Thermal flags',sum(r['thermal'] for r in out))
    print(ratio[2])
if __name__=='__main__':main()

