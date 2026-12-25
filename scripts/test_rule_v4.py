from scripts.analysis_v4 import *
from scripts.holdout_v4 import design as schedule
def main():
    folder=root/'holdout'
    assert json.loads((folder/'device.json').read_text())['protocol_sha256']==hashlib.sha256(Path('holdout_v4.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    idx={};out=[];pos=Counter()
    for i,(q,d,n,l,order) in enumerate(schedule()):
        obj=json.loads((folder/f'{i:03}.json').read_text())
        assert obj['key']==[q,d,n,l,list(order)] and len(obj['records'])==2
        for j,(c,r) in enumerate(zip(order,obj['records'])):
            pos[d,l,c,j]+=1
            assert r['seed']==2040+q and r['params']==d*(13314+n*(12*d+13))
            assert [r[k] for k in ('rep','width','depth','length','micro','mode')]==[q,d,n,l,*modes[c]]
            assert r['ac']==r['ac_end']==1
            out.append(dict(block=i,position=j,**{k:v for k,v in r.items() if k!='samples'}))
            if r['status']=='oom':continue
            assert r['status']=='ok' and math.isfinite(r['loss'])
            assert r['tokens']==262144==r['steps']*32*l
            assert r['joules']==(r['end_mJ']-r['start_mJ'])/1000>0
            assert 0<r['alloc']<=r['reserved']<=7168 and r['cuda_ms']>0
            assert math.isclose(r['joules'],r['watts']*r['seconds'])
            mask=r['throttle0']|r['throttle1']
            for sample in r['samples']:mask|=sample[-1]
            assert mask==r['mask'] and bool(mask&32)==r['thermal']
            idx[d,l,q,r['micro']]=r
    assert len(out)==64 and set(pos.values())=={4}
    save('holdout/trials',out)
    print(Counter((r['status'],r.get('thermal')) for r in out))
    assert len(idx)==64
    estimates=[];blocks=[]
    values={}
    for d in (640,896):
        for l in lengths:
            for clear in (0,1):
                a=[];b=[];reps=[]
                for q in rounds:
                    u,v=idx[d,l,q,8],idx[d,l,q,16]
                    if clear and (u['thermal'] or v['thermal']):continue
                    a.append(u['joules']);b.append(v['joules']);reps.append(q)
                vals=[100*(1-y/x) for x,y in zip(a,b)]
                if not clear:values[d,l]=vals
                estimates.append(dict(width=d,length=l,clear=clear,pooled=100*(1-sum(b)/sum(a)) if a else None,rounds=str(reps),**stats(vals)))
        estimates.append(dict(width=d,length='short-long',clear=0,**stats([x-y for x,y in zip(values[d,128],values[d,512])])))
    save('holdout/effects',estimates)
    res=[]
    for base in [8,16]:
        base_j=[];rule_j=[];clear_a=[];clear_b=[]
        for q in rounds:
            a=b=0
            for d,l in itertools.product((640,896),lengths):
                sel=16 if l==128 else 8
                first,second=idx[d,l,q,base],idx[d,l,q,sel]
                a+=first['joules'];b+=second['joules']
                if not (idx[d,l,q,8]['thermal'] or idx[d,l,q,16]['thermal']):
                    clear_a.append(first['joules']);clear_b.append(second['joules'])
            blocks.append(dict(baseline=base,rep=q,J0=a,J1=b,saving=100*(1-b/a)))
            base_j.append(a);rule_j.append(b)
        res.append(dict(baseline=base,pooled=100*(1-sum(rule_j)/sum(base_j)),clear_cells=len(clear_a),clear_saving=100*(1-sum(clear_b)/sum(clear_a)) if clear_a else None,**stats([100*(1-y/x) for x,y in zip(base_j,rule_j)])))
    a,b=sorted(res,key=lambda r:r['p_sign'])
    a['holm']=min(1,2*a['p_sign']);b['holm']=max(a['holm'],b['p_sign'])
    save('holdout/policy',res);save('holdout/rounds',blocks)
    print(res)
if __name__=='__main__':main()
