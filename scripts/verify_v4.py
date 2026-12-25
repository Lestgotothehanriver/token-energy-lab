"""Audit headline contrasts directly from raw integer energy endpoints."""
from pathlib import Path
import csv,json,math,statistics as st
from collections import Counter
root=Path('data/scale_v4')
def read(path):
    with (root/path).open() as f:return list(csv.DictReader(f))
def trials(directory,count):
    data=[]
    for i in range(count):
        block=json.loads((root/directory/f'{i:03}.json').read_text())
        for r in block['records']:
            if r['status']=='oom':
                assert 'joules' not in r
                continue
            e=r['end_mJ']-r['start_mJ']
            assert e>0 and math.isclose(e/r['tokens'],r['mj_token'])
            assert math.isclose(e/1000,r['watts']*r['seconds'])
            assert math.isclose(r['tps']*r['seconds'],r['tokens'])
            assert math.isfinite(r['loss']) and 0<r['alloc']<=r['reserved']<=7168
            assert 0<r['cuda_ms'] and r['ac']==r['ac_end']
            data.append(r)
    return data
def verify():
    a,b,c=trials('',96),trials('holdout',32),trials('matched',16)
    assert list(map(len,(a,b,c)))==[376,64,64]
    assert sum(r['tokens'] for r in a+b+c)==49807360
    assert len(set(r['params'] for r in a+b+c))==8
    assert sum(r['thermal'] for r in a+b+c)==135
    def table(rows):
        return {(r['rep'],r['width'],r['depth'],r['length'],r['micro']):r['end_mJ']-r['start_mJ'] for r in rows if r['mode']=='off'}
    x,y,z=map(table,[a,b,c])
    assert len(x)==280 and len(y)==len(z)==64
    primary=[];paired=[];e8=[];e16=[];sel=[]
    for i in range(8):
        gaps=[]
        for d in (512,768,1024):
            for n in (6,12):
                ratios=[x[i,d,n,l,8]/x[i,d,n,l,1] for l in (128,512)]
                gaps.append(100*(ratios[1]-ratios[0]))
        primary.append(st.mean(gaps))
        costs=lambda rule:sum(y[i,d,9,l,rule(l)] for d in (640,896) for l in (128,512))
        e8.append(costs(lambda l:8));e16.append(costs(lambda l:16));sel.append(costs(lambda l:16 if l==128 else 8))
        ratios=[z[i,640,9,l,1]*z[i,768,6,l,8]/(z[i,768,6,l,1]*z[i,640,9,l,8]) for l in (128,512)]
        paired.append(math.log(math.sqrt(math.prod(ratios))))
    assert all(j>0 for j in primary+paired)
    assert all(u<v<w for u,v,w in zip(e16,sel,e8))
    for values,expected in [(primary,[31.02,28.09,33.96]),(paired,[18.76,15.84,21.76])]:
        center=st.mean(values);margin=2.364624*st.stdev(values)/math.sqrt(8)
        numbers=[center,center-margin,center+margin]
        if values is paired:numbers=[100*math.expm1(j) for j in numbers]
        assert [round(j,2) for j in numbers]==expected
    assert [round(100*(1-sum(sel)/sum(a0)),2) for a0 in [e8,e16]]==[8.54,-3.28]
    assert sum(int(r['kernels']) for r in read('kernel_models.csv'))==369032
    replay=[r for r in read('replay.csv') if r['rule']=='energy']
    assert len(replay)==184 and all(int(r['config'])==(2 if r['length']=='128' else 1) for r in replay)
    assert sum(int(r['blocked']) for r in read('support.csv'))==8
    partial=[json.loads(f.read_text()) for f in root.glob('interrupted-*.json')]
    assert sum(len(g['records']) for g in partial)==5
    print('PASS: 512 scheduled, 504 complete, 8 allocation failures, 5 interrupted-block records excluded, 49807360 timed targets, 369032 kernels.')
if __name__=='__main__':verify()
