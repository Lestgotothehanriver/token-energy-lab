import csv, io, json, math, sys, zipfile, hashlib
from pathlib import Path
from collections import Counter
from scripts.replicate import schedule
p=Path(sys.argv[1])
z=zipfile.ZipFile(p)
assert z.testzip() is None
meta=json.loads(z.read('device.json'))
print(meta)
assert meta['gpu']==sys.argv[2]
def rows(name):
    return list(csv.DictReader(io.StringIO(z.read(name+'.csv').decode())))
t=rows('trials')
smoke=p.name.startswith('smoke')
assert len(t)==(3 if smoke else 72)
counts=Counter()
samples=Counter()
if 'telemetry.csv' in z.namelist():
    for r in rows('telemetry'):
        i=int(r['trial'])
        samples[i]+=1
        assert int(r['mask']) & ~int(t[i]['mask'])==0
for i,(r,key) in enumerate(zip(t,schedule(smoke),strict=True)):
    rep,l,m,c=key
    assert (int(r['rep']),int(r['length']),int(r['micro']),r['mode'])==key
    counts[l,m,c]+=1
    assert int(r['trial'])==i and int(r['steps'])*32*l==int(r['tokens'])==(16384 if smoke else 262144)
    j=float(r['joules'])
    assert j>0 and j==(int(r['end_mJ'])-int(r['start_mJ']))/1000
    assert math.isfinite(float(r['loss'])) and samples[i]==int(r['samples'])
    assert math.isclose(float(r['mj_token']),1000*j/int(r['tokens']))
    if i: assert int(r['start_mJ'])>=int(t[i-1]['end_mJ'])
assert set(counts.values())=={1 if smoke else 6}
summary={(int(r['length']),r['change'],int(r['clear_only'])):r for r in rows('summary')}
for l in sorted({k[0] for k in counts}):
    group=[r for r in t if int(r['length'])==l]
    for change,modes in [('off_to_all',[(8,'off'),(8,'all')]),('1to8',[(1,'off'),(8,'off')])]:
        a,b=[[r for r in group if (int(r['micro']),r['mode'])==k] for k in modes]
        for clear in (0,1):
            pairs=[(x,y) for x,y in zip(a,b,strict=True) if not clear or not (int(x['mask'])|int(y['mask']))&32]
            r=summary.get((l,change,clear))
            if not pairs:
                assert r is None
                print(l,change,clear,'no eligible pairs')
                continue
            j0,j1=[sum(float(x['joules']) for x in g) for g in zip(*pairs)]
            vals=[100*(1-float(y['joules'])/float(x['joules'])) for x,y in pairs]
            assert int(r['n'])==len(vals) and int(r['rounds_saving'])==sum(v>0 for v in vals)
            for k,v in dict(saving=100*(1-j1/j0),minimum=min(vals),maximum=max(vals),J0=j0,J1=j1).items():
                assert math.isclose(float(r[k]),v,abs_tol=1e-9)
            print(l,change,clear,round(float(r['saving']),4),[round(v,3) for v in vals])
print('PASS',len(t),counts,'samples',sum(samples.values()),'sha256',hashlib.sha256(p.read_bytes()).hexdigest())
