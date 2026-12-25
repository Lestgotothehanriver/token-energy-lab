"""Independent consistency checks over archived v3 outputs. No torch dependency."""
import csv,math,statistics as st,json,zipfile,hashlib
from pathlib import Path
from collections import Counter
root=Path('data/rtx3080')
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-8),(a,b)
assert read(root/'choices.csv')==read(root/'calibration_choices.csv')
rows=read(root/'grid/trials.csv')
assert len(rows)==810
assert Counter(r['status'] for r in rows)=={'ok':760,'oom':50}
assert len(set((r['phase'],r['rep'],r['length'],r['micro'],r['mode']) for r in rows))==810
for r in rows:
    if r['status']=='ok':
        assert int(r['ac'])==1
        eq(int(r['end_mJ'])-int(r['start_mJ']),1000*float(r['joules']))
        assert 0<float(r['alloc'])<=float(r['reserved'])<=7168
policy=read(root/'policies.csv')
choices=read(root/'calibration_choices.csv')
assert len(choices)==300
index={(r['rep'],r['length'],r['micro'],r['mode']):r for r in rows if r['phase']=='valid'}
results={}
for row in policy:
    fit,k=row['fit'],row['rule']
    cc=[r for r in choices if r['fit']==fit and r['rule']==k]
    assert len({(r['length'],r['budget']) for r in cc})==25
    energies=[]
    for i in range(5):
        selected=[index[str(i),r['length'],r['micro'],r['mode']] for r in cc]
        assert all(float(r['alloc'])<=int(c['budget']) for r,c in zip(selected,cc))
        assert sum(int(r['tokens']) for r in selected)==1679360
        energies.append(sum(int(r['end_mJ'])-int(r['start_mJ']) for r in selected))
    results[fit,k]=energies
    eq(sum(energies)/8396800,row['mj_token'])
    eq(sum(energies)/1000,row['joules'])
for row in policy:
    fit,k=row['fit'],row['rule']
    p=results[fit,'P'];b=results[fit,k]
    eq(100*(1-sum(p)/sum(b)),row['saving'])
    vals=[100*(1-x/y) for x,y in zip(p,b)]
    eq(st.mean(vals),row['mean']);eq(st.stdev(vals),row['sd'])
    for key,m in [('low',-1),('high',1)]:eq(st.mean(vals)+m*2.77645*st.stdev(vals)/math.sqrt(5),row[key])
focus=read(root/'focus/trials.csv')
assert len(focus)==72 and sum(int(r['tokens']) for r in focus)==18874368
assert sum(int(r['tokens']) for r in rows if r['status']=='ok')==50544640
assert sum(int(r['thermal']) for r in focus)==30
for x in focus:
    assert float(x['seconds'])>0 and float(x['cuda_ms'])>0
    eq(float(x['watts'])*float(x['seconds']),x['joules'])
    eq(float(x['tps'])*float(x['seconds']),x['tokens'])
for zpath in root.glob('replication-*.zip'):
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():assert z.read(n).replace(b'\r\n',b'\n')==(root/'focus'/n).read_bytes().replace(b'\r\n',b'\n')
profiles=read(root/'profiles/summary.csv')
assert len(profiles)==7 and sum(int(r['kernels']) for r in profiles)==38875
for row in profiles:
    trace=read(root/'profiles'/(row['case']+'.csv'))
    assert len(trace)==len({r['correlation'] for r in trace})==int(row['kernels'])
    assert len({r['stream'] for r in trace})==1
    assert all(int(a['relative_ns'])+int(a['duration_ns'])<=int(b['relative_ns']) for a,b in zip(trace,trace[1:]))
    eq(sum(int(r['duration_ns']) for r in trace)/1e6,row['kernel_sum_ms'])
    eq((int(trace[-1]['relative_ns'])+int(trace[-1]['duration_ns']))/1e6,row['span_ms'])
print('PASS 882 attempts, 832 successful, 50 OOM, 69419008 timed targets, 12 policy rows, 38875 kernels')
