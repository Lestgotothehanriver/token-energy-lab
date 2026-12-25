"""Freeze workload choices using only synthetic observations."""
from scripts.analyze_v3 import *
groups=defaultdict(list)
for i in range(360):
    x=json.loads((root/'grid'/f'{i:03}.json').read_text())
    assert x['phase']=='cal'
    groups['cal',x['length'],(x['micro'],x['mode'])].append(x)
assert len(groups)==72 and all(len(v)==5 for v in groups.values())
print(Counter(r['status'] for v in groups.values() for r in v))
rows=[]
for label,policy in [('frozen',Policy(read())),('refit',Policy(groups))]:
    print(label,policy.fixed)
    for l,b in GRID:
        for rule in RULES:
            m,g,c=policy.choose(l,b,32,rule)
            rows.append(dict(fit=label,length=l,budget=b,rule=rule,micro=m,accum=g,mode=c))
save('calibration_choices',rows)
