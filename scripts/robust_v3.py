"""Predefined diagnostics for sensitivity to calibration and workload composition."""
from scripts.analyze_v3 import *
from scripts.policy import BUDGETS
from itertools import combinations_with_replacement
def diagnostics():
    fresh=read(root/'grid/trials.csv')
    output=[];stability=[];fixed=[];filters=[]
    for label,groups in [('frozen',read()),('refit',fresh)]:
        policy=Policy(groups)
        def key(pol,l,b,rule):
            m,_,c=pol.choose(l,b,32,rule)
            return m,c
        def retrieve(l,b,k):
            rows=fresh['valid',l,k]
            assert len(rows)==5 and all(r['status']=='ok' and float(r['alloc'])<=b for r in rows)
            return rows
        # Resample the same synthetic round indices jointly across shapes.
        # Hold feasibility fixed at the five-run maximum to isolate ranking variation.
        counts=defaultdict(Counter)
        for sample in combinations_with_replacement(range(5),5):
            weight=math.factorial(5)//math.prod(math.factorial(n) for n in Counter(sample).values())
            resampled={k:[v[i] for i in sample] for k,v in groups.items() if k[0]=='cal' and all(r['status']=='ok' for r in v)}
            boot=Policy(resampled)
            for l,table in boot.table.items():
                for k,(e,_,t) in table.items():table[k]=(e,policy.table[l][k][1],t)
            for l,b in GRID:
                for rule in 'PT':counts[l,b,rule][key(boot,l,b,rule)]+=weight
        for (l,b,rule),freq in counts.items():
            assert sum(freq.values())==3125
            stability.append(dict(fit=label,length=l,budget=b,rule=rule,retention=freq[key(policy,l,b,rule)]/3125,unique=len(freq)))
        common=set.intersection(*(set(v) for v in policy.table.values()))
        for budget in BUDGETS:
            feasible=[k for k in common if max(v[k][1] for v in policy.table.values())<=budget]
            chosen=min(feasible,key=lambda k:(sum(v[k][0] for v in policy.table.values()),k))
            fixed.append(dict(fit=label,budget=budget,micro=chosen[0],mode=chosen[1]))
        def get(l,b,r):
            if r=='F':
                z=next(x for x in fixed if x['fit']==label and x['budget']==b)
                return retrieve(l,b,(z['micro'],z['mode']))
            return retrieve(l,b,key(policy,l,b,r))
        for rule in 'ABCDTF':
            for panel in ('all','384','different'):
                use=[(l,b) for l,b in GRID if panel=='all' or (panel=='384' and l==384) or (panel=='different' and get(l,b,rule)!=get(l,b,'P'))]
                if not use:continue
                def totals(r):
                    rr=[get(l,b,r) for l,b in use]
                    return [dict(rep=i,joules=total(a,'joules'),seconds=total(a,'seconds'),tokens=total(a,'tokens'),alloc=max(float(x['alloc']) for x in a)) for i,a in enumerate(zip(*rr))]
                output.append(dict(fit=label,baseline=rule,panel=panel,cells=len(use),**compare(totals(rule),totals('P'))))
            pairs=[(a,b) for l,budget in GRID for a,b in zip(get(l,budget,rule),get(l,budget,'P')) if not (int(a['mask'])|int(b['mask']))&32]
            if pairs:
                a,b=zip(*pairs)
                filters.append(dict(fit=label,baseline=rule,pairs=len(pairs),saving=100*(1-total(b,'joules')/total(a,'joules'))))
    save('ranking_stability',stability);save('fixed_by_budget',fixed);save('diagnostics',output);save('clear_only',filters)
if __name__=='__main__':diagnostics()
