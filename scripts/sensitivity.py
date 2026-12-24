import statistics as st
from scripts.policy import GRID, Policy, read
from scripts.analyze import save, change


def main():
    groups = read()
    results = []
    for first in (0,2):
        policy = Policy(groups, first)
        table = policy.table
        common = set.intersection(*(set(v) for v in table.values()))
        for l,b in GRID:
            keys = [k for k in common if max(v[k][1] for v in table.values())<=b]
            fixed = min(keys, key=lambda k: sum(v[k][0] for v in table.values()))
            decisions = {'budget_fixed':fixed}
            for rule in 'ABCP':
                m,_,mode = policy.choose(l,b,32,rule)
                decisions[rule] = m,mode
            for name,key in decisions.items():
                rows = groups['valid',l,key]
                assert len(rows)==5 and all(r['status']=='ok' and float(r['alloc'])<=b for r in rows)
                results.append(dict(first_rep=first,rule=name,length=l,budget=b,micro=key[0],mode=key[1],
                                    joules=sum(float(r['joules']) for r in rows)))
        sums = {name:sum(r['joules'] for r in results if r['rule']==name and r['first_rep']==first)
                for name in decisions}
        print(first,{name: -change(sums['P'],total) for name,total in sums.items()})
    save('sensitivity',results)
    for phase in ('cal','valid'):
        for i in range(5):
            rows = [rs[i] for (p,l,k),rs in groups.items() if p==phase and rs[i]['status']=='ok']
            print(phase,i,len(rows),*[round(st.mean(float(r[k]) for r in rows),2)
                                      for k in ['temp1','mhz1','watts','mj_token']])
    residuals = []
    for (p,l,k),rows in groups.items():
        if p!='valid' or any(r['status']!='ok' for r in rows):
            continue
        for name in ('temp1','mhz1','mj_token'):
            avg = st.mean(float(r[name]) for r in rows)
            for r in rows:
                r[name+'_delta'] = float(r[name])/avg-1
        residuals.extend(rows)
    for name in ('temp1','mhz1'):
        print(name,st.correlation([r[name+'_delta'] for r in residuals],
                                  [r['mj_token_delta'] for r in residuals]))


if __name__=='__main__':
    main()
