import csv
import timeit
import statistics as st
from scripts.policy import read, Policy, GRID, LENGTHS, BUDGETS


def save(name, rows):
    with open('data/'+name+'.csv','w',newline='') as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(a):
    mean = st.mean(a)
    sd = st.stdev(a)
    half = {3:4.303,4:3.182,5:2.776}[len(a)]*sd/len(a)**.5
    return dict(mean=mean, median=st.median(a), sd=sd, low=mean-half, high=mean+half)


def change(a,b):
    return 100*(a/b-1)


def main(confirm=False, transfer=False):
    from scripts.policy import RULES, GRID, TRANSFER
    cells_used = TRANSFER if transfer else GRID
    rules = RULES if confirm else 'ABCP'
    groups = read()
    assert len(groups)==162
    summaries = []
    for (p,l,k), rows in sorted(groups.items()):
        assert [int(r['rep']) for r in rows]==list(range(5))
        if any(r['status']!='ok' for r in rows):
            print('excluded',p,l,k,sum(r['status']=='oom' for r in rows))
            continue
        for col in 'mj_token ms_step tps watts alloc reserved loss0 loss1 grad temp1 mhz1 util1'.split():
            summaries.append(dict(phase=p,length=l,micro=k[0],mode=k[1],metric=col,
                                  **stats([float(r[col]) for r in rows])))
    if not confirm:
        save('summary',summaries)
    policy = Policy(groups)
    prefix = 'transfer_' if transfer else ('confirm_' if confirm else '')
    if confirm:
        groups = read('data/confirm.csv')
    n = min(len(v) for v in groups.values()) if confirm else 5
    assert 3 <= n <= 5
    profiles = []
    for l,b in cells_used:
        for rule in rules:
            m,g,mode = policy.choose(l,b,32,rule)
            for row in groups['valid',l,(m,mode)][:n]:
                assert row['status']=='ok' and float(row['alloc'])<=b
                profiles.append(dict(rule=rule,budget=b,accum=g,**row))
    assert len(profiles)==len(cells_used)*len(rules)*n
    save(prefix+'replay',profiles)

    def totals(rule, cells=cells_used, reps=range(5)):
        rows = [r for r in profiles if r['rule']==rule and
                (int(r['length']),r['budget']) in cells and int(r['rep']) in reps]
        j = sum(float(r['joules']) for r in rows)
        tokens = sum(int(r['tokens']) for r in rows)
        dt = sum(float(r['ms_step'])*int(r['steps']) for r in rows)/1000
        return dict(rule=rule,joules=j,tokens=tokens,mj_token=1000*j/tokens,seconds=dt,
                    tps=tokens/dt,peak=max(float(r['alloc']) for r in rows),
                    mean_peak=st.mean(float(r['alloc']) for r in rows))

    def savings(rule, cells, reps=range(5)):
        return -change(totals('P',cells,reps)['mj_token'],totals(rule,cells,reps)['mj_token'])

    cells, summary = [], []
    prop = totals('P')
    for rule in rules[:-1]:
        base = totals(rule)
        values = []
        for l,b in cells_used:
            val = savings(rule,[(l,b)])
            values.append(val)
            cells.append(dict(length=l,budget=b,baseline=rule,saving=val,
                              time_change=change(totals('P',[(l,b)])['seconds'],totals(rule,[(l,b)])['seconds'])))
        s = stats([savings(rule,cells_used,[i]) for i in range(n)])
        summary.append(dict(**base,saving=savings(rule,cells_used),cell_mean=st.mean(values),
                            best=max(values),best_cell=str(cells_used[values.index(max(values))]),
                            time_change=change(prop['seconds'],base['seconds']),
                            peak_change=change(prop['peak'],base['peak']),
                            avg_peak_change=change(prop['mean_peak'],base['mean_peak']),
                            held384='' if transfer else savings(rule,[(384,b) for b in BUDGETS]),
                            held3072='' if transfer else savings(rule,[(l,3072) for l in LENGTHS]),**s))
    summary.append(prop)
    save(prefix+'comparisons',summary)
    save(prefix+'cells',cells)
    for row in summary:
        print(row)
    if confirm:
        return
    cal = [r for (p,l,k),rs in groups.items() if p=='cal' for r in rs]
    us = timeit.repeat(lambda:[policy.choose(l,b) for l,b in GRID],number=1000,repeat=5)
    print('calibration seconds, measured joules, median lookup us',
          sum(float(r['elapsed']) for r in cal),sum(float(r['joules'] or 0) for r in cal),
          st.median(us)*1000/len(GRID))


if __name__ == '__main__':
    import sys
    main('--confirm' in sys.argv)
    if '--confirm' in sys.argv:
        main(True, True)
        pooled = []
        for path in ('data/replay.csv','data/confirm_replay.csv'):
            with open(path) as f:
                pooled.extend(csv.DictReader(f))
        def total(rule, field):
            return sum(float(r[field]) for r in pooled if r['rule']==rule)
        combined = []
        def energy_in_cell(rule,l,b):
            return sum(float(r['joules']) for r in pooled if r['rule']==rule and
                       int(r['length'])==l and int(r['budget'])==b)
        for rule in 'ABCP':
            rows = [r for r in pooled if r['rule']==rule]
            tokens = int(total(rule,'tokens'))
            j = total(rule,'joules')
            t = sum(float(r['ms_step'])*int(r['steps']) for r in rows)/1000
            assert len(rows)==250 and tokens==int(total('P','tokens'))
            effects = [100*(1-energy_in_cell('P',l,b)/energy_in_cell(rule,l,b)) for l,b in GRID]
            combined.append(dict(rule=rule,tokens=tokens,joules=j,mj_token=j*1000/tokens,
                                 saving=100*(1-total('P','joules')/j),seconds=t,tps=tokens/t,
                                 cell_mean=st.mean(effects),best=max(effects),
                                 best_cells=str([c for c,v in zip(GRID,effects) if v==max(effects)])))
        save('pooled',combined)
