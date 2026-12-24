"""Audit the published trials and verify every replay against its source."""
import csv
import math
from pathlib import Path
from scripts.policy import GRID, TRANSFER, RULES, Policy, read


def rows(name):
    with Path('data', name+'.csv').open() as f:
        return list(csv.DictReader(f))


def check():
    policy = Policy(read())
    for src, count in [('raw',810),('confirm',241)]:
        trials = rows(src)
        assert len(trials)==count or (src=='confirm' and len(trials)==315)
        rounds = 5 if src=='raw' else len(trials)//63
        index = {}
        for r in trials:
            key = tuple(r[k] for k in ('phase','rep','length','micro','mode'))
            assert key not in index
            index[key] = r
            if r['status']=='oom':
                assert not r['joules'] and src=='raw'
                continue
            assert r['status']=='ok'
            n,l,k = map(int,(r['tokens'],r['length'],r['steps']))
            assert n==32*l*k and k==math.ceil(1024/l)
            assert all(math.isfinite(float(r[f])) for f in ('loss0','loss1','grad','watts'))
            assert 0<float(r['alloc'])<=float(r['reserved'])<=7168
            assert math.isclose(float(r['mj_token']),1000*float(r['joules'])/n)
            assert math.isclose(float(r['watts']),float(r['tps'])*float(r['mj_token'])/1000)
        print(src, len(index), 'attempts,', sum(r['status']=='oom' for r in trials),'OOM')
        for prefix,grid,rules in ([('',GRID,'ABCP')] if src=='raw' else
                                  [('confirm_',GRID,RULES),('transfer_',TRANSFER,RULES)]):
            replay = rows(prefix+'replay')
            seen = set()
            costs = {}
            for r in replay:
                l,b = int(r['length']),int(r['budget'])
                rule = r['rule']
                m,g,c = policy.choose(l,b,32,rule)
                assert (l,b) in grid and rule in rules
                assert int(r['accum'])==g and float(r['alloc'])<=b
                original = index['valid',r['rep'],str(l),str(m),c]
                assert all(r[k]==v for k,v in original.items())
                seen.add((rule,l,b,r['rep']))
            assert len(seen)==len(replay)==rounds*len(grid)*len(rules)
            for rule in rules:
                subset = [r for r in replay if r['rule']==rule]
                costs[rule] = sum(float(r['joules']) for r in subset)/sum(int(r['tokens']) for r in subset)
            for r in rows(prefix+'comparisons'):
                x = costs[r['rule']]
                assert math.isclose(float(r['mj_token']),x*1000)
                if r['saving']:
                    assert math.isclose(float(r['saving']),100*(1-costs['P']/x),abs_tol=1e-9)
    gradients = rows('gradients')
    assert len(gradients)==85
    print('minimum cosine',min(float(r['cosine']) for r in gradients))
    print('maximum relative L2',max(float(r['rel_l2']) for r in gradients))
    print('Verified all trials and replays.')


if __name__=='__main__':
    check()
