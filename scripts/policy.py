"""Fit on synthetic trials only. Budgets refer to peak allocated MiB."""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

LENGTHS = (128, 256, 384, 512, 1024)
BUDGETS = (2048, 3072, 4096, 5120, 8192)
GRID = [(l, b) for l in LENGTHS for b in BUDGETS]
TRANSFER = [(l,b) for l in (192,768) for b in (2560,3584,4608,5632)]
RULES = 'ABCDTP'


def read(path='data/raw.csv'):
    groups = defaultdict(list)
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            groups[r['phase'], int(r['length']), (int(r['micro']), r['mode'])].append(r)
    return groups


class Policy:
    def __init__(self, groups, first_rep=0):
        fit = defaultdict(dict)
        for (phase, length, key), rows in groups.items():
            if phase != 'cal' or len(rows) != 5 or any(r['status'] != 'ok' for r in rows):
                continue
            fit[length][key] = (st.mean(float(r['mj_token']) for r in rows[first_rep:]),
                                max(float(r['alloc']) for r in rows),
                                st.mean(float(r['ms_step']) for r in rows[first_rep:]))
        self.table = dict(fit)
        common = set.intersection(*(set(v) for v in fit.values()))
        feasible = [k for k in common if max(v[k][1] for v in fit.values()) <= min(BUDGETS)]
        self.fixed = min(feasible, key=lambda k: sum(v[k][0] for v in fit.values()))

    def predict(self, length):
        if length in self.table:
            return self.table[length]
        lo = max(l for l in self.table if l < length)
        hi = min(l for l in self.table if l > length)
        t = (length-lo)/(hi-lo)
        a, b = self.table[lo], self.table[hi]
        return {k: ((1-t)*a[k][0]+t*b[k][0], b[k][1],
                    (1-t)*a[k][2]+t*b[k][2]) for k in a.keys() & b.keys()}

    def choose(self, length, budget, batch=32, rule='P'):
        if batch != 32 or not 128 <= length <= 1024:
            raise ValueError('outside calibration range')
        estimates = self.predict(length)
        keys = [k for k, (_, mem, _) in estimates.items() if mem <= budget and batch % k[0] == 0]
        if not keys:
            raise ValueError('no feasible calibration point')
        if rule == 'A':
            k = (1, 'off')
        elif rule == 'B':
            k = min(keys, key=lambda k: (-k[0], estimates[k][0], k))
        elif rule == 'C':
            k = self.fixed
        elif rule == 'D':
            k = max(k for k in keys if k[1] == 'off')
        elif rule == 'T':
            k = min(keys, key=lambda k: (estimates[k][2], k))
        elif rule == 'P':
            k = min(keys, key=lambda k: (estimates[k][0], k))
        else:
            raise ValueError(rule)
        if k not in keys:
            raise ValueError('infeasible baseline')
        return k[0], batch//k[0], k[1]


if __name__ == '__main__':
    import sys
    print(Policy(read()).choose(*map(int, sys.argv[1:])))


