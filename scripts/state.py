"""Descriptive, post hoc matched-shape comparison of NVML reason flags."""
import csv
import statistics as st
from collections import defaultdict
from scripts.analyze import save


def main():
    result = []
    for source in ('raw','confirm'):
        with open('data/'+source+'.csv') as f:
            rows = [r for r in csv.DictReader(f) if r['phase']=='valid' and r['status']=='ok']
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            flag = [bool(int(row['throttle'+t]) & 32) for t in '01']
            if flag[0]==flag[1]:
                groups[row['length'],row['micro'],row['mode']][flag[0]].append(row)
        print(source, len(rows), 'SW thermal at end',sum(bool(int(r['throttle1'])&32) for r in rows),
              'HW thermal at end',sum(bool(int(r['throttle1'])&64) for r in rows))
        for (l,m,c),g in groups.items():
            if not g[True] or not g[False]:
                continue
            point = dict(source=source,length=l,micro=m,mode=c,n_on=len(g[True]),n_off=len(g[False]))
            for col in ('mj_token','ms_step','watts','temp1','mhz1'):
                a,b = [st.mean(float(r[col]) for r in g[flag]) for flag in (True,False)]
                point[col+'_ratio'] = a/b
            result.append(point)
        here = [r for r in result if r['source']==source]
        print(len(here),'matched', {k:round(st.median(r[k] for r in here),3)
                                   for k in here[0] if k.endswith('_ratio')} if here else {})
    save('states',result)


if __name__=='__main__':
    main()
