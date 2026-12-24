"""Post hoc diagnostics, using only the archived traces. Run from repository root."""
import csv
from collections import defaultdict
from statistics import median
from pathlib import Path
from math import isclose
D=Path("data")

def read(name):
    with (D/(name+'.csv')).open() as fp:
        return list(csv.DictReader(fp))

def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def clear(row):
    return not (int(row['throttle0']) | int(row['throttle1'])) & 0x20

def total(rows,col):
    return sum(float(r[col]) for r in rows)

def compare(a,b):
    """b relative to a. Pool equal-work pairs before taking ratios."""
    assert a and len(a)==len(b) and total(a,'tokens')==total(b,'tokens')
    def stats(rows):
        sec=sum(float(r['ms_step'])*int(r['steps'])/1000 for r in rows)
        j=total(rows,'joules')
        return sec,j/sec,j
    ta,wa,ja=stats(a)
    tb,wb,jb=stats(b)
    assert isclose(tb/ta*wb/wa,jb/ja)
    return dict(n=len(a),time=tb/ta,power=wb/wa,energy=jb/ja,
                saving=100*(1-jb/ja),J0=ja,J1=jb,W0=wa,W1=wb,
                seconds0=ta,seconds1=tb,
                peak_ratio=total(b,'alloc')/total(a,'alloc'))

def intensity(m,L):
    M=m*L
    K,N=768,3072
    return M*K*N/(M*K+K*N+M*N)

def main():
    trials=[r for r in read('raw') if r['phase']=='valid' and r['status']=='ok']
    rows={(int(r['rep']),int(r['length']),int(r['micro']),r['mode']):r for r in trials}
    assert len(rows)==425
    pairs=[]
    for L in [128,256,384,512,1024]:
        for m,c,m2,c2 in [(1,'off',8,'off'),(8,'off',8,'all')]+[(i,'off',i*2,'off') for i in [1,2,4,8,16]]:
            for filt in [False,True]:
                ab=[]
                for rep in range(5):
                    a,b=[rows.get((rep,L,mm,cc)) for mm,cc in [(m,c),(m2,c2)]]
                    if a and b and (not filt or clear(a) and clear(b)):
                        ab.append((a,b))
                if ab:
                    pairs.append(dict(length=L,m0=m,c0=c,m1=m2,c1=c2,clear_only=int(filt),
                                      intensity0=intensity(m,L),intensity1=intensity(m2,L),**compare(*zip(*ab))))
    save('hardware_pairs',pairs)
    pooled=defaultdict(list)
    sensitivity=[]
    for name in ['replay','confirm_replay','transfer_replay']:
        grid=defaultdict(dict)
        for r in read(name):
            grid[r['rule']][r['length'],r['budget'],r['rep']]=r
        for rule in sorted(set(grid)-{'P'}):
            x,y=grid[rule],grid['P']
            assert x.keys()==y.keys()
            for filt in [False,True]:
                ab=[(x[k],y[k]) for k in x if not filt or clear(x[k]) and clear(y[k])]
                sensitivity.append(dict(panel=name,base=rule,clear_only=int(filt),**compare(*zip(*ab))))
            if name!='transfer_replay' and rule in 'BC':
                for k in x:
                    for group in ('all',k[0]):
                        pooled[rule,group].append((x[k],y[k]))
    save('hardware_filter',sensitivity)
    results=[dict(base=r,length=l,**compare(*zip(*ab))) for (r,l),ab in pooled.items()]
    save('hardware_mix',results)
    for source in ['raw','confirm']:
        matched=[r for r in read('states') if r['source']==source]
        print(source,len(matched),[round(median(float(r[col+'_ratio']) for r in matched),3)
                for col in ['mhz1','watts','ms_step','mj_token']])
    for r in results:
        if r['length']=='all':
            assert abs(r['saving']-{'C':32.754824,'B':5.932441}[r['base']])<1e-5
            print(r)
if __name__=='__main__':
    main()
