"""Secondary screens and diagnostics, added after inspecting the first panel."""
from scripts.analysis_v4 import *
def check(x):
    screens=[]
    for key in ['all','clear_four','drop_first','drop_split_rounds','minimum_1.5s']:
        v=[];counts=[]
        for q in rounds:
            vs=[]
            for s in shapes:
                z=[x[*s,l,c,q] for l in lengths for c in [0,1]]
                if key=='clear_four' and any(r['thermal'] for r in z):continue
                if key=='drop_first' and q==0:continue
                if key=='drop_split_rounds' and q in (0,6):continue
                if key=='minimum_1.5s' and min(r['seconds'] for r in z)<1.5:continue
                vs.append(100*(z[3]['joules']/z[2]['joules']-z[1]['joules']/z[0]['joules']))
            if vs:v.append(st.mean(vs));counts.append(len(vs))
        screens.append(dict(screen=key,counts=str(counts),**stats(v)))
    save('sensitivity',screens)
    # Diagnose how often common support, rather than predicted cost, removes m=16.
    rows=[]
    for s,l,b in itertools.product(shapes,lengths,(4096,7168)):
        def ok(z,c):return all(x[*z,l,c,q]['status']=='ok' for q in rounds)
        def fits(z,c):return ok(z,c) and max(x[*z,l,c,q]['alloc'] for q in rounds)<=b
        if not fits(s,1):continue
        donors=[z for z in shapes if z!=s and ok(z,2)]
        rows.append(dict(width=s[0],depth=s[1],length=l,budget=b,target16=int(fits(s,2)),n_donors16=len(donors),blocked=int(fits(s,2) and len(donors)<5)))
    save('support',rows)
    print('masking',sum(r['blocked'] for r in rows))
    for l in lengths:
        rr=[100*(1-x[*s,l,1,q]['joules']/x[*s,l,0,q]['joules']) for s in shapes for q in rounds]
        print(l,st.mean(rr),min(rr),max(rr))
    print('completed work',376*65536+64*262144)
if __name__=='__main__':check(audit())
