"""Build vector figures from audited observations only."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scripts.analyze_v3 import root,load,Path
from scripts.policy import LENGTHS
out=Path('figures/rtx3080')
out.mkdir(parents=True,exist_ok=True)
colors=['#15476B','#D65822','#008476','#894F94','#807023']
mpl.rcParams.update({'font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#7B8891','axes.labelcolor':'#102F46','axes.axisbelow':True,'pdf.fonttype':42,'axes.linewidth':.6,'lines.linewidth':1.3,'legend.frameon':False,'legend.fontsize':7,'xtick.major.size':2,'ytick.major.size':2})
def chart(y,x):
    fig,ax=plt.subplots(figsize=(3.45,2.35),layout='constrained')
    ax.grid(axis='y',color='#DDE4E8',lw=.5)
    ax.set(xlabel=x,ylabel=y)
    return ax
def save(name):
    plt.savefig(out/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close()
focus=load(root/'focus_paired.csv')
ax=chart('Full checkpoint savings (%)','Sequence length')
ls=[128,256,512,1024]
for i,lab in enumerate(('All pairs','Thermally clear')):
    rr=[r for r in focus if r['change']=='off_to_all' and int(r['clear'])==i]
    ax.scatter([ls.index(int(r['length']))+(i-.5)*.16 for r in rr],[float(r['saving']) for r in rr],marker='os'[i],s=21,color=colors[i],label=lab)
ax.set_xticks(range(4),ls);ax.axhline(0,color='0.3',lw=.6);ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.17));save('thermal')
ax=chart('Change (%)','Sequence length')
for i,(k,label) in enumerate([('time_change','Time'),('power_change','Power'),('saving','Energy')]):
    rr=[r for r in focus if r['change']=='1to8' and r['clear']=='0']
    ax.bar(np.arange(4)+(i-1)*.24,[float(r[k])*(-1 if i==2 else 1) for r in rr],.23,color=colors[i],label=label)
ax.set_xticks(range(4),ls);ax.axhline(0,color='0.3',lw=.6);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17));save('decomposition')

if not (root/"conditions.csv").exists():raise SystemExit(0)
rows=load(root/'conditions.csv')
idx={(int(r['length']),int(r['micro']),r['mode'],r['metric']):r for r in rows if r['phase']=='valid' and int(r['n'])==5}
ms=[1,2,4,8,16,32]
for swap in (0,1):
    ax=chart('Energy (mJ / target)','Sequence length' if swap else 'Sequences per pass')
    for i,v in enumerate([1,2,4,8] if swap else LENGTHS):
        keys=[(l,v) for l in LENGTHS] if swap else [(v,m) for m in ms]
        rr=[idx[l,m,'off','mj_token'] for l,m in keys if (l,m,'off','mj_token') in idx]
        ax.plot(range(len(rr)),[float(r['mean']) for r in rr],marker='os^Dv'[i],ms=4,label=('m = ' if swap else 'L = ')+str(v),color=colors[i])
    ax.set_xticks(range(5 if swap else 6),LENGTHS if swap else ms)
    ax.legend(ncol=2);save('length' if swap else 'microbatch')
ax=chart('Energy (mJ / target)','Peak allocated memory (MiB)')
for i,mode in enumerate(['off','half','all']):
    for m in ms:
        if (512,m,mode,'alloc') not in idx:continue
        x,y=[float(idx[512,m,mode,k]['mean']) for k in ['alloc','mj_token']]
        ax.scatter(x,y,s=19,color=colors[i],marker='os^'[i],label=mode if m==1 else None)
ax.legend();save('memory')
paired=load(root/'grid_paired.csv')
ax=chart('Change (%)','Sequence length')
for i,(k,label) in enumerate([('peak_change','Peak allocation'),('saving','Energy')]):
    vals=[float(r[k])*(1 if i==0 else -1) for r in paired if r['change']=='off_to_all' and r['clear']=='0']
    ax.bar(np.arange(5)+(i-.5)*.34,vals,.33,color=colors[i],label=label)
ax.axhline(0,color='0.3',lw=.6);ax.set_xticks(range(5),LENGTHS);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2);save('checkpoint')
ax=chart('P savings (%)','Comparison policy')
for i,lab in enumerate(('frozen','refit')):
    rr=[r for r in load(root/'policies.csv') if r['fit']==lab and r['rule']!='P']
    ax.errorbar(np.arange(5)+(i-.5)*.2,[float(r['mean']) for r in rr],yerr=[float(r['high'])-float(r['mean']) for r in rr],fmt='os'[i],ms=4,color=colors[i],capsize=2,label=lab)
ax.axhline(0,color='0.3',lw=.6);ax.set_xticks(range(5),list('ABCDT'));ax.legend(ncol=2);save('policies')
