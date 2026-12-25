from scripts.analysis_v4 import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#7B8891','axes.labelcolor':'#132f46','axes.axisbelow':True,'pdf.fonttype':42,'axes.linewidth':.6,'legend.frameon':False,'legend.fontsize':7,'xtick.major.size':2,'ytick.major.size':2})
out=Path('figures/scale_v4');out.mkdir(parents=True,exist_ok=True)
def read(p):
    with (root/(p+'.csv')).open() as f:return list(csv.DictReader(f))
blue='#124866';orange='#c4461a';teal='#017974'
def axes(h=2.18):
    fig,ax=plt.subplots(figsize=(3.38,h),layout='constrained')
    return ax
def save(name):plt.savefig(out/(name+'.pdf'),metadata={'CreationDate':None});plt.close()
a=axes(2.4)
for i,l in enumerate(lengths):
    rr=[r for r in read('effects') if r['change']=='1to8' and r['screen']=='all' and int(r['length'])==l]
    a.errorbar([float(r['mean']) for r in rr],np.arange(6)+.11*(2*i-1),xerr=[float(r['high'])-float(r['mean']) for r in rr],capsize=2,fmt='os'[i],color=[blue,orange][i],ms=4,label=f'L = {l}')
a.set_yticks(range(6),[f'{d} × {n}' for d,n in shapes]);a.invert_yaxis();a.grid(axis='x',alpha=.3)
a.set(xlim=(0,90),xlabel='Energy saved from m = 1 to 8 (%)',ylabel='Width × layers')
a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.96));save('effects')
a=axes(2.05)
for i,r in enumerate(read('contrasts')[:7]):
    v=json.loads(r['values'])
    if i:a.plot(range(1,9),v,color='#95adba',lw=.75,alpha=.7)
v=json.loads(read('contrasts')[0]['values'])
a.plot(range(1,9),v,'o-',ms=4,color=teal,lw=2)
a.grid(axis='y',alpha=.3);a.axhline(0,lw=.6,color='0.4')
a.set(xlabel='Round',ylabel='Short − long (pp)',xticks=range(1,9));save('rounds')
a=axes(2.22)
for i,r in enumerate(read('holdout/policy')):
    v=json.loads(r['values'])
    a.plot(range(1,9),v,marker=['o','s'][i],ms=4,color=[blue,orange][i],label='vs. fixed '+r['baseline'])
a.axhline(0,color='0.4',lw=.7);a.grid(axis='y',alpha=.25);a.set(xlabel='New-model round',ylabel='Frozen rule savings (%)',xticks=range(1,9),ylim=(-6,12));a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.96));save('transfer')
a=axes(2.25)
rows=read('kernel_models')
for j,k in enumerate(['depth','passes','params']):
    values=[st.mean(float(r['ape_'+k]) for r in rows if (r['depth']=='9')==extra) for extra in [False,True]]
    x=np.array([0,1])+(j-1)*.245
    a.bar(x,values,.225,color=[blue,teal,orange][j],label=['Layers × passes','Passes','Params × passes'][j])
    for t,y in zip(x,values):a.text(t,y+1.1,f'{y:.1f}',ha='center',fontsize=7)
a.set(xticks=[0,1],xticklabels=['Six-model folds','Two new models'],ylim=(0,58),ylabel='Count error (MAPE, %)')
a.grid(axis='y',alpha=.25);a.legend(loc='upper right',fontsize=6.8);save('count')
a=axes(2.3)
for j,l in enumerate(['128','512']):
    rr=[r for r in read('matched/effects') if r['clear']=='0' and r['length']==l]
    x=np.array([0,1])+j*.09-.045
    vals=np.array([json.loads(r['values']) for r in rr])
    color=[blue,orange][j]
    a.plot(x,vals,color=color,alpha=.22,lw=.85)
    a.errorbar(x,[float(r['mean']) for r in rr],yerr=[float(r['high'])-float(r['mean']) for r in rr],color=color,capsize=3,fmt=['o-','s-'][j],ms=4,lw=1.8,label='L = '+l)
a.set(xticks=[0,1],xticklabels=['m = 1','m = 8'],xlim=(-.25,1.25),ylim=(0,65),ylabel='9-layer energy premium (%)')
a.grid(axis='y',alpha=.3);a.legend(loc='upper right');save('matched')
