import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.hardware import read
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,1,figsize=(3.28,3.7),layout='constrained')
for ax,m,title in zip(axs,[1,8],['a   Microbatch 1 to 8, no checkpoints','b   Full checkpointing at microbatch 8']):
    ax.set_title(title,loc='left',fontsize=8,fontweight='bold')
    ax.axhline(0,color='#8896a1',lw=.7)
    for f,mark,col,lab in [(0,'o','#164f72','All pairs'),(1,'s','#be5321','Flag clear at both ends')]:
        rows=[r for r in read('hardware_pairs') if int(r['m0'])==m and r['m1']=='8' and int(r['clear_only'])==f]
        vals=[float(r['saving']) for r in rows]
        ax.plot(range(5),vals,marker=mark,color=col,label=lab,lw=1.2,ls='--' if f else '-',ms=4,mfc='white' if f else col)
    ax.set_xticks(range(5),[128,256,384,512,1024])
    ax.set_ylabel('Energy saved')
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='y',alpha=.2)
axs[0].legend(frameon=False,fontsize=7,ncol=2,loc='lower left',handlelength=1.5)
axs[0].set_ylim(-4,86)
axs[1].set_xlabel('Sequence length (tokens)')
fig.savefig('figures/thermal.pdf')
