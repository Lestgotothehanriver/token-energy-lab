from pathlib import Path
import csv
from scripts.policy import Policy, read, LENGTHS, BUDGETS

ROOT = Path('.')
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = ROOT / "figures"
DATA = ROOT / "data"
BLACK = "#202123"
RED = "#ad351b"
BLUE = "#155683"
GRAY = "#5c6065"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": BLACK,
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "axes.labelpad": 2,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "lines.linewidth": 1.35,
        "svg.hashsalt": "token-energy-lab",
        "svg.fonttype": "path",
    }
)


def save(fig, name):
    for suffix, metadata in [
        ("pdf", {"ModDate": None, "CreationDate": None}),
        ("svg", {"Date": None}),
    ]:
        fig.savefig(
            OUT / f"{name}.{suffix}",
            bbox_inches="tight",
            pad_inches=0.055,
            metadata=metadata,
            facecolor="white",
        )
    plt.close(fig)



rows = list(csv.DictReader((DATA/'summary.csv').open()))
energy = {(int(r['length']), int(r['micro']), r['mode']):float(r['mean'])
          for r in rows if r['phase']=='valid' and r['metric']=='mj_token'}
mem = {(int(r['length']), int(r['micro']), r['mode']):float(r['mean'])
       for r in rows if r['phase']=='valid' and r['metric']=='alloc'}
modes = [('off', BLUE, 'o'), ('half', GRAY, 's'), ('all', RED, '^')]


def axis(x,y):
    fig, ax = plt.subplots(figsize=(3.08,1.60))
    ax.set(xlabel=x,ylabel=y)
    return fig,ax


def curve(ax,x,y,color,marker,label):
    ax.plot(x,y,color=color,marker=marker,ms=3,mfc='white',mew=.85,label=label)
    ax.legend(fontsize=7)


fig, ax = axis('Sequences per microbatch','Energy (mJ/token)')
for l,color,marker in [(128,BLUE,'o'),(512,RED,'^'),(1024,GRAY,'s')]:
    x = sorted(m for n,m,c in energy if l==n and c=='off')
    curve(ax,x,[energy[l,m,'off'] for m in x],color,marker,f'L = {l}')
ax.set_xscale('log',base=2)
ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32'])
save(fig,'microbatch')

fig, ax = axis('Sequence length (tokens)','Energy (mJ/token)')
for m,color,marker in [(1,BLUE,'o'),(4,RED,'^'),(8,GRAY,'s')]:
    curve(ax,LENGTHS,[energy[l,m,'off'] for l in LENGTHS],color,marker,f'm = {m}')
ax.set_xticks(LENGTHS)
save(fig,'length')

fig, ax = axis('Peak allocation (MiB)','Energy (mJ/token)')
points = []
for mode,color,marker in modes:
    keys = [k for k in energy if k[0]==512 and k[2]==mode]
    points.extend((mem[k],energy[k]) for k in keys)
    ax.scatter([mem[k] for k in keys],[energy[k] for k in keys],marker=marker,
               edgecolor=color,facecolor='white',s=18,label=mode,zorder=3)
best = np.inf
front = []
for x,y in sorted(points):
    if y < best:
        front.append((x,y))
        best = y
ax.step(*zip(*front),where='post',lw=.8,color=BLACK,ls='--')
ax.legend(fontsize=7)
save(fig,'frontier')

fig, ax = axis('Sequence length (tokens)','Change (%)')
for table,color,marker,label in [(energy,RED,'^','Energy/token'),(mem,BLUE,'o','Peak allocation')]:
    curve(ax,LENGTHS,[100*(table[l,8,'all']/table[l,8,'off']-1) for l in LENGTHS],color,marker,label)
ax.axhline(0,color=GRAY,lw=.5)
ax.set_xticks(LENGTHS)
ax.legend(loc='lower left',fontsize=7,bbox_to_anchor=(0,1),ncol=2)
save(fig,'checkpoint')

fig, ax = axis('','Energy (mJ/token)')
comp = list(csv.DictReader((DATA/'comparisons.csv').open()))
v = [float(r['mj_token']) for r in comp]
ax.bar(range(4),v,width=.62,color=[GRAY,RED,GRAY,BLUE])
ax.set_xticks(range(4),['A: one','B: largest','C: fixed','Policy'])
for i,y in enumerate(v):
    ax.text(i,y+.12,f'{y:.2f}',ha='center')
ax.set_ylim(0,max(v)*1.19)
save(fig,'policies')

policy = Policy(read())
fig, ax = axis('Allocation budget (GiB)','Length')
grid = [[policy.choose(l,b) for b in BUDGETS] for l in LENGTHS]
ax.imshow([[np.log2(x[0]) for x in row] for row in grid],aspect='auto',cmap='Blues',vmin=0,vmax=6)
for i,row in enumerate(grid):
    for j,(m,g,mode) in enumerate(row):
        ax.text(j,i,str(m)+{'off':'','half':'H','all':'A'}[mode],color='white' if m>=16 else BLACK,ha='center',va='center')
ax.set_xticks(range(5),[b//1024 for b in BUDGETS])
ax.set_yticks(range(5),LENGTHS)
save(fig,'choices')
