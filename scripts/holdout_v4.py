import itertools,random
from pathlib import Path
root=Path('data/scale_v4/holdout')
def design():
    rng=random.Random(608916)
    cells=list(itertools.product([640,896],[9],[128,512]))
    orders={s:rng.sample([(1,2),(2,1)]*4,8) for s in cells}
    for q in range(8):
        for s in rng.sample(cells,len(cells)):yield q,*s,orders[s][q]
