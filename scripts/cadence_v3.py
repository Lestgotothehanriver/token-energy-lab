"""Observe NVML update cadence separately under load. Never merge with trial energy."""
from scripts import run as r
import csv,threading,time,statistics,torch,pynvml as nv
from pathlib import Path
nv.nvmlInit()
r.h=nv.nvmlDeviceGetHandleByIndex(0)
assert torch.cuda.get_device_name()=='NVIDIA GeForce RTX 3080 Laptop GPU'
torch.manual_seed(42)
r.model=r.Decoder().cuda()
opt=torch.optim.AdamW(r.model.parameters(),lr=1e-4,fused=True)
x=torch.randint(r.V,(32,513),device='cuda')
def step():
    opt.zero_grad(set_to_none=True);r.backward(x,8,'off');opt.step();torch.cuda.synchronize()
for _ in range(5):step()
stop=threading.Event();samples=[]
def poll():
    while not stop.is_set():
        samples.append((time.perf_counter(),r.energy()))
        stop.wait(.001)
th=threading.Thread(target=poll)
th.start()
try:
    end=time.perf_counter()+12
    while time.perf_counter()<end:step()
finally:stop.set();th.join()
p=Path('data/rtx3080/cadence.csv')
with p.open('x',newline='') as f:
    w=csv.writer(f);w.writerow(['seconds','counter_mJ'])
    for t,v in samples:w.writerow([t-samples[0][0],v])
changes=[b[0] for a,b in zip(samples,samples[1:]) if a[1]!=b[1]]
d=[1000*(b-a) for a,b in zip(changes,changes[1:])]
print(len(samples),len(d),statistics.median(d),statistics.quantiles(d,n=100)[94],max(d))
