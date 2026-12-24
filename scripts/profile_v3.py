"""Separate CUPTI activity traces for representative updates. No energy readings."""
import csv,json,sys,subprocess,tempfile
from pathlib import Path
cases=['128-1-off','128-8-off','128-32-off','512-8-off','512-8-all','1024-8-off','1024-8-all']
root=Path('data/rtx3080/profiles')
def run(case):
    import torch
    from scripts import run as r
    from scripts.corpus import corpus
    assert torch.cuda.get_device_name()=='NVIDIA GeForce RTX 3080 Laptop GPU'
    l,m,c=case.split('-'); l,m=int(l),int(m)
    torch.manual_seed(42)
    r.model=r.Decoder().cuda()
    opt=torch.optim.AdamW(r.model.parameters(),lr=1e-4,fused=True)
    x=torch.tensor(corpus()[:2*32*(l+1)]).view(2,32,l+1).cuda()
    def step(i):
        opt.zero_grad(set_to_none=True)
        loss=r.backward(x[i],m,c)
        opt.step()
        torch.cuda.synchronize()
        return loss
    step(0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        loss=step(1)
    assert torch.isfinite(loss)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)/'trace.json'
        prof.export_chrome_trace(str(tmp))
        trace=json.loads(tmp.read_bytes().decode('utf8',errors='replace'))['traceEvents']
    kernels=[e for e in trace if e.get('cat')=='kernel' and e.get('ph')=='X']
    launches=[e for e in trace if e.get('cat')=='cuda_runtime' and e.get('name','').startswith('cudaLaunchKernel')]
    print(case,len(kernels),len(launches))
    if not kernels: raise RuntimeError('No GPU kernel activities returned')
    with (root/(case+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['name','relative_us','duration_us','stream'])
        t0=min(e['ts'] for e in kernels)
        for e in kernels:w.writerow([e['name'],e['ts']-t0,e['dur'],e['args'].get('stream')])
    return dict(case=case,kernels=len(kernels),launch_calls=len(launches),kernel_sum_ms=sum(e['dur'] for e in kernels)/1000)
if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1:
        case=sys.argv[1]
        assert case in cases
        (root/(case+'.json')).write_text(json.dumps(run(case)))
    else:
        rows=[]
        for case in cases:
            p=root/(case+'.json')
            if not p.exists():subprocess.run([sys.executable,'-m','scripts.profile_v3',case])
            if p.exists():rows.append(json.loads(p.read_text()))
        if rows:
            with (root/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        assert len(rows)==len(cases)
