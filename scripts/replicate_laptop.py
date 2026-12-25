"""Independent RTX 3080 Laptop GPU experiment. Never writes data/ or uses its observations."""
import argparse, csv, datetime, itertools, json, math, platform, random, shutil, statistics, time
from pathlib import Path
from threading import Event,Thread
from scripts.hardware import compare

MODES=((1,'off'),(8,'off'),(8,'all'))
LENGTHS=(128,256,512,1024)

def schedule(smoke):
    rng=random.Random(3090)
    orders=list(itertools.permutations(MODES))
    queues={l:rng.sample(orders,len(orders)) for l in LENGTHS}
    for rep in range(1 if smoke else 6):
        for l in ([512] if smoke else rng.sample(LENGTHS,len(LENGTHS))):
            for m,c in queues[l][rep]:
                yield rep,l,m,c

def summarize(rows,out):
    idx={(r['rep'],r['length'],r['micro'],r['mode']):r for r in rows}
    assert len(idx)==len(rows)
    ans=[]
    for l in sorted(set(r['length'] for r in rows)):
        for a,b in [(MODES[0],MODES[1]),(MODES[1],MODES[2])]:
            ab=[(idx[rep,l,*a],idx[rep,l,*b]) for rep in sorted(set(r['rep'] for r in rows))]
            for filtered in (False,True):
                pairs=[(u,v) for u,v in ab if not filtered or not ((u['mask']|v['mask']) & 32)]
                if not pairs: continue
                for u,v in pairs: assert u['tokens']==v['tokens']
                z=compare(*zip(*pairs))
                vals=[100*(1-v['joules']/u['joules']) for u,v in pairs]
                ans.append(dict(length=l,change='1to8' if a[0]==1 else 'off_to_all',
                          clear_only=int(filtered),minimum=min(vals),maximum=max(vals),
                          rounds_saving=sum(x>0 for x in vals),**z))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=ans[0]);w.writeheader();w.writerows(ans)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--profile',choices=['128-1-off','128-8-off','512-8-off','512-8-all'])
    ap.add_argument('--resume',type=Path)
    args=ap.parse_args()
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    import torch, pynvml as nv
    from scripts import run as r
    from scripts.corpus import corpus
    cu=torch.cuda
    nv.nvmlInit()
    if not cu.is_available() or not cu.is_bf16_supported(): raise RuntimeError('CUDA BF16 required')
    matches=[k for k in range(cu.device_count()) if 'NVIDIA GeForce RTX 3080 Laptop GPU' in cu.get_device_name(k)]
    if len(matches)!=1 or nv.nvmlDeviceGetCount()!=1:
        raise RuntimeError('Requires exactly one visible RTX 3080 Laptop GPU and one NVML GPU to match counters.')
    cu.set_device(matches[0])
    h=nv.nvmlDeviceGetHandleByIndex(0)
    if 'NVIDIA GeForce RTX 3080 Laptop GPU' not in str(nv.nvmlDeviceGetName(h)): raise RuntimeError('NVML device mismatch')
    r.h=h
    torch.manual_seed(42)
    r.model=r.Decoder().cuda()
    init={k:v.cpu() for k,v in r.model.state_dict().items()}
    assert sum(p.numel() for p in r.model.parameters())==81103872
    words=torch.tensor(corpus())
    def setup(rep,l,k):
        r.model.zero_grad(set_to_none=True)
        r.model.load_state_dict(init)
        opt=torch.optim.AdamW(r.model.parameters(),lr=1.e-4,fused=True)
        idx=(torch.arange((k+1)*32*(l+1))+135000*rep)%len(words)
        x=words[idx].view(k+1,32,l+1).cuda()
        def step(i,m,c):
            opt.zero_grad(set_to_none=True)
            loss=r.backward(x[i],m,c)
            opt.step()
            cu.synchronize()
            return loss
        return step,opt
    if args.profile:
        l,m,c=args.profile.split('-');l=int(l);m=int(m)
        step,opt=setup(0,l,1); step(0,m,c)
        with cu.nvtx.range('token_step'):
            step(1,m,c)
        return
    label='smoke' if args.smoke else 'replication'
    out=Path(label+'-3080Laptop-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    if args.resume: out=args.resume
    else: out.mkdir()
    meta=dict(vram_MiB=cu.get_device_properties(0).total_memory//2**20,python=platform.python_version(),gpu=cu.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
              driver=str(nv.nvmlSystemGetDriverVersion()),system=platform.system(),
              protocol=label,order_seed=3090,parameters=81103872,steps_numerator=8192)
    if args.resume: assert json.loads((out/'device.json').read_text())==meta
    (out/'device.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
    def append(name,row):
        with (out/name).open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row)
            if not f.tell():w.writeheader()
            w.writerow(row)
    r.energy();r.sensors()
    step,opt=setup(0,512,1)
    end=time.monotonic()+(2 if args.smoke else 60)
    while time.monotonic()<end:step(0,8,'off')
    del step,opt
    rows=[]
    if args.resume and (out/'trials.csv').exists():
        for row in csv.DictReader((out/'trials.csv').open()):
            rows.append({k:v if k=='mode' else int(v) if k in ('rep','length','micro','tokens','steps','mask') else float(v) for k,v in row.items()})
        if (out/'telemetry.csv').exists():
            fpath=out/'telemetry.csv'
            lines=fpath.read_text().splitlines(True)
            fpath.write_text(''.join(lines[:1]+[line for line in lines[1:] if int(line.split(',')[0])<len(rows)]))
    for i,(rep,l,m,c) in enumerate(schedule(args.smoke)):
        if i<len(rows):
            assert tuple(rows[i][k] for k in ('rep','length','micro','mode'))==(rep,l,m,c)
            continue
        k=1 if args.smoke else 8192//l
        step,opt=setup(rep,l,k)
        for _ in range(2):step(0,m,c)
        cu.reset_peak_memory_stats()
        log=[];stop=Event()
        def poll():
            while not stop.wait(.2):
                log.append((time.perf_counter(),*r.sensors()))
        t=Thread(target=poll,daemon=True)
        a,b=cu.Event(enable_timing=True),cu.Event(enable_timing=True)
        s=r.sensors(); t.start()
        try:
            e0=r.energy(); t0=time.perf_counter(); a.record()
            losses=[step(j,m,c) for j in range(1,k+1)]
            b.record(); b.synchronize()
            sec=time.perf_counter()-t0; e1=r.energy()
        finally:
            stop.set(); t.join()
        f=r.sensors()
        mask=int(s[-1])|int(f[-1])
        for timestamp,temp,clock,busy,bits in log:
            mask|=int(bits)
            append('telemetry.csv',dict(trial=i,seconds=timestamp-t0,temp=temp,mhz=clock,busy=busy,mask=bits))
        j=(e1-e0)/1000
        if j<=0 or not torch.isfinite(torch.stack(losses)).all() or int(opt.state[r.model.pos]['step'])!=k+2:
            raise RuntimeError('Energy, loss or update validation failed')
        row=dict(seconds=sec,cuda_ms=a.elapsed_time(b),tps=k*32*l/sec,reserved=cu.max_memory_reserved()/2**20,
                 util0=s[2],util1=f[2],thermal=int(bool(mask&32)),power_cap=int(bool(mask&4)),trial=i,rep=rep,length=l,micro=m,mode=c,steps=k,tokens=k*32*l,
                 joules=j,mj_token=1000*j/(k*32*l),ms_step=sec*1000/k,watts=j/sec,
                 alloc=cu.max_memory_allocated()/2**20,mask=mask,temp0=s[0],temp1=f[0],
                 mhz0=s[1],mhz1=f[1],samples=len(log),start_mJ=e0,end_mJ=e1,loss=float(losses[-1]))
        append('trials.csv',row); rows.append(row)
        print(i+1,rep,l,m,c,round(row['mj_token'],3),'mJ/token',mask,flush=True)
        del step,opt,losses
    summarize(rows,out)
    print(shutil.make_archive(str(out),'zip',out))
if __name__=='__main__':main()

