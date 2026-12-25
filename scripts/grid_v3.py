"""Longer, fresh-batch grid on one RTX 3080 Laptop. Run from the repository root."""
import csv,ctypes,gc,itertools,json,math,platform,random,time
from pathlib import Path
from threading import Event,Thread

def design():
    for phase in ('cal','valid'):
        for rep in range(5):
            grid=list(itertools.product([128,256,512,1024]+([384] if phase=='valid' else []),[1,2,4,8,16,32],['off','half','all']))
            random.Random(f'v3-{phase}-{rep}').shuffle(grid)
            for key in grid: yield phase,rep,*key

def main():
    import torch,pynvml as nv
    from scripts import run as r
    from scripts.corpus import corpus
    cu=torch.cuda
    nv.nvmlInit()
    assert nv.nvmlDeviceGetCount()==cu.device_count()==1 and cu.is_bf16_supported()
    r.h=nv.nvmlDeviceGetHandleByIndex(0)
    assert cu.get_device_name()=='NVIDIA GeForce RTX 3080 Laptop GPU' and cu.get_device_name() in str(nv.nvmlDeviceGetName(r.h))
    cu.set_per_process_memory_fraction(.875)
    torch.manual_seed(42)
    r.model=r.Decoder().cuda()
    assert sum(p.numel() for p in r.model.parameters())==81103872
    init={k:v.cpu() for k,v in r.model.state_dict().items()}
    words=torch.tensor(corpus())
    out=Path('data/rtx3080/grid')
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(gpu=cu.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,driver=str(nv.nvmlSystemGetDriverVersion()),python=platform.python_version(),vram_bytes=cu.get_device_properties(0).total_memory,allocator_fraction=.875)
    device=out/'device.json'
    if device.exists(): assert json.loads(device.read_text())==meta
    else: device.write_text(json.dumps(meta,indent=2))
    def trial(phase,rep,l,m,c):
        r.model.zero_grad(set_to_none=True)
        cu.empty_cache()
        r.model.load_state_dict(init)
        opt=torch.optim.AdamW(r.model.parameters(),lr=1e-4,fused=True)
        k=math.ceil(2048/l)
        size=(k+2)*32*(l+1)
        if phase=='cal': x=torch.randint(r.V,(size,),generator=torch.Generator().manual_seed(73000+rep))
        else: x=words[(torch.arange(size)+135000*rep)%len(words)]
        x=x.view(k+2,32,l+1).cuda()
        def step(i):
            opt.zero_grad(set_to_none=True)
            y=r.backward(x[i],m,c)
            opt.step()
            cu.synchronize()
            return y
        step(0);step(1)
        cu.reset_peak_memory_stats()
        log=[]
        stop=Event()
        def poll():
            while not stop.wait(.2): log.append((time.perf_counter(),*r.sensors()))
        th=Thread(target=poll,daemon=True)
        a,b=cu.Event(enable_timing=True),cu.Event(enable_timing=True)
        s=r.sensors()
        th.start()
        try:
            e0=r.energy();t=time.perf_counter();a.record()
            losses=[step(i) for i in range(2,k+2)]
            b.record();b.synchronize()
            sec=time.perf_counter()-t;e1=r.energy()
        finally:
            stop.set();th.join()
        f=r.sensors()
        mask=s[-1]|f[-1]
        for sample in log: mask|=sample[-1]
        j=(e1-e0)/1000
        assert j>0 and torch.isfinite(torch.stack(losses)).all() and int(opt.state[r.model.pos]['step'])==k+2
        n=k*32*l
        return dict(status='ok',steps=k,tokens=n,joules=j,mj_token=j*1000/n,ms_step=sec*1000/k,seconds=sec,cuda_ms=a.elapsed_time(b),watts=j/sec,tps=n/sec,
            alloc=cu.max_memory_allocated()/2**20,reserved=cu.max_memory_reserved()/2**20,temp0=s[0],temp1=f[0],mhz0=s[1],mhz1=f[1],util0=s[2],util1=f[2],mask=mask,throttle0=s[-1],throttle1=f[-1],power_cap=int(bool(mask&4)),thermal=int(bool(mask&32)),start_mJ=e0,end_mJ=e1,loss=float(losses[-1]),samples=[[q[0]-t,*q[1:]] for q in log])
    keys=list(design())
    if platform.system()=='Windows': ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    def ready():
        if platform.system()!='Windows': return True
        buf=ctypes.create_string_buffer(12)
        if not ctypes.windll.kernel32.GetSystemPowerStatus(buf):raise RuntimeError('No power status')
        ac,flags,charge=buf.raw[:3]
        return ac==1 and (charge==255 or charge>25) and not (flags&6)
    def wait_charge():
        import os
        if os.getenv("GRID_SUPERVISED")=="1": raise SystemExit(75)
        while True:
            buf=ctypes.create_string_buffer(12)
            if not ctypes.windll.kernel32.GetSystemPowerStatus(buf): raise RuntimeError('No power status')
            if ready() and buf.raw[2]>=75: break
            print('Charging',time.time(),buf.raw[2],flush=True)
            time.sleep(60)
    def warm():
        end=time.monotonic()+60
        while time.monotonic()<end: trial('cal',0,512,8,'off')
    if not all((out/f'{i:03}.json').exists() for i in range(len(keys))):
        if not ready(): wait_charge()
        warm()
    rows=[]
    for i,key in enumerate(keys):
        path=out/f'{i:03}.json'
        row=dict(zip(('phase','rep','length','micro','mode'),key))
        if path.exists():
            old=json.loads(path.read_text())
            assert all(old[k]==v for k,v in row.items())
            row=old
        else:
            if not ready():
                wait_charge()
                warm()
            buf=ctypes.create_string_buffer(12)
            if platform.system()=='Windows' and ctypes.windll.kernel32.GetSystemPowerStatus(buf):
                row.update(ac=buf.raw[0],charge=buf.raw[2])
            row['start_s']=time.time()
            try: row.update(trial(*key))
            except torch.cuda.OutOfMemoryError: row.update(status='oom',samples=[])
            if row['status']=='oom':
                r.model.zero_grad(set_to_none=True)
                gc.collect();cu.empty_cache()
            row['elapsed']=time.time()-row['start_s']
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
            print(i+1,key,row['status'],round(row['elapsed'],2),row.get('temp1'),flush=True)
        rows.append(row)
    with (out/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row if k!='samples')),extrasaction='ignore')
        w.writeheader();w.writerows(rows)
if __name__=='__main__': main()
