"""Longer, fresh-batch grid on one RTX 3080 Laptop. Run from the repository root."""
import csv,ctypes,gc,itertools,json,math,platform,random,time
from pathlib import Path
from threading import Event,Thread


import hashlib,sys,subprocess
root=Path('data/scale_v4')
modes=[(1,'off'),(8,'off'),(16,'off'),(8,'all')]
def design():
    rng=random.Random(42386)
    shapes=list(itertools.product([512,768,1024],[6,12],[128,512]))
    base=[(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
    for cycle in range(2):
        order={key:rng.sample(base,4) for key in shapes}
        for i in range(4):
            for key in rng.sample(shapes,len(shapes)):
                yield (cycle*4+i,*key,order[key][i])
def power():
    buf=ctypes.create_string_buffer(12)
    assert ctypes.windll.kernel32.GetSystemPowerStatus(buf)
    return tuple(buf.raw[:3])
def low():
    ac,flag,pct=power()
    return pct<=35 or bool(flag&6)
def main(holdout=False):
    if holdout:
        from scripts.holdout_v4 import design as schedule,root as destination
    else:schedule,destination=design,root
    seed=2040 if holdout else 1040
    protocol='holdout_v4.md' if holdout else 'protocol_v4.md'

    import torch,pynvml as nv
    from scripts import run as r
    from scripts.corpus import corpus
    cu=torch.cuda
    nv.nvmlInit()
    assert nv.nvmlDeviceGetCount()==cu.device_count()==1 and cu.is_bf16_supported()
    r.h=nv.nvmlDeviceGetHandleByIndex(0)
    assert cu.get_device_name()=='NVIDIA GeForce RTX 3080 Laptop GPU' and cu.get_device_name() in str(nv.nvmlDeviceGetName(r.h))
    cu.set_per_process_memory_fraction(.875)

    from model.scaled import Decoder
    words=torch.tensor(corpus())
    destination.mkdir(parents=True,exist_ok=True)
    meta=dict(gpu=cu.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,driver=str(nv.nvmlSystemGetDriverVersion()),python=platform.python_version(),vram_bytes=cu.get_device_properties(0).total_memory,allocator_fraction=.875,protocol_sha256=hashlib.sha256(Path(protocol).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    path=destination/'device.json'
    if path.exists():assert json.loads(path.read_text())==meta
    else:path.write_text(json.dumps(meta,indent=2))
    def setup(d,n,rep):
        r.model=None
        gc.collect();cu.empty_cache()
        torch.manual_seed(seed+rep)
        model=Decoder(d,n)
        assert sum(p.numel() for p in model.parameters())==d*(13314+n*(12*d+13))
        state={k:v.clone() for k,v in model.state_dict().items()}
        r.model=model.cuda()
        return state
    def trial(rep,l,m,c):
        r.model.zero_grad(set_to_none=True)
        cu.empty_cache()
        r.model.load_state_dict(init)
        opt=torch.optim.AdamW(r.model.parameters(),lr=1e-4,fused=True)
        k=math.ceil((8192 if holdout else 2048)/l)
        size=(k+2)*32*(l+1)
        x=words[(torch.arange(size)+135000*rep+(67891 if holdout else 0))%len(words)]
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

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    init=setup(768,6,0)
    end=time.monotonic()+60
    while time.monotonic()<end:
        if low():sys.exit(75)
        trial(0,512,8,'off')
    for i,(rep,d,n,l,order) in enumerate(schedule()):
        path=destination/f'{i:03}.json'
        if path.exists():
            assert json.loads(path.read_text())['key']==[rep,d,n,l,list(order)]
            continue
        if low():sys.exit(75)
        init=setup(d,n,rep)
        ac=power()[0]
        if holdout and not ac:sys.exit(75)
        records=[]
        for j in order:
            if low() or power()[0]!=ac:break
            m,c=modes[j]
            row=dict(rep=rep,width=d,depth=n,length=l,micro=m,mode=c,seed=seed+rep,params=d*(13314+n*(12*d+13)),ac=ac,battery=power()[2],start_s=time.time())
            try:row.update(trial(rep,l,m,c))
            except torch.cuda.OutOfMemoryError: row.update(status='oom',samples=[])
            if row['status']=='oom':
                r.model.zero_grad(set_to_none=True)
                gc.collect();cu.empty_cache()
            row.update(elapsed=time.time()-row['start_s'],ac_end=power()[0],battery_end=power()[2])
            records.append(row)
            if row['ac_end']!=ac:break
        obj=dict(key=[rep,d,n,l,order],records=records)
        if len(records)!=len(order) or ac!=power()[0] or records[-1]['ac_end']!=ac:
            (destination/f'interrupted-{i}-{time.time_ns()}.json').write_text(json.dumps(obj))
            sys.exit(75 if low() or holdout else 76)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj));tmp.replace(path)
        print(i+1,d,n,l,[v['status'] for v in records],power(),flush=True)
if __name__=='__main__':
    if '--worker' in sys.argv:main('--holdout' in sys.argv)
    else:
        recharge=low()
        while True:
            ac,flags,pct=power()
            if ac: ctypes.windll.kernel32.SetThreadExecutionState(1)
            if (ac or "--holdout" not in sys.argv) and not low() and (not recharge or ac and pct>=75):
                rc=subprocess.run([sys.executable,'-u','-m','scripts.scale_v4','--worker']+sys.argv[1:]).returncode
                if rc==0:break
                if rc not in (75,76):sys.exit(rc)
                recharge=rc==75
                continue
            print('Charging',power(),flush=True)
            time.sleep(45)
