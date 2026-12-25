"""Separate CUPTI activity traces for representative updates. No energy readings."""
import csv,json,sys,subprocess,tempfile
from pathlib import Path
from scripts.scale_v4 import low,power
import time
cases=[f'{d}-{n}-{l}-{m}-off' for d in (512,768,1024) for n in (6,12) for l in (128,512) for m in (1,8)]
root=Path('data/scale_v4/profiles')
if '--extra' in sys.argv:
    sys.argv.remove('--extra')
    cases=[f'{d}-9-{l}-{m}-off' for d in (640,896) for l in (128,512) for m in (1,8)]
    root=root.parent/'holdout'/'profiles'
def run(case):
    import torch
    from scripts import run as r
    from scripts.corpus import corpus
    assert torch.cuda.get_device_name()=='NVIDIA GeForce RTX 3080 Laptop GPU'
    from model.scaled import Decoder
    d,n,l,m=map(int,case.split('-')[:4]); c='off'
    torch.manual_seed(1040)
    r.model=Decoder(d,n).cuda()
    opt=torch.optim.AdamW(r.model.parameters(),lr=1e-4,fused=True)
    x=torch.tensor(corpus()[:2*32*(l+1)]).view(2,32,l+1).cuda()
    def step(i):
        opt.zero_grad(set_to_none=True)
        loss=r.backward(x[i],m,c)
        opt.step()
        torch.cuda.synchronize()
        return loss
    step(0)
    import ctypes as ct,struct
    # CUDA 12.1 cupti_activity.h, CUpti_ActivityKernel9 prefix (64-bit Windows).
    assert torch.version.cuda=='12.1' and ct.sizeof(ct.c_void_p)==8
    lib=ct.WinDLL(str(Path(torch.__file__).parent/'lib/cupti64_2023.1.1.dll'))
    vp,sz,u32=ct.c_void_p,ct.c_size_t,ct.c_uint32
    ptr=ct.POINTER
    buffers={};kernels=[];errors=[]
    @ct.WINFUNCTYPE(None,ptr(vp),ptr(sz),ptr(sz))
    def request(out,size,limit):
        buf=ct.create_string_buffer(8*1024*1024)
        addr=ct.addressof(buf)
        buffers[addr]=buf
        out[0]=addr;size[0]=len(buf);limit[0]=0
    @ct.WINFUNCTYPE(None,vp,u32,vp,sz,sz)
    def complete(ctx,stream,addr,size,valid):
        try:
            rec=vp()
            while valid:
                rc=lib.cuptiActivityGetNextRecord(vp(addr),sz(valid),ct.byref(rec))
                if rc==12:break
                if rc:raise RuntimeError(rc)
                raw=ct.string_at(rec,96)
                if struct.unpack_from('<I',raw)[0]!=10: continue
                start,end=struct.unpack_from('<QQ',raw,16)
                kernels.append((start,end,*struct.unpack_from('<7I',raw,48),struct.unpack_from('<I',raw,92)[0]))
            dropped=sz()
            rc=lib.cuptiActivityGetNumDroppedRecords(vp(ctx),u32(stream),ct.byref(dropped))
            if rc or dropped.value:errors.append((rc,dropped.value))
        except Exception as e:errors.append(str(e))
        finally:buffers.pop(addr,None)
    def check(rc):
        if rc:raise RuntimeError('CUPTI status '+str(rc))
    check(lib.cuptiActivityRegisterCallbacks(request,complete))
    check(lib.cuptiActivityEnable(10))
    loss=step(1)
    check(lib.cuptiActivityFlushAll(0))
    check(lib.cuptiActivityDisable(10))
    check(lib.cuptiFinalize())
    assert torch.isfinite(loss) and not errors and kernels,errors
    kernels.sort()
    assert all(0<a<b for a,b,*_ in kernels)
    with (root/(case+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['relative_ns','duration_ns','stream','grid_x','grid_y','grid_z','block_x','block_y','block_z','correlation'])
        for a,b,*rest in kernels:w.writerow([a-kernels[0][0],b-a,*rest])
    summary=dict(case=case,kernels=len(kernels),unique_correlations=len(set(k[-1] for k in kernels)),kernel_sum_ms=sum(b-a for a,b,*_ in kernels)/1e6,span_ms=(max(k[1] for k in kernels)-kernels[0][0])/1e6)
    print(summary,flush=True)
    return summary
if __name__=='__main__':
    root.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>1:
        case=sys.argv[1]
        assert case in cases
        (root/(case+'.json')).write_text(json.dumps(run(case)))
    else:
        rows=[]
        for case in cases:
            if low():
                while low() or not power()[0] or power()[2]<75:
                    print('Charging',power(),flush=True)
                    time.sleep(45)
            p=root/(case+'.json')
            if not p.exists():subprocess.run([sys.executable,'-m','scripts.profile_v4',case]+(['--extra'] if root.parent.name=='holdout' else []))
            if p.exists():rows.append(json.loads(p.read_text()))
        if rows:
            with (root/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        assert len(rows)==len(cases)
