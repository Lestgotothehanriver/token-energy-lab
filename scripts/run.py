import csv
import gc
import itertools
import random
import time
from pathlib import Path
import torch
import pynvml as n
from model.net import Decoder, V
from scripts.corpus import corpus

cuda = torch.cuda
clock = time.perf_counter
B = 32
fields = 'phase rep length micro mode status elapsed start_s steps tokens joules mj_token ms_step cuda_ms_step tps watts alloc reserved temp0 temp1 mhz0 mhz1 util0 util1 throttle0 throttle1 loss0 loss1 grad'.split()


def sensors():
    return (n.nvmlDeviceGetTemperature(h, 0), n.nvmlDeviceGetClockInfo(h, 0),
            n.nvmlDeviceGetUtilizationRates(h).gpu, n.nvmlDeviceGetCurrentClocksThrottleReasons(h))


def energy():
    return n.nvmlDeviceGetTotalEnergyConsumption(h)


def batch(phase, rep, length):
    if phase == 'cal':
        x = torch.randint(V, (9, B, length + 1), generator=torch.Generator().manual_seed(100 + rep))
    else:
        i = rep * 135000
        x = words[i:i+max(4,1+1024//length)*B*(length+1)].view(-1, B, length+1)
    return x.cuda()


def backward(x, m, mode):
    total = 0
    for part in x.split(m):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(part[:, :-1], mode)
            loss = torch.nn.functional.cross_entropy(pred.flatten(0, 1), part[:, 1:].reshape(-1)) * (m / B)
        loss.backward()
        total = total + loss.detach()
        del pred
    return total


def trial(phase, rep, length, m, mode):
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    cuda.empty_cache()
    x = batch(phase, rep, length)
    opt = torch.optim.AdamW(model.parameters(), lr=.0001, fused=True)

    def step(i):
        opt.zero_grad(set_to_none=True)
        loss = backward(x[i % len(x)], m, mode)
        opt.step()
        return loss

    warm = step(0)
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    a, b = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    s = sensors()
    e = energy()
    t = clock()
    a.record()
    k = 0
    losses = []
    while True:
        k += 1
        losses.append(step(k))
        b.record()
        cuda.synchronize()
        if k >= (1024 + length - 1) // length:
            break
    dt = clock()-t
    j = (energy()-e)/1000
    f = sensors()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True).item()
    assert grad > 0 and torch.isfinite(torch.stack(losses)).all() and j > 0
    assert opt.state[model.pos]['step'].item() == k+1 and not torch.equal(model.pos.cpu(), initial['pos'])
    tokens = k*B*length
    return dict(steps=k, tokens=tokens, joules=j, mj_token=1000*j/tokens,
                ms_step=1000*dt/k, cuda_ms_step=a.elapsed_time(b)/k, tps=tokens/dt,
                watts=j/dt, alloc=cuda.max_memory_allocated()/2**20,
                reserved=cuda.max_memory_reserved()/2**20,
                temp0=s[0], temp1=f[0], mhz0=s[1], mhz1=f[1], util0=s[2], util1=f[2],
                throttle0=s[3], throttle1=f[3], loss0=warm.item(), loss1=losses[-1].item(), grad=grad)


def main(confirm=False):
    global h, model, initial, words
    n.nvmlInit()
    h = n.nvmlDeviceGetHandleByIndex(0)
    print(torch.__version__, torch.version.cuda, cuda.get_device_name(), energy(), sensors())
    assert cuda.is_bf16_supported()
    cuda.set_per_process_memory_fraction(.875)
    torch.manual_seed(42)
    model = Decoder().cuda()
    initial = {k:v.cpu() for k,v in model.state_dict().items()}
    print(sum(p.numel() for p in model.parameters()))
    words = torch.tensor(corpus())
    path = Path('data/confirm.csv' if confirm else 'data/raw.csv')
    if confirm:
        from scripts.policy import Policy, GRID, TRANSFER, RULES, read
        policy = Policy(read())
        choices = set()
        for l, b in GRID + TRANSFER:
            for rule in RULES:
                m, _, mode = policy.choose(l, b, 32, rule)
                choices.add((l, m, mode))
    path.parent.mkdir(exist_ok=True)
    done = set()
    if path.exists():
        done = {tuple(row[k] for k in fields[:5]) for row in csv.DictReader(path.open())}
    start = clock()
    while clock()-start < 20:
        trial('cal', 0, 256, 4, 'off')
    for phase in (('valid',) if confirm else ('cal','valid')):
        lengths = [128,256,512,1024] + ([384] if phase == 'valid' else [])
        for rep in range(5):
            grid = list(itertools.product(lengths, [1,2,4,8,16,32], ['off','half','all']))
            if confirm:
                grid = sorted(choices)
            random.Random(('confirm' if confirm else phase)+str(rep)).shuffle(grid)
            for length, m, mode in grid:
                key = (phase,rep,length,m,mode)
                if tuple(map(str,key)) in done:
                    continue
                if __import__('sys').platform == 'win32':
                    import ctypes
                    status = (ctypes.c_ubyte * 12)()
                    if ctypes.windll.kernel32.GetSystemPowerStatus(status) and status[2] <= 23:
                        raise SystemExit('Low battery. Resume after charging.')
                row = dict(zip(fields,key), status='ok', start_s=time.time())
                try:
                    row.update(trial(*key))
                except torch.cuda.OutOfMemoryError:
                    row.update(status='oom')
                if row['status']=='oom':
                    model.zero_grad(set_to_none=True)
                    gc.collect()
                    cuda.empty_cache()
                row['elapsed'] = time.time()-row['start_s']
                with path.open('a', newline='') as file:
                    w = csv.DictWriter(file, fields)
                    if not file.tell():
                        w.writeheader()
                    w.writerow(row)
                print(key,row['status'],row.get('mj_token'),row.get('temp1'),row['elapsed'])


if __name__ == '__main__':
    import sys
    main('--confirm' in sys.argv)



