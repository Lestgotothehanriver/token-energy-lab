"""Read-only CUPTI profiler counter availability query, Windows CUDA 12.1."""
import torch,ctypes as c
from pathlib import Path
import os
if 'CUPTI_BIN' in os.environ:
    directory=os.add_dll_directory(os.environ['CUPTI_BIN'])
    host=c.WinDLL('nvperf_host.dll')
    target=c.WinDLL('nvperf_target.dll')
torch.zeros(1,device='cuda')
assert torch.version.cuda=='12.1' and c.sizeof(c.c_void_p)==8
lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/cupti64_2023.1.1.dll'))
def query(name,args):
    rc=getattr(lib,'cuptiProfiler'+name)(c.byref(args))
    msg=c.c_char_p()
    lib.cuptiGetResultString(rc,c.byref(msg))
    print(name,rc,msg.value)
    return rc
init=(c.c_size_t*2)(16,0)
if query('Initialize',init)==0:
    size=(c.c_size_t*5)(40,0,0,0,0)
    if query('GetCounterAvailability',size)==0 and size[3]:
        image=c.create_string_buffer(size[3])
        size[4]=c.addressof(image)
        query('GetCounterAvailability',size)
    query('DeInitialize',init)

