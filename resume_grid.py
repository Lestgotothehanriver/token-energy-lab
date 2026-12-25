import ctypes as c, time,sys,subprocess,struct
from pathlib import Path
def status():
    b=c.create_string_buffer(32)
    assert c.windll.powrprof.CallNtPowerInformation(5,None,0,b,32)==0
    ac,present,charging,discharging,_,_,_,_,cap,left,rate,*_=struct.unpack('8BIIiIII',b.raw)
    print(time.ctime(),ac,round(left*100/cap,1),rate,flush=True)
    return ac,left*100/cap,rate
import os
os.environ['GRID_SUPERVISED']='1'
while True:
    ac,percent,rate=status()
    if ac and percent>=75:
        rc=subprocess.run([sys.executable,'-u','-m','scripts.grid_v3']).returncode
        if rc!=75:sys.exit(rc)
    time.sleep(60)
