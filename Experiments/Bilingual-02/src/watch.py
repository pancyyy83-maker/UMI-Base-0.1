import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from base import *
import time,subprocess,datetime
until=time.time()+3200
while time.time()<until and not (P/'Logs/finished').exists():
    out=subprocess.run(['nvidia-smi','--query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        power,temp,util,used=map(float,out.stdout.strip().split(','))
        append(LOG/'gpu.jsonl',dict(time=time.time(),power=power,temp=temp,util=util,used=used))
    except ValueError: break
    time.sleep(6)
