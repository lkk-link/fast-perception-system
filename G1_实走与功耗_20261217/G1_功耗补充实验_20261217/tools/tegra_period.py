"""Directly measure real, uncached Jetson log periods; no generated power values."""
from pathlib import Path
import json, time, statistics, subprocess, re
def measure(ms):
    path=Path('logs')/('direct_%d.log'%ms)
    proc=subprocess.Popen(['sudo','-n','/usr/bin/tegrastats','--interval',str(ms)], stdout=subprocess.PIPE,stdin=subprocess.DEVNULL,text=True)
    valid=[]
    output=0
    try:
        with path.open('x',buffering=1) as f:
            for line in proc.stdout:
                t=time.monotonic_ns()
                if not output: start=t
                if t-start>=30_000_000_000: break
                output+=1
                f.write(str(t)+' '+line)
                if re.search(r'\bVDD_IN\s+\d+mW/',line): valid.append(t)
    finally:
        proc.stdout.close()
        try: proc.wait(timeout=1)
        except subprocess.TimeoutExpired: proc.terminate();proc.wait(timeout=2)
    delta=[(b-a)*1e-6 for a,b in zip(valid,valid[1:])]
    print(json.dumps(dict(command_ms=ms,window_s=30,rows=output,valid=len(valid),mean_ms=statistics.mean(delta),min_ms=min(delta),max_ms=max(delta),passed=len(valid)>=270)),flush=True)
    return len(valid)
if measure(100)<270: measure(81)
