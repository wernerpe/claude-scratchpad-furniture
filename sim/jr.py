"""Background job runner for >30 s robot work. start(code) refuses while a job runs; tail() shows the log."""
import subprocess, time, os
def running():
    o = subprocess.run("pgrep -f '[p]ython /tmp/job.py'", shell=True, capture_output=True, text=True).stdout.split()
    return [int(p) for p in o if int(p) != os.getpid()]
RUNNER = """import sys; sys.path.insert(0,"/workspace")
import eko, numpy as np, time
from eko import *
t=time.time(); lg=open("/tmp/job.log","a")
def log(*a): print(*a,file=lg,flush=True)
try:
    exec(open(sys.argv[1]).read())
except BaseException as e:
    import traceback; log("EXC", traceback.format_exc()[-800:])
log("DONE", round(time.time()-t))
"""
def start(code, force=False):
    r = running()
    if r and not force: print("BUSY", r); return False
    open("/tmp/job.py", "w").write(RUNNER); open("/tmp/s_job.py", "w").write(code); open("/tmp/job.log", "w").close()
    subprocess.Popen("cd /workspace && .venv/bin/python /tmp/job.py /tmp/s_job.py > /tmp/job.out 2>&1", shell=True, start_new_session=True)
    return True
def tail(wait=0, n=40):
    t = time.time()
    while time.time() - t < wait:
        if "DONE" in open("/tmp/job.log").read(): break
        time.sleep(1)
    L = open("/tmp/job.log").read().splitlines(); print("\n".join(L[-n:])); e = open("/tmp/job.out").read()
    if e.strip(): print("OUT:", e[-600:])
def kill():
    for p in running(): os.kill(p, 9)

NOTIFY = """import time,json,socket,os,re,sys
pat=re.compile(sys.argv[1]); t0=time.time(); msg='jr.notify: timeout'
while time.time()-t0<float(sys.argv[2]):
    L=[l for l in open('/tmp/job.log').read().splitlines() if pat.search(l)]
    if L: msg='job log: '+L[-1][:300]; break
    time.sleep(2)
s=socket.socket(socket.AF_UNIX); s.connect(os.environ['EKO_SESSION'])
s.sendall((json.dumps({'type':'input','content':[{'type':'text','text':msg}]})+'\\n').encode())
"""
def notify(pattern="DONE", timeout=1800):
    """Background: message EKO_SESSION when a /tmp/job.log line matches regex `pattern` (default: job finished)."""
    subprocess.Popen([".venv/bin/python", "-c", NOTIFY, pattern, str(timeout)], cwd="/workspace", start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
