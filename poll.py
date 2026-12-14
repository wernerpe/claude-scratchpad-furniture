"""poll.py NAME [secs]: wait up to secs (<=27) for new lines in /tmp/NAME.log and print only lines not shown before."""
import sys, time, os
name = sys.argv[1]; secs = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
log, mark = f"/tmp/{name}.log", f"/tmp/{name}.polled"
seen = int(open(mark).read()) if os.path.exists(mark) else 0
t = time.time()
while time.time() - t < secs:
    txt = open(log).read() if os.path.exists(log) else ""
    if len(txt) < seen: seen = 0   # log was restarted
    if len(txt) > seen and ("DONE" in txt[seen:] or time.time() - t > secs - 1): break
    time.sleep(1)
print(txt[seen:].strip()[-1500:] or "(no new lines)"); open(mark, "w").write(str(len(txt)))
