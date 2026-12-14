"""Background white-ball tracker: `python balltrack.py [seconds]` appends "t x y" lines (ballpush.where) to /tmp/balltrack.txt.
Optional 2nd arg: comma-separated cams (default ext_top,ext_side,wrist2 — wrist2 covers the zone arm2 hides from ext_top). Read with balltrack.last(n) -> array (t,x,y); vel() -> (xy, v m/s) from the last ~8 s. The ball rolls for minutes and bounces off walls."""
import sys, time, numpy as np
F = "/tmp/balltrack.txt"
def last(n=10):
    L = [l.split() for l in open(F).read().splitlines()[-n:]]
    return np.array([[float(a) for a in l] for l in L if len(l) == 3])
def vel(n=5):
    A = last(n); p = np.polyfit(A[:, 0] - A[-1, 0], A[:, 1:], 1)
    return p[1], p[0], time.time() - A[-1, 0]
def ensure(secs=3600):
    """Start the tracker if no balltrack.py process is running (it ends after its seconds; a dead tracker leaves vel() stale)."""
    import subprocess
    if subprocess.run("pgrep -f '^[^ ]*python[^ ]* [^ ]*[b]alltrack.py'", shell=True, capture_output=True).returncode != 0:
        subprocess.Popen([sys.executable, "/workspace/balltrack.py", str(secs)], cwd="/workspace", start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); return "started"
    return "running"
if __name__ == "__main__":
    sys.path.insert(0, "/workspace"); import ballpush
    t_end = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 600)
    cams = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("ext_top", "ext_side", "wrist2")
    while time.time() < t_end:
        try: w = ballpush.where(cams)
        except Exception: w = None
        if w is not None:
            with open(F, "a") as f: f.write(f"{time.time():.2f} {w[0]:.4f} {w[1]:.4f}\n")
        time.sleep(1.5)
