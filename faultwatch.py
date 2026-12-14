"""Background fault watcher: polls f.state() every 2 s; logs fault changes to LOG (persistent, survives sandbox
restarts) with the last good state (busy, joint margins, TCP xyz and jaw width per arm) and notifies the session.
Auto-recovers ONLY the known host flake (incl. 'watchdog_down ... after an emergency stop', seen after two idle
deaths 4 s apart with both base lights green; one recover() fixed it), at most once per 20 s; after 2 consecutive recover() calls with ok False it notifies once and BACKS OFF
(60, 120, 240, then every 300 s) instead of stopping: bursts from host load (the user using the computer) end by
themselves, while a driver that dies after every restart needs the operator and each cycle sags the arms ~1 mm: 'driver_dead', or a 'driver_error' whose detail is just
"... [error] Running recovery" (seen with the arm idle). Every other fault (collision reflexes etc.) is left latched for me.
Start: subprocess.Popen("nohup .venv/bin/python -u faultwatch.py >> snaps/real/faultwatch.out 2>&1 &", shell=True,
cwd="/workspace", start_new_session=True)."""
import json, os, time
import numpy as np
import rs

LOG = os.path.join(rs.WS, "snaps/real/faults.log")


def margins(q14):
    """Per arm: the joint closest to its FR3 limit and the distance (rad), e.g. 'a1 j1 0.001 a2 j7 0.27'."""
    m = np.minimum(q14 - rs.Q_LO, rs.Q_HI - q14); out = []
    for a in (1, 2):
        k = int(np.argmin(m[(a - 1) * 7:a * 7])); out.append(f"a{a} j{k + 1} {m[(a - 1) * 7 + k]:.3f}")
    return " ".join(out)


def pose(s):
    """'a1 (x,y,z) w0.080 a2 ...' from a raw f.state() (world TCPs incl. arm1's base offset)."""
    return " ".join(f"a{a} ({','.join(f'{v:.2f}' for v in np.array(s['tips'][str(a)])[:3, 3] + rs.ARM_OFFSET[a])}) "
                    f"w{s['hands'][str(a)]['width_m']:.3f}" for a in (1, 2))


def stats(path=LOG):
    """Driver faults per 10 min (chronological) and, where logged, whether a move was running and the tightest joint margins."""
    import collections, re
    per, rows = [], []                        # chronological buckets (the log spans days: never sort by HH:MM)
    for l in open(path):
        m = re.match(r"\[faultwatch\] (\d\d):(\d)\d:\d\d fault -> \{", l)
        if not m: continue
        key = f"{m.group(1)}:{m.group(2)}0"
        if per and per[-1][0] == key: per[-1][1] += 1
        else: per.append([key, 1])
        b = re.search(r"busy=(\w+) margins (.*)$", l)
        if b: rows.append((l[13:21], b.group(1), b.group(2)))
    return [tuple(x) for x in per], rows


if __name__ == "__main__":
    # Keep every sandbox process (children inherit it from PID 1) off the driver cores that health()['doctor'] names.
    _free = set(range(os.cpu_count())) - rs.DRIVER_CORES
    for _p in filter(str.isdigit, os.listdir("/proc")):
        try: os.sched_setaffinity(int(_p), _free)
        except OSError: pass
    last, last_rec, q_last, busy_last, pose_last, n_fail = None, 0.0, None, None, "", 0
    while True:
        try:
            s = rs.f.state(); flt = s.get("fault")
            if s.get("q14") is not None and not flt:
                q_last, busy_last = np.array(s["q14"], float), s.get("busy")
                try: pose_last = pose(s)
                except Exception: pass
        except Exception as e:
            flt = {"kind": "state_error", "detail": str(e)[:200]}
        key = json.dumps(flt, sort_keys=True)[:400] if flt else None
        if key != last:
            msg = f"[faultwatch] {time.strftime('%H:%M:%S')} fault -> {key}"
            if flt and q_last is not None: msg += f" | before: busy={busy_last} margins {margins(q_last)} tcp {pose_last}"
            open(LOG, "a").write(msg + "\n")
            try: rs.notify(msg)
            except Exception: pass
            last = key
        flake = flt and "User Stop" not in json.dumps(flt) and (flt.get("kind") in ("driver_dead", "watchdog_down") or
                         (flt.get("kind") == "driver_error" and str(flt.get("detail", "")).rstrip().endswith("[error] Running recovery")))
        wait = 20 if n_fail < 2 else min(300, 60 * 2 ** (n_fail - 2))
        if flake and time.time() - last_rec > wait:
            last_rec = time.time()
            try:
                r = rs.f.recover(); line = f"[faultwatch] auto-recover ok={r.get('ok')} fault={r.get('fault')} did={r.get('did')}"
                if r.get("ok") and n_fail >= 2: line += f" | back after {n_fail} failed recoveries"
                n_fail = 0 if r.get("ok") else n_fail + 1
                if n_fail == 2: line += " | 2 failed recoveries: backing off (60 s, doubling to 300 s); may need the operator"
                if n_fail == 2 or "back after" in line:
                    try: rs.notify(line)
                    except Exception: pass
            except Exception as e:
                line = f"[faultwatch] auto-recover error {e}"
            open(LOG, "a").write(line + "\n")
        time.sleep(2)
