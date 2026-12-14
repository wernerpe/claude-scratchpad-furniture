"""Real-station core helpers (hardware). Only primitives verified on the real arms live here.
Usage: import rs; rs.state(); rs.snap(['ext_top']); rs.show(paths). Each tool call is a fresh process."""
import base64, io, json, os, socket, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from franka import Franka

WS = os.path.dirname(os.path.abspath(__file__))
DRIVER_CORES = {2, 4, 5, 6, 7, 18, 20, 21, 22, 23}  # health()['doctor']['driver_cores']: keep my load off them (children inherit)
os.sched_setaffinity(0, set(range(os.cpu_count())) - DRIVER_CORES)
SNAP = os.path.join(WS, "snaps", "real")
f = Franka(timeout_s=60)
HOME = [-1.5708, -0.785, 0, -2.356, 0, 1.571, 0.785, 1.571, -0.785, 0, -2.356, 0, 1.571, 0.785]
SL = {1: slice(0, 7), 2: slice(7, 14)}


def notify(text):
    """Send a text input to my own session."""
    s = socket.socket(socket.AF_UNIX); s.connect(os.environ["EKO_SESSION"])
    s.sendall((json.dumps({"type": "input", "content": [{"type": "text", "text": text}]}) + "\n").encode()); s.close()


def show(paths):
    """Send image files to my session so I can see them. They must live INSIDE the workspace (files in /tmp are silently dropped)."""
    if isinstance(paths, str): paths = [paths]
    content = [{"type": "image", "path": os.path.relpath(os.path.abspath(p), WS)} for p in paths]
    s = socket.socket(socket.AF_UNIX); s.connect(os.environ["EKO_SESSION"])
    s.sendall((json.dumps({"type": "input", "content": content}) + "\n").encode()); s.close()


def state(wait=30.0):
    """f.state() with numpy q14 and tips. While the drivers are down (q14 None; faultwatch recovers them) it retries
    for up to `wait` s, then raises."""
    t = time.time(); s = f.state()
    while s.get("q14") is None and time.time() - t < wait:
        time.sleep(1); s = f.state()
    if s.get("q14") is None: raise RuntimeError(f"no joint state, fault={s.get('fault')}")
    s["q"] = np.array(s["q14"]); s["T"] = {a: _shift(np.array(s["tips"][str(a)]), ARM_OFFSET[a]) for a in (1, 2)}
    return s


def _fresh(arm, pose, tol=0.01):
    """A wrist frame's pose agrees (tol m) with the camera origin from the current FK (tool + (0.039, 0, -0.173))."""
    if pose is None: return False
    T = state()["T"][arm]; c = T[:3, 3] - ARM_OFFSET[arm] + T[:3, :3] @ np.array([0.039, 0.0, -0.173])   # raw FK
    return np.linalg.norm(np.array(pose)[:3, 3] - c) < tol


def _decode(r):
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(r["rgb_png"]))).convert("RGB"))
    dp = r.get("depth_png16")   # colour-only cameras (webcam) have no depth
    d = None if dp is None else np.array(Image.open(io.BytesIO(base64.b64decode(dp)))).astype(np.float32) / 1000.0
    return rgb, d, {k: v for k, v in r.items() if k not in ("rgb_png", "depth_png16")}


def look(cam):
    """(rgb HxWx3 uint8, depth metres HxW float, meta) from one camera; retries transient failures for 30 s.
    Wrist cams: the pose must match the current FK, and two frames 0.3 s apart must differ (a frozen stream repeats
    frames) yet agree to 5 mm in median depth (not mid-motion). A survey frame once read the table 4.6 cm high."""
    t_end, prev = time.time() + 45, None   # 45 s: driver restarts every ~20-40 s once starved a 30 s window
    while True:
        r = f.look(cam)
        if r.get("ok") and not cam.startswith("wrist"): return _decode(r)
        if r.get("ok") and _fresh(int(cam[-1]), r.get("pose")):
            cur = _decode(r); dm = np.median(cur[1][cur[1] > 0])
            if prev is not None and not np.array_equal(prev[1], cur[1]) and abs(prev[2] - dm) < 0.005: return cur
            prev = (*cur[:2], dm)
        else: prev = None
        if time.time() > t_end: raise RuntimeError(f"look {cam}: no fresh, settled frame in 45 s (ok={r.get('ok')})")
        time.sleep(0.3 if prev else 1.0)


def snap(cams=("ext_top", "ext_side", "wrist1", "wrist2"), send=True):
    """Save RGB of each camera to snaps/real/<cam>.png (depth to /tmp/<cam>_d.npy); optionally show them."""
    os.makedirs(SNAP, exist_ok=True); paths = []
    for c in cams:
        rgb, d, _ = look(c); p = f"{SNAP}/{c}.png"
        Image.fromarray(rgb).save(p); paths.append(p)
        if d is not None: np.save(f"/tmp/{c}_d.npy", d)
    if send: show(paths)
    return paths


def down(x, y, z, yaw=0.0):
    """Tool pose pointing down; yaw 0 = HOME orientation (tool x = world -y, closing axis along world x)."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    T = np.eye(4); T[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]])
    T[:3, 3] = [x, y, z]; return T



def yaw_of(T):
    """Inverse of down(): the yaw whose down(.., yaw) has T's orientation (tool y = (-cos yaw, -sin yaw)).
    *mistake* atan2 of the tool-x column is off by pi/2 and rotated a held leg 90 deg mid-carry."""
    T = np.asarray(T); return float(np.arctan2(-T[1, 1], -T[0, 1]))

def look_at(eye, target, up=(0, 0, 1)):
    """Tool pose at `eye` with tool z (the wrist camera's viewing axis) pointing at `target`, tool x kept horizontal."""
    z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye; return T


def ik_near(arm, T, q=None, steer=True, n_theta=None):
    """Closest collision-free IK solution (full q14, other arm fixed) to q (default: current), or None. steer: also
    penalise |q2| < 0.3 (shoulder singularity, where later lines hop) and joints <0.3 rad from their limits (for picking a new configuration; chained paths use steer=False). n_theta = redundancy samples, default 61 (~0.1 rad
    apart in the last joint) when steering, 361 for chains (steer=False): near some poses one 0.1 rad theta step
    swings q2 0.3 rad, which made follow() refuse a 10 deg arc with 'joint jump'."""
    sols = ik_all(arm, T, q, steer, n_theta)
    return sols[0] if sols else None


def ik_all(arm, T, q=None, steer=True, n_theta=None):
    """All free, in-limit IK solutions (full q14) for `arm` at world pose T, best first (ik_near's cost)."""
    q = state()["q"] if q is None else np.asarray(q)
    T = _shift(np.asarray(T, float), -ARM_OFFSET[arm])
    sols = [np.array(x["q14"]) for x in f.ik({str(arm): T.tolist()}, q.tolist(), n_theta=n_theta or (61 if steer else 361)).get(str(arm), [])
            if x.get("free") and in_limits(x["q14"], arm)]
    cost = lambda g: np.abs(g - q)[SL[arm]].max() + (2.0 * max(0.0, 0.3 - margin(g, arm))
                                                     + 1.0 * max(0.0, 0.3 - abs(g[SL[arm]][1])) if steer else 0.0)
    return sorted(sols, key=cost)


def goto(arm, T, speed=0.1, max_joint=1.0, stop_force=None, zmin=None, g=None, arm_clear=0.03, q0=None, dry=False):
    """Joint-interpolated move of one arm's TCP to pose T (nearest free IK, or the given q14 g). Refuses (ok False)
    when no IK, when any joint would swing more than max_joint rad (a branch jump), or (zmin given) when the TCP would
    dip below zmin on the way (FK at 21 samples), when the two arms' model links come within arm_clear m (the
    server's collision_mode may be 'off'), or when the hand folds under the server's fold bar (firmware lockout).
    Free-space use only: the path between is not Cartesian. DRY RUN: q0 = plan from this q14 instead of the current
    one, dry=True = check only; both return {'ok', 'g' (target q14), 'swing', 'gap'} so sequences can be chained
    (q0 = previous g) and validated before anything moves."""
    q = state()["q"] if q0 is None else np.asarray(q0, float)
    g = ik_near(arm, T, q) if g is None else np.asarray(g, float)
    if g is None: return {"ok": False, "why": "no free ik"}
    dq = np.abs(g - q)[SL[arm]].max()
    if dq > max_joint: return {"ok": False, "why": f"joint swing {dq:.2f} > {max_joint}"}
    qs = [((1 - a) * q + a * g).tolist() for a in np.linspace(0, 1, 21)]
    if zmin is not None:
        zlow = np.array(f.fk(q14s=qs)["tips"][str(arm)])[:, 2, 3].min()
        if zlow < zmin: return {"ok": False, "why": f"dips to z {zlow:.3f} < {zmin}"}
    c = f.check(q14s=qs); aa = min(r["min_m"]["arm_arm"] for r in c["results"])   # collision_mode 'off': the server no longer checks
    if aa < arm_clear: return {"ok": False, "why": f"arms come within {aa:.3f} m (< {arm_clear})"}
    fo = min(r["fold_m"][str(arm)] for r in c["results"])
    if fo < c["fold_bar_m"]: return {"ok": False, "why": f"fold {fo:.3f} < bar {c['fold_bar_m']}"}
    if dry or q0 is not None: return {"ok": True, "g": g, "T": np.asarray(T), "swing": float(dq), "gap": float(aa)}
    return _move([q, g], speed=speed, stop_force=stop_force)


def bg(code, name="job", exclusive=True):
    """Run `code` (with `import rs, numpy as np, time`, log() and need(r, tag)) in a detached process; log ->
    /tmp/<name>.log, session notified with the tail when it ends. ALWAYS wrap motions in need(): it aborts the job
    when a move fails, so later steps never run from the wrong pose (a failed hover once left a 'descend' aimed at
    the box). Stop a job with kill_job(name). Refuses while ANY job runs unless exclusive=False (camera-only jobs)."""
    import subprocess
    if _job_pids(None if exclusive else name):   # exclusive: no other job at all
        raise RuntimeError(f"a job is still running (two motion jobs overlapped twice); exclusive={exclusive}")
    runner = ("import sys, time, traceback; sys.path.insert(0, %r)\nimport rs, numpy as np\n"
              "lg = open('/tmp/%s.log', 'w')\ndef log(*a): print(*a, file=lg, flush=True)\n"
              "def need(r, tag=''):\n    if not isinstance(r, dict):\n        log(tag, bool(r))\n        if not r: raise SystemExit('abort: ' + tag)\n        return r\n"
              "    log(tag, r.get('ok'), r.get('why') or (r.get('refused') or {}).get('why', ''))\n"
              "    if not rs._arrived(r): raise SystemExit('abort: ' + tag)\n    return r\n"
              "try:\n    exec(open('/tmp/%s_code.py').read())\nexcept BaseException:\n    log('EXC', traceback.format_exc()[-1500:])\n"
              "log('DONE')\nrs.notify('[%s] ' + open('/tmp/%s.log').read()[-2500:])\n") % (WS, name, name, name, name)
    for ext in ("log", "polled"):                 # a stale log/mark of an older job with the same name fools poll.py
        if os.path.exists(f"/tmp/{name}.{ext}"): os.remove(f"/tmp/{name}.{ext}")
    open(f"/tmp/{name}_code.py", "w").write(code); open(f"/tmp/{name}_run.py", "w").write(runner)
    subprocess.Popen([sys.executable, f"/tmp/{name}_run.py"], cwd=WS, start_new_session=True,
                     stdout=open(f"/tmp/{name}.out", "w"), stderr=subprocess.STDOUT)


def _job_pids(name=None):
    """PIDs of running bg jobs (all, or just `name`), read from /proc cmdlines ending in /tmp/<name>_run.py, so a tool
    call whose source merely mentions that path never matches itself (pgrep -f did, and blocked bg())."""
    import re
    pat = re.compile(r"/tmp/%s_run\.py\0$" % (re.escape(name) if name else r"[A-Za-z0-9_]+"))
    out = []
    for p in filter(str.isdigit, os.listdir("/proc")):
        try: cmd = open(f"/proc/{p}/cmdline").read()
        except OSError: continue
        if int(p) != os.getpid() and pat.search(cmd): out.append(int(p))
    return out


def kill_job(name):
    """SIGKILL the bg job `name`. The server finishes the move it is executing."""
    import signal
    for p in _job_pids(name): os.kill(p, signal.SIGKILL); print("killed", p)


def wait_job(name, timeout=25.0, tail=800):
    """Poll until bg job `name` ends or `timeout` s pass (stay under the 30 s tool limit); returns (done, log tail)."""
    t0 = time.time()
    while _job_pids(name) and time.time() - t0 < timeout: time.sleep(1.0)
    try: txt = open(f"/tmp/{name}.log").read()[-tail:]
    except OSError: txt = ""
    return not _job_pids(name), txt


def wait_ok(timeout=40.0):
    """Wait until the drivers publish joint state with no fault (faultwatch auto-recovers driver deaths). True/False."""
    t = time.time()
    while time.time() - t < timeout:
        try:
            s = f.state()
            if s.get("q14") is not None and not s.get("fault"): return True
        except Exception: pass
        time.sleep(1)
    return False


# Real FR3 joint limits (the server's IK and check use wider Panda-like ones: an IK target at q1 2.815 made arm1's
# driver die with "Running recovery" twice, right at the start of the move).
Q_LO = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159] * 2)
Q_HI = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159] * 2)


def margin(q14, arm=None):
    """Smallest distance (rad) of any joint (of one arm, or both) to its FR3 limit."""
    q14 = np.asarray(q14, float); m = np.minimum(q14 - Q_LO, Q_HI - q14)
    return float((m[SL[arm]] if arm else m).min())


def in_limits(q14, arm=None, margin_rad=0.2):
    """True when every joint is >= margin_rad inside its FR3 limit. The 0.2 default (used by every IK selector) is
    firmware-motivated: arm2 descending at (0.55,0.25) toward q4 -2.98 (0.06 rad from the limit) caused a lockout
    (driver dies at every restart) that needs a person to hand-guide the arm."""
    return margin(q14, arm) >= margin_rad


def _arrived(r):
    return r.get("ok") and (r.get("contact") or (r.get("arrival") or {}).get("ok", True))


ARM_CLEAR = 0.02   # m, model arm-to-arm floor for EVERY motion (collision_mode 'off': the server does not check)

def _samples(path, per):
    return [((1 - a) * np.asarray(p, float) + a * np.asarray(n, float)).tolist()
            for p, n in zip(path[:-1], path[1:]) for a in np.linspace(0, 1, per, endpoint=False)] + [list(map(float, path[-1]))]


def arm_gaps(path, per=4):
    """Model arm-to-arm clearance (m) at `per` joint-interpolated samples per segment of a q14 path."""
    return [r["min_m"]["arm_arm"] for r in f.check(q14s=_samples(path, per))["results"]]


def path_report(path, arm, per=4):
    """Worst-case model checks along a q14 path (plan_poses does NOT check the fold bar or arm gaps):
    {'world', 'arm_arm', 'fold' (vs fold_bar), 'fold_bar', 'margin' (rad to joint limits), 'step' (max joint step)}."""
    c = f.check(q14s=_samples(path, per)); R = c["results"]; s = SL[arm]
    return {"world": min(r["min_m"]["world"] for r in R), "arm_arm": min(r["min_m"]["arm_arm"] for r in R),
            "fold": min(r["fold_m"][str(arm)] for r in R), "fold_bar": c["fold_bar_m"],
            "margin": min(margin(p, arm) for p in path),
            "step": float(max(np.abs(np.asarray(b) - np.asarray(a))[s].max() for a, b in zip(path[:-1], path[1:])))}


CONTACT_FAULTS = ("cartesian_reflex", "joint_reflex", "self_collision")   # NOT communication_constraints_violation;
# plain "collision" would match every reply (collision_mode, start_in_collision)


def _contact_fault(r):
    """True when a failed move ended in a CONTACT reflex (the arm hit something): never blindly re-issue such a move."""
    txt = str(r) + str(f.state().get("fault"))
    return any(k in txt for k in CONTACT_FAULTS)

def _move(path, **kw):
    """f.move that survives a driver death (every ~0.5-3 min): on failure or a missed arrival (not a contact stop) wait
    for the recovery, restart the path from the current q and retry (up to 3 times). Refuses waypoints outside the FR3 limits."""
    moving = [a for a in (1, 2) if any(np.abs(np.subtract(p, path[0])[SL[a]]).max() > 1e-6 for p in path[1:])]
    path = _hold_idle(path, moving)
    if not all(in_limits(p, a, 0.0) for p in path[1:] for a in moving): return {"ok": False, "why": "waypoint outside FR3 joint limits"}
    gaps = arm_gaps(path)       # a plain line once lifted arm2 to 1.9 mm from arm1's link6 unnoticed
    if min(gaps) < ARM_CLEAR and min(gaps) < gaps[0] - 1e-4:   # (paths that only move the arms apart are allowed)
        return {"ok": False, "why": f"arms come within {min(gaps):.3f} m (< ARM_CLEAR {ARM_CLEAR})"}
    r = f.move(path=[list(map(float, p)) for p in path], **kw)
    for _ in range(3):                                   # deaths come every ~30 s in bad phases: one retry is not enough
        if _arrived(r) or (r.get("refused") or {}).get("what", "faulted") != "faulted": break   # gate refusals are final
        if _contact_fault(r): r["why"] = "contact reflex: not retried"; break   # retries re-hit P twice (splay4/6)
        wait_ok(); q = state()["q"]
        k = int(np.argmin([np.abs(np.subtract(p, q)).max() for p in path]))   # resume after the nearest waypoint,
        rest = path[k + 1:] or path[-1:]                                     # not from path[1] (that drove back)
        r = f.move(path=[q.tolist()] + [list(map(float, p)) for p in rest], **kw)
    if _arrived(r): _remember_cmd(path[-1], moving)
    return r


LAST_CMD = f"{SNAP}/last_cmd.json"


def _remember_cmd(q14, arms):
    """Store the commanded end configuration of the arms that just moved (see _hold_idle)."""
    import json
    try: d = json.load(open(LAST_CMD))
    except Exception: d = {}
    for a in arms: d[str(a)] = list(map(float, np.asarray(q14, float)[SL[a]]))
    json.dump(d, open(LAST_CMD, "w"))


def commanded(q14, arm, tol=0.01):
    """Copy of q14 with `arm`'s joints set to its last COMMANDED configuration when that is within tol rad of q14
    (larger gaps = stale memory after a recover or hand-guiding: keep q14). Build moves from this, not from the
    measured q: under load the measured q sits ~1.5 mm off the command, and re-commanding it ratchets the arm
    (a 45-stroke J7 screw drifted a leg-holding arm1 1.4 cm sideways and the hand slid off the leg)."""
    import json
    q = np.array(q14, float)
    try: c = json.load(open(LAST_CMD)).get(str(arm))
    except Exception: c = None
    if c is not None and np.abs(np.subtract(c, q[SL[arm]])).max() <= tol: q[SL[arm]] = c
    return q


def _hold_idle(path, moving, tol=0.01):
    """*verified* SAG RATCHET: every f.move commands all 14 joints, and the idle arm's entries came from its MEASURED
    q, so each move of the OTHER arm lowered a leg-holding arm1 another ~1.5 mm (6 mm over 4 arm2 peeks). Fix: hold
    idle arms at their last commanded configuration (see commanded)."""
    path = [np.array(p, float) for p in path]
    for a in (1, 2):
        if a in moving: continue
        c = commanded(path[0], a, tol)[SL[a]]
        for p in path[1:]: p[SL[a]] = c
    return [p.tolist() for p in path]


OPT_DY, OPT_DZ = -0.0295, 0.033   # wrist optical centre vs mount box (sim fit; real table plane checks out to ~5 mm)
# Arm registration: an arm's real TCP = its FK + ARM_OFFSET (world = arm2's frame). Arm1's 2 cm y offset first showed
# up as wrist1's constant error vs the box-board screw pattern seen by wrist2; a real arm1 pick confirmed it (commanding the
# raw wrist-measured y put a finger on the block top; y - 0.0206 gripped it). state()/ik_near/wrist_cloud apply it.
ARM_OFFSET = {1: np.array([0.0001, 0.0206, 0.0]), 2: np.zeros(3)}
# Camera mount correction (a, b along the camera pose x/y axes, world constant c), fitted by wcal.py. wrist2: from a
# block gripped centred, 6 yaws x 4 heights, <=2 mm. wrist1: vs the box-board screw heads seen by wrist2 (9 views,
# <=2.5 mm); its constant is ARM_OFFSET[1].
WRIST_FIX = {"wrist2": (-0.0083, 0.0038, (0.0, -0.007, 0.0)),
             "wrist1": (-0.0080, 0.0012, (0.0, 0.0, 0.0))}


def _shift(T, d):
    T = T.copy(); T[:3, 3] += d; return T


def _cam_off(cam, P):
    """World position of a wrist camera's optical origin from its raw-FK frame pose P (mount fix + arm offset)."""
    a, b, c = WRIST_FIX.get(cam, (0, 0, (0, 0, 0))); arm_off = ARM_OFFSET[int(cam[-1])] if cam else 0
    return P[:3, 3] + (OPT_DY - b) * P[:3, 1] - a * P[:3, 0] - np.array(c) + arm_off


def wrist_cloud(cam, rgb=None, d=None, meta=None):
    """World points (N,3) and colours (N,3) from a wrist camera (depth is RGB-aligned, fx≈388 verified by motion)."""
    if rgb is None: rgb, d, meta = look(cam)
    P = np.array(meta["pose"]); K = meta["intrinsics"]
    v, u = np.nonzero(d > 0); z = d[v, u]
    x = (u - K["cx"]) / K["fx"] * z; y = (v - K["cy"]) / K["fy"] * z
    R = np.stack([P[:3, 1], -P[:3, 0], P[:3, 2]], 1)
    return (R @ np.stack([x, y, z + OPT_DZ])).T + _cam_off(cam, P), rgb[v, u]




def px_world(cam, d, meta, uv, r=3):
    """World xyz at image pixels uv [(u, v), ...] from an RGB-aligned depth map (median depth of a (2r+1)^2 patch,
    zeros ignored); None where the patch has no depth (e.g. the fingers' depth shadow in the lower image)."""
    P = np.array(meta["pose"]); K = meta["intrinsics"]; R = np.stack([P[:3, 1], -P[:3, 0], P[:3, 2]], 1); out = []
    for u, v in uv:
        patch = d[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]; z = patch[patch > 0]
        if not len(z): out.append(None); continue
        z = float(np.median(z)); x = (u - K["cx"]) / K["fx"] * z; y = (v - K["cy"]) / K["fy"] * z
        out.append(R @ np.array([x, y, z + OPT_DZ]) + _cam_off(cam, P))
    return out

def zoom(frame, pt, path, half=60, scale=4, cam=None):
    """Upscaled crop (2*half px square, x scale, nearest) of a saved grab() frame around the projection of world
    point pt, with a 1-px red cross at it; saved to path (inside the workspace for show()). For close inspection."""
    cam = cam or ("wrist1" if "wrist1" in frame or "w1" in os.path.basename(frame) else "wrist2")
    rgb, _, meta, _ = load_frame(frame); u, v = np.round(project(cam, meta, [pt])[0]).astype(int)
    im = Image.fromarray(rgb).crop((u - half, v - half, u + half, v + half))
    im = im.resize((2 * half * scale,) * 2, Image.NEAREST); px = im.load(); c = half * scale
    for k in range(-12, 13): px[c + k, c] = px[c, c + k] = (255, 0, 0)
    im.save(path); return path

def grab(cam, fn):
    """Save a fresh wrist frame (rgb, d, K, pose, tool T) as npz, the format load_frame() reads."""
    rgb, d, m = look(cam); K = m["intrinsics"]
    np.savez(fn, rgb=rgb, d=d, K=[K["fx"], K["fy"], K["cx"], K["cy"]], pose=m["pose"], T=state()["T"][int(cam[-1])])


def load_frame(fn):
    """(rgb, d, meta, T) from a grab() npz; meta feeds wrist_cloud/project."""
    z = np.load(fn); fx, fy, cx, cy = z["K"]
    meta = {"pose": z["pose"], "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy}}
    return z["rgb"], z["d"], meta, (z["T"] if "T" in z.files else None)


def ready(arm, z_up=0.30, speed=0.1):
    """Park one arm at READY (HOME with joint 1 = +pi/2 for arm1, -pi/2 for arm2: hand over the +y table side, big
    joint margins): straight line up to z_up if lower, then a joint move (direct, else fold at the current joint 1
    then turn the base) that is refused unless every sample is collision-free and the tip stays above 0.12."""
    T = state()["T"][arm].copy()
    if T[2, 3] < z_up:
        T[2, 3] = z_up; r = line(arm, T)
        if not _arrived(r): r = line(arm, T, plan=True)      # IK hops (q2≈0 zone): DP-planned lift instead
        if not _arrived(r): r = line(arm, T, tol=0.02)       # parking: accept ≤2 cm hop deviations
        if not _arrived(r): return r
    q = state()["q"]; g = q.copy(); g[SL[arm]] = HOME[SL[arm]]; g[SL[arm].start] = np.pi / 2 if arm == 1 else -np.pi / 2
    m = g.copy(); m[SL[arm].start] = q[SL[arm].start]   # fallback: FOLD at the current joint 1, then turn the base
    why = None                                          # (gets arm2 off its odd post-handover branch, q1 ~2)
    for wp in ([q, g], [q, m, g]):
        qs = [((1 - a) * u + a * v).tolist() for u, v in zip(wp, wp[1:]) for a in np.linspace(0, 1, 21)]
        if not all(r["free"] for r in f.check(q14s=qs)["results"]): why = "ready path not free"; continue
        if np.array(f.fk(q14s=qs)["tips"][str(arm)])[:, 2, 3].min() < 0.12: why = "ready path dips"; continue
        return _move(wp, speed=speed)
    return {"ok": False, "why": why}


def _chain(arm, g, x, y, z0, z1, yaw, n=10):
    """Config at down(x, y, z1, yaw) reached by chaining IK from config g at z0 in n steps of ≤0.25 rad, or None."""
    for z in np.linspace(z0, z1, n)[1:]:
        h = ik_near(arm, down(x, y, z, yaw), g, steer=False)
        if h is None or np.abs(h - g).max() > 0.25: return None
        g = h
    return g


def hover(arm, x, y, z, yaws=(0.0, np.pi / 2, -np.pi / 2, np.pi), down_to=None, **kw):
    """goto a straight-down pose at (x, y, z) with the yaw whose IK needs the smallest joint swing among the candidates
    that PASS goto's path checks (dips, arm gaps, swing). down_to: plan bottom-up instead, chaining every in-limit
    IK at z=down_to up to z (the nearest bottom solution alone often has no smooth chain), so the later straight
    line() descent is smooth and stays off the joint limits.
    kw q0=/dry=True: dry run from a hypothetical q14 (see goto, plan_seq)."""
    q = state()["q"] if kw.get("q0") is None else np.asarray(kw["q0"], float); cands = []
    for yaw in yaws:
        if down_to is None: gs = [ik_near(arm, down(x, y, z, yaw), q)]
        else: gs = [_chain(arm, b, x, y, down_to, z, yaw) for b in ik_all(arm, down(x, y, down_to, yaw), q)[:8]]
        cands += [(np.abs(g - q)[SL[arm]].max(), yaw, g) for g in gs if g is not None]
    if not cands: return {"ok": False, "why": "no free ik" + ("" if down_to is None else " with a smooth descent")}
    opts = {"max_joint": 1.5, "zmin": min(0.15, z - 0.01), **kw}; why = None
    for sw, yaw, g in sorted(cands, key=lambda c: c[0]):
        r = goto(arm, down(x, y, z, yaw), **{**opts, "g": g, "q0": q, "dry": True})
        if r.get("ok"): return r if kw.get("dry") or kw.get("q0") is not None else goto(arm, down(x, y, z, yaw), **{**opts, "g": g})
        why = why or r.get("why")
    return {"ok": False, "why": why}

def plan_seq(steps, q=None):
    """DRY-RUN a sequence of hovers: steps = [(arm, x, y, z, kw), ...] (kw for hover, e.g. yaws/max_joint).
    Each step plans from the previous step's target config (all of goto's checks: IK, swing, zmin, arm gap, fold
    bar). Returns (ok, results); results[i] has 'g' and 'T'. Run it with run_seq(results) (or goto(arm, T, g=g))."""
    q = state()["q"] if q is None else np.asarray(q, float); out = []
    for arm, x, y, z, kw in steps:
        r = hover(arm, x, y, z, **{**kw, "q0": q, "dry": True}); r["arm"] = arm; out.append(r)
        if not r.get("ok"): return False, out
        q = r["g"]
    return True, out

def run_seq(results, speed=0.04, need=None):
    """Execute plan_seq results in order (goto to each planned config, re-checked from the live q)."""
    for r in results:
        m = goto(r["arm"], r["T"], g=r["g"], speed=speed, max_joint=3.0)
        if need is not None: need(m, f"seq arm{r['arm']}")
        elif not m.get("ok"): return m
    return {"ok": True}

def project(cam, meta, pts):
    """Inverse of wrist_cloud: pixel (u, v) of world points (N,3) in a wrist image with pose meta."""
    P = np.array(meta["pose"]); K = meta["intrinsics"]
    R = np.stack([P[:3, 1], -P[:3, 0], P[:3, 2]], 1)
    q = (np.atleast_2d(pts) - _cam_off(cam, P)) @ R; z = q[:, 2] - OPT_DZ
    return np.stack([K["fx"] * q[:, 0] / z + K["cx"], K["fy"] * q[:, 1] / z + K["cy"]], 1)


def overlay(frame, lines, path, cam=None, colors=((255, 0, 0), (0, 255, 0), (255, 255, 0), (255, 0, 255))):
    """Draw world polylines (each an (N,3) array) projected into a saved grab() frame; save to path (inside the
    workspace for show()). cam defaults to the wrist named in the file ('wrist1'/'wrist2' in the name), else wrist2.
    E.g. the vertical through an insert: [[(x, y, 0.004), (x, y, 0.23)]] to judge whether a held leg is upright."""
    from PIL import ImageDraw
    cam = cam or ("wrist1" if "wrist1" in frame or "w1" in os.path.basename(frame) else "wrist2")
    rgb, _, meta, _ = load_frame(frame); im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    for k, L in enumerate(lines):
        uv = project(cam, meta, np.asarray(L, float)); dr.line([tuple(p) for p in uv], fill=colors[k % len(colors)], width=2)
    im.save(path); return path


def peek(arm, eye, target, name, flip=None, max_joint=1.0, zmin=0.08, send=True, speed=0.06, arm_clear=0.03):
    """Move the TCP to `eye` with tool z (parallel to the camera axis) at `target` (the CAMERA sits ~17 cm further
    back and 3.9 cm along tool x, so camera-target distance = |eye - target| + ~0.17), save snaps/real/<name>.png with the target marked (red ring)
    and rotated so world-up is image-up; show it. Returns the goto result (image only if ok). flip None = pick the
    camera roll (flip False/True) whose IK swings the arm least (one choice once needed 2.2 rad, the other 0.37)."""
    from PIL import ImageDraw
    T = look_at(np.asarray(eye, float), target)
    if flip is None:
        q = state()["q"]; best = None
        for fl in (False, True):
            Tf = T.copy()
            if fl: Tf[:3, :2] *= -1
            g = ik_near(arm, Tf, q)
            if g is not None and (best is None or np.abs(g - q)[SL[arm]].max() < best[0]):
                best = (np.abs(g - q)[SL[arm]].max(), fl)
        flip = bool(best and best[1])
    if flip: T[:3, :2] *= -1
    r = goto(arm, T, speed=speed, max_joint=max_joint, zmin=zmin, arm_clear=arm_clear)
    if not r.get("ok"): return r
    cam = f"wrist{arm}"; rgb, _, meta = look(cam)
    (u, v), (u2, v2) = project(cam, meta, [target, np.add(target, (0, 0, 0.05))])
    im = Image.fromarray(rgb); ImageDraw.Draw(im).ellipse([u - 8, v - 8, u + 8, v + 8], outline=(255, 0, 0), width=3)
    im = im.rotate(np.degrees(np.arctan2(u2 - u, v - v2)), expand=True)
    p = f"{SNAP}/{name}.png"; im.save(p)
    if send: show([p])
    return r


def peek_plan(arm, eye, target, max_joint=1.9, zmin=0.08, arm_clear=0.03, q0=None):
    """DRY-RUN rs.peek for both camera rolls: returns (flip, goto result) of the feasible roll with the smaller swing,
    or (None, last refusal). Use it to scan eye candidates before peeking near the other arm."""
    T = look_at(np.asarray(eye, float), target); best = (None, None)
    for fl in (False, True):
        Tf = T.copy()
        if fl: Tf[:3, :2] *= -1
        r = goto(arm, Tf, max_joint=max_joint, zmin=zmin, arm_clear=arm_clear, q0=state()["q"] if q0 is None else q0, dry=True)
        if r.get("ok") and (best[0] is None or r["swing"] < best[1]["swing"]): best = (fl, r)
        elif best[0] is None: best = (None, r)
    return best


def height_map(P, x0, x1, y0, y1, res=0.01):
    """Max z of points P (N,3) on a grid of cells res over [x0,x1)×[y0,y1): rows x, cols y, NaN where empty."""
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    a = np.floor((P[:, 0] - x0) / res).astype(int); b = np.floor((P[:, 1] - y0) / res).astype(int)
    k = (a >= 0) & (a < nx) & (b >= 0) & (b < ny); H = np.full((nx, ny), -np.inf)
    np.maximum.at(H, (a[k], b[k]), P[k, 2]); H[np.isinf(H)] = np.nan; return H



def print_map(H, x0, y0, res=0.01):
    """Print a height map in cm (rows x, cols y)."""
    print(f"rows x from {x0}, cols y from {y0}, cell {res} m, cm")
    for i, row in enumerate(H):
        print(f"{x0 + i * res:.2f}", "".join(" ." if np.isnan(h) else f"{int(np.clip(h * 100, -9, 99)):2d}" for h in row))



def via_path(arm, g, zmin=0.2, n=10):
    """Joint waypoints [live q, via, g] for a big IK-branch change whose straight joint move dips: the via takes each of
    the moving arm's joints from either the live q or g (all 126 mixes), keeping the mix whose 2-segment path has the
    highest lowest TCP z and passes f.check. None if none stays above zmin. (arm2 stool flip: the direct move dipped
    to 0.10; via = live with g's q2-q4 kept the TCP >= 0.29.)"""
    import itertools
    q = state()["q"]; sl = SL[arm]; cur, tgt = q[sl].copy(), np.asarray(g, float)[sl]
    def seg(via):
        return [np.r_[q[:sl.start], (1 - a) * u + a * v, q[sl.stop:]].tolist() for u, v in ((cur, via), (via, tgt))
                for a in np.linspace(0, 1, n)]
    masks = [np.array(m) for m in itertools.product([0, 1], repeat=7) if 0 < sum(m) < 7]
    vias = [np.where(m == 1, tgt, cur) for m in masks]
    z = np.array(f.fk(q14s=sum((seg(v) for v in vias), []))["tips"][str(arm)])[:, 2, 3].reshape(len(vias), -1).min(1)
    for i in np.argsort(-z):
        if z[i] < zmin: return None
        if all(r["free"] for r in f.check(q14s=seg(vias[i]))["results"]):
            return [q, np.r_[q[:sl.start], vias[i], q[sl.stop:]], np.asarray(g, float)]
    return None


def line(arm, T, n=6, speed=0.05, stop_force=None, max_step=0.25, tol=None, plan=False):
    """Straight Cartesian TCP move to pose T (position lerp + orientation slerp, ≤2 cm per waypoint), via follow()."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    T0 = state()["T"][arm]; T = np.asarray(T)
    sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T[:3, :3]])); poses = []
    n = max(n, int(np.ceil(np.linalg.norm(T[:3, 3] - T0[:3, 3]) / 0.02)))  # ≤2 cm per waypoint keeps steps small
    for a in np.linspace(0, 1, n + 1)[1:]:
        Ti = np.eye(4); Ti[:3, :3] = sl(a).as_matrix(); Ti[:3, 3] = (1 - a) * T0[:3, 3] + a * T[:3, 3]; poses.append(Ti)
    return follow(arm, poses, speed=speed, stop_force=stop_force, max_step=max_step, tol=tol, plan=plan)



def line_arrive(arm, T, tries=3, tol=0.0008, n=4, speed=0.01):
    """line() to T, then re-command T + the measured shortfall until the TCP is within tol (small lateral lines
    stop ~50-70% short on the real arms). Returns the last line result with r['err'] = goal - actual (m)."""
    goal = np.asarray(T, float); cmd = goal.copy(); r = {"ok": False}
    for _ in range(tries):
        r = line(arm, cmd, n=n, speed=speed)
        if not r.get("ok"): return r
        wait_ok(); time.sleep(0.5)
        r["err"] = err = goal[:3, 3] - state()["T"][arm][:3, 3]
        if np.linalg.norm(err) < tol: break
        cmd[:3, 3] += err
    return r
def reconfigure(arm, q2_min=0.3, zmin=0.10, max_joint=1.5, speed=0.08):
    """FREE-SPACE ONLY (empty hand, clear surroundings): joint move to another IK solution of the CURRENT pose with
    |q2| ≥ q2_min (out of arm1's q2≈0 zone, where nearest-IK lines hop and plan_poses finds no chain), preferring
    joint-limit margin, then a small swing. The hand wanders on the way (zmin-checked); the pose is the same after."""
    st = state(); q = st["q"]; T = _shift(st["T"][arm], -ARM_OFFSET[arm]); s = SL[arm]
    L = [np.array(x["q14"]) for x in f.ik({str(arm): T.tolist()}, q.tolist(), n_theta=181).get(str(arm), [])
         if x.get("free") and in_limits(x["q14"], arm) and abs(x["q14"][s][1]) >= q2_min]
    L = [g for g in L if np.abs(g - q)[s].max() <= max_joint]
    if not L: return {"ok": False, "why": "no solution with |q2| >= q2_min within max_joint"}
    g = max(L, key=lambda g: min(margin(g, arm), 0.6) - 0.3 * np.abs(g - q)[s].max())
    return goto(arm, st["T"][arm], speed=speed, max_joint=max_joint, zmin=zmin, g=g)


def _ik_ok(arm, T, q0, n_theta=181):
    """All free, in-limit IK q14s of pose T (other arm at q0) whose hand clears the server's FOLD BAR (paths that
    fold the hand are refused by the firmware lockout, so planning through them is useless)."""
    L = [np.array(x["q14"]) for x in f.ik({str(arm): _shift(np.asarray(T, float), -ARM_OFFSET[arm]).tolist()},
                                         np.asarray(q0, float).tolist(), n_theta=n_theta).get(str(arm), [])
         if x.get("free") and in_limits(x["q14"], arm)]
    if not L: return L
    c = f.check(q14s=[g.tolist() for g in L])
    return [g for g, r in zip(L, c["results"]) if r["fold_m"][str(arm)] >= c["fold_bar_m"] + 0.005]


def plan_poses(arm, poses, q0=None, max_step=0.15, n_theta=181, walk=4):
    """Joint path (list of q14, starting with q0) through world poses, chosen by dynamic programming over ALL free,
    in-limit IK samples instead of nearest-IK chaining: edges are steps ≤ max_step (cost = step), nodes are penalised
    for joint-limit margin < 0.3 and for |q2| < 0.3 (shoulder singularity: q1/q3 race and nearest-IK hops). The first
    pose must be reachable from q0 by ≤ max_step. None if no chain exists. ~0.3 s per pose. A layer may be a LIST of
    alternative poses (e.g. several free angles of a hinged part held in the hand); the DP picks among all of them.
    With q0 None the path starts with `walk` copies of the current pose, so the DP may first re-configure in the null
    space (from arm1's q2≈0 zone the first pose is otherwise unreachable within max_step). q0="any": the first pose's
    configuration is free too (path[0] is then the chosen start config; reach it e.g. via _chain + goto(g=))."""
    s = SL[arm]; pen = lambda g: 2.0 * max(0.0, 0.3 - margin(g, arm)) + 1.0 * max(0.0, 0.3 - abs(g[s][1]))
    if isinstance(q0, str):                         # "any": free start among all IK samples of the first pose
        q0 = state()["q"]
        alts0 = [poses[0]] if np.ndim(poses[0]) == 2 else poses[0]
        L0 = [g for T in alts0 for g in _ik_ok(arm, T, q0, n_theta)]
        if not L0: return None
        layers, cost, back, poses = [L0], [np.array([pen(g) for g in L0])], [], list(poses[1:])
    else:
        if q0 is None: st = state(); q0 = st["q"]; poses = [st["T"][arm]] * walk + list(poses)   # null-space walk first
        q0 = np.asarray(q0, float); layers, cost, back = [[q0]], [np.zeros(1)], []
    for alts in poses:
        alts = [alts] if np.ndim(alts) == 2 else alts
        L = [g for T in alts for g in _ik_ok(arm, T, q0, n_theta)]
        if not L: return None
        P, Q = np.array([p[s] for p in layers[-1]]), np.array([g[s] for g in L])
        step = np.abs(Q[:, None, :] - P[None, :, :]).max(2)                       # (new, prev)
        c = np.where(step <= max_step, step + cost[-1][None, :], np.inf)
        b = c.argmin(1); c = c.min(1) + np.array([pen(g) for g in L])
        if not np.isfinite(c).any(): return None
        layers.append(L); cost.append(c); back.append(b)
    k = int(np.argmin(cost[-1])); path = []
    for i in range(len(back), 0, -1): path.append(layers[i][k]); k = back[i - 1][k]
    return [layers[0][k]] + path[::-1]


def follow(arm, poses, speed=0.05, stop_force=None, max_step=0.25, tol=None, plan=False):
    """Move one arm's TCP through a list of world poses (each the nearest free IK to the previous) in ONE joint-space
    path. Refuses (ok False) on missing IK or a joint step > max_step rad (branch jump), unless tol (m) is given and the
    FK at the step's joint-space midpoint lies within tol of the chord midpoint: near arm1's q2≈0 zone q1/q3 trade off
    freely and the nearest-IK choice hops between near-equivalent configurations (a lid arc hopped 0.5 rad per 1°).
    plan=True: use plan_poses (DP over all IK samples, avoids the q2≈0 zone and limits; max_step 0.15)."""
    if plan:
        path = plan_poses(arm, poses)
        return {"ok": False, "why": "plan_poses found no chain"} if path is None else _move(path, speed=speed, stop_force=stop_force)
    path = [state()["q"]]
    for k, Ti in enumerate(poses):
        g = ik_near(arm, Ti, path[-1], steer=False)
        if g is None: return {"ok": False, "why": f"no ik at waypoint {k}"}
        if np.abs(g - path[-1]).max() > max_step:
            tips = np.array(f.fk(q14s=[path[-1].tolist(), ((path[-1] + g) / 2).tolist(), g.tolist()])["tips"][str(arm)])
            dev = np.linalg.norm(tips[1, :3, 3] - (tips[0, :3, 3] + tips[2, :3, 3]) / 2)
            if tol is None or dev > tol: return {"ok": False, "why": f"joint jump at waypoint {k} (mid dev {dev:.4f})"}
        path.append(g)
    return _move(path, speed=speed, stop_force=stop_force)



def run_chain(arm, poses, speed=0.03, stop_force=None, max_joint=2.0, zmin=None):
    """Cartesian pose sequence when no chain exists from the CURRENT configuration (plan_poses -> None): plan with a
    free start configuration (q0='any'), goto that start config (free space, so start poses[0] high), then run the
    chain as one joint path. *verified* an arm2 box push along +y at z 0.012 had no chain from the hover branch."""
    path = plan_poses(arm, poses, q0="any")
    if path is None: return {"ok": False, "why": "no chain even with a free start"}
    r = goto(arm, poses[0], g=path[0], max_joint=max_joint, zmin=zmin)
    if not r.get("ok"): return r
    return _move([state()["q"]] + list(path[1:]), speed=speed, stop_force=stop_force)

def wrench(arm, n=2):
    """Settled world wrench [mx,my,mz,fx,fy,fz] at the TCP (mean of n raw reads, ~0.5 s each) and the latest q14.
    Pressing down reads fz NEGATIVE. Retries through driver deaths."""
    W = []
    while len(W) < n:
        s = f.state()
        if s.get("q14") is None: time.sleep(1); continue
        W.append(s["wrench"][str(arm)])
    return np.mean(W, 0), np.array(s["q14"])

def force(arm, n=2):
    """Settled world force (fx,fy,fz) the hand applies and the latest q14 (see wrench)."""
    W, q = wrench(arm, n); return W[3:], q

def grip(arm, width, force=20.0, tries=3):
    """f.grip that retries when refused (busy / driver restart) and returns the final jaw width, or None if every try
    was refused. A grip call once failed silently mid-job and the hand swung the lid arc wide open: always check.
    Width is NOT a held-object test for thin cardboard (a pinched flap reads ~0.0006, empty ~0.0002)."""
    for _ in range(tries):
        wait_ok(); r = f.grip({str(arm): {"width": width, "force": force}})
        if r.get("ok"):
            t = time.time(); time.sleep(0.3)
            while f.state()["hands"][str(arm)].get("moving") and time.time() - t < 4: time.sleep(0.2)
            return f.state()["hands"][str(arm)]["width_m"]
        time.sleep(2)
    return None

def jaws(arm, width):
    """Set a PARTIAL jaw opening. A closing grip command always closes fully (any force, even 0), while an opening
    command stops at the width; so close first when the target is narrower, then open to it. Returns the width."""
    if width < f.state()["hands"][str(arm)]["width_m"] - 0.001: grip(arm, 0.0)
    return grip(arm, width)

def contact_line(W, W0):
    """Where a single contact touches the hand: the point r (world offset from the TCP) on the contact force line
    closest to the TCP, from the wrench change W - W0 (W0 = baseline just before contact; the raw bias is 1-6 N).
    Returns (r, dF). Only meaningful when |dF| >> 1 N."""
    dW = np.asarray(W, float) - np.asarray(W0, float); F, m = dW[3:], dW[:3]
    return np.cross(F, m) / F.dot(F), F

def _fault_count():
    """Size of faultwatch's persistent fault log: changes whenever a driver death/restart was logged."""
    try: return os.path.getsize(f"{WS}/snaps/real/faults.log")
    except OSError: return -1

def guarded(arm, d, dist, step=0.001, jump=2.0, thresh=6.0, speed=0.02, log=print):
    """Move the TCP along unit world direction d in `step` increments (up to dist). After each step read the settled
    force along d, p = F·d (resistance, positive), relative to the first step. Stop when p rises by `jump` in one step
    or exceeds `thresh`. The server's stop_force does not fire on real contacts, hence this. Free-air drift is ~0.15
    N/step. Stiffness: table 12 N/mm, block top with closed fingers 3 N/mm (so a soft contact is caught only by
    thresh). WRENCH HYSTERESIS: right after a move in the OPPOSITE direction (e.g. a descent after a lift) p creeps up in free air
    (*verified* arm2 after a 2 cm lift: +0.42, +0.68, +0.87, +1.03 ... +1.27 N at 2..8 mm, levelling off by ~6 mm): start >=5 mm
    before the expected contact, or allow ~1.3 N of fake p on top of thresh.
    Joint targets are precomputed from COMMANDED poses (sub-mm re-read targets would not move). ~3.5 s/step.
    A step during which faultwatch logged a driver restart is re-baselined (the restart shifts the wrench bias).
    Raises if the path can't be planned. Returns (distance travelled, p, trace [(s, p)]); p None = reached dist untripped."""
    d = np.asarray(d, float) / np.linalg.norm(d); s = state(); T = s["T"][arm].copy(); q = s["q"]; path = []
    ks = range(1, int(round(dist / step)) + 1); poses = []
    for k in ks: Ti = T.copy(); Ti[:3, 3] += k * step * d; poses.append(Ti)
    for k, Ti in zip(ks, poses):
        g = ik_near(arm, Ti, q, steer=False)
        if g is None or np.abs(g - q).max() > 0.25: path = None; break
        path.append((k * step, g)); q = g
    if path is None:                                   # IK hop (q2≈0 zone): DP over all IK samples instead
        P = plan_poses(arm, poses, q0=s["q"])
        if P is None: raise RuntimeError("guarded: no smooth IK path")
        path = [(k * step, g) for k, g in zip(ks, P[1:])]
    first = prev = None; trace = []; q = s["q"]
    for sk, g in path:
        n0 = _fault_count()
        r = _move([q, g], speed=speed)
        if not r.get("ok"): raise RuntimeError(f"guarded: move failed at {sk:.4f}: {r}")
        # one wrench read per step: rest noise ~0.03 N (max 0.08), far below any threshold
        F, q = force(arm, 1); p = float(F @ d); first = p if first is None else first; p -= first
        if prev is not None and _fault_count() != n0:   # a driver restart shifts the wrench bias: re-baseline, don't trip
            first += p - prev; log(f"s {sk:.4f} driver restart during the step: re-baselined ({p - prev:+.2f} N ignored)"); p = prev
        trace.append((sk, p)); log(f"s {sk:.4f} p {p:+.2f}")
        if prev is not None and (p - prev > jump or p > thresh): return sk, p, trace
        prev = p
    return (path[-1][0] if path else 0.0), None, trace


def guarded_down(arm, z_min, **kw):
    """guarded() straight down from the current TCP to at most z_min. Returns (z, p, trace)."""
    z0 = state()["T"][arm][2, 3]; sk, p, tr = guarded(arm, (0, 0, -1), z0 - z_min, **kw)
    return z0 - sk, p, tr

def phase_shift(a, b):
    """Integer-pixel (dy, dx) translation of image b relative to a (grey or RGB crops of equal shape) by phase
    correlation, and the peak strength (≈1 = clean match, <0.1 = no match). Use it to tell whether a textured part
    (e.g. wood grain) moved between two frames of a camera: compare its crop against a static reference crop."""
    a, b = [np.asarray(x, float).mean(2) if np.ndim(x) == 3 else np.asarray(x, float) for x in (a, b)]
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    r = np.real(np.fft.ifft2(F / (np.abs(F) + 1e-9))); k = np.unravel_index(np.argmax(r), r.shape)
    d = [-(k[i] if k[i] <= r.shape[i] // 2 else k[i] - r.shape[i]) for i in (0, 1)]
    return (d[0], d[1]), float(r.max())


def separate(arm, dist=0.04, speed=0.015):
    """Escape a close two-arm pose: line `arm` by `dist` along whichever of 8 horizontal directions or straight up
    ends with the largest model arm-to-arm gap (rs.arm_gaps). Use when ready()/lifts are refused with 'arms come
    within ...' (common with arm1 at insert A and arm2 low by the board). Returns the line result (with 'gap')."""
    s = state(); q = s["q"]; best = None
    dirs = [(np.cos(t), np.sin(t), 0.0) for t in np.arange(8) * np.pi / 4] + [(0.0, 0.0, 1.0)]
    for d in dirs:
        T = s["T"][arm].copy(); T[:3, 3] += dist * np.asarray(d)
        g = ik_near(arm, T, q, steer=False)
        if g is None or np.abs(g - q).max() > 0.3: continue
        gap = min(arm_gaps([q, g], per=3)[1:])
        if best is None or gap > best[0]: best = (gap, T)
    if best is None: return {"ok": False, "why": "separate: no smooth escape"}
    r = line(arm, best[1], speed=speed); r["gap"] = best[0]; return r

def repeek(arm, old_npz, name, **kw):
    """Re-take a saved wrist frame from the SAME camera pose (before/after comparisons of one spot). peek's eye is the
    TCP, ~0.17 m IN FRONT of the camera along its axis, and its roll can come out flipped: try both flips and keep the
    one whose camera x axis matches. *verified* reproduced an arm2 frame to ~3.5 cm / same orientation. Runs >30 s:
    call it inside bg(). Returns the new npz path or None."""
    P = load_frame(old_npz)[2]["pose"]; fwd = P[:3, 2]; cam = P[:3, 3]
    for fl in (False, True):
        r = peek(arm, tuple(cam + 0.17 * fwd), tuple(cam + 0.5 * fwd), name, flip=fl, send=False, **kw)
        if not r.get("ok"): continue
        fn = f"{SNAP}/{name}.npz"; grab(f"wrist{arm}", fn)
        if load_frame(fn)[2]["pose"][:3, 0] @ P[:3, 0] > 0.5: return fn
    return None
