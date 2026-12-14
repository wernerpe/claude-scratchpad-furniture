"""Can-opener on the cardboard box's -y slot (between the -y side wall and the plate's -y edge, at the box's +x/-y
corner): find the slot by contact, then lever the plate's -y edge up with one finger pivoting on the wall top.
Set partial jaw openings with rs.jaws (a closing grip command always closes fully).
Arm1, yaw pi/2 (closing along y), jaws 0.04: the finger at TCP+(0.02..0.034) in y is the slot finger."""
import numpy as np
import rs



def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roll_about(T, a, pivot_yz):
    """Pose T rotated by a about the world-x line through (y, z) = pivot_yz (a > 0 swings points below it to +y)."""
    p = np.array([T[0, 3], pivot_yz[0], pivot_yz[1]]); T2 = np.array(T, float).copy()
    T2[:3, :3] = Rx(a) @ T2[:3, :3]; T2[:3, 3] = p + Rx(a) @ (T2[:3, 3] - p); return T2


def pry(arm, pivot_yz, deg=(5, 10, 15, 20), lift=0.03, thresh=20.0, rise=0.0015, log=print):
    """Roll the hand in steps about the pivot (tip goes +y under the plate) while raising the TCP `rise` m per degree,
    then a guarded lift of `lift` m. Logs the force after each step; stops when |F - F0| exceeds thresh. Returns the
    last force. rise: a pure roll of a low hand has IK only to ~12° (the model's outer finger reaches the table);
    1.5 mm/deg keeps IK to 40° (arm2, yaw π/2, tip z 0.011, pivot (0.39, 0.03))."""
    T0 = rs.state()["T"][arm]; F0 = rs.force(arm)[0]
    for a in deg:
        T = roll_about(T0, np.radians(a), pivot_yz); T[2, 3] += rise * a
        r = rs.line(arm, T, n=3, speed=0.02)
        F = rs.force(arm)[0] - F0; log(f"roll {a} deg: arrived {rs._arrived(r)} dF {F.round(1)}")
        if not rs._arrived(r) or np.linalg.norm(F) > thresh: return F
    s, p, tr = rs.guarded(arm, (0, 0, 1), lift, step=0.003, jump=8.0, thresh=thresh, log=log)
    return rs.force(arm)[0] - F0


def hook(arm, d, lean=20, reach=0.03, lift=0.04, thresh=25.0, log=print):
    """Can-opener HOOK from a closed hand whose tip sits just below an edge's underside: lean the hand `lean` deg
    about the tip (finger body tips away from the edge, horizontal unit d points toward the edge), guarded slide along
    d until contact (jump 1 N) or `reach`, then a guarded lift of `lift` stopping at `thresh` N. A roll about a pivot
    at tip height barely moves the tip sideways, so it only rides up the edge face; hooking needs this lean + slide.
    Lean 20° works for arm2 at tip z 0.020 (yaw pi/2, 5° steps plan); 30° hits the model table. Returns the lift
    trace [(s, p)] and the undo pose list (reverse it to set down and back out)."""
    d = np.array([d[0], d[1], 0.0]) / np.hypot(d[0], d[1]); T0 = rs.state()["T"][arm]
    ax = np.cross([0, 0, 1.0], d)                                        # rotation axis: tip moves toward d when below
    Tl = T0.copy(); Tl[:3, :3] = _rot(ax, -np.radians(lean)) @ T0[:3, :3]
    for plan in (False, True):
        r = rs.line(arm, Tl, n=max(2, lean // 5), speed=0.02, plan=plan); log("lean", plan, r.get("ok"), r.get("why", ""))
        if rs._arrived(r): break
    else: raise RuntimeError("hook: lean failed")
    s, p, _ = rs.guarded(arm, d, reach, step=0.003, jump=1.0, thresh=3.0, log=log); log(f"slide {s:.3f} p {p}")
    Ts = rs.state()["T"][arm]
    s2, p2, tr = rs.guarded(arm, (0, 0, 1), lift, step=0.003, jump=8.0, thresh=thresh, log=log); log(f"lift {s2:.3f} p {p2}")
    return tr, [T0, Tl, Ts]


def _rot(axis, a):
    """Rotation matrix about unit axis by a (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def hook_poses(T, d, lean=20, reach=0.04, lift=0.04):
    """The hook() pose sequence from start pose T (tip at the TCP): lean in 5° steps about the tip, slide along d,
    lift, all in 5 mm steps."""
    d = np.array([d[0], d[1], 0.0]) / np.hypot(d[0], d[1]); ax = np.cross([0, 0, 1.0], d); S = [T]
    for a in range(5, lean + 1, 5):
        X = T.copy(); X[:3, :3] = _rot(ax, -np.radians(a)) @ T[:3, :3]; S.append(X)
    L = S[-1]
    for k in np.arange(0.005, reach + 1e-9, 0.005): X = L.copy(); X[:3, 3] += k * d; S.append(X)
    R = S[-1]
    for k in np.arange(0.005, lift + 1e-9, 0.005): X = R.copy(); X[2, 3] += k; S.append(X)
    return S


def plan_hook(arm, tip, d, lean=20, reach=0.04, lift=0.04, z_top=0.12, yaws=None):
    """Find a straight-down yaw at tip (x,y,z) whose whole hook sequence plans (rs.plan_poses q0='any') and whose
    start config chains straight up to z_top. Returns (yaw, top_config) or None. Approach: goto(down(x,y,z_top,yaw),
    g=top_config), line down, then hook()."""
    yaws = np.radians(np.arange(-180, 180, 30)) if yaws is None else yaws
    for yaw in yaws:
        T = rs.down(tip[0], tip[1], tip[2], yaw); P = rs.plan_poses(arm, hook_poses(T, d, lean, reach, lift), q0="any")
        if P is None: continue
        top = rs._chain(arm, P[0], tip[0], tip[1], tip[2], z_top, yaw)
        if top is not None: return float(yaw), top
    return None
