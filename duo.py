"""Two-arm SYNCHRONOUS Cartesian motion: both arms in ONE f.move (e.g. squeeze-carry of the stool board between
the closed hands). path() chains each arm's IK separately and zips them into q14 waypoints; rs._move adds the
death retries, the arm-gap check and the idle-arm hold. Run multi-step motions inside rs.bg."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
import rs


def lerp(T0, T1, n):
    """n poses from T0 (excluded) to T1: position lerp, orientation slerp."""
    sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T1[:3, :3]])); out = []
    for a in np.linspace(0, 1, n + 1)[1:]:
        T = np.eye(4); T[:3, :3] = sl(a).as_matrix(); T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]; out.append(T)
    return out


def path(poses, q, max_step=0.25):
    """q14 path [q, ...] through poses = {arm: [T, ...]} (equal lengths), IK chained per arm from q."""
    try: return _chained(poses, q, max_step)
    except RuntimeError:                  # nearest-IK hops (e.g. arm1's q2~0 zone): DP over all IK samples per arm
        out = [np.asarray(q, float).copy() for _ in range(len(next(iter(poses.values()))) + 1)]
        for a, Ts in poses.items():
            q0 = np.asarray(q, float).copy(); b = 3 - a; q0[rs.SL[b]] = np.asarray(rs.HOME)[rs.SL[b]]
            P = rs.plan_poses(a, Ts, q0=q0)   # partner parked at HOME: it moves along (gaps checked by rs._move)
            if P is None: raise RuntimeError(f"duo.path: no IK chain for arm {a}")
            for o, g in zip(out, P): o[rs.SL[a]] = np.asarray(g)[rs.SL[a]]
        return out


def _chained(poses, q, max_step):
    out = [np.asarray(q, float)]
    for i in range(len(next(iter(poses.values())))):
        g = out[-1].copy()
        for a, Ts in poses.items():
            s = rs.ik_near(a, Ts[i], out[-1], steer=False)
            if s is None: raise RuntimeError(f"duo.path: no IK for arm {a} at waypoint {i}")
            g[rs.SL[a]] = s[rs.SL[a]]
        if np.abs(g - out[-1]).max() > max_step: raise RuntimeError(f"duo.path: joint jump at waypoint {i}")
        out.append(g)
    return out


def line(targets, speed=0.03, step=0.01, T0=None, q=None, dry=False):
    """Both arms along straight lines to targets = {arm: T} in the same time (<= step m per waypoint).
    T0/q override the start (planning ahead); dry=True returns the q14 path without moving."""
    st = rs.state(); q = rs.commanded(rs.commanded(st["q"] if q is None else q, 1), 2)
    T0 = T0 or {a: st["T"][a] for a in targets}
    n = max(2, int(np.ceil(max(np.linalg.norm(targets[a][:3, 3] - T0[a][:3, 3]) for a in targets) / step)))
    p = path({a: lerp(T0[a], np.asarray(targets[a], float), n) for a in targets}, q)
    return p if dry else rs._move(p, speed=speed)


def shift(d, speed=0.03, **kw):
    """Translate both TCPs by world vectors d = {arm: (dx, dy, dz)} (or one 3-vector for both)."""
    st = rs.state(); d = d if isinstance(d, dict) else {1: d, 2: d}; tg = {}
    for a, v in d.items(): T = st["T"][a].copy(); T[:3, 3] += v; tg[a] = T
    return line(tg, speed=speed, **kw)


def carry(Tobj0, Tobj1, speed=0.03, step=0.01, T0=None, q=None, dry=False):
    """Move a rigidly held object (both hands keep their grasp) from object pose Tobj0 to Tobj1 (e.g. a frame at the
    board centre): the object pose is lerped/slerped and each hand follows as Tobj(t) @ inv(Tobj0) @ T_hand."""
    st = rs.state(); T0 = T0 or {a: st["T"][a] for a in (1, 2)}
    q = rs.commanded(rs.commanded(st["q"] if q is None else q, 1), 2)
    rel = {a: np.linalg.solve(Tobj0, T0[a]) for a in T0}
    Ts = lerp(np.asarray(Tobj0, float), np.asarray(Tobj1, float), 40)        # fine sampling to measure hand travel
    travel = max(sum(np.linalg.norm((A @ rel[a])[:3, 3] - (B @ rel[a])[:3, 3]) for A, B in zip([Tobj0] + Ts[:-1], Ts)) for a in rel)
    Ts = lerp(np.asarray(Tobj0, float), np.asarray(Tobj1, float), max(2, int(np.ceil(travel / step))))
    p = path({a: [To @ rel[a] for To in Ts] for a in rel}, q)
    return p if dry else rs._move(p, speed=speed)


def frame(x, y, z, yaw):
    """Object frame at (x, y, z) rotated yaw about world z."""
    T = np.eye(4); c, s = np.cos(yaw), np.sin(yaw); T[:2, :2] = [[c, -s], [s, c]]; T[:3, 3] = (x, y, z); return T


def forces():
    """Settled world forces {1: F, 2: F} from two state reads."""
    W = []
    while len(W) < 2:
        s = rs.f.state()
        if s.get("q14") is None: rs.time.sleep(1); continue
        W.append([s["wrench"]["1"][3:], s["wrench"]["2"][3:]])
    W = np.mean(W, 0); return {1: W[0], 2: W[1]}


def squeeze(dirs, dist, step=0.001, jump=1.5, thresh=3.0, extra=0.004, speed=0.02, log=print):
    """Close both hands on an object from opposite sides: step each arm along its unit world direction dirs[arm]
    until its resistance p = F·d (relative to the first step) rises by `jump` in a step or exceeds `thresh`; then push
    both `extra` further together. Returns {arm: travel at contact or None}."""
    dirs = {a: np.r_[v, [0.0] * (3 - len(v))] / np.linalg.norm(v) for a, v in dirs.items()}   # xy or xyz
    st = rs.state(); T = {a: st["T"][a].copy() for a in dirs}; done = {a: None for a in dirs}
    base, last, s = None, None, 0.0
    while s < dist - 1e-9 and any(v is None for v in done.values()):
        s += step; tg = {}
        for a in dirs:
            if done[a] is None: T[a][:3, 3] += step * dirs[a]
            tg[a] = T[a].copy()
        r = line(tg, speed=speed, step=step)
        if not rs._arrived(r): log("squeeze move failed", r.get("why")); return done
        F = forces(); p = {a: float(F[a] @ dirs[a]) for a in dirs}
        if base is None: base = dict(p); last = dict(p)
        for a in dirs:
            if done[a] is None and (p[a] - last[a] > jump or p[a] - base[a] > thresh): done[a] = round(s, 4)
        log("squeeze", round(s * 1e3, 1), {a: round(p[a] - base[a], 2) for a in dirs}, done); last = p
    if all(v is not None for v in done.values()) and extra > 0:
        tg = {}
        for a in dirs: T[a][:3, 3] += extra * dirs[a]; tg[a] = T[a]
        line(tg, speed=speed, step=0.002); F = forces(); log("squeezed", {a: round(float(F[a] @ dirs[a]), 1) for a in dirs})
    return done
