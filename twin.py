"""Two-arm twist of a stool leg standing in an insert (see SEMANTIC 'STOOL'): arm1 grips the leg top straight down,
arm2 grips it low from the side with a horizontal hand; the closing axes are perpendicular and both hands are centred
on the insert c, so the two symmetric grasps hold the leg vertical, and both hands rotate together about the vertical
line through c. Doubles the slip torque of one 20 N fin-ray pinch (~0.6 N·m). Motions are slow: run inside rs.bg."""
import numpy as np
import rs

BASE2 = np.array([0.7, 0.0])


def about(T, c, th, dz=0.0):
    """Pose T rotated by th rad about the vertical line through c = (x, y), then shifted dz in z."""
    R = np.eye(4); R[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    C = np.eye(4); C[:2, 3] = c; Ci = np.eye(4); Ci[:2, 3] = -np.asarray(c)
    out = C @ R @ Ci @ np.asarray(T, float); out[2, 3] += dz; return out


def approach_dir(c, ang=None):
    """Horizontal unit approach direction: at angle ang (rad, from world x) or, if None, from arm2's base to c."""
    if ang is not None: return np.array([np.cos(ang), np.sin(ang), 0.0])
    a = np.asarray(c, float) - BASE2; a /= np.linalg.norm(a); return np.array([a[0], a[1], 0.0])


def side_pose(c, z, back=0.02, ang=None):
    """Arm2 horizontal side grasp of a vertical leg at c: tool z = approach_dir(c), closing axis (tool y) horizontal
    and perpendicular, tool x down. The TCP (fingertips) sits `back` m past the leg axis."""
    a = approach_dir(c, ang); y = np.array([-a[1], a[0], 0.0]); T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, a), y, a], 1); T[:3, 3] = (c[0], c[1], z) + back * a; return T



def path(c, ths, pitch=0.00125, q=None, T0=None, z=None, max_step=0.25, arm_clear=0.02, fold_extra=0.005):
    """Joint path (list of q14 starting at q) rotating BOTH current TCP poses by each angle in ths about c, lowered by
    the thread pitch per turn (dz = pitch·th/2π: tightening = negative angles goes down). Each arm's IK is chained from its previous waypoint.
    T0 = {1: T, 2: T} overrides the start poses (for planning; q is then the seed); z = {arm: z} pins the start TCP
    heights (the measured TCPs creep down ~1.6 mm per loaded cycle, so pass the grasp heights). Raises on missing IK, a joint step > max_step, model arm-arm clearance < arm_clear or fold margin < bar + extra."""
    st = rs.state(); q = st["q"] if q is None else np.asarray(q, float); T0 = T0 or {a: st["T"][a] for a in (1, 2)}
    T0 = {a: T0[a].copy() for a in (1, 2)}
    for a, za in (z or {}).items(): T0[a][2, 3] = za
    out = [q]
    for th in ths:
        g = out[-1].copy()
        for a in (1, 2):
            s = rs.ik_near(a, about(T0[a], c, th, pitch * th / (2 * np.pi)), out[-1], steer=False)
            if s is None: raise RuntimeError(f"twin.path: no IK for arm {a} at {th:+.2f}")
            g[rs.SL[a]] = s[rs.SL[a]]
        if np.abs(g - out[-1]).max() > max_step: raise RuntimeError(f"twin.path: joint jump at {th:+.2f}")
        ch = rs.f.check(q14=g.tolist()); r = ch["results"][0]; bar = ch.get("fold_bar_m", 0.05)
        if r["min_m"]["arm_arm"] < arm_clear: raise RuntimeError(f"twin.path: arms {r['min_m']['arm_arm']:.3f} m at {th:+.2f}")
        if min(r["fold_m"].values()) < bar + fold_extra: raise RuntimeError(f"twin.path: fold {r['fold_m']} at {th:+.2f}")
        out.append(g)
    return out


def sweep(c, dth, step=0.1, speed=0.03, z=None, log=print):
    """Rotate both hands by dth about c in one move (dth < 0 = clockwise from above = tighten). Logs the settled
    torques mz and fz of both arms before/after. Returns the move result."""
    ths = np.linspace(0, dth, max(2, int(np.ceil(abs(dth) / step)) + 1))[1:]
    p = path(c, ths, z=z); W0 = {a: rs.wrench(a, 1)[0] for a in (1, 2)}
    r = rs._move(p, speed=speed); W1 = {a: rs.wrench(a, 1)[0] for a in (1, 2)}
    log(f"sweep {dth:+.2f} ok {r.get('ok')} {r.get('why', '')} " + " ".join(
        f"arm{a} mz {W0[a][2]:+.2f}->{W1[a][2]:+.2f} fz {W0[a][5]:+.1f}->{W1[a][5]:+.1f}" for a in (1, 2)))
    return r


def regrip(c, dth, width=0.05, force=20.0, z=None, log=print):
    """Open both hands to `width`, rotate both back by dth about c (the leg stays inside the open fingers), close
    arm2 then arm1. Returns the jaw widths (a fin-ray wrap on the 3 cm dowel reads ~0.003-0.02; ~0.0002 = missed)."""
    for a in (2, 1): rs.jaws(a, width)
    r = sweep(c, dth, z=z, log=log)
    if not rs._arrived(r): raise RuntimeError(f"twin.regrip: {r.get('why')}")
    w = {a: rs.grip(a, 0.0, force) for a in (2, 1)}; log("regrip widths", w); return w
