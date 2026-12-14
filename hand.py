"""Real-station pick/place primitives built on rs (guarded, stepwise; all slow: run them inside rs.bg)."""
import numpy as np
import rs


def _at(arm, x, y, z, yaw, n=4, speed=0.04):
    r = rs.line(arm, rs.down(x, y, z, yaw), n=n, speed=speed)
    if not r.get("ok"): raise RuntimeError(f"line to {x:.3f},{y:.3f},{z:.3f}: {r.get('why') or r}")


def _line(arm, T, speed=0.03):
    """line(), falling back to the DP-planned line when the chained IK hops (q2~0 zone: 'joint jump')."""
    r = rs.line(arm, T, n=2, speed=speed)
    return r if r.get("ok") else rs.line(arm, T, n=2, speed=speed, plan=True)


def pick(arm, x, y, yaw, z_grip, force=20.0, clear=0.05, lift=0.03, log=print):
    """Open, line to z_grip+clear above (x,y), guarded descent to z_grip (trips at 3 N: a finger on an edge),
    grip at `force`, check that something is held (jaw width > 5 mm), lift by `lift`. Returns the jaw width."""
    rs.f.grip({str(arm): {"width": 0.08, "force": 10}})
    _at(arm, x, y, z_grip + clear, yaw)
    z, p, _ = rs.guarded_down(arm, z_grip, step=0.002, thresh=3, jump=1.5, log=log)
    if p is not None: raise RuntimeError(f"pick: contact at z {z:.4f} (p {p:+.1f} N): finger on the object?")
    w = rs.f.grip({str(arm): {"width": 0.0, "force": force}})[str(arm)]["width_m"]
    if w < 0.005: raise RuntimeError("pick: closed on nothing")
    _at(arm, x, y, z_grip + lift, yaw, n=1, speed=0.02)
    return w


def place(arm, z_min, z_expect=None, thresh=3.0, rise=0.05, log=print):
    """Lower the held object straight down until it lands (force rise) or z_min, open, retreat `rise` up.
    z_expect (the expected landing TCP z): first a plain line to 1.5 cm above it, since guarded steps cost ~2.5 s/2 mm.
    Returns the landing TCP z."""
    if z_expect is not None:
        T = rs.state()["T"][arm]; T[2, 3] = min(T[2, 3], z_expect + 0.015)
        r = _line(arm, T)
        if not r.get("ok"): raise RuntimeError(f"place approach: {r.get('why')}")
    z, p, _ = rs.guarded_down(arm, z_min, step=0.002, thresh=thresh, jump=1.5, log=log)
    rs.f.grip({str(arm): {"width": 0.08, "force": 10}})
    T = rs.state()["T"][arm]; T[2, 3] += rise
    r = _line(arm, T)
    if not r.get("ok"): raise RuntimeError(f"place retreat: {r.get('why')}")
    return z


def carry(arm, x, y, z, yaw=None, n=10, speed=0.05):
    """Straight Cartesian move to (x, y, z), keeping the current orientation unless yaw is given."""
    Tg = rs.state()["T"][arm].copy() if yaw is None else rs.down(x, y, z, yaw)
    Tg[:3, 3] = [x, y, z]
    r = rs.line(arm, Tg, n=n, speed=speed)
    if not r.get("ok"): raise RuntimeError(f"carry: {r.get('why')}")


def push(arm, x, y, yaw, d, steps, z_min=0.004, z_ok=(0.0, 0.025), dz=0.001, step=0.005, fmax=15.0, log=print):
    """Closed-hand slide along world-xy unit vector d: line to z_ok[1] + 1 cm at (x, y), guarded touch-down (to z_min),
    require the touch height in z_ok, then `steps` lines of `step` at touch height + dz; stops when |dF| > fmax or a
    line fails. Returns the steps done.
    PUSH a lying leg from its side (defaults; it moved 3.5 cm off the mailer lid at ~2.4 N, touch z ~0.021 on the lid).
    ROLL a lying leg by friction on its top: z_min 0.02, z_ok (0.022, 0.04), dz -0.002, step 0.01 (leg travels ~half
    the hand's). Arm1 cannot slide low toward its own base: at (0.28,0.27) z 0.008 a -x line is refused 'fold_too_tight'."""
    if rs.state()["hands"][str(arm)]["width_m"] > 0.005: rs.grip(arm, 0.0, 20.0)
    _at(arm, x, y, z_ok[1] + 0.01, yaw)
    z, p, _ = rs.guarded_down(arm, z_min, step=0.002, thresh=3.0, jump=1.5, log=log); log("touch z", z, p)
    if not z_ok[0] <= z <= z_ok[1]: raise RuntimeError(f"push: touch z {z:.4f} outside {z_ok}")
    T = rs.down(x, y, z + dz, yaw); F0 = rs.force(arm)[0]
    for k in range(1, steps + 1):
        Tk = T.copy(); Tk[:2, 3] += step * k * np.asarray(d, float)
        r = _line(arm, Tk, speed=0.015); F = rs.force(arm)[0] - F0; log(k, r.get("ok"), np.round(F, 1), r.get("why") or "")
        if not r.get("ok") or np.linalg.norm(F) > fmax: return k - 1
    return steps


def pinch_drag(arm, x, y, yaw, d, dist, z_grip=0.012, open_w=0.05, force=10.0, fmax=20.0, log=print):
    """Pinch a thin upright wall (cardboard box wall) at (x, y) straddling it (yaw = closing axis across the wall),
    slide it `dist` along world-xy unit vector d in 1 cm lines, release and lift 5 cm. Guarded descent to z_grip
    (a touch above z_grip + 1 cm aborts: a finger landed on the wall). Returns the distance dragged."""
    rs.f.grip({str(arm): {"width": open_w, "force": 10}})
    _at(arm, x, y, z_grip + 0.03, yaw)
    done = 0.0
    try:
        z, p, _ = rs.guarded_down(arm, z_grip, thresh=3.0, jump=1.5, log=log); log("down z", z, p)
        if p is not None and z > z_grip + 0.01: raise RuntimeError(f"pinch_drag: touched at z {z:.4f}")
        w = rs.f.grip({str(arm): {"width": 0.0, "force": force}})[str(arm)]["width_m"]; log("jaw", w)
        if w < 0.001: raise RuntimeError("pinch_drag: closed on nothing")
        T = rs.state()["T"][arm].copy(); F0 = rs.force(arm)[0]
        while done < dist - 1e-6:
            step = min(0.01, dist - done); Tk = T.copy(); Tk[:2, 3] += (done + step) * np.asarray(d, float)
            r = rs.line(arm, Tk, speed=0.02); F = rs.force(arm)[0] - F0; log(round(done + step, 3), r.get("ok"), np.round(F, 1))
            if not r.get("ok"): break
            done += step
            if np.linalg.norm(F) > fmax: break
    finally:   # always let go and leave upward (a failed pinch once left the closed hand at z 0.012)
        rs.f.grip({str(arm): {"width": open_w, "force": 10}})
        Tu = rs.state()["T"][arm].copy(); Tu[2, 3] += 0.05; _line(arm, Tu)
    return done
