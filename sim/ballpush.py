"""Finger-cage ball pushing (white bouncy ball): vertical hand open 0.08, closing axis ALONG the push, TCP z 0.015.
cage_on: hover over the ball, re-fit, descend around it.  leg: straight caged push (yaw fixed).  turn: yaw in place.
Each move is jac_follow-planned from the live q and gated by path_clear; returns run_path's dict or {ok False, why}."""
import numpy as np, eko, ball

ZC = 0.015

def _T(xy, z, ang, tilt=0.0, head=None):
    """Closing axis (tool y) || ang (mod pi). tilt>0 leans tool z (fingertips) toward heading `head` (rad)."""
    T = eko.pose_ypr(xy[0], xy[1], z, ang)
    if tilt and head is not None:
        s = np.sign(T[0, 0] * np.cos(head) + T[1, 0] * np.sin(head)) or 1.0
        T = eko.pose_ypr(xy[0], xy[1], z, ang, s * tilt)
    return T

def yaw_of(T):
    T = np.asarray(T); return np.arctan2(T[0, 0], -T[1, 0])    # inverse of pose_ypr's yaw (tool x = (sin, -cos))

def _go(arm, poses, speed, check=True, stop_force=None):
    j = eko.jac_follow(arm, poses, eko.f.state()["q14"], 0.5)
    if not j["ok"]: return {"ok": False, "why": j.get("why")}
    if check:
        pc = eko.path_clear(*[np.asarray(q) for q in j["path"]])
        if not pc[0]: return {"ok": False, "why": pc[1]}
    return eko.run_path(arm, j["path"], range(1, len(j["path"])), speed=speed, stop_force=stop_force)

def glide(arm, T1, n=None, speed=0.05, stop_force=None):
    """Checked Cartesian move (jac_follow + path_clear + run_path) from the live pose to T1; n defaults to ~2 cm steps.
    Use instead of reach.ik_go when staged_q hangs, or eko.jline (unchecked)."""
    T0 = np.array(eko.f.state()["tips"][str(arm)]); T1 = np.asarray(T1, float)
    n = n or max(4, int(np.ceil(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) / 0.02)))
    return _go(arm, eko.interp_poses(T0, T1, n), speed, True, stop_force)

def _line(p0, p1, step=0.02):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    return [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n + 1)[1:]]

def where(cams=("ext_top", "ext_side")):
    """Ball xy from the first camera that sees it (ext_side sees it under/behind things ext_top misses; 'wrist1'/'wrist2'
    see it when the arm occludes the ext views), else None."""
    for cam in cams:
        P, C = eko.cloud(cam) if cam.startswith("wrist") else eko.ext_cloud(cam)
        P, C = np.asarray(P).reshape(-1, 3), np.asarray(C).reshape(-1, 3)
        r = ball.find_white(None, 2.0, P, C, (0.0, 0.06), nmin=15)
        if r is not None and r[1] < 0.023: return r[0][:2]
    return None

def wball(arm, near=None, r=0.12):
    """Ball xy from this arm's WRIST camera (works in ext blind zones, e.g. x<-0.39), optionally within r of near."""
    P, C = eko.cloud(f"wrist{arm}")
    if near is not None:
        m = np.linalg.norm(P[:, :2] - np.asarray(near), axis=1) < r; P, C = P[m], C[m]
    b = ball.find_white(None, P=P, C=C, zr=(-0.02, 0.1))
    return None if b is None or b[1] > 0.023 else b[0][:2]

def cage_on(arm, xy, ang, zh=0.12, speed=0.04, vb=None, ahead=0.0, tol=0.03, wrist=False):
    """Hand must already hover near (xy, zh) with yaw ang. Opens 0.08, re-fits the ball (ext cams, or the wrist
    cam if wrist=True), descends to ZC around it (aimed at b + vb·ahead for a rolling ball)."""
    eko.grip(arm, 0.08, 20)
    b = wball(arm, xy) if wrist else where()
    if b is None and not wrist: b = wball(arm, xy)          # ext view hidden by the hand itself (x < -0.3)
    if b is None or np.linalg.norm(b - xy) > tol: return {"ok": False, "why": f"ball at {b}"}
    if vb is not None: b = b + np.asarray(vb) * ahead
    T0 = np.array(eko.f.state()["tips"][str(arm)])
    P = [_T(p[:2], p[2], ang) for p in _line(np.r_[T0[:2, 3], zh], np.r_[b, zh])] if np.linalg.norm(T0[:2, 3] - b) > 0.003 else []
    P += [_T(b, z, ang) for z in np.linspace(zh, ZC, int(np.ceil((zh - ZC) / 0.025)) + 1)[1:]]
    r = _go(arm, P, speed, stop_force=6); r["ball"] = b; return r

def leg(arm, p1, speed=0.02, step=0.02):
    T0 = np.array(eko.f.state()["tips"][str(arm)]); ang = yaw_of(T0)
    return _go(arm, [_T(p[:2], ZC, ang) for p in _line(T0[:3, 3], np.r_[p1, ZC], step)], speed)

def turn(arm, ang, speed=0.02, n=None):
    T0 = np.array(eko.f.state()["tips"][str(arm)]); a0 = yaw_of(T0)
    d = (ang - a0 + np.pi / 2) % np.pi - np.pi / 2          # closing axis is an axis: turn the short way
    n = n or max(2, int(np.ceil(abs(d) / 0.15)))
    return _go(arm, [_T(T0[:2, 3], T0[2, 3], a0 + d * t) for t in np.linspace(0, 1, n + 1)[1:]], speed)


# ---- V-push: closing axis PERPENDICULAR to the push, fingers open ~0.03 (< ball Ø 0.04) so the ball nests in front of the
# gap and is laterally stable while pressed; works along smooth curves (the cage above loses the ball on in-place turns).
def smooth(pts, it=3):
    P = np.asarray(pts, float)
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]): Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        P = np.array(Q + [P[-1]])
    return P

def v_poses(pts, yaw0=None, step=0.015, z=ZC, tilt=0.0):
    """Dense poses along the smoothed polyline pts, yaw = heading + pi/2 (+pi flips chosen closest to yaw0);
    tilt leans the fingertips forward (needed to push the ball over a lying mug's lip); a list = profile along the path."""
    P = smooth(pts); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); L = np.r_[0, np.cumsum(seg)]
    s = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / step)) + 1))
    X = np.c_[np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])]
    hd = np.unwrap(np.arctan2(*np.gradient(X, axis=0)[:, ::-1].T)); h = hd + np.pi / 2
    if yaw0 is not None: h += np.pi * np.round((yaw0 - h[0]) / np.pi)
    if callable(tilt): tl = np.array([tilt(x) for x in X])      # tilt(xy) -> rad, e.g. 0.9 only near the tunnel
    else: tl = np.interp(s / max(L[-1], 1e-9), np.linspace(0, 1, len(tilt)), tilt) if np.ndim(tilt) else np.full(len(s), tilt)
    return [_T(x, z, a, t, d) for x, a, d, t in zip(X, h, hd, tl)]

def v_on(arm, b, head, back=0.035, w=0.03, zh=0.12, speed=0.04):
    """From a hover near the ball: set width w, descend to ZC at b - back*heading with the closing axis perpendicular."""
    eko.grip(arm, w, 20)
    d = np.array([np.cos(head), np.sin(head)]); p = np.asarray(b) - back * d
    T0 = np.array(eko.f.state()["tips"][str(arm)]); yaw = head + np.pi / 2
    yaw += np.pi * np.round((yaw_of(T0) - yaw) / np.pi)
    P = [_T(q[:2], q[2], yaw) for q in _line(T0[:3, 3], np.r_[p, zh])] if np.linalg.norm(T0[:2, 3] - p) > 0.003 else []
    P += [_T(p, z, yaw) for z in np.linspace(zh, ZC, int(np.ceil((zh - ZC) / 0.025)) + 1)[1:]]
    return _go(arm, P, speed, stop_force=6)

def v_push(arm, pts, speed=0.02):
    """pts[0] should be the current TCP xy; pushes along the smoothed polyline."""
    T0 = np.array(eko.f.state()["tips"][str(arm)])
    P = v_poses(pts, yaw_of(T0))
    return _go(arm, P[1:], speed)



# ---- ball → lying mug via the bench tunnel (arm1 tilted V from the west) ----
def box_pts(lo, hi, h=0.004):
    """Surface grid of an axis-aligned box (for hand_pts_hits)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); g = [np.arange(a, b + h / 2, h) for a, b in zip(lo, hi)]
    P = []
    for ax in range(3):
        for v in (lo[ax], hi[ax]):
            o = [g[i] if i != ax else [v] for i in range(3)]
            P.append(np.stack(np.meshgrid(*o, indexing="ij"), -1).reshape(-1, 3))
    return np.vstack(P)

def mug_pts(c, axis_deg, L=0.082, R=0.04, h=0.004):
    """Shell of a lying mug (open mouth toward axis_deg): centre c, axis horizontal, closed bottom disc."""
    d = np.array([np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg)), 0]); n = np.array([-d[1], d[0], 0]); z = np.array([0, 0, 1.0])
    C = np.array([c[0], c[1], R]); P = []
    for s in np.arange(-L / 2, L / 2 + 1e-9, h):
        for a in np.arange(0, 2 * np.pi, h / R): P.append(C + s * d + R * (np.cos(a) * n + np.sin(a) * z))
    for r in np.arange(0, R, h):
        for a in np.arange(0, 2 * np.pi, h / max(r, h)): P.append(C - L / 2 * d + r * (np.cos(a) * n + np.sin(a) * z))
    return np.array(P)

BENCH = [((0.148, 0.325, 0.0), (0.28, 0.344, 0.157)), ((0.148, 0.576, 0.0), (0.28, 0.595, 0.157)),
         ((0.148, 0.30, 0.137), (0.24, 0.62, 0.157))]

def scene_pts(mug=((0.346, 0.603), -49.0)):
    return np.vstack([box_pts(*b) for b in BENCH] + ([mug_pts(*mug)] if mug else []))

def route_check(arm, poses, S, w=0.03, excl=((0.2, 0.46, 0.2), (0.346, 0.603, 0.08))):
    """(hand_pts_hits worst index/hits over poses vs cloud S, jac_follow ok, path_clear) — no motion."""
    import contextlib
    H = [eko.hand_pts_hits(T, S, w) for T in poses]; bad = [i for i, h in enumerate(H) if sum(h)]
    j = eko.jac_follow(arm, poses, eko.f.state()["q14"], 0.5)
    if not j["ok"]: return bad, H, j.get("why"), None
    with contextlib.ExitStack() as es:
        for x, y, r in excl: es.enter_context(eko.obst_except((x, y), r))
        pc = eko.path_clear(*[np.asarray(q) for q in j["path"]])
    return bad, H, True, pc[:2]


def arc_to_line(p0, h0, m, h1, n=8, pre=0.0, post=(0.04, -0.02)):
    """Ball path: straight from p0 heading h0 (rad) for `pre`, then a circular arc (radius solved) that ends heading h1
    exactly on the line through m (e.g. a mouth centre) with direction h1, then along it to m - post[0]*d ... m - post[1]*d
    (post[1] < 0 = beyond m). Returns (points Nx2, R) or (None, None)."""
    p0 = np.asarray(p0, float) + pre * np.array([np.cos(h0), np.sin(h0)]); m = np.asarray(m, float)
    d = np.array([np.cos(h1), np.sin(h1)]); nrm = np.array([-d[1], d[0]])
    dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi; s = np.sign(dh)            # +1 left turn, -1 right turn
    def pts(R):
        c = p0 + s * R * np.array([-np.sin(h0), np.cos(h0)])
        return [c + R * np.array([np.sin(h), -np.cos(h)]) * s for h in np.linspace(h0, h0 + dh, n)]
    Rs = np.linspace(0.01, 0.4, 4000); off = np.array([(pts(R)[-1] - m) @ nrm for R in Rs])
    k = np.argmin(np.abs(off))
    if abs(off[k]) > 0.002 or (pts(Rs[k])[-1] - m) @ d > -post[0]: return None, None
    P = [np.asarray(p0) - pre * np.array([np.cos(h0), np.sin(h0)])] + pts(Rs[k]) + [m - post[0] * d, m - post[1] * d]
    return np.array(P), Rs[k]

def tcp_path(Bp, back=0.022, it=2):
    """TCP polyline trailing a (smoothed) ball path by `back` along its tangent."""
    Bp = smooth(Bp, it); t = np.gradient(Bp, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    return Bp - back * t


_S = None
def _hand_ok(poses, w):
    """Synthetic bench+lying-mug points vs the hand along push poses -> index of the first hit or None."""
    global _S
    if _S is None: _S = scene_pts(((0.345, 0.601), -47.7))
    for i, T in enumerate(poses):
        if sum(eko.hand_pts_hits(T, _S, w)): return i
    return None

def _plan_V(arm, line, zh=0.08):
    """Approach + push plan for a V line: Cartesian interp to a hover above line[0] (jac_follow), or, if that fails,
    a joint jump to an ik_near hover solution; then down to line[0] and along. Returns (ok, path q14 list, k, why),
    path[0] = live q, path[1..k] = approach ending at line[0]."""
    T1 = np.array(eko.f.state()["tips"][str(arm)]); q = eko.f.state()["q14"]
    hov = line[0].copy(); hov[2, 3] = zh
    ang = np.arccos(np.clip((np.trace(T1[:3, :3].T @ hov[:3, :3]) - 1) / 2, -1, 1))
    P = eko.interp_poses(T1, hov, max(4, int(np.linalg.norm(hov[:3, 3] - T1[:3, 3]) / 0.02), int(ang / 0.08)))
    P += eko.interp_poses(hov, line[0], 4)[1:]
    j = eko.jac_follow(arm, P + line[1:], q, 0.5)
    if j["ok"]: return True, j["path"], len(P), None
    why = str(j.get("why"))
    for Tik in (hov, line[0]):                       # seed the line from an IK solution, then walk up to the hover
        qs = eko.ik_near(arm, Tik, q)
        if qs is None: why += " | no ik"; continue
        q14 = list(q); q14[(arm - 1) * 7:(arm - 1) * 7 + 7] = list(qs)[:7]
        D = eko.interp_poses(line[0], hov, 4)
        up = eko.jac_follow(arm, D, q14, 0.5)
        if not up["ok"]: why += " | up " + str(up.get("why")); continue
        qh = up["path"][-1]; j2 = eko.jac_follow(arm, D[::-1] + line[1:], qh, 0.5)
        if not j2["ok"]: why += " | line " + str(j2.get("why")); continue
        return True, [q] + j2["path"], 1 + len(D), None
    return False, None, 0, why

def _plan_flips(arm, pts, T1, tilt, w, zh, check=True):
    """v_poses along pts with both closing-axis flips (yaw vs yaw+pi); hand check + _plan_V; first that works."""
    why = ""
    for fl in (0.0, np.pi):
        line = v_poses(pts, yaw0=yaw_of(T1) + fl, tilt=tilt)
        hb = _hand_ok(line, w) if check else None
        if hb is not None: why += f"[flip {fl:.1f}: hand hits bench/mug at pose {hb}]"; continue
        ok, path, k, wy = _plan_V(arm, line, zh)
        if ok: return ok, path, k, None
        why += f"[flip {fl:.1f}: {wy}]"
    return False, None, 0, why

def chase(arm, L=0.25, back=0.06, lead_t=None, zh=0.08, tilt=0.5, w=0.03, rel=1.6, then=None, excl=(), dry=False):
    """Catch a ROLLING ball from behind: land a V `back` m behind its predicted position (balltrack, lead_t s ahead) on its
    line, then drive along its heading at rel×its speed (≥0.012) so the V closes gently and pushes; `then` = extra ball-path
    points to continue along (smoothed). Arriving late is safe (the chase closes the gap); early would land on the ball."""
    import balltrack, contextlib
    xy, v, age = balltrack.vel(4); sp = float(np.linalg.norm(v)); h = float(np.arctan2(v[1], v[0])); d = np.array([np.cos(h), np.sin(h)])
    if lead_t is None:   # plan ≈3 s + approach at 0.1 m/s (+ descent/settling overhead)
        lead_t = 3.0 + 1.3 * np.linalg.norm(np.asarray(xy) - np.array(eko.f.state()["tips"][str(arm)])[:2, 3]) / 0.1 + 8.0
    p1 = np.asarray(xy) + np.asarray(v) * (lead_t + age); s0 = p1 - back * d
    if callable(then): then = then(s0 + L * d, h)          # e.g. lambda p, h: bezier_to(p, h, E) + a tail
    Bp = [s0 + back * d * 0.5, s0 + (L * 0.5) * d, s0 + L * d] + ([np.asarray(p) for p in then] if then is not None else [])
    T1 = np.array(eko.f.state()["tips"][str(arm)])
    info = {"ball": xy, "v": v, "p1": p1, "speed": sp}
    q = eko.f.state()["q14"]; ok, path, k, why = _plan_flips(arm, np.array([s0] + Bp), T1, tilt, w, zh); j = {"path": path}
    if not ok: return {"ok": False, "plan": True, "why": why, **info}
    with contextlib.ExitStack() as es:
        for c, r in excl: es.enter_context(eko.obst_except(c, r))
        pc = eko.path_clear(np.asarray(q), *[np.asarray(x) for x in j["path"]])
    if not pc[0]: return {"ok": False, "plan": True, "why": pc[1], **info}
    if dry: return {"ok": True, "dry": True, **info}
    eko.grip(arm, w, 20)
    r = eko.run_path(arm, j["path"], range(0, k + 1), speed=0.1)   # idx 0: allow the ik jump
    if not r.get("ok"): return {"ok": False, "why": "approach", **info}
    r = eko.run_path(arm, j["path"], range(k + 1, len(j["path"])), speed=max(0.012, rel * sp))
    return {**r, **info}


def bezier_to(p, h, E, hE=0.0, k=0.4, n=12):
    """Smooth ball path from p (heading h) to E (heading hE): cubic Bezier, handles k×distance."""
    p, E = np.asarray(p, float), np.asarray(E, float); D = k * np.linalg.norm(E - p)
    c1 = p + D * np.array([np.cos(h), np.sin(h)]); c2 = E - D * np.array([np.cos(hE), np.sin(hE)])
    t = np.linspace(0, 1, n)[1:, None]
    return (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * E


def TUN_TILT(xy):
    """V tilt by TCP position: 0.9 (needed under the bench plank) east of x 0.0 near the tunnel line, else 0.5 (reach)."""
    return float(np.interp(xy[0], [-0.06, 0.02], [0.5, 0.9])) if abs(xy[1] - 0.462) < 0.06 else 0.5

def auto_catch(arm, E, tail, tmax=1800, excl=(), tilt=None, maxturn=150, log=print, **kw):
    """Every ~2 s while balltrack sees the ball rolling: try chase() (V lands behind it, pushes it on) then ambush()
    (V waits on its path facing it, pushes it back), each continuing along bezier_to(E, heading 0) + tail (TCP pts).
    Plans whose total heading change exceeds maxturn deg are skipped. Returns the first executed result or None."""
    import balltrack, time as _t
    E = np.asarray(E, float); t0 = _t.time()
    if tilt is None: tilt = TUN_TILT
    def TH(p, h):
        pts = [np.asarray(p, float)] + list(bezier_to(p, h, E, 0.0, 0.5)) + [np.asarray(x, float) for x in tail]
        hd = np.unwrap(np.r_[h, np.arctan2(*np.diff(pts, axis=0)[:, ::-1].T)])
        if np.degrees(np.abs(np.diff(hd)).sum()) > maxturn: raise ValueError("turn")
        return pts[1:]
    while _t.time() - t0 < tmax:
        xy, v, age = balltrack.vel(4)
        if age < 3 and np.linalg.norm(v) > 0.0006:
            for name, fn in (("chase", chase), ("ambush", ambush)):
                try: r = fn(arm, then=TH, excl=excl, tilt=tilt, **kw.get(name, {}))
                except ValueError: continue
                if not r.get("plan"): r["mode"] = name; return r
                log(name, r.get("why"))
        _t.sleep(2.0)
    return None

def ambush(arm, tfree=60.0, Dmin=0.07, Dmax=0.2, back=0.022, zh=0.08, tilt=0.5, w=0.03, speed=0.012, then=None,
           excl=(), n=8, dry=False, settle=6.0):
    """Park a V ON the rolling ball's predicted path, facing it (push heading = ball heading + pi), let it roll in and
    nest (slow contacts are inelastic), then push it back along its path and on along `then(p_tcp, h)` (TCP points).
    The landing is sp*tfree ahead (clipped to Dmin..Dmax) so planning+moving finish before the ball arrives."""
    import balltrack, contextlib, time as _t
    t0 = _t.time(); xy, v, age = balltrack.vel(n); sp = float(np.linalg.norm(v)); d = np.asarray(v) / max(sp, 1e-9)
    D = float(np.clip(sp * tfree, Dmin, Dmax)); a = np.asarray(xy) + np.asarray(v) * age + D * d   # ball contact point
    tcp = a + back * d; hp = float(np.arctan2(-d[1], -d[0]))
    pts = [tcp, tcp - 0.03 * d, tcp - 0.06 * d] + ([np.asarray(p, float) for p in then(tcp - 0.06 * d, hp)] if then else [])
    T1 = np.array(eko.f.state()["tips"][str(arm)])
    info = {"ball": xy, "v": v, "tcp": tcp, "D": D, "eta": t0 + D / max(sp, 1e-9)}
    q = eko.f.state()["q14"]; ok, path, k, why = _plan_flips(arm, np.array(pts), T1, tilt, w, zh); j = {"path": path}
    if not ok: return {"ok": False, "plan": True, "why": why, **info}
    with contextlib.ExitStack() as es:
        for c, r in excl: es.enter_context(eko.obst_except(c, r))
        pc = eko.path_clear(np.asarray(q), *[np.asarray(x) for x in j["path"]])
    if not pc[0]: return {"ok": False, "plan": True, "why": pc[1], **info}
    info["t_plan"] = _t.time() - t0
    if dry: return {"ok": True, "dry": True, **info}
    eko.grip(arm, w, 20)
    r = eko.run_path(arm, j["path"], range(0, k + 1), speed=0.1)   # idx 0: allow the ik jump
    info["t_land"] = _t.time() - t0
    if not r.get("ok"): return {"ok": False, "why": "approach", **info}
    if not speed: return {"ok": True, "held": True, **info}     # speed=0: just park the V as a stop
    while _t.time() < info["eta"] + settle: _t.sleep(0.5)       # let it roll in and settle
    r = eko.run_path(arm, j["path"], range(k + 1, len(j["path"])), speed=speed)
    return {**r, **info}


def v_route(arm, b, h, E, tail=(), tilt=0.25, w=0.03, back=0.05, zh=0.08, k=0.45, speed=0.006, excl=(), dry=False):
    """Push a (nearly) RESTING ball at b: land a V `back` behind it (heading h), push along ball path
    b -> bezier_to(E, heading 0) -> tail (ball points); TCP trails by 0.022. Plans via _plan_flips (IK-seeded)."""
    import contextlib
    b = np.asarray(b, float); d = np.array([np.cos(h), np.sin(h)])
    B = np.array([b, b + 0.01 * d] + list(bezier_to(b + 0.01 * d, h, E, 0.0, k, 14)) + [np.asarray(x, float) for x in tail])
    tp = tcp_path(B); pts = np.vstack([b - (0.022 + back) * d, tp])
    T1 = np.array(eko.f.state()["tips"][str(arm)]); q = eko.f.state()["q14"]
    ok, path, kk, why = _plan_flips(arm, pts, T1, tilt, w, zh)
    if not ok: return {"ok": False, "plan": True, "why": why}
    with contextlib.ExitStack() as es:
        for c, r in excl: es.enter_context(eko.obst_except(c, r))
        pc = eko.path_clear(np.asarray(q), *[np.asarray(x) for x in path])
    if not pc[0]: return {"ok": False, "plan": True, "why": pc[1]}
    if dry: return {"ok": True, "dry": True, "path": path, "k": kk}
    eko.grip(arm, w, 20)
    r = eko.run_path(arm, path, range(0, kk + 1), speed=0.1)
    if not r.get("ok"): return {"ok": False, "why": "approach", "r": r}
    return eko.run_path(arm, path, range(kk + 1, len(path)), speed=speed)


MOUTH = (np.array([1.0006, -0.1389]), -1.5818)   # lying mug: mouth-plane centre, axis heading INTO the mug

def catch_cage(arm, lead=25.0, zh=0.07, box=None, tmax=60, off=0.07, log=print):
    """Cage a (possibly rolling) ball: glide to hover at zh over its position `lead` s ahead (yaw along its motion), wait
    until it is within 2.5 cm of that spot, then cage_on around it (aiming 1 s ahead). Uses balltrack (must be running)."""
    import time as _t, balltrack
    balltrack.ensure()
    xy, v, age = balltrack.vel(4)
    sp = float(np.linalg.norm(v)); a = float(np.arctan2(v[1], v[0])) if sp > 3e-4 else 0.0
    p = xy + v * (lead + age)
    if box is not None and not (box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3]): return {"ok": False, "why": f"pred {p} out of box"}
    u = np.array([np.cos(a), np.sin(a)]); O = [u, -u, np.array([-u[1], u[0]]), np.array([u[1], -u[0]])]
    o = max(O, key=lambda w: w[0])          # hover 7 cm to the +x side: ext_top (at x -0.6, z 1.15) then still sees the ball
    y0 = yaw_of(np.array(eko.f.state()["tips"][str(arm)]))
    for a in sorted([a, a + np.pi], key=lambda x: abs((x - y0 + np.pi) % (2 * np.pi) - np.pi)):   # closing axis: a ≡ a+π
        r = glide(arm, _T(p + off * o, zh, a), speed=0.08); log("hover", np.round(p, 3), round(sp * 1000, 1), r.get("ok"), r.get("why"))
        if r.get("ok"): break
    else:
        r = go_hover(arm, p + off * o, zh, yaws=(a, a + np.pi), log=log)     # glide hit a joint limit: IK-seeded jump
        if not r.get("ok"): return r
    t0 = _t.time()
    while _t.time() - t0 < tmax:
        xy, v, age = balltrack.vel(3); q = xy + v * (age + 1.0); e = p - q
        if age < 3 and e @ u < 0.01 and abs(e @ [-u[1], u[0]]) < 0.04: break      # abreast of the hover spot
        _t.sleep(0.3)
    else: return {"ok": False, "why": "ball never came"}
    return cage_on(arm, q, a, zh=zh, vb=v, ahead=3.5, tol=0.05)

def cage_route(arm, pts, speed=0.015, settle=6.0, lift=0.07, lead=6.0, log=print):
    """Caged ball (cage_on done): for each target xy, RE-CAGE toward it (never turn in place: the fingers sweep the ball out):
    lift to `lift`, re-fit the ball, cage_on with the closing axis pointing at the target, leg there, settle."""
    import time as _t
    for p in pts:
        T = np.array(eko.f.state()["tips"][str(arm)])
        if np.linalg.norm(T[:2, 3] - np.asarray(p)) < 0.03: continue      # already there
        T1 = T.copy(); T1[2, 3] = lift
        r = glide(arm, T1, speed=0.04); log("lift", r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        import balltrack
        _t.sleep(1.5); xy, v, age = balltrack.vel(3)          # the ball keeps rattling in a cage: it leaves at mm/s
        if age > 3: return {"ok": False, "why": "ball lost"}
        b = xy + v * (lead + age); log("ball", np.round(xy, 3), np.round(v * 1000, 1))
        a = float(np.arctan2(p[1] - b[1], p[0] - b[0])); y0 = yaw_of(np.array(eko.f.state()["tips"][str(arm)]))
        if abs((a - y0 + np.pi) % (2 * np.pi) - np.pi) > np.pi / 2: a += np.pi     # closing axis: a ≡ a+π, turn the short way
        r = glide(arm, _T(b, lift, a), speed=0.06)
        if not r.get("ok"): return r
        xy, v, age = balltrack.vel(3)
        r = cage_on(arm, xy + v * age, a, zh=lift, vb=v, ahead=2.5, tol=0.05); log("recage", np.round(p, 3), r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        _t.sleep(1.0); r = leg(arm, np.asarray(p, float), speed); log("leg", r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        _t.sleep(settle)
    return {"ok": True}

def mouth_push(arm, b, back=0.03, post=0.02, tilt=(0.5, 0.5, 0.7), speed=0.005, zh=0.08, dry=False):
    """V push of a ball resting at b (near the mouth line) into the lying mug: land `back` behind it on the mug axis,
    push along the axis to `post` beyond the mouth plane (tilt ramps to 0.7 so the fingertips pass under the rim)."""
    import contextlib
    m, h = MOUTH; d = np.array([np.cos(h), np.sin(h)]); b = np.asarray(b, float)
    s0 = float((b - m) @ -d)                               # ball's distance out from the mouth plane
    B = np.array([m - s * d for s in np.linspace(s0, -post, max(3, int((s0 + post) / 0.01)))])
    pts = np.vstack([m - (s0 + 0.022 + back) * d, tcp_path(B)])
    T1 = np.array(eko.f.state()["tips"][str(arm)]); q = eko.f.state()["q14"]
    ok, path, k, why = _plan_flips(arm, pts, T1, list(tilt), 0.03, zh, check=False)
    if not ok: return {"ok": False, "why": why, "s0": s0}
    with eko.obst_except(tuple(m), 0.1):
        pc = eko.path_clear(np.asarray(q), *[np.asarray(x) for x in path])
    if not pc[0]: return {"ok": False, "why": pc[1], "s0": s0}
    if dry: return {"ok": True, "dry": True, "s0": s0}
    eko.grip(arm, 0.03, 20)
    r = eko.run_path(arm, path, range(0, k + 1), speed=0.08)
    if not r.get("ok"): return {"ok": False, "why": "approach", "r": r}
    return eko.run_path(arm, path, range(k + 1, len(path)), speed=speed)


def hover_at(arm, xy, z, a):
    """Checked glide to a vertical hover (xy, z) with closing-axis yaw a or a+π (nearest to the live yaw first);
    falls back to chain_to + qline. Returns the yaw used, or None."""
    y0 = yaw_of(np.array(eko.f.state()["tips"][str(arm)]))
    for aa in sorted((a, a + np.pi), key=lambda x: abs((x - y0 + np.pi) % (2 * np.pi) - np.pi)):
        r = glide(arm, _T(xy, z, aa), speed=0.06)
        if r and r.get("ok"): return aa
    for aa in (a, a + np.pi):
        try:
            Q = eko.chain_to(arm, [_T(xy, z, aa)])
            if Q is not None and eko.qline(arm, Q[-1], zmin=min(z, 0.1) - 0.01, speed=0.05).get("ok"): return aa
        except Exception: pass
    return None

def wroute(arm, pts, b=None, speed=0.015, zh=0.12, log=print):
    """Wrist-cam cage route (no ext cams needed): per leg re-find the ball from a hover at zh, cage it with the
    closing axis along the leg, drag it to the next point, lift. Returns the last wrist ball fit."""
    b = np.asarray(b if b is not None else wball(arm), float)
    for p in pts:
        p = np.asarray(p, float); h = np.arctan2(*(p - b)[::-1])
        a = hover_at(arm, b, zh, h); log("hover", np.round(b, 3), a)
        if a is None: return None
        bb = wball(arm, b)
        if bb is None: log("lost at hover"); return None
        r = cage_on(arm, bb, a, zh=zh, tol=0.06, wrist=True); log("cage", r.get("ok"), r.get("why"))
        if not r.get("ok"): return None
        r = leg(arm, p, speed); log("leg", r.get("ok"))
        glide(arm, _T(p, zh, a), speed=0.04)
        b = wball(arm, p); log("ball", b)
        if b is None: return None
    return b


def _Tpush(xy, z, h, p):
    """Pitched push pose: fingers lean p rad from vertical toward heading h (tool y horizontal, ⟂ h)."""
    d = np.array([np.cos(h), np.sin(h)]); T = np.eye(4)
    T[:3, 0] = [np.cos(p) * d[0], np.cos(p) * d[1], np.sin(p)]
    T[:3, 1] = [np.sin(h), -np.cos(h), 0.0]
    T[:3, 2] = [np.sin(p) * d[0], np.sin(p) * d[1], -np.cos(p)]
    T[:3, 3] = [xy[0], xy[1], z]; return T


def mouth_push2(arm, b=None, p=0.35, z=0.022, back=0.035, post=0.03, speed=0.004, log=print):
    """Low-pitch V push into the lying mug (MOUTH): hover 0.08 behind the ball, descend to TCP z, push along the
    axis until the TCP is `post` inside the mouth plane, then pull straight back out and lift. Lift before any
    re-orientation near the ball (a pitch change at z 0.035 flicked it 1 m away)."""
    m, h = MOUTH; d = np.array([np.cos(h), np.sin(h)])
    b = np.asarray(where() if b is None else b, float)
    s0 = float((b - m) @ -d); lat = float((b - m) @ np.array([-d[1], d[0]]))
    start = m - (s0 + 0.02 + back) * d; end = m + post * d
    log("ball s0 %.3f lateral %.3f" % (s0, lat))
    eko.grip(arm, 0.03, 20)
    with eko.obst_except(tuple(m), 0.12):
        r = glide(arm, _Tpush(start, 0.08, h, p), 4, 0.02, 10); log("hover", r.get("ok"))
        if not r.get("ok"): return r
        r = glide(arm, _Tpush(start, z, h, p), 3, 0.005, 4); log("down", r.get("ok"))
        r = glide(arm, _Tpush(end, z, h, p), max(4, int((end - start) @ d / 0.01)), speed, 12)
        log("push", r.get("ok"), r.get("contact", {}).get("stopped"))
        T = np.array(eko.f.state()["tips"][str(arm)]); log("tcp", np.round(T[:3, 3], 3))
        glide(arm, _Tpush(start, z + 0.005, h, p), 4, 0.01, 10)
        glide(arm, _Tpush(start, 0.12, h, p), 3, 0.02, 10)
    return r


def nudge(arm, h, dist, p=0.6, z=0.025, speed=0.01, back=0.045, zh=0.12, stop=8, log=print):
    """Pitched two-finger nudge of the ball along heading h by `dist` (works where a vertical hover has no IK, e.g. the
    ball near arm2's base: p 0.6 = fingers leaning toward h). Descend 'back' behind the ball, push, lift to zh."""
    import balltrack
    b, v, age = balltrack.vel(3); d = np.array([np.cos(h), np.sin(h)]); s = b - back * d
    P = [_Tpush(s, zz, h, p) for zz in np.linspace(zh, z, 6)]
    P += [_Tpush(s + d * dist * k / 8, z, h, p) for k in range(1, 9)]
    e = s + d * dist; P += [_Tpush(e - 0.01 * d, zz, h, p) for zz in np.linspace(z + 0.02, zh, 4)]
    j = eko.jac_follow(arm, [P[0]], None, 0)
    if not j["ok"]: return {"ok": False, "why": "start " + str(j.get("why"))}
    r = eko.run_path(arm, j["path"], range(1, len(j["path"])), speed=0.1, stop_force=stop)
    j = eko.jac_follow(arm, P, None, 0)
    if not j["ok"]: return {"ok": False, "why": j.get("why")}
    q = j["path"]; n0 = 1 + 6
    with eko.obst_except(b, 0.08):
        r1 = eko.run_path(arm, q, range(1, n0), speed=0.1, stop_force=stop)
        r2 = eko.run_path(arm, q, range(n0, n0 + 8), speed=speed, stop_force=stop)
        r3 = eko.run_path(arm, q, range(n0 + 8, len(q)), speed=0.1, stop_force=15)
    log("nudge", np.round(b, 3), "->", np.round(e + back * d, 3), ((r2 or {}).get("contact") or {}).get("stopped"))
    return {"ok": True, "from": b}


def upright_transit(arm, g, n=15, check=True):
    """Joint path from the current q to q14 g via an UPRIGHT arm (q2 0, q4 -0.3, q6 0.6): straighten at the current q1,
    swing q1/q7, set q3/q5/q7, then lower q2/q4 60% with q6, then g. Reaches low poses near arm2's own base (ball beside
    the chest) where straight qlines hit the maze/stud_tower/arm1. Returns list of q14 (None if the gate refuses)."""
    q = np.array(eko.f.state()["q14"], float); g = np.asarray(g, float); o = 0 if arm == 1 else 7
    U1 = q.copy(); U1[o:o + 7] = [q[o], 0, 0, -0.3, 0, 0.6, q[o + 6]]
    U2 = U1.copy(); U2[o] = g[o]; U2[o + 6] = g[o + 6]
    V = U2.copy(); V[[o + 2, o + 4, o + 6]] = g[[o + 2, o + 4, o + 6]]
    W = V.copy(); W[[o + 1, o + 3]] = 0.6 * g[[o + 1, o + 3]] + 0.4 * V[[o + 1, o + 3]]; W[o + 5] = g[o + 5]
    path = []
    for a, b in [(q, U1), (U1, U2), (U2, V), (V, W), (W, g)]: path += [a + (b - a) * t for t in np.linspace(0, 1, n)][1:]
    path = [p.tolist() for p in path]
    if check and not eko.path_clear(*path)[0]: return None
    return path


def _ikf(arm, T, q0, m=0.03):
    """Local IK on fk_local (ms): L-BFGS-B from seed q0 (7), m inside the joint limits. Returns (q7, pos err)."""
    from scipy.optimize import minimize
    lo, hi = eko.LIM_LO + m, eko.LIM_HI - m
    def c(x):
        F = eko.fk_local(arm, x); dp = F[:3, 3] - T[:3, 3]; R = F[:3, :3].T @ T[:3, :3]
        return 100 * dp @ dp + 0.3 * np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) ** 2 + 1e-4 * np.sum((x - q0) ** 2)
    r = minimize(c, np.clip(q0, lo, hi), bounds=list(zip(lo, hi)), method="L-BFGS-B")
    return r.x, float(np.linalg.norm(eko.fk_local(arm, r.x)[:3, 3] - T[:3, 3]))

class shrink_obst:
    """Context: temporarily replace OBST box `name` by one clipped to x/y limits (lo/hi dicts), e.g. the maze box to its
    real board edge x<=0.53 so a finger can work beside it."""
    def __init__(self, name, xhi=None):
        self.n, self.xhi = name, xhi
    def __enter__(self):
        self.old = eko.OBST.get(self.n)
        if self.old is not None and self.xhi is not None:
            c, R, h = [np.array(a, float) for a in self.old]; x0 = c[0] - h[0]; x1 = min(c[0] + h[0], self.xhi)
            c = c.copy(); h = h.copy(); c[0] = (x0 + x1) / 2; h[0] = (x1 - x0) / 2; eko.OBST[self.n] = (c, R, h)
    def __exit__(self, *a):
        if self.old is not None: eko.OBST[self.n] = self.old

def kick(arm, push_h, lean_h=None, p=0.0, v=0.006, back=0.035, dist=0.06, z=0.02, zh=0.25, seed=None, go=True, log=print):
    """Closed-hand KICK of the ball along push_h (ball leaves at ≈1.75 v). Hand pitched p toward lean_h (default push_h),
    closing axis ⟂ lean. Hover behind the ball at zh (_ikf from `seed`, else a natural seed; checked qline), jac descend
    to z, push `dist` at v, lift. Wrap in shrink_obst('maze', 0.53) beside the maze. Returns dict(ok, why/from)."""
    import balltrack
    balltrack.ensure()
    lean_h = push_h if lean_h is None else lean_h
    b, vel, age = balltrack.vel(3); d = np.array([np.cos(push_h), np.sin(push_h)]); s = b - back * d
    base = np.array(eko.link_pts(arm, np.zeros(7))[0][:2]); a1 = np.arctan2(s[1] - base[1], s[0] - base[0])
    best = None
    for q7s in ([seed] if seed is not None else [a1 + lean_h - 0.785 + k for k in (0, np.pi, -np.pi)]):
        for Rz in (np.eye(4), np.diag([-1, -1, 1, 1.0])):
            q, e = _ikf(arm, _Tpush(s, zh, lean_h, p) @ Rz, np.array([a1, 0.4, 0, -2.0, 0, 2.4, q7s]))
            if e < 1e-3 and (best is None or abs(q[6]) < abs(best[6])): best = q
    if best is None: return {"ok": False, "why": "no hover IK"}
    q14 = np.array(eko.f.state()["q14"], float); g = q14.copy(); o = 0 if arm == 1 else 7; g[o:o + 7] = best
    P = [_Tpush(s, zz, lean_h, p) for zz in np.linspace(zh, z, 6)]
    P += [_Tpush(s + d * dist * k / 8, z, lean_h, p) for k in range(1, 9)]
    e = s + d * dist; P += [_Tpush(e, zz, lean_h, p) for zz in np.linspace(z + 0.02, zh, 4)]
    with eko.obst_except(b, 0.06): r = eko.qline(arm, g, go=False, zmin=0.08)
    if not go: return {"ok": r["ok"], "why": r.get("why"), "b": b, "q": best}
    eko.grip(arm, 0.0, 20)
    with eko.obst_except(b, 0.06): r = eko.qline(arm, g, zmin=0.08)
    if not r["ok"]: return {"ok": False, "why": ("qline", r.get("why"))}
    j = eko.jac_follow(arm, P, None, 0)
    if not j["ok"]: return {"ok": False, "why": j.get("why")}
    q = j["path"]; b2 = balltrack.vel(2)[0]
    if np.linalg.norm(b2 - b) > 0.01: return {"ok": False, "why": "ball moved", "b": b2}
    with eko.obst_except(b, 0.06):
        r1 = eko.run_path(arm, q, range(0, 7), speed=0.1, stop_force=8)
        r2 = eko.run_path(arm, q, range(6, 15), speed=v, stop_force=10)
        r3 = eko.run_path(arm, q, range(14, len(q)), speed=0.1, stop_force=15)
    log("kick", np.round(b, 3), [((r or {}).get("contact") or {}).get("stopped") for r in (r1, r2, r3)])
    return {"ok": True, "from": b}


def go_pose(arm, Ts, zmin=0.07, log=print, go=True):
    """Joint-space move to the first reachable pose in Ts (4x4 list, e.g. [_Tpush(...), _Tpush(...)@diag(-1,-1,1,1)]):
    _ikf over q1/q7 seeds, ranked by joint-limit crowding + |q7| + distance from now, then a checked qline (TCP ≥ zmin
    on the way), else upright_transit. Use when a Cartesian glide hits a joint limit. Returns dict(ok, why, q)."""
    base = np.array(eko.link_pts(arm, np.zeros(7))[0][:2]); q14 = np.array(eko.f.state()["q14"], float)
    o = 0 if arm == 1 else 7; C = []
    for T in Ts:
        a1 = float(np.arctan2(T[1, 3] - base[1], T[0, 3] - base[0]))
        for q1 in (a1, a1 + 0.6, a1 - 0.6, a1 + 1.2):
            for q7 in (0.0, 1.5, -1.5):
                q, e = _ikf(arm, T, np.array([q1, 0.3, 0, -2.0, 0, 2.3, q7]))
                if e < 1e-3: C.append(q)
    if not C: return {"ok": False, "why": "no IK"}
    mg = lambda q: np.clip(0.3 - np.minimum(q - eko.LIM_LO, eko.LIM_HI - q), 0, None).sum()   # joint-limit crowding
    C.sort(key=lambda q: 3 * mg(q) + 0.3 * abs(q[6]) + 0.2 * np.abs(q - q14[o:o + 7]).sum())
    for q in C[:6]:
        g = q14.copy(); g[o:o + 7] = q
        r = eko.qline(arm, g, go=False, zmin=zmin)
        if r["ok"]: pth = r["path"]
        else:
            pth = upright_transit(arm, g)
            if pth is None: continue
        if not go: return {"ok": True, "q": q, "n": len(pth)}
        r = eko.run_path(arm, [list(p) for p in pth], range(0, len(pth)), speed=0.1, stop_force=15)
        log("go_pose", np.round(Ts[0][:3, 3], 3), r.get("ok"), str(r.get("refused"))[:120])
        return {"ok": bool(r.get("ok")), "why": r.get("refused"), "q": q}
    return {"ok": False, "why": "no clear path"}

def go_hover(arm, xy, z=0.15, yaws=(0.0, np.pi / 2, -np.pi / 2, np.pi), go=True, log=print):
    """Vertical hover over xy at z from anywhere (go_pose over yaws; arm2 park → north side (0.56,0.47) in 54 s)."""
    return go_pose(arm, [_T(xy, z, yaw) for yaw in yaws], min(0.08, z - 0.01), log, go)
def hunt(arm, box, tmax=300, lead=12, home=None, tries=3, log=print):
    """Catch a ROLLING ball with catch_cage whenever balltrack predicts it inside `box` (x0,x1,y0,y1) `lead` s ahead
    (and 5 s earlier); between tries go_hover(home, 0.15). Stops once the ball stays within 3.5 cm of the TCP 4 s after
    the cage came down (then the hand is left in place, caged)."""
    import time as _t, balltrack
    balltrack.ensure(); t0 = _t.time(); n = 0
    inb = lambda q: box[0] <= q[0] <= box[1] and box[2] <= q[1] <= box[3]
    while _t.time() - t0 < tmax and n < tries:
        b, v, a = balltrack.vel(3)
        if a < 3 and inb(b + v * lead) and inb(b + v * max(lead - 5, 0)):
            n += 1; log("hunt try", n, np.round(b, 3), np.round(v * 1000, 1))
            r = catch_cage(arm, lead=lead, zh=0.07, box=box, log=log); log("catch", str(r)[:160])
            _t.sleep(4); b2, v2, a2 = balltrack.vel(3); log("ball", np.round(b2, 3), np.round(v2 * 1000, 1), round(a2, 1))
            if r.get("ok"):              # caged = the ball stays within the finger span (it rattles for a while: never test speed)
                tc = np.array(eko.f.state()["tips"][str(arm)])[:2, 3]; w = wball(arm, tc) if a2 > 3 else b2
                if w is not None and np.linalg.norm(np.asarray(w) - tc) < 0.035: return {"ok": True, "ball": w}
            if home is not None: go_hover(arm, home, 0.15, log=log)
        _t.sleep(0.5)
    return {"ok": False, "why": "no catch", "tries": n}


def mouth_cage(arm=2, b=None, p=0.5, z=0.025, post=0.04, speed=0.004, log=print):
    """Pitched CAGE push into the lying mug: fingers lean west (h=π) with the closing axis along the mouth axis, so the
    fore finger slides INTO the mouth while the aft finger pushes the ball over the lip. Pitch is set at 0.12 (never
    near the ball); descend straddling the ball, go along the axis to `post` inside the mouth plane, back out, lift."""
    m, h = MOUTH; d = np.array([np.cos(h), np.sin(h)])
    b = np.asarray(where() if b is None else b, float)
    lat = float((b - m) @ np.array([-d[1], d[0]])); s0 = float((b - m) @ -d)
    log("mouth_cage ball s0 %.3f lateral %.3f" % (s0, lat))
    if abs(lat) > 0.015 or not 0.03 < s0 < 0.35: return {"ok": False, "why": "ball off axis", "s0": s0, "lat": lat}
    c = m - s0 * d; end = m + post * d; eko.grip(arm, 0.08, 20)
    with eko.obst_except(tuple(m), 0.12):
        r = glide(arm, _Tpush(c, 0.12, np.pi, p), None, 0.03, 10); log("hover", r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        r = glide(arm, _Tpush(c, z, np.pi, p), 5, 0.006, 4); log("down", r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        r = glide(arm, _Tpush(end, z, np.pi, p), max(4, int((s0 + post) / 0.01)), speed, 12)
        log("push", r.get("ok"), r.get("why")); T = np.array(eko.f.state()["tips"][str(arm)]); log("tcp", np.round(T[:3, 3], 3))
        glide(arm, _Tpush(m - 0.06 * d, z + 0.005, np.pi, p), 6, 0.006, 10)
        glide(arm, _Tpush(m - 0.06 * d, 0.12, np.pi, p), 3, 0.02, 10)
    return r


def steer_push(arm, goal, p=0.35, z=0.022, step=0.008, tol=0.02, tmax=240, gap=0.03, near_mouth=False, log=print):
    """CLOSED-LOOP V push of a drifting ball to `goal`: fingers side by side (grip `gap` < ball Ø) leaning p toward the
    push heading; every balltrack update re-aim the heading at goal and put the TCP just behind the ball (+`step`).
    Aims at goal minus the ball's sideways velocity. Repositions (lift 0.07, go behind, descend) when the ball slips > 2 cm off the push line. Returns ball xy."""
    import time as _t, balltrack, contextlib
    goal = np.asarray(goal, float); t0 = _t.time(); eko.grip(arm, gap, 20)
    ctx = eko.obst_except(tuple(MOUTH[0]), 0.12) if near_mouth else contextlib.nullcontext()
    def ballnow(maxage=3.5, wait=0.0):
        t1 = _t.time()
        while True:
            b, v, a = balltrack.vel(3)
            if a <= maxage: return b + v * min(a, 2.0), v
            if _t.time() - t1 > wait: return None, None
            _t.sleep(0.5)
    def P_(xy, zz, hh):                                       # _Tpush in the flip (q7±π) the hand is in now
        T = _Tpush(xy, zz, hh, p); c = np.array(eko.f.state()["tips"][str(arm)])
        return T @ np.diag([-1.0, -1, 1, 1]) if T[:3, 1] @ c[:3, 1] < 0 else T
    def approach(b):
        _, vb = ballnow(maxage=8.0)
        if vb is not None: b = b + np.clip(vb, -0.003, 0.003) * 25       # the approach takes ≈25 s
        u = (goal - b) / np.linalg.norm(goal - b); h = float(np.arctan2(u[1], u[0])); s = b - 0.05 * u
        r = glide(arm, P_(s, 0.08, h), None, 0.04, 10)
        if not r.get("ok"):
            T1 = _Tpush(s, 0.08, h, p); r = go_pose(arm, [T1, T1 @ np.diag([-1.0, -1, 1, 1])], 0.07, log)
            if not r.get("ok"): return r, h
        b2, vb = ballnow()
        if b2 is not None: b2 = b2 + np.clip(vb, -0.003, 0.003) * 8; u = (goal - b2) / np.linalg.norm(goal - b2); h = float(np.arctan2(u[1], u[0])); s = b2 - 0.045 * u
        r = glide(arm, P_(s, 0.08, h), 3, 0.03, 10)
        if not r.get("ok"):                                   # the adjusted hover is off-branch: descend where we are
            T = np.array(eko.f.state()["tips"][str(arm)]); s = T[:2, 3]
            h = float(np.arctan2(T[1, 2], T[0, 2])) if p > 0.05 else h
        r = glide(arm, P_(s, z, h), 4, 0.01, 4); return r, h
    with ctx:
        b, v = ballnow(wait=10)
        if b is None: return {"ok": False, "why": "ball not tracked"}
        r, h = approach(b); log("approach", np.round(b, 3), r.get("ok"), r.get("why"))
        if not r.get("ok"): return r
        while _t.time() - t0 < tmax:
            _t.sleep(0.3); b, v = ballnow()
            if b is None:                       # hidden (arm occludes ext_top): creep on along the heading for a while
                if balltrack.vel(3)[2] > 12: log("ball hidden"); return {"ok": False, "why": "ball hidden"}
                hd = np.array([np.cos(h), np.sin(h)]); tcp = np.array(eko.f.state()["tips"][str(arm)])[:2, 3]
                if (goal - tcp) @ hd < 0.02: return {"ok": False, "why": "hidden near goal"}
                glide(arm, P_(tcp + 0.005 * hd, z, h), 2, 0.005, 12); continue
            e = goal - b; dist = float(np.linalg.norm(e))
            if dist < tol: log("at goal", np.round(b, 3)); return {"ok": True, "ball": b}
            u = e / dist; tcp = np.array(eko.f.state()["tips"][str(arm)])[:2, 3]
            hd = np.array([np.cos(h), np.sin(h)]); rel = b - tcp
            lat = float(rel @ np.array([-hd[1], hd[0]])); along = float(rel @ hd)
            if abs(lat) > 0.02 or along < 0.0 or along > 0.08:
                log("reposition lat %.3f along %.3f" % (lat, along))
                backoff(arm, 0.02, 0.07); r, h = approach(b)
                if not r.get("ok"): return r
                continue
            w = 0.005 * u - (v - (v @ u) * u)                                  # cancel the ball's sideways drift
            hn = float(np.arctan2(w[1], w[0])); dh = (hn - h + np.pi) % (2 * np.pi) - np.pi; h = h + float(np.clip(dh, -0.12, 0.12))
            hd = np.array([np.cos(h), np.sin(h)]); pp = np.array([-hd[1], hd[0]])
            tgt = tcp + step * hd + 0.5 * float((b - tcp) @ pp) * pp           # constant step + half the lateral error
            r = glide(arm, P_(tgt, z, h), 2, 0.006, 12)
            if not r.get("ok"): log("step fail", r.get("why")); return r
    return {"ok": False, "why": "timeout"}


def fence_bounce(arm, h=0.0, p=0.35, z=0.022, push=0.03, speed=0.01, log=print):
    """Ball resting against a wall in direction h: land a pitched V (leaning toward h) 5 cm behind it, tap it `push`
    toward the wall so it rebounds (restitution ≈0.75) back the other way, then back off and lift out of its path."""
    import time as _t, balltrack
    b, v, a = balltrack.vel(3)
    if a > 5: b = where()
    if b is None: return {"ok": False, "why": "ball not seen"}
    d = np.array([np.cos(h), np.sin(h)]); s = np.asarray(b) - 0.05 * d; eko.grip(arm, 0.03, 20)
    r = glide(arm, _Tpush(s, 0.10, h, p), None, 0.04, 10); log("hover", r.get("ok"), r.get("why"))
    if not r.get("ok"): return r
    r = glide(arm, _Tpush(s, z, h, p), 4, 0.01, 4); log("down", r.get("ok"), r.get("why"))
    if not r.get("ok"): return r
    r = glide(arm, _Tpush(s + (0.022 + push) * d, z, h, p), 4, speed, 10); log("tap", r.get("ok"), r.get("why"))
    r2 = glide(arm, _Tpush(s + 0.01 * d, 0.10, h, p), 3, 0.03, 10); log("up", r2.get("ok"))
    return r


def mouth_loop(arm=2, zone=(0.96, 1.22, -0.33, 0.35), watch=(1.1, -0.1, 0.35), tmax=3600, tries=8, log=print):
    """Autonomous: whenever the ball (balltrack) is in `zone` and predicted to stay 8 s, steer_push it into the lying
    mug's MOUTH (from south of y −0.10 it is first staged at (1.12,−0.03) east of the mug); between tries hover at `watch` (wrist2 covers arm2's ext_top shadow).
    Success = last seen within 2.5 cm of the mouth-inside point and then hidden/unmoving."""
    import time as _t, balltrack
    m, h = MOUTH; d = np.array([np.cos(h), np.sin(h)]); goal = m + 0.02 * d; t0 = _t.time(); n = 0
    inb = lambda q: zone[0] <= q[0] <= zone[1] and zone[2] <= q[1] <= zone[3] and (q[1] > -0.10 or q[0] > 1.07)
    def park_watch():
        backoff(arm, 0.025, 0.12); go_hover(arm, watch[:2], watch[2], log=log)
    park_watch()
    while _t.time() - t0 < tmax and n < tries:
        b, v, a = balltrack.vel(3)
        if a < 3 and inb(b) and inb(b + v * 8):
            n += 1; log("mouth try", n, np.round(b, 3), np.round(v * 1000, 1))
            if b[1] < -0.10:                    # south-east of the mouth line: stage it NE of the mug first (V leaning north)
                r = steer_push(arm, (1.12, -0.03), p=0.15, tol=0.03, tmax=500, log=log); log("stage", str(r)[:120])
                if not r.get("ok"): park_watch(); continue
            r = steer_push(arm, goal, p=0.35, tol=0.012, tmax=600, near_mouth=True, log=log); log("steer", str(r)[:120])
            if r.get("ok"):
                with eko.obst_except(tuple(m), 0.12):
                    backoff(arm, 0.04, 0.15)
                _t.sleep(6); b2, v2, a2 = balltrack.vel(3); log("after", np.round(b2, 3), np.round(v2 * 1000, 1), round(a2, 1))
                if np.linalg.norm(b2 - goal) < 0.03 or (a2 > 5 and np.linalg.norm(b2 - goal) < 0.05): return {"ok": True, "ball": b2}
            park_watch()
        _t.sleep(1.0)
    return {"ok": False, "tries": n}


def backoff(arm, dist=0.025, z=0.10):
    """Leave a ball without flicking it: slide the (pitched) fingers back out along their lean, then lift to z."""
    T = np.array(eko.f.state()["tips"][str(arm)]); l = T[:2, 2]
    if np.linalg.norm(l) > 0.1: T[:2, 3] -= dist * l / np.linalg.norm(l); T[2, 3] += 0.005; glide(arm, T, 3, 0.01, 10)
    T = np.array(eko.f.state()["tips"][str(arm)])
    if T[2, 3] < z: T[2, 3] = z; glide(arm, T, 4, 0.02, 10)
