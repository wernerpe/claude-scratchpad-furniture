"""ball.py - find the white bouncy ball (R~0.0197) in the external cloud. Park arms off the region first."""
import numpy as np
import eko

def sphere_fit(Q):
    A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]; c = s[:3]; R = np.sqrt(s[3] + c @ c)
    return c, R, np.abs(np.linalg.norm(Q - c, axis=1) - R).mean()

def find_white(hint=None, r=0.08, P=None, C=None, zr=(0.0, 0.06), nmin=30):
    """Return (center, R, resid, npts) of best white sphere cluster (near hint xy if given), or None. Good hit: R 0.018-0.022, resid <0.001. nmin 30: a far ball (x≈0.44) gave only 41 points."""
    if P is None: P, C = eko.ext_cloud()
    C = np.asarray(C, int); m = (C.min(1) > 185) & (np.ptp(C, 1) < 30) & (P[:, 2] > zr[0]) & (P[:, 2] < zr[1])
    if hint is not None: m &= np.linalg.norm(P[:, :2] - np.asarray(hint)[:2], axis=1) < r
    Q = P[m]; best = None
    while len(Q) > 20:
        seed = Q[np.argmax(Q[:, 2])]; k = np.linalg.norm(Q - seed, axis=1) < 0.045
        if k.sum() > 20:
            c, R, e = sphere_fit(Q[k])
            if 0.017 < R < 0.023 and e < 0.0006 and k.sum() >= nmin and (best is None or e < best[2]): best = (c, R, e, int(k.sum()))
        Q = Q[~k]
    return best

def watch(p, secs=300, dt=4.0, still=0.002, log=print):
    """Track the rolling ball from xy p until it moved < still m over two consecutive dt intervals (or secs pass).
    Returns the last centre (or None if lost). Search radius grows while lost."""
    import time
    p = np.asarray(p, float)[:2]; t0 = time.time(); calm = 0; r = 0.15; last = None
    while time.time() - t0 < secs:
        time.sleep(dt); q = find_white(p, r=r)
        if q is None: r = min(r * 2, 1.5); log('lost, r', r); continue
        c = q[0]; d = float(np.linalg.norm(c[:2] - p)); p = c[:2]; r = 0.15; last = c
        log(np.round(c, 3).tolist(), round(d / dt, 4)); calm = calm + 1 if d < still else 0
        if calm >= 2: return c
    return last

def track(p, n=3, dt=3.0, r=0.15):
    """n fits dt apart near xy p -> (pos_now_est, vel_xy, t_ref) from a linear fit (t_ref = time of pos). None if lost."""
    import time
    T, X = [], []
    for i in range(n):
        if i: time.sleep(dt)
        q = find_white(p, r=r); tt = time.time()
        if q is None: return None
        T.append(tt); X.append(q[0][:2]); p = q[0][:2]
    t_last = T[-1]; T = np.array(T) - t_last; X = np.array(X)
    A = np.c_[T, np.ones(len(T))]; sol = np.linalg.lstsq(A, X, rcond=None)[0]
    return sol[1], sol[0], t_last

def catch(arm, p, lead=60.0, z=0.013, force=10, log=print, go=True):
    """Intercept the ROLLING ball: track it, put an open vertical hand (closing axis across the motion) on its predicted path
    `lead` s ahead, then close when the prediction (refreshed from ext fits) says it is between the pads. Returns held width or None."""
    import time
    tr = track(p)
    if tr is None: log('lost'); return None
    pos, v, t0 = tr
    sp = float(np.linalg.norm(v)); log('pos', np.round(pos, 3), 'v', np.round(v, 4), 'speed', round(sp, 4))
    if sp < 0.001: c = pos; yaw = 0.0
    else: c = pos + v * lead; yaw = float(np.arctan2(v[1], v[0]) + np.pi / 2)
    T = eko.down(c[0], c[1], z, yaw); Th = eko.down(c[0], c[1], 0.17, yaw)  # jump_to keeps the tip above zmin 0.15
    log('target', np.round(c, 3), 'yaw', round(yaw, 2))
    if not go: return c, yaw
    eko.grip(arm, 0.075)
    r = eko.jump_to(arm, Th); log('hover', r.get('ok'), r.get('why'))
    if not r.get('ok'): eko.park(arm); r = eko.jump_to(arm, Th); log('hover after park', r.get('ok'), r.get('why'))
    if not r.get('ok'): return None
    r = eko.jac_to(arm, T, speed=0.03); log('down', r.get('ok'), r.get('why'))
    if not r.get('ok'): return None
    u = v / sp if sp > 0.001 else np.zeros(2); tq = t0; last = pos
    while True:
        q = find_white(last, r=0.2); now = time.time()
        if q is not None and np.linalg.norm(q[0][:2] - c) > 0.03:  # far from the hand: refresh the prediction
            last = q[0][:2]; tq = now
        s_rem = float((c - last) @ u) - sp * (now - tq)
        log('remaining m', round(s_rem, 4))
        if s_rem < 0.004 or now - t0 > lead + 30: break
        time.sleep(max(0.0, min(2.0, (s_rem - 0.004) / max(sp, 1e-3) - 0.2)))
    eko.grip(arm, 0.0, force); time.sleep(0.5)
    w = eko.f.state()['hands'][str(arm)]['width_m']; log('width', round(w, 4)); return w

def wrist_find(arm, xy, z=0.45):
    """Top-down wrist look (eko.peek) over xy, then find_white on the wrist cloud (sees areas the ext cams miss, e.g. x<-0.39).
    Returns (fit or None, cloud xy extent)."""
    if not eko.peek(arm, xy, z=z, cam=False): return None, None
    P, C = eko.cloud(f"wrist{arm}")[:2]; P = np.asarray(P); C = np.asarray(C); k = np.isfinite(P).all(1)
    P, C = P[k], C[k]
    return find_white(None, P=P, C=C, zr=(-0.02, 0.1)), (P[:, :2].min(0).round(2), P[:, :2].max(0).round(2))
