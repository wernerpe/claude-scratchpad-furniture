"""Pivot a mug between lying and upright with one open finger in its mouth (no grasp). See SEMANTIC Mug: PIVOT STAND-UP.
Lying mug: mouth centre m (xy), h = axis angle pointing INTO the mug (mouth->bottom). Upright mug at c tips toward u
(mouth ends facing u) = the same geometry with the virtual lying mouth m = c + (R+0.088)u, h = angle(-u)."""
import numpy as np, pickle
from eko import f, jac_follow, path_clear, obst_except, interp_poses, qline, run_path, grip

R, L = 0.039, 0.088

def rot(ax, t):
    ax = ax / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

def poses(m, h, zc=0.03, beta=25, fl=-1, k=1.0):
    """pose(t_deg, back): TCP pose with the finger on the mug axis, rolled t about the bottom edge O.
    k<1 turns the hand only k*t (the finger point still follows the mug) when the full turn hits joint limits."""
    m = np.asarray(m, float); d = np.r_[np.cos(h), np.sin(h), 0]; a = np.r_[-d[1], d[0], 0]; O = np.r_[m, 0] + L * d
    z = rot(a, np.radians(beta)) @ d; y = fl * a; R0 = np.c_[np.cross(y, z), y, z]
    C0 = np.r_[m, 0] + 0.02 * d + np.r_[0, 0, zc] + 0.0375 * a
    def pose(t, back=0.0):
        Rr = rot(a, np.radians(t)); T = np.eye(4); T[:3, :3] = rot(a, np.radians(k * t)) @ R0; T[:3, 3] = O + Rr @ (C0 - O) - back * (T[:3, :3] @ [0, 0, 1]); return T
    return pose

def plan(P, keep=(-0.2, 0.6), kr=0.16, arm=1):
    """free IK seeds of P[0] (then of P[-1], following the list reversed) -> jac_follow -> path_clear.
    Returns [q per pose] or None."""
    for rev in (False, True):
        PP = P[::-1] if rev else P
        r = f.ik(targets={str(arm): np.asarray(PP[0]).tolist()}, q14=f.state()['q14'])
        for x in [x for x in r.get(str(arm), []) if x['free']][::2]:
            q = list(x['q14']); j = jac_follow(arm, PP[1:], q, 0.5)
            if not j['ok']: continue
            with obst_except(keep, kr):
                if path_clear(*j['path'])[0]:
                    Q = list(j['path'])  # jac_follow's path starts with q itself (len P)
                    return Q[::-1] if rev else Q
    return None

def standup_poses(m, h, **kw):
    pose = poses(m, h, **kw); T0 = pose(0, 0.10); T0[2, 3] += 0.12
    return list(interp_poses(T0, pose(0, 0.10), 6)) + [pose(0, b) for b in np.linspace(0.08, 0, 5)] + [pose(t) for t in range(5, 81, 5)]

def lay_poses(c, u_ang, t_in=80, **kw):
    """upright mug at c tipped so its mouth faces u_ang. Drop in vertically at t_in (t=90 has no IK), arc t_in->0,
    back out along -z. Returns (P, virtual lying mouth m); run with execute(Q, n_in=8)."""
    u = np.r_[np.cos(u_ang), np.sin(u_ang)]; m = np.asarray(c) + (R + L) * u
    pose = poses(m, u_ang + np.pi, **kw); T = pose(t_in); P = []
    for dz in np.linspace(0.16, 0, 9):
        Tk = T.copy(); Tk[2, 3] += dz; P.append(Tk)
    return P + [pose(t) for t in range(t_in - 5, -1, -5)] + [pose(0, b) for b in (0.03, 0.06, 0.09)], m

def execute(Q, n_in=10, keep=(-0.2, 0.6), kr=0.16, arc_speed=0.015, arc_stop=30, n_arc=None, arm=1, log=print):
    grip(arm, 0.035); log(qline(arm, Q[0], zmin=0.1).get('ok'))
    with obst_except(keep, kr):
        r = run_path(arm, Q, range(1, n_in + 1), speed=0.02, stop_force=8); log('in', r.get('ok'), r.get('why'))
        if not r.get('ok'): return r
        r = run_path(arm, Q, range(n_in + 1, len(Q) if n_arc is None else n_in + 1 + n_arc), speed=arc_speed, stop_force=arc_stop)
        log('arc', r.get('ok'), r.get('why'))
    return r

def lift_straight(arm=1, dz=0.16, keep=(-0.2, 0.6), kr=0.16):
    s = f.state(); T = np.array(s['tips'][str(arm)]); q = s['q14']; P = []
    for z in np.linspace(0.02, dz, 8):
        Tk = T.copy(); Tk[2, 3] += z; P.append(Tk)
    j = jac_follow(arm, P, q, 0.5)
    if not j['ok']: return j
    with obst_except(keep, kr): return run_path(arm, [q] + list(j['path']), range(1, len(P) + 1), speed=0.03, stop_force=15)

def measure_lying(u_hint, near, cam='wrist1', zlo=0.03):
    """From a vertical wrist hover above a lying mug: body points z 0.03-0.09 -> PCA axis/extents.
    Returns (centre, mouth, h) with h = axis angle INTO the mug (mouth->bottom), mouth side chosen by u_hint
    (the direction the mouth faces). mouth = centre + 0.0448*u."""
    from eko import cloud
    P = np.asarray(cloud(cam)[0]); B = P[(P[:, 2] > zlo) & (P[:, 2] < 0.09)]
    B = B[np.linalg.norm(B[:, :2] - np.asarray(near), axis=1) < 0.12]; c0 = np.median(B[:, :2], 0); B = B[np.linalg.norm(B[:, :2] - c0, axis=1) < 0.08][:, :2]
    mu = B.mean(0); w, V = np.linalg.eigh(np.cov((B - mu).T)); ax = V[:, 1]
    s = (B - mu) @ ax; t = (B - mu) @ V[:, 0]
    c = mu + ax * (s.max() + s.min()) / 2 + V[:, 0] * (t.max() + t.min()) / 2
    u = ax if ax @ np.r_[np.cos(u_hint), np.sin(u_hint)] > 0 else -ax
    print('len %.4f wid %.4f' % (s.max() - s.min(), t.max() - t.min()))
    return c, c + 0.0448 * u, np.arctan2(-u[1], -u[0])

def rim_lay_poses(c, u_ang, top=0.083, depth=0.012, t_end=85, pre=0.10):
    """Upright mug at c laid down with its mouth toward u by a RIM PINCH on the far (-u) wall: vertical hand,
    closing axis along u (fingers straddle the wall), then roll about the u-side bottom edge O = c+R*u.
    (A pure push slides the mug instead of tipping it.) P[:4] = descent, P[4:] = arc; grip between."""
    u = np.r_[np.cos(u_ang), np.sin(u_ang), 0]; a = np.cross([0, 0, 1.], u); O = np.r_[c, 0] + R * u
    y = u; z = np.r_[0, 0, -1.]; R0 = np.c_[np.cross(y, z), y, z]
    C0 = np.r_[c, 0] - (R - 0.002) * u + np.r_[0, 0, top - depth]
    def pose(t, dz=0.0):
        Rr = rot(a, np.radians(t)); T = np.eye(4); T[:3, :3] = Rr @ R0; T[:3, 3] = O + Rr @ (C0 + np.r_[0, 0, dz] - O); return T
    return [pose(0, dz) for dz in (pre, 0.06, 0.03, 0)] + [pose(t) for t in range(5, t_end + 1, 5)]

def rim_lay(D, arm=1, log=print):
    """Execute a rim_lay_poses plan D={'P','Q','c'}: open 0.03 → qline Q[0] → descend → pinch 20 N (w≈0.004 = on the
    wall) → arc → open → back the fingers off the rim along -tool z (at 65° the mug HANGS on the inner finger like
    a hook; a straight lift carried it back upright) → lift."""
    P, Q, c = D['P'], D['Q'], D['c']
    grip(arm, 0.03); r = qline(arm, Q[0], zmin=0.1)
    if not r.get('ok'): return r
    with obst_except(c, 0.12):
        r = run_path(arm, Q, range(1, 4), speed=0.015, stop_force=8)
        if not r.get('ok') or r.get('contact', {}).get('stopped'): return {'ok': False, 'why': 'descent', 'r': r}
        w = grip(arm, 0.0, 20)[str(arm)]['width_m']; log('pinch w', round(w, 4))
        if w < 0.002: grip(arm, 0.03); return {'ok': False, 'why': 'missed the wall'}
        r = run_path(arm, Q, range(4, len(Q)), speed=0.015, stop_force=30); log('arc', r.get('ok'))
        grip(arm, 0.03)
        s = f.state(); T = np.array(s['tips'][str(arm)]); q = s['q14']; z = T[:3, 2]; PP = []
        for b in np.linspace(0.01, 0.05, 5):
            Tk = T.copy(); Tk[:3, 3] = T[:3, 3] - b * z; PP.append(Tk)
        j = jac_follow(arm, PP, q, 0.5)
        if not j['ok']: return {'ok': False, 'why': 'back-off ik', 'j': j.get('why')}
        r = run_path(arm, j['path'], range(1, len(j['path'])), speed=0.02, stop_force=15); log('backoff', r.get('ok'))
    return lift_straight(arm, 0.15, keep=c, kr=0.15)
