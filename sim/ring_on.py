
"""Thread a held ring (arm1 rim/face pinch) onto the maze free end E. Poses along the observed E axis."""
import numpy as np, eko
from scipy.spatial.transform import Rotation as Rr, Slerp

def rot(k, a):
    k = k / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

def e_poses(ax, tip, sg, phi, ss, off=(-0.001, 0.015), d=(0.95, 0.3, 0)):
    """hand poses putting the wire at tool (x,z)=off from the TCP (ring axis = tool y = sg*ax), stations ss along ax from tip"""
    d = np.array(d, float); d0 = d - (d @ ax) * ax; d0 /= np.linalg.norm(d0)
    zt = rot(ax, phi) @ d0; yt = sg * ax; xt = np.cross(yt, zt); out = []
    for s in ss:
        T = np.eye(4); T[:3, :3] = np.c_[xt, yt, zt]; T[:3, 3] = tip + s * ax - off[1] * zt - off[0] * xt; out.append(T)
    return out

def interp(T0, T1, n):
    sl = Slerp([0, 1], Rr.from_matrix([T0[:3, :3], T1[:3, :3]])); out = []
    for t in np.linspace(0, 1, n + 1)[1:]:
        T = np.eye(4); T[:3, :3] = sl([t]).as_matrix()[0]; T[:3, 3] = T0[:3, 3] + t * (T1[:3, 3] - T0[:3, 3]); out.append(T)
    return out

def wire_pts(M, zcut=0.166, step=0.003):
    import maze_flip as mf
    W, _ = mf.wire_m(); W = W[W[:, 2] <= zcut]; Ww = (M[:3, :3] @ W.T).T + M[:3, 3]; out = [Ww[0]]
    for a, b in zip(Ww[:-1], Ww[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step)); out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)

def plan(ax, tip, M, sg, phi, arm=1, s_hi=0.07, s_lo=-0.03, w=0.011):
    q = np.array(eko.f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    T0 = eko.fk_local(arm, q[sl]); ss = np.arange(s_hi, s_lo - 1e-9, -0.004)
    Es = e_poses(ax, tip, sg, phi, ss); pre = interp(T0, Es[0], 20)
    r = eko.jac_follow(arm, pre + Es, null=0.2)
    if not r["ok"]: return None, r.get("why")
    Q = np.array(r["path"]); Q[:, 7:] = q[7:] if arm == 1 else Q[:, 7:]
    if arm == 2: Q[:, :7] = q[:7]
    fr = [eko.f.check(x.tolist())["results"][0] for x in Q[::2]]
    if not all(c["free"] for c in fr): return None, "gate"
    Ww = wire_pts(M); Ts = [eko.fk_local(arm, x[sl]) for x in Q]
    hits = [eko.hand_pts_hits(T, Ww, w) for T in Ts]
    return dict(Q=Q, npre=len(pre) + 1, hits=hits, wmin=min(c["min_m"]["world"] for c in fr)), None

def tool_line(arm, T, dl, n=6):
    """poses moving the TCP by dl (tool-frame vector) in n steps, orientation fixed"""
    out = []
    for k in range(1, n + 1):
        X = T.copy(); X[:3, 3] = T[:3, 3] + T[:3, :3] @ (np.asarray(dl, float) * k / n); out.append(X)
    return out

def move_tool(arm, dl, n=6, speed=0.01, stop=5):
    """jac_follow a tool-frame line with the other arm frozen; gate-checked; returns f.move result"""
    q = np.array(eko.f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    T = eko.fk_local(arm, q[sl]); r = eko.jac_follow(arm, tool_line(arm, T, dl, n))
    if not r["ok"]: return dict(ok=False, why=r.get("why"))
    Q = np.array(r["path"]); o = slice(7, 14) if arm == 1 else slice(0, 7); Q[:, o] = q[o]
    if not all(eko.f.check(x.tolist())["results"][0]["free"] for x in Q): return dict(ok=False, why="gate")
    return eko.f.move(path=Q.tolist(), speed=speed, stop_force=stop)

def wrist_sees(arm=1, rad=0.10):
    """tool-frame grey (wire) and red (ring) points from the arm's own wrist camera"""
    q = np.array(eko.f.state()["q14"]); T = eko.fk_local(arm, q[:7] if arm == 1 else q[7:])
    P, C = eko.cloud(f"wrist{arm}"); P = np.asarray(P).reshape(-1, 3); C = np.asarray(C).reshape(-1, 3).astype(int)
    ok = np.isfinite(P).all(1) & (np.linalg.norm(P - T[:3, 3], axis=1) < rad)
    g = ok & (np.ptp(C, 1) < 25) & (C.min(1) > 90) & (C.max(1) < 200); r = ok & (C[:, 0] > 150) & (C[:, 1] < 70) & (C[:, 2] < 70)
    return (P[g] - T[:3, 3]) @ T[:3, :3], (P[r] - T[:3, 3]) @ T[:3, :3], T

def ring_centre_xz(L):
    """centre (x,z) of a ring held with its axis along tool y: grid search for the annulus r 0.012-0.0215 with an empty hole"""
    best = None
    for cx in np.arange(-0.02, 0.0201, 0.001):
        for cz in np.arange(-0.01, 0.035, 0.001):
            d = np.hypot(L[:, 0] - cx, L[:, 2] - cz); sc = ((d > 0.012) & (d < 0.0215)).sum() - 5 * (d < 0.011).sum()
            if best is None or sc > best[0]: best = (sc, cx, cz)
    return np.array(best[1:])

def wire_line_xz(G, ylo=0.02, yhi=0.12):
    """median (x,z) of wire surface points seen below the held ring (tool y in [ylo,yhi]); z is the camera-facing surface"""
    k = (G[:, 1] > ylo) & (G[:, 1] < yhi) & (np.abs(G[:, 0]) < 0.04)
    return (np.median(G[k][:, [0, 2]], 0) if k.sum() > 5 else None), int(k.sum()), (G[k][:, 1].min() if k.sum() else None)

def mug_measure(arm=2, near=(0.414, 0.732), P=None, C=None):
    """rim centre (R 0.039 circle fit on grey/white rim points z 0.07-0.09), rim top z, handle angle/radius, from a wrist cloud"""
    if P is None:
        P, C = eko.cloud(f"wrist{arm}"); P = np.asarray(P).reshape(-1, 3); C = np.asarray(C).reshape(-1, 3).astype(int)
    ok = np.isfinite(P).all(1) & (np.hypot(P[:, 0] - near[0], P[:, 1] - near[1]) < 0.09)
    wt = ok & (np.ptp(C, 1) < 30) & (C.min(1) > 90)
    top = np.percentile(P[wt][:, 2], 98); rim = wt & (P[:, 2] > top - 0.008); X = P[rim][:, :2]; best = None
    for cx in np.arange(near[0] - 0.03, near[0] + 0.03, 0.001):
        for cy in np.arange(near[1] - 0.03, near[1] + 0.03, 0.001):
            e = np.median(np.abs(np.hypot(X[:, 0] - cx, X[:, 1] - cy) - 0.039))
            if best is None or e < best[0]: best = (e, cx, cy)
    c = np.array(best[1:]); d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
    h = wt & (d > 0.046) & (d < 0.08) & (P[:, 2] > 0.015) & (P[:, 2] < top - 0.015)
    v = P[h][:, :2] - c; a = np.arctan2(v[:, 1], v[:, 0])
    ang = float(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) if len(v) else None
    return dict(c=c, err=best[0], top=float(top), handle=ang, nh=int(h.sum()), hr=float(np.percentile(np.hypot(*v.T), 90)) if len(v) else None)
