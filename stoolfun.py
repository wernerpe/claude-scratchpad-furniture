"""Pick up the standing stool with a two-arm opposite-edge pinch, celebrate (dance), and set it down.
fit_top(npz): seat pose from an overhead wrist frame (bright wood blob projected onto the seat-top plane).
pinch(c, yaw, side, depth, z, flip): hand pose pinching the mid of the board edge on `side` (+1 / -1 along the
board u axis), tool z horizontal INTO the board, closing axis vertical (the lower finger carries the weight)."""
import numpy as np
from scipy import ndimage
import rs

TOP_Z, THICK, HALF = 0.245, 0.02, 0.1125        # seat top z, board thickness, half side


def fit_top(npz, cam="wrist2", seed=None, z=TOP_Z):
    """(centre xy, yaw rad, extents) of the seat top: brightest warm blob (at pixel `seed`) projected onto z."""
    rgb, d, meta, _ = rs.load_frame(npz)
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    m = ndimage.binary_opening(((r + g + b) / 3 > 110) & (r - b > 15), iterations=2)
    L, _ = ndimage.label(m)
    lab = L[seed[1], seed[0]] if seed else np.bincount(L.ravel())[1:].argmax() + 1
    m = ndimage.binary_fill_holes(L == lab)
    X, Y = np.meshgrid(np.arange(0.2, 0.95, 0.003), np.arange(0.2, 0.95, 0.003), indexing="ij")
    W = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    uv = np.round(np.asarray(rs.project(cam, meta, W))).astype(int); u, v = uv[:, 0], uv[:, 1]
    ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0]); hit = np.zeros(len(W), bool)
    hit[ok] = m[v[ok], u[ok]]; P = W[hit, :2]; c = P.mean(0); best = None
    for a in np.radians(np.arange(0, 90, 0.5)):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); q = (P - c) @ R
        lo, hi = q.min(0), q.max(0)
        if best is None or (hi - lo).prod() < best[0]: best = ((hi - lo).prod(), a, hi - lo, c + ((hi + lo) / 2) @ R.T)
    _, a, e, c = best
    return c, a, e


def axes(yaw):
    return np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])


def pinch(c, yaw, side, depth, z=TOP_Z - THICK / 2, flip=1, pitch=0.0):
    """TCP `depth` inside the edge mid on `side` of the board (negative depth = outside). yaw picks the edge pair
    (add pi/2 for the other pair); pitch (rad) tilts the approach downward about the edge line."""
    u, _ = axes(yaw); h = -side * u; zt = np.cos(pitch) * h + np.sin(pitch) * np.array([0, 0, -1.0])
    yt = flip * (np.cos(pitch) * np.array([0, 0, 1.0]) + np.sin(pitch) * h); xt = np.cross(yt, zt)
    T = np.eye(4); T[:3, :3] = np.c_[xt, yt, zt]
    T[:3, 3] = np.r_[c, z] + side * (HALF - depth) * u
    return T


def _clear_T(Ts, c, yaw, half=0.13, top=0.26):
    """Per-pose distance of the hand (TCP, back along tool z, +-6 cm along the closing axis) to the stool keep-out
    box (board square +-half, below z top). Ts: (N,4,4)."""
    u, w = axes(yaw); pts = []
    for s in np.linspace(0, 0.18, 7):
        for o in (-0.06, 0.0, 0.06): pts.append(Ts[:, :3, 3] - s * Ts[:, :3, 2] + o * Ts[:, :3, 1])
    P = np.stack(pts, 1); d = P[..., :2] - c
    out = np.maximum(np.maximum(np.abs(d @ u[:2]) - half, np.abs(d @ w[:2]) - half), 0.0)
    return np.hypot(out, np.maximum(P[..., 2] - top, 0.0)).min(1)


def box_clear(arm, qs, c, yaw):
    Ts = np.array(rs.f.fk(q14s=[list(map(float, q)) for q in qs])["tips"][str(arm)])
    return float(_clear_T(Ts, c, yaw).min())


def lerp_q(q0, q1, n=12):
    return [(1 - t) * np.asarray(q0, float) + t * np.asarray(q1, float) for t in np.linspace(0, 1, n)]


def clear_via(arm, q, g, c, yaw, need=0.05):
    """([vias], clearance) for a joint move q -> g of `arm` that keeps the hand off the stool: no via if the direct
    move clears `need`, else the best of the 126 per-joint mixes of q and g (one batched FK, f.check on the best)."""
    import itertools
    q, g = np.asarray(q, float), np.asarray(g, float); sl = rs.SL[arm]
    d0 = box_clear(arm, lerp_q(q, g), c, yaw)
    if d0 >= need: return [], d0
    vias = []
    for m in itertools.product([0, 1], repeat=7):
        if 0 < sum(m) < 7: v = q.copy(); v[sl] = np.where(np.array(m) == 1, g[sl], q[sl]); vias.append(v)
    segs = [lerp_q(q, v, 8) + lerp_q(v, g, 8) for v in vias]
    Ts = np.array(rs.f.fk(q14s=[x.tolist() for s in segs for x in s])["tips"][str(arm)])
    d = _clear_T(Ts, c, yaw).reshape(len(vias), -1).min(1)
    for i in np.argsort(-d)[:10]:
        if d[i] <= d0: break
        if all(r["free"] for r in rs.f.check(q14s=[x.tolist() for x in segs[i]])["results"]): return [vias[i]], float(d[i])
    return [], d0


def turn(L, ax, deg):
    """Object frame L rotated `deg` about the world axis ax through its own origin."""
    from scipy.spatial.transform import Rotation as Rot
    T = L.copy(); T[:3, :3] = Rot.from_rotvec(np.radians(deg) * np.asarray(ax, float)).as_matrix() @ L[:3, :3]; return T


def nudge(L, d):
    T = L.copy(); T[:3, 3] += d; return T


def moves(L, yaw, k=1.0):
    """Named celebration moves of the held stool, each a frame list that starts after and ends at the lifted frame
    L; k scales the amplitudes."""
    u, w = axes(yaw); z = np.array([0, 0, 1.0])
    return {"bounce": [nudge(L, 0.04 * k * z), L] * 2,
            "sway": [nudge(L, 0.03 * k * w), nudge(L, -0.03 * k * w), L],
            "twirl": [turn(L, z, 15 * k), turn(L, z, -15 * k), L],
            "rock": [turn(L, w, 7 * k), turn(L, w, -7 * k), L],
            "shimmy": [nudge(L, 0.015 * k * u), nudge(L, -0.015 * k * u)] * 2 + [L]}


def plan_carry(frames, T0, q, speed=0.03):
    """Dry-plan duo.carry through object frames (frames[0] = current); returns (paths, worst report)."""
    import duo
    paths, worst = [], {"world": 9, "arm_arm": 9, "margin": 9}
    rel = {a: np.linalg.solve(frames[0], T0[a]) for a in T0}
    for A, B in zip(frames[:-1], frames[1:]):
        p = duo.carry(A, B, T0={a: A @ rel[a] for a in rel}, q=q, dry=True)
        for a in (1, 2):
            r = rs.path_report(p, a)
            for k in worst: worst[k] = min(worst[k], r[k])
        paths.append(p); q = p[-1]
    return paths, worst
