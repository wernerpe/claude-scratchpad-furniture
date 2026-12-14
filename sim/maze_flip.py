"""Maze-with-wire tools: fit6 (6-DOF ICP of the wire model, works when the maze is tilted), wire-aware hand/link checks
(wire_hits, approach_safe), and the ring route leg2 -> bend 3 -> off E with a rim pinch (ring_route2, rim_pose,
held_ring_poses, plan_ring, exec_ring). mframe() uses maze.MAP (upright maze); set MHELD / pass M for other poses.
Maze frame m: origin (A, z=0 table), x = hd(h1) (leg-1 heading), z up. See SEMANTIC 'Wire maze'."""
import numpy as np, eko, maze

def mframe(A=None, h1=None):
    A = np.array(maze.MAP["A"] if A is None else A); h1 = maze.MAP["h1"] if h1 is None else h1
    T = np.eye(4); T[:3, 0] = maze.hd(h1); T[:3, 1] = np.cross([0, 0, 1], T[:3, 0]); T[:3, 2] = [0, 0, 1]; T[:3, 3] = [A[0], A[1], 0]; return T

def wire_m():
    """dense wire (maze frame) from the foot of post A to the free tip, with station tangents."""
    P, Tn = maze.wire_path(np.r_[maze.MAP["A"], 0.024]); Mi = np.linalg.inv(mframe())
    return (Mi[:3, :3] @ P.T).T + Mi[:3, 3], (Mi[:3, :3] @ Tn.T).T

def rot(n, deg):
    n = np.asarray(n, float) / np.linalg.norm(n); a = np.radians(deg); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

MHELD = None  # set to a 4x4 maze pose (e.g. fit6 result) to override the MAP frame in wire_world/wire_hits

def wire_world(step=0.003):
    """dense world points of the wire centreline for the current MAP (or MHELD when set)"""
    W, _ = wire_m(); M = mframe() if MHELD is None else MHELD; Ww = (M[:3, :3] @ W.T).T + M[:3, 3]
    out = [Ww[0]]
    for a, b in zip(Ww[:-1], Ww[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step)); out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)

def wire_hits(qs, arm=2, w=0.03, rl=0.05):
    """(hand finger hits, hand body hits, link-point hits within rl) of arm configs qs against the wire"""
    Ww = wire_world(); qs = [list(map(float, q)) for q in qs]
    Ts = eko.f.fk(q14s=qs)["tips"][str(arm)]; hf = hb = hl = 0
    for q, T in zip(qs, Ts):
        a, b = eko.hand_pts_hits(np.asarray(T), Ww, w); hf += a; hb += b
        L = np.asarray(eko.link_pts(arm, q[(arm - 1) * 7:arm * 7]))[3:-4]
        hl += int((np.linalg.norm(L[:, None] - Ww[None], axis=2) < rl).sum())
    return hf, hb, hl

def approach_safe(H0, q_at, arm=2, back=0.10, ztop=0.30, w=0.03):
    """joint path pre(ztop) -> back-off -> H0 tracked from q_at; checked vs OBST (maze popped) and wire. -> (B, info) or (None, why)"""
    H0 = np.asarray(H0); bk = []
    for k in range(1, 9): T = H0.copy(); T[:3, 3] -= back * k / 8 * H0[:3, 2]; bk.append(T)
    z0 = bk[-1][2, 3]; n = max(1, int((ztop - z0) / 0.02))
    for k in range(1, n + 1): T = bk[-1].copy(); T[2, 3] = z0 + (ztop - z0) * k / n; bk.append(T)
    r = eko.jac_follow(arm, bk, list(q_at), null=0.0)
    if not r["ok"]: return None, r.get("why")
    B = np.array([q_at] + list(r["path"]))[::-1]
    oc = maze.obst_clear(B, arm=arm); wh = wire_hits(B, arm, w)
    return B, dict(obst=oc[1:], wire=wh)

def fit6(G, n, Etop, W=None, iters=30):
    """6-DOF ICP of the maze wire model (maze frame, wire_m) to grey world points G. Init: plate normal n, E tip world Etop,
    heading scanned. -> (M 4x4, median err)"""
    from scipy.spatial import cKDTree
    if W is None: W, _ = wire_m()
    Wd = np.array([W[0]] + [a + (b - a) * t for a, b in zip(W[:-1], W[1:]) for t in (0.5, 1.0)])
    Wd = Wd[Wd[:, 2] > 0.03]
    tree = cKDTree(G); best = (np.inf, None)
    n = np.asarray(n, float) / np.linalg.norm(n); a0 = np.cross(n, [1, 0, 0]); a0 /= np.linalg.norm(a0)
    for h in range(0, 360, 15):
        x = rot(n, h) @ a0 if False else np.cos(np.radians(h)) * np.cross(a0, n) + np.sin(np.radians(h)) * a0
        R = np.c_[x, np.cross(n, x), n]; t = np.asarray(Etop) - R @ W[-1]
        for it in range(iters):
            Q = (R @ Wd.T).T + t; d, i = tree.query(Q); k = d < np.percentile(d, 80)
            A_, B_ = Wd[k], G[i[k]]; ca, cb = A_.mean(0), B_.mean(0)
            U, S, Vt = np.linalg.svd((A_ - ca).T @ (B_ - cb)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R = Vt.T @ D @ U.T; t = cb - R @ ca
        d, _ = tree.query((R @ Wd.T).T + t); e = float(np.median(d))
        if e < best[0]: M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; best = (e, M)
    return best[1], best[0]

def ring_route(M, x0=-0.026, rc=0.008, ztop=0.26, ds=0.003):
    """ring centre + axis along leg 2 -> bend 3 (corner cut, arc radius rc) -> up E -> past the tip, in WORLD via maze pose M.
    returns list of (c, axis)"""
    W, _ = wire_m(); C = np.array([-0.037, 0.037, 0.095]); y, z = W[88][1], W[88][2]
    pts = []
    for x in np.arange(x0, C[0] + rc, -ds): pts.append((np.array([x, y, z]), np.array([-1.0, 0, 0])))
    o = np.array([C[0] + rc, y, z + rc])
    for a in np.linspace(0, 90, 10)[1:]:
        r = np.radians(a); c = o + rc * np.array([-np.sin(r), 0, -np.cos(r)]); pts.append((c, np.array([-np.cos(r), 0, np.sin(r)])))
    for zz in np.arange(z + rc + ds, ztop, ds): pts.append((np.array([C[0], y, zz]), np.array([0, 0, 1.0])))
    return [(M[:3, :3] @ c + M[:3, 3], M[:3, :3] @ ax) for c, ax in pts]

def rim_pose(M, c, ax, r=0.019):
    """side pinch on the ring rim at +y_m: TCP r out along +y_m, tool z = -y_m, closing (tool y) = ring axis"""
    ym = M[:3, 1]; T = np.eye(4); T[:3, 2] = -ym; T[:3, 1] = ax; T[:3, 0] = np.cross(ax, -ym); T[:3, 3] = c + r * ym
    return T

def exec_ring(pl, open_w=0.035, chunk=6, speed=0.006, stop=12, log=print, upto=None):
    """rim pinch of the ring (plan from ring_route/rim_pose search) and drag it along the route; stops on fault/slip/force"""
    arm, B, P = pl["arm"], pl["B"], pl["P"]; sl = slice(7 * (arm - 1), 7 * arm)
    eko.grip(arm, open_w)
    q = np.array(eko.f.state()["q14"]); q1 = q.copy(); q1[sl] = B[0][sl]
    J = np.array([q + (q1 - q) * a for a in np.linspace(0, 1, 30)])
    if not all(x["free"] for x in eko.f.check(q14s=J.tolist())["results"]): return dict(ok=False, why="jump gate")
    if sum(wire_hits(J[::3], arm, open_w)): return dict(ok=False, why="jump wire")
    eko.f.move(path=J.tolist(), speed=0.1)
    def cur(Q):
        Q = np.array(Q, float).copy(); c = np.array(eko.f.state()["q14"]); o = [i for i in range(14) if not (sl.start <= i < sl.stop)]; Q[:, o] = c[o]; return Q
    eko.f.move(path=cur(B[:-3]).tolist(), speed=0.02)
    r = eko.f.move(path=cur(B[-4:]).tolist(), speed=0.008, stop_force=8); s = maze.st(arm); log("at ring", s, (r.get("contact") or {}).get("stopped"))
    if s["fault"]: return dict(ok=False, why="fault at ring")
    eko.grip(arm, 0.0, 20); s = maze.st(arm); log("closed", s)
    if s["w"] < 0.006: return dict(ok=False, why="missed ring", st=s)
    n = len(P) if upto is None else upto
    for a in range(0, n - 1, chunk):
        r = eko.f.move(path=cur(P[a:min(a + chunk + 1, n)]).tolist(), speed=speed, stop_force=stop); s = maze.st(arm)
        log("route", a + chunk, r.get("ok"), (r.get("contact") or {}).get("stopped"), s["wr"], s["w"], s["fault"])
        if not r.get("ok") or s["fault"] or (r.get("contact") or {}).get("stopped") or s["w"] < 0.006: return dict(ok=False, why="stopped at %d" % a, st=s)
    return dict(ok=True)

def ring_route2(M, x0=-0.026, drop=0.008, **kw):
    """ring_route with the ring CENTRE hanging `drop` below the wire on the leg (hole top on the wire), fading to 0 over the bend.
    returns list of (ring centre, axis) in world"""
    rt = ring_route(np.eye(4), x0=x0, **kw); out = []; n = len(rt)
    ks = [k for k, (c, a) in enumerate(rt) if abs(a[0] + 1) > 1e-6]; k0 = ks[0] if ks else n; k1 = k0 + 9
    for k, (c, a) in enumerate(rt):
        f = 1.0 if k < k0 else max(0.0, 1 - (k - k0) / 9.0)
        down = np.cross(a, [0, 1.0, 0])  # axis -x -> down = -z (ring-frame down rotates with the axis)
        c2 = c + drop * f * down
        out.append((M[:3, :3] @ c2 + M[:3, 3], M[:3, :3] @ a))
    return out

def plan_ring(M, r=0.015, arms=(1, 2), log=print, route=None):
    """IK + jac_follow + safe approach for the rim pinch route -> list of plans (arm, s, P, B)"""
    global MHELD
    MHELD = M; eko.OBST.pop("maze", None)
    rt = route or ring_route2(M); Ts = [rim_pose(M, c, a, r) for c, a in rt]
    q = list(map(float, eko.f.state()["q14"])); res = []
    for arm in arms:
        c5 = 5 + 7 * (arm - 1)
        sols = [x["q14"] for x in eko.f.ik({str(arm): Ts[0]}, q)[str(arm)] if x["free"] and x["q14"][c5] > 0.7]
        for s in sols[::3]:
            j = eko.jac_follow(arm, Ts[1:], s, null=0.3)
            if not j["ok"]: continue
            P = np.array([s] + j["path"]); oc = maze.obst_clear(P, arm=arm)
            if oc[1] < 0: continue
            B, info = approach_safe(Ts[0], s, arm, 0.06, 0.25, w=0.035)
            if B is None or info["obst"][0] < 0 or sum(info["wire"]): continue
            res.append(dict(arm=arm, s=s, P=P, B=B, Ts=Ts)); log("plan", arm, round(oc[1], 3), info)
            if len(res) >= 2: return res
    return res

def shift_route(route, M, d_tool, r=0.015):
    """translate every ring-route point by d_tool, given in the start rim-pose tool frame (measured ring offset)"""
    T0 = rim_pose(M, route[0][0], route[0][1], r); d = T0[:3, :3] @ np.asarray(d_tool, float)
    return [(c + d, a) for c, a in route]

def held_ring_poses(M, T_now, c_tool, route=None):
    """hand poses that carry the pinched ring along a ring route. c_tool = ring centre in the current tool frame.
    The route is translated so its first centre is the actual ring centre; the hand-ring offset is kept fixed."""
    route = route or ring_route2(M); c_now = T_now[:3, :3] @ np.asarray(c_tool, float) + T_now[:3, 3]
    d = c_now - route[0][0]; F0 = rim_pose(M, c_now, route[0][1], 0.0); O = np.linalg.inv(F0) @ T_now
    return [rim_pose(M, c + d, a, 0.0) @ O for c, a in route]
