"""Held-INVERTED wire maze tools (arm1 edge-pinches the plate upside down; see SEMANTIC_MEMORY 'Wire maze').
Wire model = 126 stations (0 post A at the plate, ~20 bend 1, 40-48 leg 1, 55-62 U apex, 66-84 leg 2, 95-110 bend 3,
110-125 free end, 125 = tip) stored in maze_inv_wire.npz as W (world) + T (arm1 tip when W was fitted); it rides
with arm1's tip.  wire_now() -> current world model, refit() ICP to wrist2 grey, ring_st() -> station of the red ring,
tilt()/run_poses() move arm1 (jac_follow + q6>=0.65 + gate + maze.obst_clear), fork_pose()/wire_hand_hits() plan
an arm2 fork straddling the wire."""
import eko, numpy as np, maze
from scipy.spatial import cKDTree
F = "/workspace/maze_inv_wire.npz"
def rotw(ax, deg):
    ax = np.asarray(ax, float); ax /= np.linalg.norm(ax); a = np.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def run_poses(S, speed=0.08, force=False, stop=25, go=True):
    """arm1 through poses S; refuses on IK/limit, q6<0.65 (latches tracking), gate, obst (unless force)."""
    eko.OBST.pop("maze", None); q = list(map(float, eko.f.state()["q14"]))
    r = eko.jac_follow(1, S, q, null=0.3)
    if not r["ok"]: return dict(ok=False, why=r.get("why"))
    Pp = np.array(r["path"])
    if Pp[:, 5].min() < 0.65: return dict(ok=False, why="q6")
    if not all(x["free"] for x in eko.f.check(q14s=Pp.tolist())["results"]): return dict(ok=False, why="gate")
    oc = maze.obst_clear(Pp, arm=1)
    if not oc[0] and not force: return dict(ok=False, why=("obst", oc))
    if not go: return dict(ok=True, path=Pp, obst=oc)
    m = eko.f.move(path=Pp.tolist(), speed=speed, stop_force=stop); s = maze.st(1)
    return dict(ok=bool(m.get("ok")) and not s["fault"], w=s["w"], fault=s["fault"])
def tilt(ax, deg, step=2.0, speed=0.08, piv=None, force=False, go=True, T=None):
    """rotate arm1's tip (and the held maze) by deg about world axis ax through piv (default: the TCP)."""
    T = np.array(eko.f.state()["tips"]["1"]) if T is None else np.asarray(T); piv = T[:3, 3] if piv is None else np.asarray(piv); S = []
    n = max(1, int(abs(deg) / step))
    for k in range(1, n + 1):
        R = rotw(ax, deg * k / n); M = np.eye(4); M[:3, :3] = R @ T[:3, :3]; M[:3, 3] = piv + R @ (T[:3, 3] - piv); S.append(M)
    return run_poses(S, speed, force, go=go)
def shake(ax, amp=6, n=3, speed=0.3):
    for k in range(n):
        a = tilt(ax, -amp, step=3, speed=speed); b = tilt(ax, amp, step=3, speed=speed)
        if not (a["ok"] and b["ok"]): return a, b
    return a, b
def wire_now():
    d = np.load(F); M = np.array(eko.f.state()["tips"]["1"]) @ np.linalg.inv(d["T"])
    return (M[:3, :3] @ d["W"].T).T + M[:3, 3]
def _grey(P, C): C = np.asarray(C).astype(int); return P[(np.ptp(C, 1) < 25) & (C.min(1) > 90) & (C.max(1) < 200)]
def refit(iters=30):
    """ICP of the model to wrist2 grey points within 4 cm (arm2 must look at the wire). -> (n, median err, max shift)"""
    W = wire_now(); P, C = eko.cloud("wrist2"); G = _grey(P, C); G = G[cKDTree(W).query(G)[0] < 0.04]; Wc = W.copy()
    for it in range(iters):
        d, i = cKDTree(Wc).query(G); keep = d < np.percentile(d, 80); a = Wc[i[keep]]; b = G[keep]; ca, cb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ca).T @ (b - cb)); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
        Wc = (R @ (Wc - ca).T).T + cb
    np.savez(F, W=Wc, T=np.array(eko.f.state()["tips"]["1"]))
    return len(G), float(np.median(cKDTree(Wc).query(G)[0])), float(np.abs(Wc - W).max())
def ring_st(W=None):
    """(median station of red points within 3.5 cm of the wire, count) from wrist2."""
    W = wire_now() if W is None else W; kd = cKDTree(W); P, C = eko.cloud("wrist2"); C = np.asarray(C).astype(int)
    R = P[(C[:, 0] > 120) & (C[:, 1] < 70) & (C[:, 2] < 70) & (kd.query(P)[0] < 0.035)]
    return (None, len(R)) if len(R) < 20 else (int(np.median(kd.query(R)[1])), len(R))
def fork_pose(W, s, back=0.0, zr=(-0.8, -0.3, -0.5)):
    """arm2 fork on station s: tool x = wire tangent, tool z = zr made perpendicular to it, fingers either side."""
    d = W[min(s + 2, len(W) - 1)] - W[max(s - 2, 0)]; d /= np.linalg.norm(d)
    z = np.array(zr, float); z -= z.dot(d) * d; z /= np.linalg.norm(z)
    T = np.eye(4); T[:3, 0] = d; T[:3, 1] = np.cross(z, d); T[:3, 2] = z; T[:3, 3] = W[s] + z * (0.006 - back); return T
def wire_hand_hits(Q, W, w, arm=2):
    """per config: (finger, body) hits of the dense model wire in eko.hand_pts_hits."""
    Wd = np.concatenate([np.linspace(W[i], W[i + 1], 4, endpoint=False) for i in range(len(W) - 1)])
    Ts = np.asarray(eko.f.fk(q14s=[list(q) for q in Q])["tips"][str(arm)])
    return [tuple(int(np.sum(h)) for h in eko.hand_pts_hits(T, Wd, w=w)) for T in Ts]

def _ext_masks():
    P, C = eko.ext_scene(); C = np.asarray(C); C = (C * 255 if C.max() <= 1 else C).astype(int)
    grey = (np.ptp(C, 1) < 25) & (C.min(1) > 90) & (C.max(1) < 200); red = (C[:, 0] > 120) & (C[:, 1] < 70) & (C[:, 2] < 70)
    return P, grey, red
def refit_ext(iters=15, rad=0.03):
    """ICP of the model to EXT grey points within rad of it (no arm2 needed; ext sees the hanging wire).
    For a big re-seat (maze pivoted in the pads) seed the model first (see SEMANTIC 'Wire maze'). Saves the npz."""
    W = wire_now(); P, g, _ = _ext_masks(); G = P[g]; G = G[cKDTree(W).query(G)[0] < rad]; kd = cKDTree(G); Wc = W.copy()
    for it in range(iters):
        _, im = kd.query(Wc); a, b = Wc, G[im]; ca, cb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ca).T @ (b - cb)); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
        Wc = (R @ (Wc - ca).T).T + cb
    np.savez(F, W=Wc, T=np.array(eko.f.state()["tips"]["1"]))
    d = kd.query(Wc)[0]; return len(G), float(np.median(d)), float(np.abs(Wc - W).max())
def _icp(W, G, iters=15):
    kd = cKDTree(G); Wc = W.copy()
    for it in range(iters):
        _, im = kd.query(Wc); a, b = Wc, G[im]; ca, cb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ca).T @ (b - cb)); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
        Wc = (R @ (Wc - ca).T).T + cb
    return Wc, float(np.median(kd.query(Wc)[0]))  # model->data (robust to extra grey clutter)
def refit_global(rad=0.12, degs=(0, 20, 40), save=True):
    """multi-seed ICP of the model to ext grey points within rad of its centroid: seeds = the current model rotated
    by degs about 3 axes (for slips in the pads / reflex jolts). -> (best median err, n pts). Saves if err < 5 mm."""
    W = wire_now(); c = W.mean(0); P, g, _ = _ext_masks(); G = P[g & (np.linalg.norm(P - c, axis=1) < rad)]
    white = None; best = (9, None)
    for ax in np.eye(3):
        for d in degs:
            for sg in (1, -1):
                Ws = (rotw(ax, sg * d) @ (W - c).T).T + c; Wc, e = _icp(Ws, G)
                if e < best[0]: best = (e, Wc)
    if save and best[0] < 0.005: np.savez(F, W=best[1], T=np.array(eko.f.state()["tips"]["1"]))
    return best[0], len(G)
def ring_ext(W=None):
    """(median station, count, red centroid) of ext red points within 3.5 cm of the wire."""
    W = wire_now() if W is None else W; kd = cKDTree(W); P, _, red = _ext_masks(); R = P[red]; d, i = kd.query(R); k = d < 0.035
    return (None, int(k.sum()), None) if k.sum() < 15 else (int(np.median(i[k])), int(k.sum()), R[k].mean(0))
def slopes(W, a, b):
    dl = np.linalg.norm(np.diff(W, axis=0), axis=1); return (np.diff(W[:, 2]) / np.maximum(dl, 1e-6))[a:b]
def best_tilt(s, win=12, pen=0.004, maxdeg=60, W=None, piv=None):
    """world tilt (axis az, deg) about piv (arm1 TCP) making stations s..s+win steepest-downhill, penalising deg.
    -> sorted list of (score, max slope, az, deg)."""
    W = wire_now() if W is None else W; piv = np.array(eko.f.state()["tips"]["1"])[:3, 3] if piv is None else piv; out = []
    for az in range(0, 360, 15):
        ax = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0])
        for deg in range(0, maxdeg + 1, 5):
            Wr = (rotw(ax, deg) @ (W - piv).T).T + piv; m = float(slopes(Wr, s, min(s + win, len(W) - 1)).max())
            out.append((m + pen * deg, m, az, deg))
    return sorted(out)


# ---- orientation planning for held maze: gravity targets in the maze (tip) frame ----
def wire_local(W=None):
    T = np.array(eko.f.state()["tips"]["1"]); W = wire_now() if W is None else W
    return (np.linalg.inv(T) @ np.c_[W, np.ones(len(W))].T)[:3].T

def g_best(Wl, a, b, centre=(45, 75), n=20000):
    """best tip-frame gravity dir for stations a..b: max of min(along-wire, outward-from-bend-centre)."""
    tg = np.gradient(Wl, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; c = (Wl[centre[0]] + Wl[centre[1]]) / 2
    G = np.random.default_rng(0).normal(size=(n, 3)); G /= np.linalg.norm(G, axis=1)[:, None]
    D = []
    for s in range(a, b):
        d = c - Wl[s]; d -= d @ tg[s] * tg[s]; D.append(d / np.linalg.norm(d))
    m = np.minimum(np.min(G @ tg[a:b].T, 1), np.min(-(G @ np.array(D).T), 1)); i = m.argmax()
    return G[i], m[i]

def _rot_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)

def orient_search(g, Wl, pos, psis=range(-180, 180, 20), zmin=0.33, q=None, per_branch=False):
    """arm1 IK for tip orientations with tip-frame gravity g (yaw psi free) at positions pos.
    returns list sorted by joint distance: (dist, psi, p, q7, Tn)."""
    s = eko.f.state(); T = np.array(s["tips"]["1"]); q = np.array(s["q14"]) if q is None else np.asarray(q)
    R0 = T[:3, :3] @ _rot_to(T[:3, :3].T @ [0, 0, -1], g).T; out = []
    for psi in psis:
        R = rotw((0, 0, 1), psi) @ R0
        for p in pos:
            Tn = np.eye(4); Tn[:3, :3] = R; Tn[:3, 3] = p
            if (Tn @ np.c_[Wl, np.ones(len(Wl))].T)[2].min() < zmin: continue
            r = eko.f.ik({"1": Tn}, q.tolist())["1"]
            ok = [x for x in r if x["free"] and x["q14"][5] > 0.75 and abs(x["q14"][4]) < 2.5]
            groups = {}
            for x in ok: groups.setdefault(str(x.get("branch")) if per_branch else 0, []).append(x)
            for grp in groups.values():
                b = min(grp, key=lambda x: np.linalg.norm(np.array(x["q14"][:7]) - q[:7]))
                out.append((float(np.linalg.norm(np.array(b["q14"][:7]) - q[:7])), psi, tuple(p), np.array(b["q14"]), Tn))
    return sorted(out, key=lambda x: x[0])


def g_pose(g, psi, p, Tref):
    """tip pose with tip-frame gravity g, extra world yaw psi (deg), position p; relative to reference tip pose Tref."""
    R = rotw((0, 0, 1), psi) @ Tref[:3, :3] @ _rot_to(Tref[:3, :3].T @ [0, 0, -1], g).T
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M

def g_chain(keys, Tref, step=3.0):
    """keys: [(g, psi, p)...]; returns interpolated pose list (gravity slerp, linear psi/p)."""
    S = []
    for (g0, s0, p0), (g1, s1, p1) in zip(keys[:-1], keys[1:]):
        g0 = np.asarray(g0) / np.linalg.norm(g0); g1 = np.asarray(g1) / np.linalg.norm(g1)
        ang = np.degrees(np.arccos(np.clip(g0 @ g1, -1, 1))); n = max(1, int(max(ang, abs(s1 - s0), 100 * np.linalg.norm(np.subtract(p1, p0))) / step))
        for k in range(1, n + 1):
            u = k / n; g = g0 * (1 - u) + g1 * u; S.append(g_pose(g, s0 + (s1 - s0) * u, np.add(p0, np.subtract(p1, p0) * u), Tref))
    return S


def ring_metric(Wl, a, b, centre=(45, 75)):
    """-> fn(g) = (min along-wire, min outward) over stations a..b for tip-frame gravity g."""
    tg = np.gradient(Wl, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; c = (Wl[centre[0]] + Wl[centre[1]]) / 2; D = []
    for s in range(a, b):
        d = c - Wl[s]; d -= d @ tg[s] * tg[s]; D.append(d / np.linalg.norm(d))
    D = np.array(D); A = tg[a:b]
    return lambda g: (float((A @ g).min()), float((-(D @ g)).min()))

def qlink(qa, qb, Wl, a, b, n=15, amin=0.05, omin=-0.15, zmin=0.33):
    """joint-interp qa->qb for arm1 (maze held): ok if gate-free, q6>0.7, maze above zmin, ring metric holds."""
    Qs = [qa + (qb - qa) * u for u in np.linspace(0, 1, n)]
    if min(x[5] for x in Qs) < 0.7: return False, "q6"
    Ts = np.asarray(eko.f.fk(q14s=[x.tolist() for x in Qs])["tips"]["1"]); fm = ring_metric(Wl, a, b)
    for T in Ts:
        al, ou = fm(T[:3, :3].T @ [0, 0, -1])
        if al < amin or (b <= 72 and ou < omin): return False, ("ring", round(al, 2), round(ou, 2))
        if (T @ np.c_[Wl, np.ones(len(Wl))].T)[2].min() < zmin: return False, "z"
    if not all(x["free"] for x in eko.f.check(q14s=[x.tolist() for x in Qs])["results"]): return False, "gate"
    oc = maze.obst_clear(np.array(Qs), arm=1)
    return (True, Qs) if oc[0] else (False, "obst")


def plan_layers(C, wins, q0, Wl, beam=5, near=10, amin=-0.1, omin=-0.3, log=print):
    """beam search through candidate layers C[i] (orient_search outputs) linking by qlink over station window wins[i]."""
    layer = [(0.0, [np.asarray(q0)], [])]
    for i, (Ci, w) in enumerate(zip(C, wins)):
        new = []; whys = {}
        for cost, qs, lab in layer:
            qa = qs[-1]
            for c in sorted(Ci, key=lambda c: np.linalg.norm(c[3][:7] - qa[:7]))[:near]:
                ok, why = qlink(qa, c[3], Wl, *w, omin=omin, amin=amin)
                if ok: new.append((cost + np.linalg.norm(c[3][:7] - qa[:7]), qs + [c[3]], lab + [(c[1], c[2])]))
                else: k = str(why)[:10]; whys[k] = whys.get(k, 0) + 1
        new.sort(key=lambda x: x[0]); layer = new[:beam]
        log(i, len(new), [round(float(x[0]), 2) for x in layer], whys)
        if not layer: return None
    return layer


def ring_sim(Wl, gs, s, mu=0.15):
    """crude quasi-static ring slide along tip-frame wire Wl for a sequence of tip-frame gravities gs; returns station trace."""
    tg = np.gradient(Wl, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; tr = []
    for g in gs:
        for _ in range(len(Wl)):
            a = tg[int(s)] @ g
            if a > mu and s < len(Wl) - 1: s += 1
            elif a < -mu and s > 0: s -= 1
            else: break
        tr.append(s)
    return tr

def q_gravs(Qs, arm=1):
    Ts = np.asarray(eko.f.fk(q14s=[list(map(float, q)) for q in Qs])["tips"][str(arm)]); return [T[:3, :3].T @ [0, 0, -1] for T in Ts]
