"""The wooden board (22.5 cm square seat, 2 cm thick, rounded corners) from a wrist cloud: top plane + outline."""
import os
import time
import numpy as np
import rs


def measure(P, box=(0.22, 0.62, 0.30, 0.78), zmin=0.0, tol=0.004, seed=0):
    """Fit the board's top face in cloud P (N,3) inside box (x0,x1,y0,y1): RANSAC plane (|n_z|>0.8), then a
    min-area rectangle over angles (PCA axes are arbitrary for a square). Returns dict: n (unit normal, up),
    d (n·p = d), corners (4,2) xy of the bounding rectangle (rounded corners lie ~1 cm inside), top z at each
    corner, size, angle, n_pts. zmin 0.0 keeps a board lying flat (top ≈0.008; the table is ≈-0.012)."""
    x0, x1, y0, y1 = box
    Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > zmin)]
    rng = np.random.default_rng(seed); best = None
    for _ in range(400):
        s = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9: continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.8: continue
        k = int((np.abs((Q - s[0]) @ n) < tol).sum())
        if best is None or k > best[0]: best = (k, n if n[2] > 0 else -n, s[0])
    _, n, p0 = best; d = float(n @ p0); B = Q[np.abs(Q @ n - d) < tol]; xy = B[:, :2]; rect = None
    for th in np.radians(np.arange(0, 90, 0.5)):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); p = xy @ R
        lo, hi = np.percentile(p, 0.5, 0), np.percentile(p, 99.5, 0)
        if rect is None or np.prod(hi - lo) < rect[0]: rect = (np.prod(hi - lo), th, lo, hi, R)
    _, th, lo, hi, R = rect
    C = np.array([R @ np.array([u, v]) for u, v in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
    z = (d - C @ n[:2]) / n[2]
    return {"n": n, "d": d, "corners": C, "top_z": z, "size": hi - lo, "angle": float(np.degrees(th)), "n_pts": len(B)}


def top_z(b, xy):
    """Board top-face height at world xy."""
    return float((b["d"] - np.asarray(xy) @ b["n"][:2]) / b["n"][2])


def inserts(frame, rough, cam="wrist2", r_px=30, floor=0.0055, iters=2):
    """Refine insert (bore) positions in a saved grab() frame (overhead view, camera ~0.3-0.4 m up): each rough world
    xy (e.g. the outline rule centre + 0.644*(corner - centre), which can be ~1-2 cm off) is projected; the minimum of
    the blurred grey image within r_px (the bore is a small, very dark hole) plus a centroid of the near-minimum pixels
    around it gives the bore, intersected with the plane `floor` below the local board top (median cloud z 2-4 cm
    around it); repeated `iters` times. Pass None for an occupied insert (a standing leg hides it): it is completed as
    the 4th corner of the square (= sum of the two corners beside the middle one minus the middle one). CHECK the
    result: sides should be ~0.156 m and the diagonals ~0.221 m (an 18 px window once locked onto the wrong blob).
    Returns (4,3)."""
    import leg
    from scipy.ndimage import gaussian_filter
    rgb, d, meta, _ = rs.load_frame(frame); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
    gray = gaussian_filter(rgb.astype(float).sum(2) / 3, 1.5); vv, uu = np.mgrid[:gray.shape[0], :gray.shape[1]]; out = []
    for xy in rough:
        if xy is None: out.append(None); continue
        p = np.array([xy[0], xy[1], 0.0])
        for _ in range(iters):
            h = np.linalg.norm(P[:, :2] - p[:2], axis=1)
            top = np.median(P[(h > 0.02) & (h < 0.04) & (P[:, 2] > -0.005) & (P[:, 2] < 0.03), 2])
            u0, v0 = rs.project(cam, meta, np.array([[p[0], p[1], top - floor]]))[0]
            m = (uu - u0) ** 2 + (vv - v0) ** 2 < r_px ** 2; i = np.argmin(np.where(m, gray, np.inf))
            um, vm = uu.flat[i], vv.flat[i]; k = ((uu - um) ** 2 + (vv - vm) ** 2 < 25) & (gray < gray.flat[i] + 15)
            p = leg.pix2plane(cam, meta, np.array([[uu[k].mean(), vv[k].mean()]]), np.array([0, 0, 1.0]), top - floor)[0]
        out.append(p)
    miss = [i for i, p in enumerate(out) if p is None]
    if len(miss) == 1:
        H = [p for p in out if p is not None]
        mid = int(np.argmin([sum(np.linalg.norm(p - q) for q in H) for p in H]))
        out[miss[0]] = sum(p for i, p in enumerate(H) if i != mid) - H[mid]
    return np.array(out)


def square_fix(H, side=0.151, tol=0.003):
    """Repair ONE bad insert in a 4x2 list ordered around the square: the corner whose other three fit the square
    best (two sides `side`, diagonal side*sqrt2) is replaced by their parallelogram completion if it is off by
    > tol. Returns (array, replaced index or None)."""
    H = np.array(H, float)
    def fit(i):
        a, b, o = H[(i - 1) % 4], H[(i + 1) % 4], H[(i + 2) % 4]
        e = abs(np.linalg.norm(a - o) - side) + abs(np.linalg.norm(b - o) - side) + abs(np.linalg.norm(a - b) - side * 2 ** 0.5)
        return e, a + b - o
    i = min(range(4), key=lambda k: fit(k)[0])
    if np.linalg.norm(H[i] - fit(i)[1]) > tol:
        H[i] = fit(i)[1]
        return H, i
    return H, None


def press(arm, xy, depth=0.003, z0=0.10, z_fast=0.025, yaws=(0.0, np.pi / 2, -np.pi / 2, np.pi), speed=0.05, arm_clear=0.03,
          z_max=0.018, log=print):
    """Closed hand straight down onto the board top at xy (an insert socket gives some form closure; the 3.6 cm
    tips rest on the 3.5 cm rim, touch at TCP ~0.012-0.014), guarded touch, then press `depth` below the touch
    height (fin-ray tips ~3-4 N/mm: 3 mm ~ 9-12 N). Used to ANCHOR the board and as the first half of drag().
    *verified* An ANCHOR held while the OTHER arm moves must be shallow (depth ~0.001-0.0015): a 3 mm press tripped
    a cartesian_reflex on the pressing arm at the other arm's first move (three times); 1 mm never did.
    z0: hover height; at I1-like spots (~0.49 m from arm2's base) the yaw -pi/2 chain jumps at z 0.10, use 0.085.
    ON THE FRICTION MATS (2026-10) the board top is ~0.0295: pass z_fast ~0.045 and z_max ~0.036.
    Returns the pressing pose T0 (4x4)."""
    if (rs.grip(arm, 0.0) or 1) > 0.005: raise RuntimeError("hand not empty/closed")
    T = rs.state()["T"][arm].copy()
    if T[2, 3] < 0.12:          # left low by a previous press/slide (+5 cm lifts end ~0.06): hover refuses dips < 0.09
        T[2, 3] = 0.12
        if not rs._arrived(rs.line(arm, T, n=3, speed=0.03)): raise RuntimeError("lift before press")
    r = rs.hover(arm, xy[0], xy[1], z0, yaws=yaws, down_to=0.0, speed=speed, arm_clear=arm_clear)   # yaws: pick one that keeps the other arm clear
    if not r.get("ok"): raise RuntimeError(f"hover {r.get('why') or r.get('error')}")
    T0 = rs.state()["T"][arm].copy(); T0[2, 3] = z_fast
    if not (rs.line(arm, T0, n=4, speed=0.04).get("ok") or rs.line(arm, T0, n=6, speed=0.04, plan=True).get("ok")):
        raise RuntimeError("fast descent")   # plan=True: the plain line jumps IK branches at e.g. (0.73,0.43) yaw pi
    time.sleep(1.0)            # settle first: right after the fast descent the guarded baseline jumped (false touch 1 cm high)
    z, p, _ = rs.guarded_down(arm, -0.006, thresh=3.0, jump=1.5)
    T0[2, 3] = z - depth
    if not rs.line(arm, T0, n=2, speed=0.01).get("ok"): raise RuntimeError("press")
    fz = rs.force(arm)[0][2]
    log(f"touch z {z:.4f}, pressing at {z - depth:.4f}, fz {fz:+.1f}")
    if z > z_max: raise RuntimeError(f"touch at z {z:.4f} > z_max {z_max}: above the board top, false trip or obstacle")
    return T0


def slide(arm, T0, offsets, fmax=20.0, watch=None, log=print):
    """Slide the board by friction from the pressing pose T0 (from press()): ABSOLUTE line steps (from T0, so
    arrival errors don't ratchet) through the xy `offsets` (list of (dx, dy), ~<=2 cm apart). Stops when the push
    along the step direction exceeds fmax; always lifts >=5 cm (to z >= 0.12) at the end. Returns [(x, y, z, push, fz)]. Force
    readings carry a direction-dependent bias of a few N: judge the result by camera (board.inserts).
    *verified* (straight drags): ~9-12 N press carried the board ~fully (rotating it ~20 deg per 12 cm when pulled
    from one socket); ~1 N press moved it only ~80% of the hand travel. watch() -> str is logged after each step
    (e.g. the other arm's wrench)."""
    out, prev = [], np.zeros(2)
    try:
        for o in offsets:
            o = np.asarray(o, float); d = np.r_[o - prev, 0.0]; d /= max(np.linalg.norm(d), 1e-9); prev = o
            T = T0.copy(); T[:2, 3] += o
            r = rs.line(arm, T, n=2, speed=0.02)
            if not rs._arrived(r): log(f"line failed {r.get('why') or r.get('error')}"); break
            F = np.array(rs.force(arm)[0]); push, fz = float(F @ d), float(F[2])
            p = rs.state()["T"][arm][:3, 3]; out.append((*p.round(4), round(push, 2), round(fz, 2)))
            log(f"offset {np.round(o, 3)} push {push:+.2f} fz {fz:+.2f} tcp {p.round(4)}" + (f" | {watch()}" if watch else ""))
            if push > fmax: log("push limit"); break
    finally:
        T = rs.state()["T"][arm].copy(); T[2, 3] = max(T[2, 3] + 0.05, 0.12)
        rs.line(arm, T, n=3, speed=0.03)
    return out


def drag(arm, xy, d, dist, step=0.02, depth=0.003, z0=0.10, log=print, **kw):
    """press() at xy, then slide() `dist` metres along xy direction d in `step` increments."""
    d = np.asarray(d, float) / np.linalg.norm(d); n = int(np.ceil(dist / step - 1e-9))
    T0 = press(arm, xy, depth, z0=z0, log=log)
    return slide(arm, T0, [d * min((k + 1) * step, dist) for k in range(n)], log=log, **kw)


def turn(arm, xy, pivot, phis_deg, T0=None, depth=0.003, log=print, **kw):
    """Rotate the board about `pivot` (an insert holding a leg) with closed tips pressed in the socket at xy: slide
    along the circle through the angles phis_deg (relative to the start, keep consecutive ones <=5 deg apart).
    Positive = CCW seen from above = a leg standing in the pivot insert TIGHTENS (right-hand thread), so e.g.
    [-5,-10,-5,0,5,...] = back-turn then tighten. T0 = an existing pressing pose at xy (else press() first).
    Feasibility: dry-run with turn_map (only the DIAGONAL socket works; adjacent ones crowd the hands).
    UNTESTED on hardware."""
    p = np.asarray(pivot, float)[:2]; v = np.asarray(xy, float)[:2] - p
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    T0 = press(arm, xy, depth, log=log) if T0 is None else T0
    return slide(arm, T0, [rot(np.radians(a)) @ v - v for a in phis_deg], log=log, **kw)


INSERTS = os.path.join(rs.SNAP, "inserts_now.npy")


def track(arm=1, eye=(0.40, 0.18, 0.42), rough=None, name="board_track", hidden=(), r_px=15,
          sides=(0.148, 0.158), diags=(0.211, 0.223), **peek_kw):
    """STOOL recipe step 1 (no contact): wrist peek at the board from `eye`, refine the four inserts from `rough`
    (default: the last saved INSERTS, same order is kept; indices in `hidden` are completed from the other three,
    e.g. the one a held leg covers) and check they form the ~0.151-0.157 m square. r_px 30 locked onto the dark gap
    at the board edge; 15 worked. A leg held by the peeking arm always hangs into its own view (it hid an insert):
    with arm1 holding a leg, peek with arm2. Saves INSERTS
    only when the check passes. Returns (H (4,3) or None, ok, side lengths (or the failed goto result), diagonals)."""
    rough = np.load(INSERTS) if rough is None else np.asarray(rough)
    c = rough[:, :2].mean(0)
    r = rs.peek(arm, eye, (c[0], c[1], 0.02), name, send=False, **peek_kw)   # e.g. arm_clear, speed, max_joint
    if not r.get("ok"): return None, False, r, None
    fn = os.path.join(rs.SNAP, name + ".npz"); rs.grab(f"wrist{arm}", fn)
    H = inserts(fn, [None if i in hidden else p[:2] for i, p in enumerate(rough)], cam=f"wrist{arm}", r_px=r_px)
    o = np.argsort(np.arctan2(*(H[:, :2] - H[:, :2].mean(0)).T[::-1]))   # walk the square in angle order
    d = lambda i, j: float(np.linalg.norm(H[o[i], :2] - H[o[j], :2]))
    s = [d(i, (i + 1) % 4) for i in range(4)]; g = [d(0, 2), d(1, 3)]
    ok = all(sides[0] <= x <= sides[1] for x in s) and all(diags[0] <= x <= diags[1] for x in g)
    if ok: np.save(INSERTS, H[:, :2])   # same xy format as before
    return H, ok, s, g


def holes_from_pixels(frame, uv, cam="wrist2", z=0.004, order=None):
    """Inserts from HAND-PICKED hole pixels uv (3 or 4 (u, v) in the raw saved frame) when inserts()/track() fail
    (e.g. after a big board move, their seeds are stale): rays meet the socket-floor plane z. With 3 pixels the
    missing corner is completed (the picked middle one must be the corner adjacent to both others). Returns
    (H (4,2), side lengths, diagonals); check sides ~0.151, diagonals ~0.213 before saving to INSERTS."""
    from leg import pix2plane
    _, _, meta, _ = rs.load_frame(frame)
    W = pix2plane(cam, meta, np.asarray(uv, float), np.array([0, 0, 1.0]), z)[:, :2]
    if len(W) == 3: W = np.vstack([W, W[0] + W[2] - W[1]])
    s = [float(np.linalg.norm(W[i] - W[(i + 1) % 4])) for i in range(4)]
    g = [float(np.linalg.norm(W[0] - W[2])), float(np.linalg.norm(W[1] - W[3]))]
    return W, s, g


def turn_map(pivots, phis_deg, lever=0.2135, z1=0.165, z2=0.03, yaws1=(np.pi / 2, np.pi), gap_min=0.04, q_seed=None, log=print):
    """DRY-RUN map for 'turn the board, not the leg': arm1 holds a vertical leg at pivot insert p (TCP z1, straight
    down), arm2's closed tips press in the socket at p + lever*(cos phi, sin phi) (TCP z2). For each pivot and phi
    returns the best (arm gap m, arm2 margin rad) over arm1/arm2 yaws, or None when no IK / gap < gap_min. A board
    turn is feasible over a run of consecutive feasible phis (CCW = increasing phi = leg tightening). The IK model
    has no leg or board, so keep gap_min generous."""
    q0 = rs.state()["q"] if q_seed is None else np.asarray(q_seed, float); out = {}
    for p in pivots:
        g1s = [g for g in (rs.ik_near(1, rs.down(p[0], p[1], z1, y), q0) for y in yaws1) if g is not None]
        for ph in phis_deg:
            a = np.radians(ph); s = (p[0] + lever * np.cos(a), p[1] + lever * np.sin(a)); best = None
            for g1 in g1s:
                for y2 in (0.0, np.pi / 2, np.pi, -np.pi / 2):
                    g = rs.ik_near(2, rs.down(s[0], s[1], z2, y2), g1)
                    if g is None: continue
                    gap = float(min(rs.arm_gaps([g, g])))
                    if gap >= gap_min and (best is None or gap > best[0]): best = (round(gap, 3), round(float(rs.margin(g, 2)), 2))
            out[(tuple(np.round(p, 3)), ph)] = best
        log("pivot", np.round(p, 3).tolist(), "".join("#" if out[(tuple(np.round(p, 3)), ph)] else "." for ph in phis_deg))
    return out

def edge_push(arm, mid, n, dist, out=0.05, z=0.002, step=0.01, fmax=25.0, max_joint=2.0, broad=False, log=print):
    """Translate the board (even with legs on: a friction drag() slid over the 4-leg stool) by pushing its edge sideways:
    closed hand beside the edge midpoint `mid` (xy) `out` m outside along the outward edge normal n, thin finger face
    (tool x) toward the board, tip at z; guarded approach along -n to the edge, then slide() `dist` m along -n.
    Ends 2 cm back off the edge and lifted to z 0.15. Returns slide()'s rows. broad=True: push with the BROAD finger
    face (closing axis along n), so the ~20 cm wide hand body lies along n, not along the edge (legs standing near the
    edge ends). On the friction mats the board face spans z 0.011-0.031: use z ~0.02."""
    n3 = np.r_[np.asarray(n, float) / np.linalg.norm(n), 0.0]; zt = np.array([0.0, 0.0, -1.0])
    def hover(x):   # the closed hand is symmetric: either thin finger face (tool x = -n or +n) can push
        T = np.eye(4); T[:3, :3] = np.stack([x, np.cross(zt, x), zt], 1)
        if broad: T[:3, :2] = np.stack([np.cross(x, zt), x], 1)   # tool y (closing axis) along n
        T[:3, 3] = np.r_[np.asarray(mid, float) + out * n3[:2], 0.10]; return T, rs.goto(arm, T, max_joint=max_joint, zmin=0.08, dry=True)
    T, d = min((hover(s * n3) for s in (-1, 1)), key=lambda h: h[1]["swing"] if h[1]["ok"] else 9.0)
    if not d["ok"]: raise RuntimeError("hover beside the edge: " + str(d.get("why")))
    if (rs.grip(arm, 0.0) or 1) > 0.005: raise RuntimeError("hand not empty/closed")
    if not rs._arrived(rs.goto(arm, T, max_joint=max_joint, zmin=0.08, speed=0.04)): raise RuntimeError("hover beside the edge")
    T[2, 3] = z
    try:
        if not (rs._arrived(rs.line(arm, T, n=5, speed=0.02)) or rs._arrived(rs.line(arm, T, n=5, speed=0.02, plan=True))):
            raise RuntimeError("descent beside the edge")
        s, p, _ = rs.guarded(arm, -n3, out, step=0.002, thresh=1.5, jump=1.0, log=log)   # *verified* the 4-leg stool slides at ~2.5 N: a 4 N threshold never trips; log("edge contact after", s, "p", p)
        if p is None: raise RuntimeError("no edge contact (board not where measured)")
    except Exception:
        T = rs.state()["T"][arm].copy(); T[2, 3] = 0.12; rs.line(arm, T, n=3, speed=0.03); raise
    T0 = rs.state()["T"][arm].copy()
    rows = slide(arm, T0, [-n3[:2] * min((k + 1) * step, dist) for k in range(int(np.ceil(dist / step - 1e-9)))], fmax=fmax, log=log)
    T = rs.state()["T"][arm].copy(); T[:3, 3] += 0.02 * n3   # back off, then lift by goto (a straight line lift hit an IK jump)
    if rs._arrived(rs.line(arm, T, n=2, speed=0.02)): T[2, 3] = 0.15; rs.goto(arm, T, max_joint=1.0, zmin=-0.01, speed=0.05)
    return rows


def fit_flat(npz, cam, box=(0.0, 0.9, 0.0, 0.8), zmin=0.008, half=0.0755):
    """Board lying flat (inserts up) in a saved overhead wrist frame: WOOD-COLOURED points (HSV hue 8-30, S>60,
    V>120; the black mat and the plane-only fit got mixed up) -> measure() -> dict(c, yaw, top, inserts (4,2)
    = c +- half along both board axes, corners). Inserts are estimates (+-5 mm): refine with inserts()/track()."""
    import cv2
    rgb, d, meta, _ = rs.load_frame(npz); P, C = rs.wrist_cloud(cam, rgb, d, meta)
    hsv = cv2.cvtColor(C.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    k = np.isfinite(P).all(1) & (hsv[:, 0] > 8) & (hsv[:, 0] < 30) & (hsv[:, 1] > 60) & (hsv[:, 2] > 120)
    Q = P[k & (P[:, 2] > zmin)]                      # the board = the wood blob closest to 22.5 cm square in area
    from scipy import ndimage
    g = 0.005; ij = np.floor(Q[:, :2] / g).astype(int); ij -= ij.min(0); occ = np.zeros(ij.max(0) + 1, bool)
    occ[ij[:, 0], ij[:, 1]] = True; lab, n = ndimage.label(ndimage.binary_closing(occ, iterations=2))
    areas = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)) * g * g
    best = 1 + int(np.argmin(np.abs(areas - 0.0506))); Q = Q[lab[ij[:, 0], ij[:, 1]] == best]
    b = measure(Q, box=box, zmin=zmin); c = b["corners"].mean(0)
    e = b["corners"][1] - b["corners"][0]; yaw = float(np.arctan2(e[1], e[0]))
    u1 = np.array([np.cos(yaw), np.sin(yaw)]); u2 = np.array([-u1[1], u1[0]])
    ins = np.array([c + half * (s1 * u1 + s2 * u2) for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return dict(c=c, yaw=yaw, top=float(np.median(b["top_z"])), size=b["size"], inserts=ins, corners=b["corners"], n=b["n"])


def push_pose(xy, z, d, tilt_deg=45.0, roll=np.pi):
    """Closed-hand push pose: tool z = horizontal push direction d tilted tilt_deg DOWN (hand body rises away from the
    pushed object, clear of legs standing near the edge), closing axis horizontal (roll rotates it about tool z), TCP at (xy, z)."""
    d = np.r_[np.asarray(d, float) / np.linalg.norm(d), 0.0]; t = np.radians(tilt_deg)
    zt = np.cos(t) * d + np.sin(t) * np.array([0, 0, -1.0]); zt /= np.linalg.norm(zt)
    yt = np.cross(zt, [0, 0, 1.0]); yt /= np.linalg.norm(yt); xt = np.cross(yt, zt)
    yt = np.cos(roll) * yt + np.sin(roll) * xt; xt = np.cross(yt, zt)
    T = np.eye(4); T[:3, :3] = np.stack([xt, yt, zt], 1); T[:3, 3] = np.r_[xy, z]; return T


def tilt_push(arm, start_xy, d, dist, z=0.022, tilt_deg=45.0, roll=np.pi, approach=0.08, step=0.01, fmax=20.0, hover_z=0.15, pre_z=None, hold=False, log=print):
    """Slide a flat object (the upside-down stool's BOARD) by its edge with tilted closed fingertips: hover above
    start_xy (outside the edge), descend to z, guarded approach along d up to `approach`, then slide() `dist` along d.
    Backs off 2 cm and lifts to z 0.15. *verified* tilt 75 roll -pi/2 slides the board at ~6 N; tilt 45 pressed it
    into the mat (17 N, cartesian reflex, 1 cm). pre_z: re-orient high first. hold=True: stop at
    first contact and STAY there (a chock), no slide / back-off; returns []. *verified* plan: arm2 tilt 45 roll pi along (-0.96,-0.27) from (0.585,0.47)."""
    d2 = np.asarray(d, float) / np.linalg.norm(d); d3 = np.r_[d2, 0.0]
    if (rs.grip(arm, 0.0) or 1) > 0.005: raise RuntimeError("hand not empty/closed")
    Th = push_pose(start_xy, hover_z, d2, tilt_deg, roll)   # arm1 near its base: no IK at 0.15 for tilt 75, use 0.08
    poses = [push_pose(start_xy, zz, d2, tilt_deg, roll) for zz in np.arange(hover_z, z, -0.02)]   # descent ...
    poses += [push_pose(np.asarray(start_xy) + s * d2, z, d2, tilt_deg, roll) for s in np.arange(0, approach + dist + 1e-9, 0.02)]
    path = rs.plan_poses(arm, poses, q0="any")   # ... and push in ONE branch: a nearest-IK hover can't descend
    if path is None: raise RuntimeError("no push chain")
    if pre_z is not None:   # big wrist re-orientation (q7 ~2 rad) done high above first; the direct hover goto is refused
        if not rs._arrived(rs.goto(arm, push_pose(start_xy, pre_z, d2, tilt_deg, roll), max_joint=2.6, zmin=0.15, speed=0.05)): raise RuntimeError("pre-hover")
    if not rs._arrived(rs.goto(arm, Th, g=path[0], max_joint=2.6, zmin=0.08, speed=0.05)): raise RuntimeError("hover")
    T = Th.copy(); T[2, 3] = z
    if not (rs._arrived(rs.line(arm, T, n=5, speed=0.02)) or rs._arrived(rs.line(arm, T, n=5, speed=0.02, plan=True))):
        raise RuntimeError("descent")
    p = None
    try:
        if approach > 0:   # approach=0: no guard (light objects such as the cardboard box slide below the threshold)
            s, p, _ = rs.guarded(arm, d3, approach, step=0.002, thresh=2.0, jump=1.0, log=log)
            log(f"contact after {s} at {p}")
            if p is None: raise RuntimeError("no edge contact")
        if hold: return []
        T0 = rs.state()["T"][arm].copy()
        n = int(np.ceil(dist / step - 1e-9))
        return slide(arm, T0, [d2 * min((k + 1) * step, dist) for k in range(n)], fmax=fmax, log=log)
    finally:
        if hold and approach > 0 and p is not None: return []   # chock: stay in contact
        T = rs.state()["T"][arm].copy(); T[:3, 3] -= 0.02 * d3
        rs.line(arm, T, n=2, speed=0.02); T[2, 3] = 0.15; rs.goto(arm, T, max_joint=1.0, zmin=-0.01, speed=0.05)


def edge_entry(c, yaw_deg, d, lat=0.0, half=0.1125):
    """Where a push along d enters the square board (centre c, yaw): the point on its boundary hit by the line
    through c + lat * (d rotated +90 deg) running along d. lat 0 = line of action through the centre (pure slide);
    lat > 0 (push point left of the centre line, seen along d) turns the board CW, lat < 0 CCW."""
    d = np.asarray(d, float) / np.linalg.norm(d); p = np.asarray(c, float) + lat * np.array([-d[1], d[0]])
    t = np.radians(yaw_deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q, e = R.T @ (p - c), R.T @ d   # board frame
    lam = min((s * half - q[i]) / e[i] for i in (0, 1) for s in (-1, 1) if abs(e[i]) > 1e-9 and (s * half - q[i]) / e[i] < 0 and np.all(np.abs(q + (s * half - q[i]) / e[i] * e) <= half + 1e-9))
    return p + lam * d
