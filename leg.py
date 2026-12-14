"""Stool legs: the four ~22 cm x 3 cm wooden dowels with a threaded stud at one end, screwed into the square seat's
four threaded inserts (see SEMANTIC 'STOOL'). Pieces: find the dowels (ridges of a wrist cloud), roll a held dowel so the
stud hangs down (Rx about world x), hole detection on the seat. Motion sequences are slow: run them inside rs.bg."""
import time
import numpy as np
from scipy.signal import find_peaks
import rs


def Rx(a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4); R[1:3, 1:3] = [[c, -s], [s, c]]; return R


def rolled(x, y, z, yaw=np.pi, a=np.pi / 2):
    """A down(yaw) grasp of a dowel lying along world y, rolled by a about world x: a=+pi/2 turns its -y end DOWN
    (hand then points +y). Position (x, y, z) = TCP."""
    T = Rx(a) @ rs.down(0, 0, 0, yaw); T[:3, 3] = (x, y, z); return T


def stud_down(R, stud, xyz, phi=0.0):
    """Tool pose that turns a held dowel stud-DOWN: R = current tool rotation (3x3), stud = world unit vector from the
    grasp toward the stud end (any tilt: a half-finished roll after a reflex is fine); rotates the stud onto -z by the
    smallest rotation, then phi about the vertical (the leg stays vertical, only the hand's heading changes).
    Position xyz = TCP. (It used to assume a horizontal stud and always add 90 deg: no IK when resuming a roll.)"""
    from scipy.spatial.transform import Rotation as Rot
    s = np.asarray(stud, float); s /= np.linalg.norm(s)
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(phi * np.array([0, 0, 1.0])).as_matrix() @ rot_between(s, np.array([0, 0, -1.0])) @ R
    T[:3, 3] = xyz; return T

def roll_plan(arm, poses, zmin=0.2, n=21):
    """Rank candidate targets `poses` (list of 4x4) for ONE checked joint-space goto from the current q: per pose the
    min-swing IK solution, scored by swing; returns [(swing, lowest TCP z on the path, arm_arm, fold, margin, g, i)]
    sorted by swing, keeping only paths that stay above zmin, >=3 cm from the other arm and above the fold bar."""
    q = rs.state()["q"]; out = []
    for i, T in enumerate(poses):
        S = rs.f.ik({str(arm): rs._shift(np.asarray(T), -rs.ARM_OFFSET[arm]).tolist()}, q.tolist(), n_theta=121)[str(arm)]
        G = [np.array(s["q14"]) for s in S if s.get("free") and rs.in_limits(np.array(s["q14"]), arm)]
        if not G: continue
        g = min(G, key=lambda g: np.abs(g - q)[rs.SL[arm]].max())
        qs = [((1 - a) * q + a * g).tolist() for a in np.linspace(0, 1, n)]
        zl = np.array(rs.f.fk(q14s=qs)["tips"][str(arm)])[:, 2, 3].min()
        c = rs.f.check(q14s=qs); aa = min(r["min_m"]["arm_arm"] for r in c["results"])
        fo = min(r["fold_m"][str(arm)] for r in c["results"])
        if zl >= zmin and aa >= 0.03 and fo >= c["fold_bar_m"]:
            out.append((float(np.abs(g - q)[rs.SL[arm]].max()), float(zl), aa, fo, rs.margin(g, arm), g, i))
    return sorted(out, key=lambda c: c[0])


def pix2plane(cam, meta, uv, n, d):
    """World points where the camera rays through pixels uv (N,2) meet the plane n·p = d."""
    Pm = np.array(meta["pose"]); K = meta["intrinsics"]; R = np.stack([Pm[:3, 1], -Pm[:3, 0], Pm[:3, 2]], 1)
    o = rs._cam_off(cam, Pm) + R @ np.array([0, 0, rs.OPT_DZ]); uv = np.atleast_2d(uv)
    r = (R @ np.stack([(uv[:, 0] - K["cx"]) / K["fx"], (uv[:, 1] - K["cy"]) / K["fy"], np.ones(len(uv))])).T
    return o + ((d - o @ n) / (r @ n))[:, None] * r


Q7_LO, Q7_HI = -2.85, 2.85   # joint 7 stroke range (FR3 limit ±3.016)


def set_q7(arm, q7, speed=0.08):
    """Joint move of joint 7 only (rotates the tool about tool z in place: the TCP lies on the J7 axis)."""
    q = rs.state()["q"]; g = rs.commanded(q, arm); g[rs.SL[arm].start + 6] = q7
    return rs._move([q, g], speed=speed)


def stroke(arm, dq7, speed=0.06, log=print):
    """Twist the held part by dq7 rad about tool z (q7 increasing = clockwise seen from above with the tool pointing
    down = tightening a right-hand thread). Logs the settled wrench (mz = torque about z at the TCP, fz) before and
    after. Returns (move result, wrench before, wrench after)."""
    W0, q = rs.wrench(arm); g = rs.commanded(q, arm); j = rs.SL[arm].start + 6   # no sag ratchet
    g[j] = float(np.clip(g[j] + dq7, Q7_LO, Q7_HI))
    r = rs._move([q, g], speed=speed); W1, _ = rs.wrench(arm)
    log(f"stroke dq7 {g[j] - q[j]:+.2f} ok {r.get('ok')} fz {W0[5]:+.1f}->{W1[5]:+.1f} mz {W0[2]:+.3f}->{W1[2]:+.3f}")
    return r, W0, W1


def regrip(arm, q7, dz=0.0, width=0.05, force=20.0, lift=0.0, log=print):
    """Open to `width`, swing joint 7 back to q7 (optionally shift the TCP by dz first, e.g. to follow a thread down),
    close at `force`. lift > 0: rise by lift before the swing and come back down after it, so the fingers never
    drag a barely threaded leg (*mistake* swinging q7 in place knocked a fresh catch out). Returns the jaw width
    after closing (fin-ray on a 3 cm dowel reads ~0.003-0.004; a centred deep grasp ~0.018)."""
    rs.grip(arm, width, 10)
    for h, tag in ((dz, "shift"), (lift, "lift")):
        if not h: continue
        T = rs.state()["T"][arm].copy(); T[2, 3] += h
        r = rs.line(arm, T, n=max(1, int(abs(h) / 0.03)), speed=0.03)
        if not rs._arrived(r): raise RuntimeError(f"regrip {tag}: {r.get('why')}")
    r = set_q7(arm, q7)
    if not rs._arrived(r): raise RuntimeError(f"regrip q7: {r.get('why')}")
    if lift:
        T = rs.state()["T"][arm].copy(); T[2, 3] -= lift
        r = rs.line(arm, T, n=max(1, int(lift / 0.03)), speed=0.03)
        if not rs._arrived(r): raise RuntimeError(f"regrip descend: {r.get('why')}")
    w = rs.grip(arm, 0.0, force); log("regrip width", w); return w


def rot_between(u, v, frac=1.0):
    """Rotation matrix turning unit direction u toward v (by frac of the angle, about u x v)."""
    u = np.asarray(u, float) / np.linalg.norm(u); v = np.asarray(v, float) / np.linalg.norm(v)
    k = np.cross(u, v); s = np.linalg.norm(k)
    if s < 1e-9: return np.eye(3)
    k /= s; th = frac * np.arctan2(s, u @ v); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K




def bore_axis(insert, centre, deg=8.5):
    """Unit axis (up) of an ANGLED stool insert: tilted `deg` outward along centre -> insert (unverified angle)."""
    d = np.asarray(insert, float)[:2] - np.asarray(centre, float)[:2]; d /= np.linalg.norm(d); t = np.radians(deg)
    return np.array([d[0] * np.sin(t), d[1] * np.sin(t), np.cos(t)])


def align_tool(arm, a, n=6, speed=0.02, plan=False, log=print):
    """Rotate the tool about the TCP until tool z points along -a (a = measured leg axis, up): relaxes fin-ray fingers
    holding a leaning leg at an angle, and makes J7 twists turn about the leg's own axis. Logs [fx, fy, fz]."""
    T = rs.state()["T"][arm]; poses = []
    for k in range(1, n + 1):
        P = T.copy(); P[:3, :3] = rot_between(-T[:3, 2], a, k / n) @ T[:3, :3]; poses.append(P)
    r = rs.follow(arm, poses, speed=speed, plan=plan)
    log("align_tool", rs._arrived(r), r.get("why", ""), "W", np.round(rs.wrench(arm)[0][3:], 2).tolist()); return r


def axis_from_clouds(fns, cam, c, z0, z1, r=0.015, rad=0.05, dz=0.01):
    """Axis of a held (or standing) leg from the DEPTH of >= 2 saved wrist frames seen from different sides (camera
    >= 0.2 m away): pool the cloud points within rad of the vertical through c = (x, y), fit a fixed-radius-r circle
    per z slice in [z0, z1) (pick heights between the board top and the fingers), then a line through the circle
    centres (slices with rms > 3 mm or > 4 mm off the line are dropped, keeping >= 60%). Returns (unit axis a with a_z > 0, axis point at z0, per-slice rows (z, cx, cy, rms))."""
    from scipy.optimize import least_squares
    P = np.vstack([rs.wrist_cloud(cam, *rs.load_frame(fn)[:3])[0] for fn in fns])
    P = P[np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < rad]; rows = []
    for z in np.arange(z0, z1, dz):
        Q = P[(P[:, 2] >= z) & (P[:, 2] < z + dz), :2]
        if len(Q) < 30: continue
        s = least_squares(lambda q: np.hypot(*(Q - q).T) - r, Q.mean(0), loss="soft_l1", f_scale=0.003)
        rows.append((z + dz / 2, *s.x, np.sqrt(np.mean(s.fun ** 2))))
    if len(rows) < 2: return None, None, np.array(rows)   # nothing leg-like near c (e.g. it fell over)
    R = np.array(rows); keep = R[:, 3] < 0.003   # slices that caught the board/box edge jump ~3 cm: reject them
    while True:
        A = np.c_[R[keep, 0] - z0, np.ones(keep.sum())]
        (ax, x0), (ay, y0) = np.linalg.lstsq(A, R[keep, 1], rcond=None)[0], np.linalg.lstsq(A, R[keep, 2], rcond=None)[0]
        res = np.hypot(R[:, 1] - (x0 + ax * (R[:, 0] - z0)), R[:, 2] - (y0 + ay * (R[:, 0] - z0)))
        worst = np.argmax(np.where(keep, res, -1))
        if res[worst] < 0.004 or keep.sum() <= max(2, 0.6 * len(R)): break
        keep[worst] = False
    a = np.array([ax, ay, 1.0]); return a / np.linalg.norm(a), np.array([x0, y0, z0]), R[keep]


def side_views(arm, c, name, azs=(150, 190), r=0.25, z=0.26, aim_z=0.03, max_joint=1.9, send=True, log=print, **peek_kw):
    """Peek at a leg near c = (x, y) from azimuths azs (deg, camera at c + r(cos, sin), height z) and save each frame
    to snaps/real/<name>_<az>.npz for axis_from_clouds. Arm1 views that work around the board's -x side: az 150/190
    (az 200 collides with arm2). peek_kw (speed, arm_clear) go to rs.peek. Returns the saved paths (failed peeks are skipped)."""
    out = []
    for az in azs:
        a = np.radians(az); eye = (c[0] + r * np.cos(a), c[1] + r * np.sin(a), z)
        res = rs.peek(arm, eye, (c[0], c[1], aim_z), f"{name}_{az}", max_joint=max_joint, send=send, **peek_kw); log("peek", az, res.get("ok"), res.get("why", ""))
        if res.get("ok"): fn = f"{rs.SNAP}/{name}_{az}.npz"; rs.grab(f"wrist{arm}", fn); out.append(fn)
    return out


def escape_up(arm, rise=0.05, n=6, speed=0.02, log=print):
    """Leave a released leg: open fully, rise `rise` (world z) while rotating the tool to vertical (the tilted
    straight -tool z retreat has no IK beside the board / meets the other arm's elbow), then READY."""
    rs.jaws(arm, 0.08); time.sleep(1.0)
    T0 = rs.state()["T"][arm].copy(); poses = []
    for k in range(1, n + 1):
        T = T0.copy(); T[:3, :3] = rot_between(T0[:3, 2], (0, 0, -1.0), k / n) @ T0[:3, :3]; T[2, 3] += rise * k / n
        poses.append(T)
    r = rs.follow(arm, poses, speed=speed, plan=True); log("escape rise", rs._arrived(r), r.get("why", ""))
    if not rs._arrived(r): return False
    return rs._arrived(rs.ready(arm))


def upright(arm, a, end, n=6, speed=0.02, plan=False, log=print):
    """Stand a GRIPPED leaning leg (axis a, measured) upright in place by rotating the tool about the leg's end point
    `end` (e.g. the axis point at the board top) in n steps, so the end stays put. Logs the wrench [fx, fy, fz]."""
    T = rs.state()["T"][arm]; end = np.asarray(end, float)
    r = rs.follow(arm, [align_pose(T, a, end, end, k / n) for k in range(1, n + 1)], speed=speed, plan=plan)
    log("upright", rs._arrived(r), r.get("why", ""), "W", np.round(rs.wrench(arm)[0][3:], 2).tolist()); return r


def axis_grasp(arm, f, a, s=0.14, jaw=0.05, back=0.06, top=0.22, q7_pick="high", frac=1.0, align_tol=2e-4, check=None, rise=0.02, arm_clear=0.03, log=print):
    """Approach a leaning leg ALONG its axis (tool z = -a, closing axis along the lean) with the jaws open at `jaw`,
    ending at the grasp point f + s*a (f = foot/stud point, a = axis, up). Picks the yaw with the highest q7 (most
    room to unscrew = q7 decreasing), or the lowest with q7_pick='low' (most room to TIGHTEN), or the smallest joint swing with q7_pick='swing'. Does NOT close: check a wrist frame first, then rs.grip(arm, 0, 20). frac < 1 tilts the tool only that fraction of the lean (steep leans have no IK; closing along the lean then pivots the leg toward the tool axis).
    check(g, G) -> bool filters candidate grasps (g = IK q14, G = grasp pose). rise = first lift the TCP to the pre-grasp
    height + rise (0.12 was needed from a park at z 0.26: lower starts made the joint goto dip into the leg's height).
    arm_clear = the pre-grasp goto's model arm-gap floor (0.02 let arm2 reach P beside arm1 holding B at idx0). Returns the grasp pose (4x4) or None."""
    a = np.asarray(a, float) / np.linalg.norm(a); f = np.asarray(f, float); u = a[:2] / np.linalg.norm(a[:2])
    t = rot_between([0, 0, 1.0], a, frac) @ np.array([0, 0, 1.0])     # tool axis: frac of the way to the leg axis
    R0 = rot_between([0, 0, -1.0], -t); q = rs.state()["q"]; best = None
    for yaw in np.linspace(-np.pi, np.pi, 721)[:-1]:
        D = np.array(rs.down(0, 0, 0, yaw))[:3, :3]
        if abs(abs(D[:2, 1] @ u) - 1) > align_tol: continue   # closing axis along the lean (0.04 ~ ±16 deg)
        G = np.eye(4); G[:3, :3] = R0 @ D; G[:3, 3] = f + s * a
        g = rs.ik_near(arm, G, q)
        if g is None or (check is not None and not check(g, G)): continue   # e.g. the upright pose must stay reachable
        key = {"high": -g[rs.SL[arm]][6], "low": g[rs.SL[arm]][6]}.get(q7_pick, np.abs(g - q)[rs.SL[arm]].max())
        if best is None or key < best[2]: best = (g, G, key)
    if best is None: log("axis_grasp: no ik"); return None
    # pre-grasp >= 3 cm ABOVE the leg top (top = leg length from f) and no joint-path dip below it: a pre-grasp
    # inside the leg's length reached by a joint goto from a side-view pose swept the fingers into P (2 reflexes)
    G = best[1]; P = G.copy(); P[:3, 3] += max(back, top + 0.03 - s) * t; q7 = best[0][rs.SL[arm]][6]; log("axis_grasp q7", round(q7, 2))
    U = rs.state()["T"][arm].copy()   # side-view peeks leave the TCP LOW (~0.15) beside the leg: the joint goto to P
    if U[2, 3] < P[2, 3] + rise:       # then swept sideways at that height into P (cartesian reflex twice), so rise first
        U[2, 3] = P[2, 3] + rise
        if not rs._arrived(rs.line(arm, U, speed=0.03)): log("axis_grasp rise failed"); return None
    rs.jaws(arm, jaw)
    if abs(q7 - q[rs.SL[arm]][6]) > 1.0 and not rs._arrived(set_q7(arm, q7)):   # wrist-only spin in free air first
        log("axis_grasp q7 spin failed"); return None
    gP = rs.ik_near(arm, P, best[0], steer=False)   # pre-grasp in the SAME branch as the chosen grasp config
    for mv in (lambda: rs.goto(arm, P, speed=0.05, max_joint=1.8, g=gP, zmin=P[2, 3] - 0.01, arm_clear=arm_clear), lambda: (lambda r: r if rs._arrived(r) else rs.line(arm, G, speed=0.02, plan=True))(rs.line(arm, G, speed=0.02))):
        r = mv()   # the axis line falls back to a DP-planned joint path (nearest-IK lines can hit 'joint jump')   # lazily: a tuple of calls ran the line to G even after the goto was refused (swept into the leg)
        if not rs._arrived(r): log("axis_grasp move failed", r.get("why", "")); return None
    return G


def pick_lying(arm, xy, yaw, open_w=0.05, z_hover=0.10, z_fast=None, z_min=None, speed=0.05, thresh=3.0, jump=1.5,
               arm_clear=0.03, max_joint=1.5, z_floor=0.0, fast_gap=0.035, log=print):
    """Straight-down grasp of a dowel lying on the table at xy, closing across it (yaw = closing-axis heading,
    see rs.down). OPENS the jaws first (a closed hand once descended onto a leg), hovers bottom-up, lines to z_fast,
    guarded to z_min (thresh/jump: raise them to wedge a finger past a touching neighbour; z_floor = the support
    height, e.g. ~0.013 in the mailer-box tray: a stop more than 8 mm above it is refused), grips 20 N, lifts 3 cm. Returns the jaw width (wrap on the 3 cm dowel ~0.003 = held,
    <0.001 = missed)."""
    z_min = z_floor + 0.002 if z_min is None else z_min   # z_floor = support height (mailer-box tray floor ~0.013)
    if z_fast is None: z_fast = z_floor + fast_gap   # fast_gap ~0.015 for a well-located leg on the flat mat (saves ~20 guarded steps)
    if rs.jaws(arm, open_w) < open_w - 0.01: raise RuntimeError("jaws did not open")
    T = rs.state()["T"][arm].copy()
    if T[2, 3] < z_hover: T[2, 3] = z_hover; rs.line(arm, T, n=3, speed=0.04)   # hover's path check needs z >= z_hover
    r = rs.hover(arm, xy[0], xy[1], z_hover, yaws=(yaw, yaw - np.pi if yaw > 0 else yaw + np.pi), down_to=z_min, speed=speed,
                 arm_clear=arm_clear, max_joint=max_joint)
    if not r.get("ok"): raise RuntimeError(f"hover {r.get('why') or r.get('error')}")
    T = rs.state()["T"][arm].copy(); T[2, 3] = z_fast
    if not (rs.line(arm, T, n=4, speed=0.04).get("ok") or rs.line(arm, T, n=4, speed=0.04, plan=True).get("ok")):
        raise RuntimeError("descent")
    z, p, _ = rs.guarded_down(arm, z_min, thresh=thresh, jump=jump, log=log); log(f"guard stop z {z:.4f} p {p}")
    if p is not None and z > z_floor + 0.008: raise RuntimeError(f"guard tripped high (z {z:.4f}): a grip above the dowel centreline slips out (lost in a roll)")
    w = rs.grip(arm, 0.0, 20.0); log(f"grip width {w}")
    T = rs.state()["T"][arm].copy(); T[2, 3] += 0.03
    if not rs.line(arm, T, n=3, speed=0.03).get("ok"): raise RuntimeError("lift")
    return w


def axis_offset(frames, b0, axis, t=(0.07, 0.14), half=35, cam="wrist2", diam=0.03, rb=30):
    """Lateral xy offset (m) of a held leg's visible centreline from a reference line b0 + s*axis (e.g. the bore
    axis), from >= 2 saved side views at different azimuths (frames). Columns are taken where the line projects
    for s in t (keep clear of the leg end: the board and other legs are the same wood colour). Per column: wood band
    R-B > 30 within +-half px of the line (no brightness cut: the shadowed half is dark), rejected unless its width
    is ~diam; centre minus line in v; the median per view is converted with the projection Jacobian (v per mm).
    *verified* ~1-2 mm repeatability, agrees with axis_from_clouds; a by-eye 'looks centred' read was 9 mm off.
    rb = wood threshold on R-B: in arm2's views of I0 (board at x~0.6) the leg read only R-B 18-54, so 30 left no
    valid column (NaN); use ~12-15 there."""
    axis = np.asarray(axis, float); b0s = np.broadcast_to(np.asarray(b0, float), (len(frames), 3)); A, b = [], []
    for fn, b0 in zip(frames, b0s):   # per-frame b0 (each frame's own board.inserts bore) = a purely relative measure
        rgb, _, meta = rs.load_frame(fn)[:3]; rgb = rgb.astype(int)
        p = b0 + np.mean(t) * axis
        uv = np.array(rs.project(cam, meta, np.array([b0 + t[0] * axis, b0 + t[1] * axis]))); du = uv[1] - uv[0]
        J = np.array(rs.project(cam, meta, np.array([p, p + [1e-3, 0, 0], p + [0, 1e-3, 0], p + [0, 0, 1e-3]])))
        w_px = diam * 1e3 * np.linalg.norm(J[3] - J[0])          # expected band width (px), ~ from 1 mm vertical
        offs = []
        for u in range(int(uv[:, 0].min()), int(uv[:, 0].max()), 2):
            vl = uv[0][1] + (u - uv[0][0]) / du[0] * du[1]; v0 = int(vl - half)
            idx = np.nonzero(rgb[v0:v0 + 2 * half, u, 0] - rgb[v0:v0 + 2 * half, u, 2] > rb)[0]
            if len(idx) and abs(idx.max() - idx.min() - w_px) < 0.25 * w_px and idx.max() - idx.min() <= len(idx) + 3:
                offs.append((idx.min() + idx.max()) / 2 + v0 - vl)
        A.append([(J[1] - J[0])[1], (J[2] - J[0])[1]]); b.append(np.median(offs))
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0] * 1e-3


def thread_q7(arm, total, step=0.2, back=0.4, pitch=0.001, press_mm=1.0, grow_stop=4.0, f_press=None, mz_max=0.9, log=print):
    """Screw a leg held COAXIALLY with tool z (deep grasp, aligned to the bore axis) whose stud already touches the
    bore: press press_mm along tool z, back-turn `back` rad in 0.1 steps (a catch = the press fading), then tighten
    with q7 strokes of `step` (q7 increasing = tightening) up to `total` rad or the q7 limit, feeding the TCP along
    tool z by the thread pitch. Stops if the press grows by > grow_stop N (not advancing). Works for tilted bores
    (press_twist/twist rotate about the VERTICAL). Returns rows (q7, fz, mz) for judging; verify by a release test.
    f_press (N): CLOSED-LOOP axial preload instead of the open-loop pitch feed: after each stroke step 0.3 mm along
    tool z while the press (-fz) < 0.7 f_press, back 0.3 mm while > 1.5 f_press. The preload also clamps the board at
    this insert: with only the other arm's single press point the board TURNED ~14 deg about that point."""
    T = rs.state()["T"][arm].copy(); d = T[:3, 2] / np.linalg.norm(T[:3, 2])
    T[:3, 3] += press_mm * 1e-3 * d; rs.line(arm, T, n=2, speed=0.01)
    W, q = rs.wrench(arm); ref = W[5]; rows = [(q[rs.SL[arm].start + 6], W[5], W[2])]
    log(f"pressed: fz {W[5]:+.2f} mz {W[2]:+.3f}")
    for _ in range(int(round(back / 0.1))):
        r, _, W = stroke(arm, -0.1, log=log); rows.append((rs.state()["q"][rs.SL[arm].start + 6], W[5], W[2]))
    turned, fed = 0.0, 0.0
    while turned < total - 1e-6:
        r, _, W = stroke(arm, step, log=log)
        if not r.get("ok"): log("stroke refused (q7 limit?)"); break
        turned += step; rows.append((rs.state()["q"][rs.SL[arm].start + 6], W[5], W[2]))
        if f_press is not None:
            if abs(W[2]) > mz_max: log(f"torque stop |mz| {abs(W[2]):.2f}"); break
            k = 1 if -W[5] < 0.7 * f_press else (-1 if -W[5] > 1.5 * f_press else 0)
            if k: fed += k * 0.0003; T[:3, 3] += k * 0.0003 * d; rs.line(arm, T, n=1, speed=0.01)
            continue
        if W[5] < ref - grow_stop: log("press grew: not advancing, stop"); break
        if pitch * turned / (2 * np.pi) - fed >= 0.0005:
            fed += 0.0005; T[:3, 3] += 0.0005 * d; rs.line(arm, T, n=2, speed=0.01)
    log(f"thread_q7: turned {turned:.2f} rad, fed {fed * 1e3:.1f} mm")
    return rows


def screw_q7(arm, cycles, q7_start=-2.3, q7_end=2.65, mz_stop=1.0, width=0.08, min_w=0.008, lift=0.0, step=0.2, log=print, **kw):
    """Drive a CAUGHT, coaxially held leg further in: per cycle regrip (open to `width`, swing q7 back to q7_start in
    place, re-close) then thread_q7 (no press, no back-turn) up to q7_end. Stops when the hand comes up empty or
    |mz| after a stroke exceeds mz_stop (the leg end seating; free threading read ~0.4 N*m incl. J7 bias).
    lift: rise this much (world z) before each q7 swing-back so the open fingers don't drag the leg (regrip).
    step: rad per q7 stroke (0.2 = careful catch-phase; ~1.0 once caught and |mz| stays low = ~5x faster).
    Returns (rad turned, stop reason)."""
    turned = 0.0
    for c in range(cycles):
        q7 = rs.state()["q"][rs.SL[arm].start + 6]
        if q7 > q7_start + 0.5:
            w = regrip(arm, q7_start, width=width, lift=lift, log=log)
            if w is None or w < min_w: return turned, f"regrip too shallow or empty (width {w})"
        q7 = rs.state()["q"][rs.SL[arm].start + 6]
        rows = thread_q7(arm, q7_end - q7, step=step, back=0.0, press_mm=0.0, grow_stop=6.0, log=log, **kw)
        turned += rows[-1][0] - rows[0][0]; mz = max(abs(r[2]) for r in rows[1:]) if len(rows) > 1 else 0.0
        log(f"screw_q7 cycle {c}: turned {turned:.2f} rad total, max |mz| {mz:.2f}")
        if mz > mz_stop: return turned, "torque stop (seated?)"
    return turned, "cycles done"



def top_read(arm, c, zlo, r=0.05):
    """(z, xy) of the highest wood-coloured surface (a leg's top end) within r of xy c and above zlo, from a fresh
    wrist frame of `arm` (95th-percentile z; xy = mean of the points within 1 cm of it), or (None, None)."""
    fn = f"{rs.SNAP}/top_read.npz"; rs.grab(f"wrist{arm}", fn)
    P, C = rs.wrist_cloud(f"wrist{arm}", *rs.load_frame(fn)[:3]); C = C.astype(float)
    wood = (C[:, 0] > C[:, 1] + 10) & (C[:, 1] > C[:, 2] + 5) & (C[:, 0] > 60)   # not white/black/blue hands
    P = P[wood & (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < r) & (P[:, 2] > zlo) & (P[:, 2] < 0.45)]
    if len(P) < 20: return None, None
    zt = np.percentile(P[:, 2], 95); return zt, P[P[:, 2] > zt - 0.01, :2].mean(0)


def top_grasp(arm, c, zlo, z0, a=(0, 0, 1), q7=None, depth=0.08, above=0.10, jaw=0.07, tol=0.006, iters=4, log=print):
    """Deep COAXIAL grasp of a leg's top end (standing in an insert, or held stud-down by the other arm = handover):
    tool z = -a (a = leg axis, up; the current tool yaw is kept), first read from the TCP at (c, z0), then re-hover
    `above` over the measured top along a until it moves < tol (top_read: wood within 5 cm of c, z > zlo), optional
    set_q7, open to jaw, line to 6 mm over the top, guarded 3 mm steps along -a to top - depth, grip 20 N.
    Returns the jaw width (centred deep wrap ~0.018-0.022; ~0.014 = off-centre, the twist then squeezes it out)."""
    a = np.asarray(a, float) / np.linalg.norm(a); R = rs.state()["T"][arm][:3, :3]; R = rot_between(R[:, 2], -a) @ R
    def at(p):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T
    p = np.array([*c, z0]); first = True
    for _ in range(iters):
        r = rs.goto(arm, at(p), max_joint=1.2, zmin=zlo + 0.03) if first else rs.line(arm, at(p), n=3, speed=0.03)
        if not rs._arrived(r): raise RuntimeError(f"top_grasp move: {r.get('why')}")
        if first and q7 is not None: set_q7(arm, q7); R = rs.state()["T"][arm][:3, :3]
        zt, xy = top_read(arm, p[:2], zlo)
        if zt is None: raise RuntimeError("top_grasp: no top seen")
        top = np.array([*xy, zt]); log(f"top {top.round(4)}")
        if not first and np.linalg.norm(top[:2] - (p - above * a)[:2]) < tol: break
        p = top + above * a; first = False
    else: raise RuntimeError(f"top_grasp: reads did not converge (last {top.round(4)})")
    rs.jaws(arm, jaw)
    if not rs._arrived(rs.line(arm, at(top + 0.006 * a), n=4, speed=0.03)): raise RuntimeError("top_grasp: line over top")
    s, f, _ = rs.guarded(arm, -a, depth + 0.006, step=0.003, jump=1.5, thresh=3.0, log=lambda *x: None)
    if f is not None: raise RuntimeError(f"top_grasp: descent tripped ({f:.1f} N)")
    w = rs.grip(arm, 0.0, 20.0); log(f"top_grasp jaw {w}"); return w if w is not None else 0.0

def handover_deep(taker, giver, depth=0.08, q7=-2.0, log=print):
    """Hand a leg held stud-DOWN by `giver` (side grasp after roll_plan) to a deep coaxial top grasp by `taker`:
    hover over the giver's TCP at z 0.46, set_q7 (low q7 = tightening range), foot top from the taker's wrist depth,
    jaws 0.07, line to 6 mm above the foot (abort if > 1 cm off), guarded 3 mm steps to foot top - depth, grip 20 N
    (deep wrap ~0.018-0.022), then the giver opens to 0.05, backs out 6 cm along -tool z, 10 cm sideways away from the taker and 6 cm up.
    *verified* twice with taker 1 / giver 2. Returns the taker's jaw width."""
    p2 = rs.state()["T"][giver][:3, 3]
    w = top_grasp(taker, p2[:2], p2[2] + 0.05, z0=0.46, q7=q7, depth=depth, log=log)
    if w < 0.01: raise RuntimeError("no deep grasp")
    rs.jaws(giver, 0.05); T0 = rs.state()["T"][giver].copy()
    for back in (0.06, 0.03):
        T = T0.copy(); T[:3, 3] -= back * T0[:3, 2]
        if rs.line(giver, T, n=4, speed=0.03).get("ok"): break
    else:   # *mistake* a +x line with the closing axis ~x dragged a finger across the leg: decide by hand
        raise RuntimeError("giver open but stuck around the leg: back-out along -tool z has no IK")
    away = rs.state()["T"][giver][:2, 3] - rs.state()["T"][taker][:2, 3]   # clear sideways away from the taker
    away = 0.10 * away / max(np.linalg.norm(away), 1e-6)
    for dv in ((*away, 0), (0, 0, 0.06)):
        T[:3, 3] += dv; rs.line(giver, T, n=4, speed=0.03)
    return w


VIEWS = [(40, 0.30, 0.30), (0, 0.40, 0.32)]   # arm2 eyes (az deg, r, z) around an insert near arm1 (both have IK)


VIEWS_B = VIEWS + [(340, 0.345, 0.30)]   # arm2 eyes (az deg, r, z) around insert A/B with arm1 holding a leg there


def board_z(cam, B, r=(0.025, 0.05)):
    """Median board-top height in a ring r around insert B from a fresh frame of `cam` (lift test: a caught stud
    raises the board corner when the leg is lifted)."""
    P, _ = rs.wrist_cloud(cam); h = np.hypot(P[:, 0] - B[0], P[:, 1] - B[1])
    m = (h > r[0]) & (h < r[1]) & (P[:, 2] > 0.0) & (P[:, 2] < 0.03)
    return float(np.median(P[m, 2])) if m.sum() > 50 else None


def leg_minus_hole(fns, A, dv, h=0.0, centre=None, cam="wrist2"):
    """Stud-vs-hole check, step 2: dv[i] = v_leg - v_hole (crop px = image px) per frame. Least squares with the
    image-v Jacobian of each view at A gives the leg axis minus hole in world xy (m) at the stud height; with h (stud
    height above the hole, m) and the board centre it subtracts the 8.5 deg bore-tilt term. Shift the TCP by the
    NEGATIVE of the result (absolute coordinates). Returns (offset m, residuals px)."""
    A = np.asarray(A, float); J = []
    for fn in fns:
        _, _, meta, _ = rs.load_frame(fn); p0 = rs.project(cam, meta, A[None])[0]
        J.append([(rs.project(cam, meta, (A + e)[None])[0] - p0)[1] * 1000 for e in ([1e-3, 0, 0], [0, 1e-3, 0])])
    J = np.array(J); x = np.linalg.lstsq(J, np.asarray(dv, float), rcond=None)[0]; res = J @ x - np.asarray(dv, float)
    if h and centre is not None:
        b = bore_axis(A, centre, 8.5); x = x - h * b[:2] / b[2]
    return x, res


WRIST_TCP = np.r_[-0.039, 0.0, 0.1731]   # TCP in the wrist-camera frame P (inv(P) @ T of saved frames; same on both hands)


def stud_point(arm, e_tool=None):
    """World point on the held leg's axis at TCP height: TCP + R @ e_tool (the leg's offset from the q7 axis in the
    tool frame, from the orbit test; default snaps/real/leg_offset.json). Pass it as c to twist/thread_axis."""
    import json
    if e_tool is None: e_tool = json.load(open(f"{rs.SNAP}/leg_offset.json"))["e_tool_m"]
    T = rs.state()["T"][arm]
    return T[:3, 3] + T[:3, :3] @ np.asarray(e_tool, float)


def save_axis(arm, a, p, note="", fn="leg_axis.json"):
    """Store a MEASURED held-leg axis (world unit a pointing up, world point p on it, e.g. from axis_from_clouds)
    in the TOOL frame, so axis_line() follows the hand. Re-measure after every regrip. Supersedes stud_point's
    e_tool, which assumed the leg is parallel to tool z (leg P sat 11 deg off it)."""
    import json
    T = rs.state()["T"][arm]; R, t = T[:3, :3], T[:3, 3]
    json.dump(dict(a_tool=(R.T @ np.asarray(a, float)).tolist(), p_tool=(R.T @ (np.asarray(p, float) - t)).tolist(),
                   note=note), open(f"{rs.SNAP}/{fn}", "w"))

def align_pose(b, target, phi=0.0, T=None, fn="leg_axis.json", arm=1):
    """Tool pose that puts the held leg (axis saved by save_axis: a_tool, p_tool) ALONG unit direction b (up) with its
    saved axis point at world `target`, spun phi rad about b (the free parameter: scan it for IK margin).
    *mistake* phi is RELATIVE to the current hand orientation (R = T now): pass phi=0 for every correction after the
    first alignment, or each call adds another spin (gave a joint jump)."""
    import json
    from scipy.spatial.transform import Rotation as Rot
    d = json.load(open(f"{rs.SNAP}/{fn}")); T = rs.state()["T"][arm] if T is None else T
    b = np.asarray(b, float) / np.linalg.norm(b); R = T[:3, :3]
    R1 = Rot.from_rotvec(b * phi).as_matrix() @ rot_between(R @ np.array(d["a_tool"]), b) @ R
    out = np.eye(4); out[:3, :3] = R1; out[:3, 3] = np.asarray(target, float) - R1 @ np.array(d["p_tool"]); return out


def axis_line(arm, T=None, fn="leg_axis.json"):
    """(a, p): the held leg's axis (unit, up) and a point on it (stud tip height when measured) in WORLD, from the
    tool-frame line saved by save_axis and the current (or given) TCP pose T. Pass p as c and a as axis to
    twist/thread_axis to turn the leg about its own axis."""
    import json
    d = json.load(open(f"{rs.SNAP}/{fn}")); T = rs.state()["T"][arm] if T is None else T
    return T[:3, :3] @ np.array(d["a_tool"]), T[:3, 3] + T[:3, :3] @ np.array(d["p_tool"])


def band_dv(fn, A, axis=(0, 0, 1.0), z=(0.07, 0.12), cam="wrist2", tol=0.03):
    """Low side view, leg-vs-bore in image px: the held leg's band is segmented in DEPTH (nearest pixels per image
    column over heights z above A; columns past the leg's end or with odd widths dropped) and its mean centre v is
    compared with the projected bore line A + s*axis at the same image u. The projection is corrected by the
    detected hole (dark-blob centroid within 12 px of rs.project(A)) minus rs.project(A). No extrapolation to the
    hole: fitting the band's slope and extrapolating 70-110 px made repeats differ by 8-10 px. Returns
    (v_leg - v_bore, info); feed a list to leg_minus_hole. Leg width reads ~25-30 px from 0.41 m."""
    rgb, d, meta, _ = rs.load_frame(fn); g = rgb.astype(float).mean(2); A = np.asarray(A, float)
    u0, v0 = rs.project(cam, meta, A[None])[0]
    vv, uu = np.mgrid[:g.shape[0], :g.shape[1]]; m = (uu - u0) ** 2 + (vv - v0) ** 2 < 144
    i = np.argmin(np.where(m, g, np.inf)); k = m & (g < g.flat[i] + 20); hu, hv = uu[k].mean(), vv[k].mean()
    line = rs.project(cam, meta, A + np.outer(np.linspace(0, 0.2, 41), np.asarray(axis, float)))
    ua = rs.project(cam, meta, np.array([[A[0], A[1], z[0]], [A[0], A[1], z[1]]]))[:, 0]; rows = []
    for u in range(int(min(ua)), int(max(ua)) + 1, 2):
        col = d[:, u].astype(float); vs = np.arange(len(col)); w = (vs > v0 - 120) & (vs < v0 + 60) & (col > 0)
        if w.sum() < 10: continue
        near = np.percentile(col[w], 5); band = w & (col < near + tol * (1000 if near > 10 else 1))
        if band.sum() >= 5: rows.append((u, vs[band].min(), vs[band].max(), near))
    rows = np.array(rows, float); w = rows[:, 2] - rows[:, 1]
    rows = rows[(np.abs(rows[:, 3] - np.median(rows[:, 3])) < 0.03 * (1000 if rows[0, 3] > 10 else 1)) & (np.abs(w / np.median(w) - 1) < 0.3)]
    um = rows[:, 0].mean(); o = np.argsort(line[:, 0])
    vb = np.interp(um, line[o, 0], line[o, 1]) + (hv - v0)
    return float(rows[:, 1:3].mean() - vb), dict(hole_minus_proj=(hu - u0, hv - v0), width_px=float(np.median(rows[:, 2] - rows[:, 1])), n=len(rows))


def centre_offset(fns, A, axis=(0, 0, 1.0), cam="wrist2"):
    """Leg-minus-hole (m, world xy, at the hole's height) from >= 2 low side views (band_dv + leg_minus_hole).
    Shift the TCP by the negative. Views at az 0 and 340 constrain y well and x only ~3x worse."""
    dv, info = zip(*[band_dv(fn, A, axis, cam=cam) for fn in fns])
    off, res = leg_minus_hole(fns, A, dv, cam=cam); return off, dv, info


def lift_test(arm, a, ins, h=0.01, cam="wrist1", r=(0.035, 0.08), log=print):
    """CATCH TEST for a held leg in an insert: lift the TCP by h along axis a, measure (wrist `cam` cloud) the world z of
    the board top in a ring r around the insert xy `ins` before vs after, then go back down along the same line.
    Returns the board's rise (m): ~h = threaded (the board came along), ~0 = not caught (the stud left the bore, or the
    fin-ray slipped up the leg). The ring must see board top, not fingers/leg: check the counts in the log."""
    a = np.asarray(a, float) / np.linalg.norm(a); ins = np.asarray(ins, float)[:2]
    def board_z():
        rgb, d, meta = rs.look(cam); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
        P = P[np.isfinite(P).all(1)]; rr = np.linalg.norm(P[:, :2] - ins, axis=1)
        m = (rr > r[0]) & (rr < r[1]) & (P[:, 2] > -0.005) & (P[:, 2] < 0.04)
        return (float(np.median(P[m, 2])) if m.sum() > 200 else None), int(m.sum())
    z0, n0 = board_z(); T0 = rs.state()["T"][arm].copy(); T1 = T0.copy(); T1[:3, 3] += h * a
    r1 = rs.line(arm, T1, n=2, speed=0.01)
    z1, n1 = board_z() if rs._arrived(r1) else (None, 0)
    rs.line(arm, T0, n=2, speed=0.01)
    rise = None if z0 is None or z1 is None else z1 - z0
    log(f"lift_test: board z {z0} ({n0} pts) -> {z1} ({n1} pts), rise {None if rise is None else round(rise * 1e3, 1)} mm of {h * 1e3:.0f}")
    return rise


def lying_rgb(frame, cam, hsv_lo=(10, 70, 120), hsv_hi=(40, 145, 255), dz=0.02, r=0.15, box=None):
    """A wooden leg in a saved wrist frame found by COLOUR (pale wood: PIL-HSV H 10-40, S 70-145, V>=120; brown
    cardboard S 155-180 / V ~95 and the bluish table are rejected), so it works inside the mailer-box tray where
    depth/height filters fail. Largest blob -> its cloud points (robust z/xy band) -> PCA in xy.
    Returns (centre xyz, unit xy dir, end_a xy, end_b xy, top z, n_points). Ends are of the VISIBLE part (fingers or
    the bright end cap can shorten it by a few cm); which end has the stud is not decided here. box = world xy window (x0, x1, y0, y1): use it whenever the stool board is in view (else the board is the largest blob). *mistake* tuned on a wrist1 frame: on a wrist2 frame (other exposure)
    the cardboard passed the mask and a shaded leg fragmented, so check the overlay before trusting it."""
    from PIL import Image
    from scipy import ndimage
    rgb, d, meta, _ = rs.load_frame(frame)
    h = np.array(Image.fromarray(rgb).convert("HSV")).astype(int)
    m = np.all((h >= hsv_lo) & (h <= hsv_hi), axis=2)
    P, _ = rs.wrist_cloud(cam, rgb, d, meta); uv = np.round(rs.project(cam, meta, P)).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < m.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < m.shape[0])
    if box is not None:          # world xy (x0, x1, y0, y1): keep only colour pixels whose cloud point lies inside
        inb = np.zeros(m.shape, bool); k = ok & (P[:, 0] > box[0]) & (P[:, 0] < box[1]) & (P[:, 1] > box[2]) & (P[:, 1] < box[3])
        inb[uv[k, 1], uv[k, 0]] = True; m &= inb
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0: return None
    m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    sel = np.zeros(len(P), bool); sel[ok] = m[uv[ok, 1], uv[ok, 0]]
    Q = P[sel]; med = np.median(Q, 0)
    Q = Q[(np.abs(Q[:, 2] - med[2]) < dz) & (np.linalg.norm(Q[:, :2] - med[:2], axis=1) < r)]
    c = Q.mean(0); a = np.linalg.eigh(np.cov((Q[:, :2] - c[:2]).T))[1][:, -1]; s = (Q[:, :2] - c[:2]) @ a
    return c, a, c[:2] + s.min() * a, c[:2] + s.max() * a, float(np.percentile(Q[:, 2], 95)), len(Q)

def measure_lean(c, name, arm=1, azs=(150, 170), log=print):
    """(a, f, lean_deg) of a leg standing in a socket near c = (x, y): two wrist side views from azimuths `azs`
    (r 0.27, camera height 0.26; arm1 views from the -x side) + axis_from_clouds (z 0.03-0.20, rad 0.06, outlier
    slices dropped); f = the axis point at z 0.012 (the foot). Coordinates are the viewing arm's camera's (aim that
    arm with them). NOTE: the views leave the TCP LOW (~0.15) next to the leg: rise before any sideways move."""
    fns = side_views(arm, c, name, azs=azs, r=0.27, z=0.26, speed=0.05, send=False, log=log)
    a, p, _ = axis_from_clouds(fns, f"wrist{arm}", c, 0.03, 0.20, rad=0.06)
    if a is None: return None, None, None
    f = p + a * (0.012 - p[2]) / a[2]; lean = float(np.degrees(np.arccos(a[2])))
    log("lean", round(lean, 1), "axis", np.round(a, 3).tolist(), "foot", np.round(f, 4).tolist()); return a, f, lean


def find_lying(fn, cam="wrist2", z=(0.010, 0.050), cell=0.005, min_pts=200, span=(0.15, 0.30), colour=False):
    """Lying legs in a saved wrist frame: points in a height band `z`, split into components, PCA per component.
    Returns [(centre xy, unit axis xy, span m, top z)] for components with length in `span` and width < 5 cm
    (rejects the seat board and box walls; a band starting at 0.016 split a real leg). Default components = 5 mm
    occupancy grid in xy (works on wrist1/2). colour=True: components of the pale-wood colour mask (lying_rgb's HSV
    thresholds) in IMAGE space instead, which separates legs lying side by side (they merge in the xy grid)."""
    from scipy import ndimage
    from PIL import Image
    rgb, d, meta, _ = rs.load_frame(fn); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
    v, u = np.nonzero(d > 0); inb = (P[:, 2] > z[0]) & (P[:, 2] < z[1])
    if colour:
        hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(int)
        M = (hsv[..., 0] >= 10) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 70) & (hsv[..., 1] <= 145) & (hsv[..., 2] >= 120)
        lab, n = ndimage.label(ndimage.binary_opening(M)); lq = np.where(inb, lab[v, u], 0)
    else:
        g = np.floor(P[:, :2] / cell).astype(int); o = g[inb].min(0)
        G = np.zeros(g[inb].max(0) - o + 1, bool); G[tuple((g[inb] - o).T)] = True
        lab, n = ndimage.label(ndimage.binary_closing(G)); lq = np.zeros(len(P), int); lq[inb] = lab[tuple((g[inb] - o).T)]
    out = []
    for k in range(1, n + 1):
        q = P[lq == k]
        if len(q) < min_pts: continue
        c = q[:, :2].mean(0); w, vv = np.linalg.eigh(np.cov((q[:, :2] - c).T)); ax = vv[:, 1]; s_ = (q[:, :2] - c) @ ax
        c = c + ax * (s_.max() + s_.min()) / 2; L = s_.max() - s_.min()
        if span[0] <= L <= span[1] and 4 * np.sqrt(w[0]) < 0.05:
            out.append((c, ax, float(L), float(np.percentile(q[:, 2], 90))))
    return out


def held_axis(I, a, name, azs=(0, -40, 25), z=(0.045, 0.10), log=print):
    """Depth-measured axis of the leg arm1 holds over insert I (bore axis a): arm2 side views (r 0.30, z 0.30) +
    axis_from_clouds over heights z (between the board top and arm1's fingers). Returns (axis, point at z[0],
    point on the BORE line at z[0]) or None. *verified* (leg C over I0) 4 view subsets agreed to 0.5 mm / 0.5 deg;
    the deep-held leg sat 13.5 mm off the TCP-axis estimate and 2.7 deg off the bore (colour axis_offset failed:
    the board behind is the same wood colour)."""
    fr = side_views(2, I[:2], name, azs=azs, r=0.30, z=0.30, send=False, log=log, arm_clear=0.012)
    if len(fr) < 2: return None
    ax, p0, R = axis_from_clouds(fr, "wrist2", (I + 0.06 * a)[:2], z[0], z[1])
    if ax is None: return None
    b = I + (z[0] - I[2]) / a[2] * a
    log("held axis", np.round(ax, 3), "offset to bore mm", np.round((np.asarray(p0)[:2] - b[:2]) * 1e3, 1),
        "tilt deg", round(float(np.degrees(np.arccos(min(1.0, abs(ax @ a))))), 1), "rows", len(R))
    return ax, np.asarray(p0), b


def foot_view(I, name, eye_off=(0.06, 0.12, 0.32), z_top=0.020, half=0.025, grab_only=False, log=print):
    """Arm2 overhead close-up of insert I (world xy) for judging a held leg's end against the socket rim BY EYE
    (side views cannot give x): peek from I + eye_off (also (0.12, 0.06, 0.32) works with arm1 at I0), crop around the
    projected insert, mark I (red), I+1 cm x (red), I+1 cm y (blue) at height z_top,
    save snaps/real/<name>.png (5x) and show it. *verified* the crescent of an off-centre leg end is clearly visible.
    grab_only: arm2 is already there, only grab. Returns the npz path or None."""
    from PIL import Image, ImageDraw
    fn = f"{rs.SNAP}/{name}.npz"
    if not grab_only:
        r = rs.peek(2, (I[0] + eye_off[0], I[1] + eye_off[1], eye_off[2]), (I[0], I[1], 0.015), name, max_joint=1.9,
                    speed=0.05, arm_clear=0.012, send=False)
        if not r.get("ok"): log("foot_view peek failed", r.get("why", "")); return None
    rs.grab("wrist2", fn); rgb, d, meta, _ = rs.load_frame(fn)
    P = lambda x, y: rs.project("wrist2", meta, np.array([x, y, z_top]))[0]
    u0, v0 = P(I[0], I[1]).astype(int); S = 5; h = int(half * 2400)   # ~60 px for half 0.025
    im = Image.fromarray(rgb).crop((u0 - h, v0 - h, u0 + h, v0 + h)).resize((2 * h * S,) * 2, Image.LANCZOS); dr = ImageDraw.Draw(im)
    q = lambda x, y: tuple(((P(x, y) - (u0 - h, v0 - h)) * S).tolist())
    for (dx, dy), c in (((0, 0), (255, 0, 0)), ((0.01, 0), (255, 0, 0)), ((0, 0.01), (0, 0, 255))):   # sparse marks: a grid hid the crescent
        x, y = q(I[0] + dx, I[1] + dy); dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=c, width=2)
    dr.text(q(I[0] + 0.012, I[1]), "+x", fill=(255, 0, 0)); dr.text(q(I[0], I[1] + 0.012), "+y", fill=(0, 0, 255))
    im.save(f"{rs.SNAP}/{name}.png"); rs.show([f"{rs.SNAP}/{name}.png"]); return fn


def cloud_axis(P, z_top, z0=0.04, z1=0.14, rad=0.04, T=None):
    """Held leg's axis from ONE wrist cloud P (world pts): points within rad of arm1's tool-z line, per-1cm-slice xy
    medians in [z0, z1], straight-line fit x(z), y(z). Returns (a = unit axis pointing up, point on it at z_top).
    Medians lie on the visible half-cylinder: shift the point ~9.5 mm away from the camera for the true axis
    (foot_offset does). *verified* slope repeatable to ~1 deg over 3 frames (held leg read 13-14 deg tilt)."""
    T = rs.state()["T"][1] if T is None else T
    ax = -T[:3, 2]; v = P - T[:3, 3]; t = v @ ax
    Q = P[(np.linalg.norm(v - np.outer(t, ax), axis=1) < rad) & (P[:, 2] > z0) & (P[:, 2] < z1)]
    R = np.array([(z + 0.005, *np.median(Q[(Q[:, 2] >= z) & (Q[:, 2] < z + 0.01), :2], 0))
                  for z in np.arange(z0, z1, 0.01) if ((Q[:, 2] >= z) & (Q[:, 2] < z + 0.01)).sum() > 8])
    k = np.linalg.lstsq(np.c_[R[:, 0], np.ones(len(R))], R[:, 1:], rcond=None)[0]
    a = np.array([k[0, 0], k[0, 1], 1.0]); return a / np.linalg.norm(a), np.r_[k[0] * z_top + k[1], z_top]


def hole_xy(fn, I, z_top=0.020, r_px=25):
    """Insert hole centre (world xy at z_top) in a wrist2 frame: darkest smoothed blob within r_px of rs.project(I),
    ray-cut at z_top. Gate the result yourself (a covered hole returns some other dark spot)."""
    from scipy import ndimage
    from scipy.optimize import least_squares
    rgb, d, meta, _ = rs.load_frame(fn)
    u0, v0 = rs.project("wrist2", meta, np.array([I[0], I[1], z_top]))[0].astype(int)
    sub = ndimage.uniform_filter(rgb.astype(float).mean(2)[v0 - r_px:v0 + r_px, u0 - r_px:u0 + r_px], 5)
    vv, uu = np.unravel_index(np.argmin(sub), sub.shape); px = np.array([uu + u0 - r_px, vv + v0 - r_px])
    return least_squares(lambda q: rs.project("wrist2", meta, np.array([q[0], q[1], z_top]))[0] - px, I[:2]).x


def foot_offset(fn, I, z_top=0.020, bias=0.0095, r_px=25, log=print):
    """From an arm2 foot_view frame (npz) with arm1 holding a leg a few cm above insert I: hole centre (darkest blob
    near the projected insert, ray-cut at z_top) and the held leg's axis from depth points near arm1's TCP axis (2 cm
    slices z 0.04-0.10, medians shifted `bias` away from the camera = visible-half-cylinder bias), extrapolated to z_top.
    Returns (shift xy that moves the leg onto the hole, hole xy, leg xy). Same camera for both = calibration bias cancels."""
    rgb, d, meta, _ = rs.load_frame(fn); hole = hole_xy(fn, I, z_top, r_px)
    a, p0 = cloud_axis(rs.wrist_cloud("wrist2", rgb=rgb, d=d, meta=meta)[0], z_top, 0.04, 0.10, rad=0.03)
    cam = np.asarray(meta["pose"])[:3, 3]; uh = cam[:2] - hole; uh /= np.linalg.norm(uh)
    legxy = p0[:2] - bias * uh
    log("foot_offset hole", hole.round(4), "leg", legxy.round(4), "shift mm", np.round((hole - legxy) * 1e3, 1), "axis", a.round(3))
    return hole - legxy, hole, legxy


def ring_view(fn, centres, out, crop=None, r=0.015, half=100, scale=4):
    """Overlay world circles (radius r, e.g. the 3 cm leg end) on a saved wrist frame and save an upscaled crop for
    show(): centres = {colour: (x, y, z)} (e.g. the bore at z 0.021 = board top). The crop defaults to a 2*half px square
    around the first centre. Used to visually servo a held leg's end onto a bore (end covers the hole = aligned)."""
    from PIL import Image, ImageDraw
    cam = "wrist1" if "w1" in fn.rsplit("/", 1)[-1] or "wrist1" in fn else "wrist2"
    rgb, _, meta, _ = rs.load_frame(fn); im = Image.fromarray(rgb); dr = ImageDraw.Draw(im); th = np.linspace(0, 2 * np.pi, 60)
    for col, c in centres.items():
        uv = rs.project(cam, meta, np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(60, c[2])])
        dr.line([tuple(p) for p in uv] + [tuple(uv[0])], fill=col, width=1)
    if crop is None:
        u, v = rs.project(cam, meta, [list(centres.values())[0]])[0]; crop = (int(u) - half, int(v) - half, int(u) + half, int(v) + half)
    im.crop(crop).resize(((crop[2] - crop[0]) * scale, (crop[3] - crop[1]) * scale), Image.NEAREST).save(out)
    return out


def hole_3d(fns, I, z0=0.003, r_px=25, cam="wrist2"):
    """Triangulated 3D centre of an empty insert's dark hole from >= 2 overhead frames (e.g. foot_view with different
    eye_off): per frame the dark-blob centroid (15th-percentile pixels near the darkest point) around rs.project(I),
    then least squares over (x, y, z). *verified* single-view ray cuts at an assumed z are biased ~0.4 mm per mm of z
    error (foot_offset's z_top 0.020 vs the real hex z ~0.003 put idx2 ~4 mm off). Returns (xyz, residual px)."""
    from scipy import ndimage
    from scipy.optimize import least_squares
    obs = []
    for fn in fns:
        rgb, _, meta, _ = rs.load_frame(fn); g = ndimage.uniform_filter(rgb.astype(float).mean(2), 3)
        u0, v0 = rs.project(cam, meta, np.array([I[0], I[1], z0]))[0].astype(int)
        sub = ndimage.uniform_filter(g[v0 - r_px:v0 + r_px, u0 - r_px:u0 + r_px], 5)
        vv, uu = np.unravel_index(np.argmin(sub), sub.shape); pu, pv = uu + u0 - r_px, vv + v0 - r_px
        w = g[pv - 12:pv + 13, pu - 12:pu + 13]; vv, uu = np.nonzero(w < np.percentile(w, 15))
        obs.append((meta, np.array([uu.mean() + pu - 12, vv.mean() + pv - 12])))
    f = lambda p: np.concatenate([rs.project(cam, m, p[None])[0] - c for m, c in obs])
    r = least_squares(f, np.array([I[0], I[1], z0])); return r.x, np.abs(r.fun).max()


def probe(arm, xy, z_ref, above=0.004, below=0.010, thresh=2.5, jump=1.0):
    """One PLUMB hop-touch of a held leg's stud at TCP xy: line_arrive to z_ref + above (z_ref = TCP z of a stud touch on
    plain board top, measured with the same grasp), guarded 1 mm steps down to z_ref - below, back up. Returns (depth below
    z_ref in m (+ = deeper), actual TCP xy at contact, force). Board top ~0, idx2 counterbore floor ~+0.004, hex > ~+0.006."""
    T = rs.state()["T"][arm].copy(); T[:2, 3] = xy; T[2, 3] = z_ref + above
    if not rs.line_arrive(arm, T, tries=3).get("ok"): return None, None, None
    z, p, _ = rs.guarded_down(arm, z_ref - below, step=0.001, thresh=thresh, jump=jump, log=lambda *a: None)
    s = rs.state(); xy_c = s["T"][arm][:2, 3].copy(); probe.last_W = s["wrench"][str(arm)]   # contact wrench (fx..mz)
    rs.line(arm, T, n=1, speed=0.02)
    return z_ref - z, xy_c, p


def comply_twist(arm, c, a, total, step=0.1, fz_t=-2.0, k_lat=6000.0, k_z=2700.0, gain=0.5, max_d=0.0006,
                 mz_stop=1.5, f_stop=12.0, speed=0.01, log=print):
    """Force-compliant screw of a held leg about the line through c along a (unit, up), for legs whose stud is OFF the
    leg axis (the hand must orbit the stud line, and a few mm of error in c builds 6 N/mm sideways).
    Per step (dth = -step: tightening, clockwise from above): rotate the COMMANDED pose about the line, plus a correction
    that relieves lateral force drift (vs the start value, k_lat N/m) and servoes fz to fz_t (press < 0, k_z N/m);
    c moves with each correction (the press is settled to fz_t BEFORE F0 is read). Returns rows (theta, q7, dz_cmd, fz, mz, fx, fy) and the final c.
    Threading = dz_cmd sinking steadily (~0.16 mm/rad for 1 mm pitch) at the target press; riding up = dz_cmd rising."""
    from scipy.spatial.transform import Rotation as Rot
    a = np.asarray(a, float) / np.linalg.norm(a); c = np.asarray(c, float).copy()
    T = rs.state()["T"][arm].copy(); z0 = T[2, 3]
    W, q = rs.wrench(arm)
    for _ in range(6):  # settle the press first: lateral friction scales with it (~0.5 fz), so F0 must be read AT fz_t
        if abs(W[5] - fz_t) < 1.0: break
        T[2, 3] -= np.clip(0.7 * (W[5] - fz_t) / k_z, -max_d, max_d)
        if not rs._arrived(rs.line(arm, T, n=2, speed=speed)): log("settle move failed"); return [], c
        W, q = rs.wrench(arm)
    F0 = np.array(W[3:5]); w0 = rs.state()["hands"][str(arm)]["width_m"]
    sl = rs.SL[arm]; rows = []; th = 0.0; dth = -abs(step) * np.sign(total)
    log(f"start F0 {np.round(F0, 2)} fz {W[5]:+.2f} mz {W[2]:+.3f} jaw {w0:.4f} q7 {q[sl][6]:+.2f}")
    while abs(th) < abs(total) - 1e-9:
        d = np.zeros(3)
        d[:2] = np.clip(-gain * (np.array(W[3:5]) - F0) / k_lat, -max_d, max_d)
        d[2] = np.clip(-gain * (W[5] - fz_t) / k_z, -max_d, max_d)
        R = Rot.from_rotvec(dth * a).as_matrix(); c = c + d
        Tn = T.copy(); Tn[:3, :3] = R @ T[:3, :3]; Tn[:3, 3] = c + R @ (T[:3, 3] + d - c)
        r = rs.line(arm, Tn, n=2, speed=speed)
        if not rs._arrived(r): log("move failed", r.get("why")); break
        T = Tn; th += dth; W, q = rs.wrench(arm, n=1); jaw = rs.state()["hands"][str(arm)]["width_m"]
        row = (th, q[sl][6], T[2, 3] - z0, W[5], W[2], W[3], W[4]); rows.append(row)
        log(" ".join(f"{v:+.4f}" if i == 2 else f"{v:+.2f}" for i, v in enumerate(row)) + f" jaw {jaw:.4f}")
        if abs(W[2]) > mz_stop or np.hypot(*(np.array(W[3:5]) - F0)) > f_stop: log("force stop"); break
        if jaw < w0 - 0.0015: log("jaw dropped: slipping"); break
        if q[sl][6] > 2.75: log("q7 near limit"); break
    return rows, c

def seat_views(ks=(0, 1, 2, 3), back=0.08, log=print):
    """No-contact seated check of standing legs: foot_view of each insert k (snaps/real/inserts_now.npy) from an arm2
    eye `back` m INWARD of it (toward the board centre, z 0.32 above the leg tops), so the outward-leaning leg does not
    hide its own foot. *verified* threaded legs fill their counterbore (thin rim only); a crescent of exposed recess
    beside the leg end = not seated. Leaves arm2 at the last eye: park it afterwards (rs.hover(2, 0.86, 0.30, 0.36))."""
    I = np.load(f"{rs.SNAP}/inserts_now.npy"); c = I[:, :2].mean(0)
    for k in ks:
        d = (I[k, :2] - c) / np.linalg.norm(I[k, :2] - c)
        log(k, foot_view(I[k, :2], f"seat_check_{k}", eye_off=(-back * d[0], -back * d[1], 0.32), log=log))


def bore_descend(arm, b, Hp, s_from, s_to, step=0.001, jump=2.0, thresh=4.0, ph=0.0, gain=1.6, tries=4, fn="leg_axis.json", log=print):
    """Lower a measured-axis leg (leg_axis.json) along unit bore b with its end face ON the bore line through Hp,
    from s_from to s_to (end-face position along b, m), closing the loop on the MEASURED TCP every step
    (lateral-only re-commands, like rs.line_arrive), so the lateral position really holds: plain line/guarded steps let the arm sit 3-6 mm off the
    command (joint 5 tracking deadband). Stops when the resistance p = F.(-b) (relative to the first step) jumps by
    `jump` in a step or exceeds `thresh`. Returns (s reached (measured), p or None, lateral error xyz of the end face)."""
    b = np.asarray(b, float) / np.linalg.norm(b); Hp = np.asarray(Hp, float); first = prev = None; p = None
    for s in np.arange(s_from, s_to - 1e-9, -step):
        goal = align_pose(b, Hp + s * b, ph, fn=fn, arm=arm); cmd = goal.copy()
        for _ in range(tries):   # correct only the LATERAL error: an axial one is the contact itself (don't push harder)
            r = rs.line(arm, cmd, n=2, speed=0.01)
            if not r.get("ok"): raise RuntimeError(f"bore_descend: line refused at s {s:.4f}: {r.get('why')}")
            err = goal[:3, 3] - rs.state()["T"][arm][:3, 3]; err -= (err @ b) * b
            if np.linalg.norm(err) < 0.0008: break
            cmd[:3, 3] += gain * err   # gain > 1: the joint deadband swallows ~half of each small correction
        F, _ = rs.force(arm, 1); pv = float(F @ -b)
        first = pv if first is None else first; pv -= first
        if prev is not None and (pv - prev > jump or pv > thresh): p = pv; break
        prev = pv
    a, e = axis_line(arm, fn=fn); sm = float((e - Hp) @ b)
    return sm, p, (e - Hp) - sm * b


def roll_lying(arm, c, n, dist=0.06, z_top=0.043, press=0.002, speed=0.02, jaw=0.0, log=print):
    """ROLL a lying dowel sideways (e.g. off its touching neighbours in the tray, to free a cross grasp): closed hand,
    tool down with the closing axis along the leg, hover over the leg centre c (xy), guarded down onto its top (expected
    ~z_top), press `press` more, slide `dist` along unit xy n at that height (the leg rolls ~dist/2), lift 5 cm.
    Returns (contact z, end TCP xy)."""
    n = np.asarray(n, float) / np.linalg.norm(n); yaw = np.arctan2(n[0], -n[1])   # closing axis (-cos, -sin)(yaw) along the leg
    if jaw: rs.jaws(arm, jaw)   # jaw > 0: two fingertip contacts `jaw` apart along the leg (more grip than the closed ridge)
    else: rs.grip(arm, 0.0, 10.0)
    r = rs.hover(arm, c[0], c[1], z_top + 0.06, yaws=(yaw, yaw + np.pi, yaw - np.pi), max_joint=1.5)
    if not r.get("ok"): raise RuntimeError(f"hover {r.get('why') or r.get('error')}")
    T = rs.state()["T"][arm].copy(); T[2, 3] = z_top + 0.01; rs.line(arm, T, n=3, speed=0.04)   # fast to 1 cm above
    z, p, _ = rs.guarded_down(arm, z_top - 0.015, thresh=3.0, jump=1.5, log=log)
    if p is None: raise RuntimeError(f"no leg top found down to {z:.4f}")
    log(f"leg top contact z {z:.4f} ({p:.1f} N)")
    T = rs.state()["T"][arm].copy(); T[2, 3] -= press; rs.line(arm, T, n=1, speed=0.01)
    T[:2, 3] += dist * n
    r = rs.line(arm, T, n=max(2, int(dist / 0.01)), speed=speed); log(f"slide ok {r.get('ok')} F {rs.wrench(arm)[0][3:].round(1)}")
    T = rs.state()["T"][arm].copy(); end = T[:2, 3].copy(); T[2, 3] += 0.05; rs.line(arm, T, n=2, speed=0.04)
    return z, end

def spin(arm, rounds, q7_lo=-2.6, q7_hi=2.6, jaw_open=0.07, w_min=0.010, speed=0.25, force=20.0, log=print):
    """FAST SCREWING of a leg that is already CAUGHT and held coaxially (deep top grasp): per round grip 20 N, one q7 move
    to q7_hi (tightening = q7 up), open to jaw_open, swing q7 back to q7_lo IN PLACE (TCP stays on the J7 axis ~ leg
    axis; 2 cm finger clearance). ~15 s/round vs ~4.5 min for screw_job's vision regrip. Seating can't be felt (the
    fin-ray grip slips at ~0.35 N*m): count turns (stud ~10 mm, ~1 mm/rev) and verify with a foot close-up.
    Stops (returns turned rad) if the grip closes narrower than w_min (leg lost). Returns total rad turned."""
    total = 0.0
    for k in range(rounds):
        w = rs.grip(arm, 0.0, force)
        if w is None or w < w_min: log(f"spin: grip {w} < {w_min}: leg lost?"); return total
        q0 = rs.state()["q"][rs.SL[arm].start + 6]; set_q7(arm, q7_hi, speed=speed)
        dq = rs.state()["q"][rs.SL[arm].start + 6] - q0; total += dq
        rs.jaws(arm, jaw_open); set_q7(arm, q7_lo, speed=speed)
        log(f"spin round {k}: grip {w:.4f} turned {dq:.2f} (total {total:.1f} rad)")
    return total

def hook_push(arm, c, n, dist=0.04, open_w=0.025, z_top=0.043, speed=0.015, log=print):
    """Drag a lying dowel OUT OF A CREASE (e.g. jammed against the tray wall, where roll_lying's closed hand just slides
    over it): jaws open to open_w (< leg diameter) CLOSING ACROSS the leg (along unit xy n), hover over the top c,
    guarded down until the fingertips sit on both shoulders, then line `dist` along n (the far-side fingertip hooks the
    leg's shoulder and pulls it along), lift 5 cm. Returns (contact z, end TCP xy). *unverified*"""
    n = np.asarray(n, float) / np.linalg.norm(n); yaw = np.arctan2(n[1], n[0])
    rs.jaws(arm, open_w)
    r = rs.hover(arm, c[0], c[1], z_top + 0.06, yaws=(yaw, yaw + np.pi, yaw - np.pi), max_joint=2.2)
    if not r.get("ok"): raise RuntimeError(f"hover {r.get('why') or r.get('error')}")
    T = rs.state()["T"][arm].copy(); T[2, 3] = z_top + 0.01; rs.line(arm, T, n=3, speed=0.04, plan=True)
    z, p, _ = rs.guarded_down(arm, z_top - 0.012, thresh=3.0, jump=1.5, log=log)
    log(f"hook contact z {z:.4f} p {p}")
    T = rs.state()["T"][arm].copy(); T[:3, 3] += dist * np.array([n[0], n[1], 0.0])
    r = rs.line(arm, T, n=4, speed=speed, plan=True); W, _ = rs.wrench(arm); log("hook drag ok", rs._arrived(r), "F", np.round(W[3:], 1))
    T = rs.state()["T"][arm].copy(); T[2, 3] += 0.05; rs.line(arm, T, n=3, speed=0.04, plan=True)
    return z, T[:2, 3].copy()


def tops(cam, fn=None, zmin=0.15, cell=0.01, min_pts=150):
    """Standing-leg tops seen in one wrist frame (fresh grab if fn is None): wood-coloured points above zmin, binned
    on a `cell` grid, connected components -> [(x, y, z95), ...] highest first. Close overhead frames (~0.1-0.2 m
    above the tops) agree with kinematic grasps to ~1 cm; far frames are biased by cm."""
    from scipy import ndimage
    if fn is None: fn = f"{rs.SNAP}/tops_{cam}.npz"; rs.grab(cam, fn)
    P, C = rs.wrist_cloud(cam, *rs.load_frame(fn)[:3]); C = C.astype(float)
    wood = (C[:, 0] > C[:, 1] + 10) & (C[:, 1] > C[:, 2] + 5) & (C[:, 0] > 60)
    Q = P[wood & (P[:, 2] > zmin) & (P[:, 2] < 0.45)]
    if len(Q) < min_pts: return []
    ij = np.floor((Q[:, :2] - Q[:, :2].min(0)) / cell).astype(int); G = np.zeros(ij.max(0) + 1, int)
    np.add.at(G, (ij[:, 0], ij[:, 1]), 1); lab, n = ndimage.label(G > 3); L = lab[ij[:, 0], ij[:, 1]]; out = []
    for k in range(1, n + 1):
        S = Q[L == k]
        if len(S) < min_pts: continue
        z = np.percentile(S[:, 2], 95); out.append((*S[S[:, 2] > z - 0.01, :2].mean(0), z))
    return sorted(out, key=lambda t: -t[2])
