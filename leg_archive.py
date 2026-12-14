"""ARCHIVE of leg.py functions from REFUTED or superseded stool-threading approaches (contact grids / hop & press
searches / socket-wall probes / world-axis twists / old axis fits). Kept importable for reference; the current recipe
(STOOL.md CURRENT BEST RECIPE) lives in leg.py. Use as `import leg_archive as legA`."""
import time
import numpy as np
from scipy.signal import find_peaks
import rs
from leg import WRIST_TCP, board_z, bore_axis, pix2plane, regrip, stroke   # core helpers


def locate_xy(views, z):
    """World (x, y) of ONE point at known height z seen in several saved wrist frames: views = [(frame_npz, cam,
    (u, v)), ...] (pixel picked by eye in each frame). Least squares on rs.project. Use it for relative alignment
    (stud tip vs bore in the SAME frames): camera calibration errors then cancel to first order."""
    from scipy.optimize import least_squares
    metas = [(rs.load_frame(f)[2], cam, np.asarray(uv, float)) for f, cam, uv in views]
    def res(p):
        return np.concatenate([rs.project(cam, m, np.array([[p[0], p[1], z]]))[0] - uv for m, cam, uv in metas])
    s = least_squares(res, [0.45, 0.35]); return s.x, res(s.x)


def ridges(fn, cam, x0=0.05, x1=0.32, y0=0.45, y1=0.75, zmin=0.015):
    """Dowel crests in a saved wrist frame: {y_slice: [(x, top_z), ...]} (3 mm x bins, 1 cm y slices every 2 cm).
    Dowels lying along y give one peak each per slice; tops read ~0.024 on the tray floor."""
    rgb, d, meta, T = rs.load_frame(fn); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
    Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]; xs = np.arange(x0, x1, 0.003); out = {}
    for yy in np.arange(y0, y1, 0.02):
        S = Q[(Q[:, 1] > yy) & (Q[:, 1] < yy + 0.01)]
        if len(S) < 50: continue
        idx = np.clip(((S[:, 0] - x0) / 0.003).astype(int), 0, len(xs) - 1); prof = np.full(len(xs), -0.02)
        np.maximum.at(prof, idx, S[:, 2])
        p, _ = find_peaks(prof, height=zmin, distance=8, prominence=0.004)
        out[round(yy + 0.005, 3)] = [(round(xs[i] + 0.0015, 3), round(prof[i], 3)) for i in p]
    return out


def touch(arm, x, y, z_start, depth=0.03, step=0.001, thresh=3.0, log=print):
    """Line the TCP to (x, y, z_start) (keeping its orientation), then guarded straight down up to `depth`. Returns the
    TCP z at contact (None if nothing was touched). With a held stud-down leg: touching the flat seat next to a hole
    gives the reference height; over the hole the stud should land >=3 mm lower (inside the countersink)."""
    T = rs.state()["T"][arm].copy(); T[:3, 3] = (x, y, z_start)
    r = rs.line(arm, T, n=2, speed=0.03)
    if not rs._arrived(r): raise RuntimeError(f"touch approach: {r.get('why')}")
    z, p, _ = rs.guarded_down(arm, z_start - depth, step=step, jump=1.5, thresh=thresh, log=log)
    log(f"touch at ({x:.3f},{y:.3f}): z {z:.4f} p {p}")
    return None if p is None else z


def search(arm, pts, z_press, lost=0.8, too_hard=15.0, hop=0.0, stop=True, log=print):
    """Peg-in-hole search with a held stud-down leg: press at commanded TCP z_press (~1 mm below the flat-contact
    height) and step through the xy points pts (COMMANDED poses, first point = start; keep steps <= ~1 mm). After each
    step read the settled fz; the press p = F0 - fz is relative to a free-air read 2 mm above the first point.
    Returns (x, y) of the step where p fell below `lost` N, or None. stop=False: scan every point (a press map, e.g.
    to outline the socket: inside it the stud lands ~5.5 mm lower, so the press vanishes), returns None. CAUTION: each insert sits in a ~36 mm,
    5-6 mm deep socket, so a drop usually means the stud/leg end entered the SOCKET, not the ~6 mm threaded bore.
    Aborts if p > too_hard. ~3 s per step. *verified* Sliding while pressed does NOT move the stud: it sticks to the
    flange and the leg tilts in the soft fin-ray grasp. So use hop > 0 (lift by hop, shift in air, press again; ~7 s
    per point) unless the stud is meant to stay put. With hop, each press is referenced to a free-air read at
    z_press + hop (keep hop > the press depth so that read is off contact)."""
    T = rs.state()["T"][arm].copy(); q = rs.state()["q"]
    def go(x, y, z):
        nonlocal q
        Ti = T.copy(); Ti[:3, 3] = (x, y, z); g = rs.ik_near(arm, Ti, q, steer=False)
        if g is None: raise RuntimeError("search: no IK")
        r = rs._move([q, g], speed=0.02)
        if not r.get("ok"): raise RuntimeError(f"search move: {r.get('why')}")
        q = g; W, _ = rs.wrench(arm, 1); return W[5]
    (x0, y0), rest = pts[0], pts[1:]
    go(x0, y0, z_press + 0.004); F0 = go(x0, y0, z_press + 0.002)   # reference after a DOWNWARD move: the wrench
    p = F0 - go(x0, y0, z_press); log(f"search start press {p:+.2f}")  # bias follows the last motion direction (~5 N)
    if p < 2 * lost: raise RuntimeError(f"search: no contact at z_press ({p:+.2f} N)")
    px, py = x0, y0
    for x, y in rest:
        if hop:   # self-referenced: a driver restart mid-search shifts the bias by ~3 N, so re-read free air per point
            go(px, py, z_press + hop + 0.001); go(x, y, z_press + hop + 0.001); F0 = go(x, y, z_press + hop)
        px, py = x, y
        p = F0 - go(x, y, z_press); log(f"search ({x:.4f},{y:.4f}) press {p:+.2f} t {time.time():.0f}")
        if p < lost and stop: return x, y
        if p > too_hard: raise RuntimeError(f"search: press {p:.1f} N too hard")
    return None


def twist(arm, c, dth, axis, step=0.1, pitch=0.001, speed=0.03, T0=None, watch=False, log=print):
    """Screw a held, seated leg: rotate the tool by dth rad about the line along `axis` (REQUIRED: thread_axis once
    omitted it and silently turned about the VERTICAL through the foot, dragging the hand 3.5-4.7 cm round a leaning leg; pass the
    tilted bore axis for the stool inserts) through c = (x, y[, z]) (the stud /
    insert position, NOT the TCP: the fin-ray holds the leg off-centre, so turning q7 would orbit the stud) while
    lowering the TCP by pitch per turn (M6: 1 mm). dth < 0 = clockwise from above = tightening (q7 rises).
    One joint-space path (rs.follow). Logs the settled wrench (fz, mz) before and after. Returns the follow result
    with r['T_end'] = the COMMANDED end pose (and r['trace'] = _traced rows when watch=True: find catches with drops()). *mistake* Chaining calls from the re-read TCP ratchets the arrival error
    (~1.3 mm per call under load): 18 calls drifted the TCP 2.4 cm down and 2 cm sideways. Pass T0=r['T_end']."""
    from scipy.spatial.transform import Rotation as Rot
    T0 = rs.state()["T"][arm].copy() if T0 is None else T0.copy(); poses = []
    c3 = np.array([c[0], c[1], c[2] if len(c) > 2 else T0[2, 3]], float); ax = np.asarray(axis, float) / np.linalg.norm(axis)
    for th in np.linspace(0, dth, max(2, int(np.ceil(abs(dth) / step)) + 1))[1:]:
        R = Rot.from_rotvec(th * ax).as_matrix()
        Ti = T0.copy(); Ti[:3, :3] = R @ T0[:3, :3]; Ti[:3, 3] = c3 + R @ (T0[:3, 3] - c3) - pitch * abs(th) / (2 * np.pi) * ax
        poses.append(Ti)
    W0, _ = rs.wrench(arm)
    if watch: r, r["trace"] = _traced(arm, lambda: rs.follow(arm, poses, speed=speed))
    else: r = rs.follow(arm, poses, speed=speed)
    W1, _ = rs.wrench(arm)
    log(f"twist {dth:+.2f} ok {r.get('ok')} {r.get('why', '')} fz {W0[5]:+.1f}->{W1[5]:+.1f} mz {W0[2]:+.3f}->{W1[2]:+.3f}")
    r["T_end"] = poses[-1]; r["W_end"] = W1; return r


def _traced(arm, fn, dt=0.05):
    """Run fn() while a thread polls f.state(): returns (fn's result, array of rows (t, q7, fz, mz))."""
    import threading
    rows, done = [], threading.Event()
    def poll():
        while not done.is_set():
            s = rs.f.state()
            if s.get("q14") is not None:
                W = s["wrench"][str(arm)]; rows.append((time.time(), s["q14"][rs.SL[arm].start + 6], W[5], W[2]))
            time.sleep(dt)
    th = threading.Thread(target=poll, daemon=True); th.start()
    try: r = fn()
    finally: done.set(); th.join()
    return r, np.array(rows)


def drops(trace, win=0.15, min_drop=1.2):
    """Sudden press releases in a twist trace (rows t, q7, fz, mz; pressing = fz < 0): q7 positions where fz rose by
    >= min_drop N within win rad of q7 travel. A stud dropping into the thread mouth releases the press at once (D1's
    real catch); a gradual relaxation over >0.5 rad was NOT a catch (D2)."""
    if len(trace) < 3: return []
    q, fz = trace[:, 1], trace[:, 2]; out = []
    for i in range(len(q)):
        j = np.nonzero(np.abs(q[i:] - q[i]) <= win)[0] + i
        if fz[j].max() - fz[i] >= min_drop: out.append((float(q[i]), float(fz[j].max() - fz[i])))
    return out


def foot_top(fn, c, cam="wrist1", r=0.08, z_lo=0.12, z_hi=0.30):
    """Top (x, y, z) of a leg standing in an insert near c, from a grab() npz of a wrist cam ~0.2+ m above the leg
    top (D435 depth is valid there, not closer): the median xy of the top 10 % of cloud points within r of c.
    The lean = top xy - c (a leg seated only in the bore mouth leaned ~11 deg; a threaded one should stand upright)."""
    rgb, d, meta, _ = rs.load_frame(fn); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
    Q = P[(P[:, 2] > z_lo) & (P[:, 2] < z_hi) & (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < r)]
    if len(Q) < 50: return None
    top = Q[Q[:, 2] > np.percentile(Q[:, 2], 90)]
    return (*np.median(top[:, :2], 0), float(np.percentile(Q[:, 2], 95)))


def screw(arm, c, total, dth=-np.pi, width=0.06, pitch=0.001, lift=0.0, mz_stop=None, axis=(0, 0, 1.0), log=print):
    """Screw a THREADED, gripped leg further in by `total` rad (<0 = tighten): twist(dth) about c from COMMANDED
    poses, then regrip (open to `width`, optionally lift by `lift` above the leg top, swing q7 back by -dth,
    re-close), repeat. The TCP follows the thread down by pitch/turn. Start with q7 low enough for one dth
    (tightening raises q7). mz_stop: stop when |mz| after a twist exceeds it (the leg end seating in its socket;
    free threading read ~0.75 N*m incl. bias). Returns the rad turned. Aborts when the hand comes up empty
    (width < 0.0015; a centred wrap on the 3 cm dowel reads 0.0023-0.004, empty 0.0002-0.0004)."""
    T = rs.state()["T"][arm].copy(); done = 0.0
    while abs(done) < abs(total) - 1e-6:
        d = max(dth, total - done) if total < 0 else min(dth, total - done)
        r = twist(arm, c, d, axis, pitch=pitch, T0=T, log=log)
        if not rs._arrived(r): raise RuntimeError(f"screw twist: {r.get('why')}")
        done += d; T = r["T_end"]
        log(f"screw turned {done:+.2f} rad, TCP z {T[2, 3]:.4f}")
        if mz_stop and abs(r["W_end"][2]) > mz_stop: log("screw: torque stop (seated?)"); break
        if abs(done) >= abs(total) - 1e-6: break
        q7 = rs.state()["q"][rs.SL[arm].start + 6]
        w = regrip(arm, q7 + d, width=width, lift=lift, log=log)   # q7 rose by |d| while tightening
        if w is None or w < 0.0015: raise RuntimeError(f"screw: lost the leg (width {w})")
        Rz = np.array([[np.cos(-d), -np.sin(-d), 0], [np.sin(-d), np.cos(-d), 0], [0, 0, 1]])
        T[:3, :3] = Rz @ T[:3, :3]
    return done


def fit_axis(frame, base, cam="wrist2", r=0.015, reach=0.13, zmin=0.04):
    """Axis of a leg standing (or leaning) in an insert, from a grab() frame: least-squares fit of a radius-r
    cylinder whose axis passes through `base` (x, y, z at the socket floor, e.g. insert xy with z 0.004) to the
    wood-coloured (R-B>30) points within `reach` of the base and above zmin (x>0.33 excludes the tray at the time of
    writing). Returns (unit axis a with a_z>0, top point, mean residual m); axis point at height z = base +
    (z-base_z)/a_z*a. *verified* A plain PCA of the surface points is biased ~1.5 cm toward the camera and a grasp
    aimed with it missed; this fit had 3.8 mm residual. *mistake* Along wrist2's line of sight it is still ~2.5 cm off
    (depth bias): check it in a wrist1 view from above, or use axis_from_top_pixel."""
    from scipy.optimize import least_squares
    rgb, d, meta, _ = rs.load_frame(frame); P, C = rs.wrist_cloud(cam, rgb, d, meta); C = C.astype(float)
    b = np.asarray(base, float)
    Q = P[(C[:, 0] - C[:, 2] > 30) & (P[:, 2] > zmin) & (P[:, 2] < 0.3) & (P[:, 0] > 0.33)
          & (np.linalg.norm(P[:, :2] - b[:2], axis=1) < reach)]
    def unit(v): a = np.array([v[0], v[1], 1.0]); return a / np.linalg.norm(a)
    def res(v): D = Q - b; a = unit(v); return np.linalg.norm(D - np.outer(D @ a, a), axis=1) - r
    s = least_squares(res, [0, 0], loss="soft_l1", f_scale=0.005)
    for _ in range(2):
        Q = Q[np.abs(res(s.x)) < 0.01]; s = least_squares(res, s.x, loss="soft_l1", f_scale=0.005)
    a = unit(s.x); return a, b + ((Q - b) @ a).max() * a, float(np.abs(res(s.x)).mean())


def axis_from_top_pixel(frame, uv, base, L=0.222, cam="wrist1"):
    """Axis of a leg leaning in an insert from ONE pixel: the image position uv of its top-end centre in a wrist
    frame taken from ABOVE (arm1 at TCP z ~0.30 over the leg), the base (insert x, y, 0.004 at the socket floor) and
    the leg length L (socket floor to top). Returns (unit axis a, top point). *verified* This beats leg.fit_axis when
    the lean points along wrist2's line of sight (fit_axis was 2.5 cm off there, and two grasps aimed with it missed)."""
    from scipy.optimize import least_squares
    _, _, meta, _ = rs.load_frame(frame); b = np.asarray(base, float)
    def top(v): a = np.array([v[0], v[1], 1.0]); return b + L * a / np.linalg.norm(a)
    s = least_squares(lambda v: rs.project(cam, meta, top(v)[None])[0] - np.asarray(uv, float), [0.0, 0.0])
    t = top(s.x); return (t - b) / L, t


def axis_from_views(views, end=None):
    """3D axis of a held/standing leg from >= 2 wrist frames taken ~60-90 deg apart: views = [(frame_npz, cam,
    [(u, v), ...]), ...] with >= 2 pixels on the leg's image CENTRELINE per view (picked by eye in raw frames). Each
    view gives the plane through its centreline rays; the planes intersect in the axis. end = (frame_npz, cam, (u, v))
    of the leg's lower end centre: returns that end as the axis point closest to its ray. Returns (unit axis a with
    a_z > 0, point on the axis (at the end if given, else the least-norm point))."""
    def ray(fn, cam, uv):
        _, _, meta, _ = rs.load_frame(fn); n = np.array([0, 0, 1.0])
        p0 = pix2plane(cam, meta, np.array([uv], float), n, 0.0)[0]; p1 = pix2plane(cam, meta, np.array([uv], float), n, 0.3)[0]
        return p0, (p1 - p0) / np.linalg.norm(p1 - p0)
    N, D = [], []
    for fn, cam, uvs in views:
        P = np.array([p for uv in uvs for p0, r in [ray(fn, cam, uv)] for p in (p0, p0 + 0.3 * r)])
        n = np.linalg.svd(P - P.mean(0))[2][-1]; N.append(n); D.append(n @ P.mean(0))
    N = np.array(N); a = np.linalg.svd(N)[2][-1]; a = a if a[2] > 0 else -a
    x = np.linalg.lstsq(np.vstack([N, a]), np.r_[D, 0.0], rcond=None)[0]
    if end is not None:
        p0, r = ray(*end); w = x - p0; b = a @ r; t = (b * (r @ w) - (w @ a)) / (1 - b * b); x = x + t * a
    return a, x


def centreline(fn, cam, c, zs, half=45):
    """Leg centreline pixels in a saved wrist frame, found automatically: at each height z in zs, sample the image
    across the projected vertical line through c = (x, y) (±half px), keep the wood run (R-B>15, R>110) nearest the
    line and return its centre. Use heights where the leg does NOT overlap the board/tray in the image. Feeds
    axis_from_views (pixels, not px offsets); returns [(u, v), ...] for the heights where a run was found."""
    rgb, _, meta, _ = rs.load_frame(fn); I = rgb.astype(int); H, W = I.shape[:2]
    wood = (I[..., 0] - I[..., 2] > 15) & (I[..., 0] > 110); out = []
    for z in zs:
        p0, p1 = rs.project(cam, meta, np.array([[c[0], c[1], z], [c[0], c[1], z + 0.01]]))
        t = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-t[1], t[0]])
        s = np.arange(-half, half + 1); px = np.rint(p0 + s[:, None] * n).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        m = np.zeros(len(s), bool); m[ok] = wood[px[ok, 1], px[ok, 0]]
        idx = np.nonzero(m)[0]
        if len(idx) < 5: continue
        runs = np.split(idx, np.nonzero(np.diff(idx) > 2)[0] + 1)
        r = min(runs, key=lambda r: abs(s[r].mean()) if len(r) >= 5 else 1e9)
        if len(r) >= 5: out.append(tuple(p0 + s[r].mean() * n))
    return out


def catch(arm, c, T, back=0.6, step=0.1, log=print):
    """Thread-catch probe on a pressed, vertical leg: back-turn (unscrew, dth > 0) in `step` rad twists about the vertical
    through c from COMMANDED pose T, logging the settled fz after each. A stud dropping into the thread mouth makes
    the press vanish SUDDENLY (fz jumps toward 0 within one step: D1's real catch); a gradual relaxation is not a
    catch. Returns (fz list starting with the pre-turn value, commanded end pose)."""
    fz = [rs.wrench(arm)[0][5]]
    for _ in range(int(round(back / step))):
        r = twist(arm, c, +step, (0, 0, 1.0), pitch=0, T0=T, log=log)
        if not rs._arrived(r): break
        T = r["T_end"]; fz.append(r["W_end"][5])
    log("catch fz", np.round(fz, 2).tolist()); return fz, T


def pivot(arm, b, n=8, speed=0.02, log=print):
    """Swing the TCP (orientation kept) along the arc about point b = (x, y, z) from where it is to straight above b.
    Only for an OPEN jaw ring around a leaning leg (upright_grasp). NOT for a gripped leg: the fin-ray grip locks the
    lean relative to the hand, so this just translates the tilted leg and drags the board (D1: 2.5 cm, tilt
    unchanged); use upright() instead. Logs the wrench [fx, fy, fz] at the end. Returns the follow() result."""
    T = rs.state()["T"][arm]; b = np.asarray(b, float); d = T[:3, 3] - b; L = np.linalg.norm(d)
    u = d[:2] / max(np.linalg.norm(d[:2]), 1e-9); t0 = np.arccos(d[2] / L)
    poses = []
    for t in np.linspace(t0, 0, n)[1:]:
        P = T.copy(); P[:3, 3] = b + L * np.array([np.sin(t) * u[0], np.sin(t) * u[1], np.cos(t)]); poses.append(P)
    r = rs.follow(arm, poses, speed=speed); log("pivot", round(np.degrees(t0), 1), "deg -> 0, W", np.round(rs.wrench(arm)[0][3:], 2).tolist())
    return r


def thread_axis(arm, c, axis, total, step=0.2, back=0.05, pitch=0.001, press_mm=1.0, k_ax=2700.0, g_lat=0.0,
                max_rise=0.003, mz_stop=1.5, f_lat_stop=12.0, max_dev=0.005, log=print):
    """Screw a held leg whose stud touches the bore by rotating the TCP about the LEG AXIS line (point c (3D) on the
    leg axis, direction `axis` = bore up), not about q7 (the fin-ray holds the leg cm off the tool axis, so q7 turns
    orbit the stud). Press press_mm along -axis, back-turn `back` rad, then tighten in `step` twists (chained
    commanded poses, feed pitch per turn) up to `total` rad or an IK refusal. COMPLIANT: after each step the TCP
    moves along the axis by half of (press error / k_ax) to hold the starting press, and sideways by -g_lat * (lateral
    force change) (m/N; keep 0: at 3e-4 it ran away 1 mm/step, the fx/fy bias rotates with the tool) (c follows); each correction is capped at 1 mm. Without
    this the press grew ~1.8 N per 0.2 rad (the rotation line is mm off the true leg axis). Stops when the summed rise
    exceeds max_rise (riding up, not threading), or mz < -mz_stop N·m / lateral force change > f_lat_stop N (jam), or the actual TCP is > max_dev from the command. Returns rows (turned, fz, mz, rise, lateral shift xy)."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); c = np.asarray(c, float).copy(); T = rs.state()["T"][arm].copy()
    T[:3, 3] -= press_mm * 1e-3 * ax; rs.line(arm, T, n=2, speed=0.01)
    W, _ = rs.wrench(arm); ref = W.copy(); log(f"pressed: fz {W[5]:+.2f} mz {W[2]:+.3f}")
    rows = [(0.0, W[5], W[2], 0.0, 0.0, 0.0)]
    r = twist(arm, c, back, ax, step=0.1, pitch=0.0, T0=T, log=log)
    if r.get("ok"): T = r["T_end"]          # a refused back-turn never ran: don't start from its end pose
    turned, rise, lat = 0.0, 0.0, np.zeros(3)
    while turned < total - 1e-6:
        r = twist(arm, c, -step, ax, step=0.1, pitch=pitch, T0=T, log=log)
        if not r.get("ok"): log("twist refused (joint range?)"); break
        T, W = r["T_end"].copy(), r["W_end"]; turned += step
        dev = np.linalg.norm(rs.state()["T"][arm][:3, 3] - T[:3, 3])   # *mistake* thread4 ended 3.5 cm off the line, all steps 'ok'
        if dev > max_dev: log(f"TCP {dev * 1e3:.1f} mm off the commanded pose: stop"); break
        up = float(np.clip(0.5 * (ref[5] - W[5]) / k_ax, -0.001, 0.001))
        sh = np.r_[np.clip(-g_lat * (W[3:5] - ref[3:5]), -0.001, 0.001), 0.0]; sh -= (sh @ ax) * ax
        T[:3, 3] += up * ax + sh; c += sh; rise += up; lat += sh
        rows.append((-turned, W[5], W[2], rise, lat[0], lat[1]))
        log(f"  turned {turned:.1f} rise {rise * 1e3:+.2f} mm lat {np.round(lat[:2] * 1e3, 2)} mm")
        if rise > max_rise: log("rising: riding up, not threading, stop"); break
        if W[2] < -mz_stop or np.linalg.norm(W[3:5] - ref[3:5]) > f_lat_stop:   # jammed / board stop loaded: don't force it
            log(f"load stop: mz {W[2]:+.2f} lateral dF {np.linalg.norm(W[3:5] - ref[3:5]):.1f} N"); break
    return rows


def lying(fn, cam, box, inserts=None, zr=(0.0, 0.04)):
    """A dowel lying on the table in a saved wrist frame: cloud points with z in zr inside box (x0,x1,y0,y1), minus
    the board (points within 0.12 m of the centre of `inserts` along both square axes) -> PCA. Returns (end0, end1,
    axis unit xy, top z median, n). Ends are 1st/99th percentiles along the axis (the stud end is not told apart)."""
    rgb, d, meta, T = rs.load_frame(fn); P, _ = rs.wrist_cloud(cam, rgb, d, meta); x0, x1, y0, y1 = box
    Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > zr[0]) & (P[:, 2] < zr[1])]
    if inserts is not None:
        H = np.asarray(inserts)[:, :2]; c = H.mean(0); u = (H[1] - H[0]) / np.linalg.norm(H[1] - H[0])
        v = np.array([-u[1], u[0]]); D = Q[:, :2] - c
        Q = Q[(np.abs(D @ u) > 0.12) | (np.abs(D @ v) > 0.12)]
    m = Q[:, :2].mean(0); _, _, Vt = np.linalg.svd(Q[:, :2] - m); a = Vt[0]; s = (Q[:, :2] - m) @ a
    return m + np.percentile(s, 1) * a, m + np.percentile(s, 99) * a, a, float(np.median(Q[:, 2])), len(Q)


def held_dip(arm, g, ends=(0.10, -0.12), n=21, col=0):
    """Lowest z of a horizontally held leg's ends (along tool x, at the given signed distances from the TCP) over
    the joint-interpolated path from the current q to g. Use before a swing with a leg held across the jaws."""
    q = rs.state()["q"]; qs = [(q + (g - q) * t).tolist() for t in np.linspace(0, 1, n)]
    Ts = np.array(rs.f.fk(q14s=qs)["tips"][str(arm)])
    return float(min((Ts[:, :3, 3] + e * Ts[:, :3, col])[:, 2].min() for e in ends))   # col 2: leg along tool z (deep grasp)


def socket_edges(bore, arm=1, r_lo=0.001, r_hi=0.026, iters=5, hop=0.014, thresh=2.5, log=print):
    """Socket centre by HOP TOUCHES (vertical only: sideways sweeps pivot the leg in the fin-ray grasp). Call with a
    held, bore-aligned stud resting on the socket floor. Along world +x, +y, -x, -y a binary search on the radius
    classifies each touch as socket floor (depth > -3 mm vs the start contact) or board top (~6 mm higher) and
    brackets the wall. hop 14 mm: the board top is ~7 mm above the floor and held-leg lines end ~2 mm low, so the old 9 mm hop dragged the stud over the lip and SHOVED THE BOARD 3.7 cm (an arm2 press anchor did not stop it). (thresh 2.5 N: free-air drift reaches ~1.5 N over 8-13 steps, and 1.5 tripped falsely). `bore` = the unit bore axis (up) used for the touches. Returns (centre offset xy (m) relative to the start contact, edges {deg: radius})."""
    bore = np.asarray(bore, float) / np.linalg.norm(bore); T0 = rs.state()["T"][arm].copy(); edges = {}

    def probe(off):
        T = rs.state()["T"][arm].copy(); T[:3, 3] += hop * bore; rs.line(arm, T, n=2, speed=0.01)
        T = T0.copy(); T[:3, 3] += hop * bore + np.r_[off, 0.0]; rs.line(arm, T, n=2, speed=0.01)
        T[:3, 3] -= (hop - 0.010) * bore; rs.line(arm, T, n=1, speed=0.01)   # fast to ~3 mm above the board top
        s, p, _ = rs.guarded(arm, -bore, 0.014, step=0.001, jump=0.8, thresh=thresh, log=lambda *a: None)
        return None if p is None else float((T0[:3, 3] - rs.state()["T"][arm][:3, 3]) @ bore)

    for deg in (0, 90, 180, 270):
        u = np.r_[np.cos(np.radians(deg)), np.sin(np.radians(deg))]; lo, hi = r_lo, r_hi
        for _ in range(iters):
            r = (lo + hi) / 2; d = probe(r * u)
            floor = d is not None and d > -0.003
            log(f"edge {deg:3d} r {r*1e3:5.1f} mm depth {'none' if d is None else f'{d*1e3:+.1f}'} -> {'floor' if floor else 'top'}")
            lo, hi = (r, hi) if floor else (lo, r)
        edges[deg] = (lo + hi) / 2
    d = probe(np.zeros(2))   # back at the start: a depth far from 0 means the leg pivoted/slipped in the grasp
    log(f"start re-touch depth {'none' if d is None else f'{d*1e3:+.1f}'} mm")
    off = np.r_[edges[0] - edges[180], edges[90] - edges[270]] / 2
    log(f"edges {dict((k, round(v*1e3, 1)) for k, v in edges.items())} -> centre offset {np.round(off*1e3, 1)} mm")
    return off, edges


def catch_test(B, centre, off, T0, arm=1, hop=0.003, back=0.4, tighten=1.5, lift=0.004, cam="wrist2", z_max=None, log=print):
    """Thread-catch test at xy offset `off` from the contact pose T0 (held, bore-aligned stud): hop, shift, guarded
    touch along -bore, back-turn `back`, tighten `tighten` rad (q7 strokes), then lift `lift` up the bore and compare
    the board-top height near B (camera `cam`, which must see B) before/after. z_max: skip the twist when the contact
    TCP z is above it (stud on the board top). Returns (rise m or None, contact
    TCP). On no catch it lowers back and unwinds the tighten (q7 range)."""
    bore = bore_axis(B, centre, 8.5)
    h = max(float((rs.state()["T"][arm][:3, 3] - T0[:3, 3]) @ bore), 0.0) + hop   # never descend unguarded
    T = rs.state()["T"][arm].copy(); T[:3, 3] += hop * bore; rs.line(arm, T, n=2, speed=0.01)
    T = T0.copy(); T[:3, 3] += h * bore + np.r_[off, 0.0]; rs.line(arm, T, n=2, speed=0.01)
    p = None
    if h > hop + 0.001: s, p, _ = rs.guarded(arm, -bore, h - hop, step=0.001, jump=0.8, thresh=1.5, log=lambda *a: None)
    if p is None: s, p, _ = rs.guarded(arm, -bore, hop + 0.006, step=0.0005, jump=0.8, thresh=1.5, log=lambda *a: None)
    if p is None: log(f"catch {np.round(np.asarray(off)*1e3,1)}: no contact"); return None, None
    Tc = rs.state()["T"][arm].copy()
    if z_max is not None and Tc[2, 3] > z_max:   # on the board top, not the socket floor: twisting would turn the board
        log(f"catch {np.round(np.asarray(off)*1e3,1)}: contact z {Tc[2,3]:.4f} > z_max {z_max:.4f}, skipped"); return None, Tc
    stroke(arm, -back, log=lambda *a: None); stroke(arm, tighten, log=lambda *a: None)
    z0 = board_z(cam, B); T = rs.state()["T"][arm].copy(); T[:3, 3] += lift * bore
    rs.line(arm, T, n=2, speed=0.01); z1 = board_z(cam, B)
    rise = None if z0 is None or z1 is None else z1 - z0
    log(f"catch {np.round(np.asarray(off)*1e3,1)}: contact z {Tc[2,3]:.4f}, board rise {None if rise is None else round(rise*1e3,2)} mm")
    if rise is None or rise < 0.0015:
        T[:3, 3] -= lift * bore; rs.line(arm, T, n=2, speed=0.01); stroke(arm, back - tighten, log=lambda *a: None)
    return rise, Tc


def view_grid(fns, A, out, half=(40, 40), size=(90, 60), zoom=5, cam="wrist2"):
    """Stud-vs-hole check, step 1: 5x NEAREST crops (10 px grid) of each low side-view frame around rs.project(A),
    tiled into `out` (workspace path, for rs.show). Read by eye per tile the leg-band centreline v and the hole
    centre v in crop px (cams are rolled 90 deg: world-up = image +u, lateral = image v)."""
    from PIL import Image, ImageDraw
    tiles = []
    for fn in fns:
        rgb, _, meta, _ = rs.load_frame(fn); u, v = rs.project(cam, meta, np.asarray(A, float)[None])[0]
        u0, v0 = int(u) - half[0], int(v) - half[1]
        t = Image.fromarray(rgb).crop((u0, v0, u0 + size[0], v0 + size[1])).resize((size[0] * zoom, size[1] * zoom), Image.NEAREST)
        dr = ImageDraw.Draw(t)
        for k in range(0, size[0], 10): dr.line([(k * zoom, 0), (k * zoom, size[1] * zoom)], fill=(0, 255, 255))
        for k in range(0, size[1], 10): dr.line([(0, k * zoom), (size[0] * zoom, k * zoom)], fill=(0, 255, 255))
        tiles.append(t)
    img = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    for i, t in enumerate(tiles): img.paste(t, (i * tiles[0].width, 0))
    img.save(out); return out


def tool_axis_px(cam, intrinsics, s, lateral=(0.0, 0.0)):
    """Pixels in a wrist frame of tool-frame points TCP + lateral(tool x, y) + s * tool z (s array, m below the TCP).
    Needs no world pose (the camera is rigid to the hand), so it works even when the joint state is missing. The
    q7 axis is tool z: a held leg's offset from it shows as its end cap vs tool_axis_px(..., tip_below)."""
    meta = {"pose": np.eye(4), "intrinsics": intrinsics}
    pts = [WRIST_TCP + (lateral[0], lateral[1], si) for si in np.atleast_1d(s)]
    return rs.project(cam, meta, np.asarray(pts) + rs.ARM_OFFSET[int(cam[-1])])


def hop_search(arm, axis, T0, offsets, hop=0.0015, depth=0.008, drop=0.002, log=print):
    """Find a bore by CONTACT DEPTH: T0 = the pose where the held stud touched (e.g. right after rs.guarded),
    offsets = world xy shifts (m) to try in order. Per point: hop up `hop` along axis, move to T0 + offset (absolute
    commands from T0, so arrival errors don't ratchet), guarded descent along -axis (1 mm steps, up to hop + depth).
    Returns (offset, depth below T0 (m), T_contact) for the first point whose contact is >= drop deeper than T0
    (the stud dropped into the hole), else (None, None, None). A tip on the socket floor vs in the bore differ ~5 mm."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    for off in offsets:
        T = np.array(T0, float).copy(); T[:3, 3] += hop * ax
        if not rs.line(arm, T, n=2, speed=0.015).get("ok"): log("hop refused"); break
        T[:2, 3] += off
        if not rs.line(arm, T, n=2, speed=0.015).get("ok"): log("shift refused", off); break
        s, p, _ = rs.guarded(arm, -ax, hop + depth, step=0.001, jump=1.0, thresh=3.0, log=lambda *a: None)
        Tc = rs.state()["T"][arm]; dz = float((T0[:3, 3] - Tc[:3, 3]) @ ax)
        log(f"off {np.round(np.asarray(off) * 1e3, 1).tolist()} mm: contact {dz * 1e3:+.1f} mm below T0 (p {p})")
        if p is not None and dz >= drop: return np.asarray(off), dz, Tc
        if p is None: log("no contact within range: stopping"); break
    return None, None, None


def press_search(arm, axis, T0, offsets, hop=0.002, press=0.001, p_hole=1.0, log=print):
    """Faster bore search than hop_search (~8 s/point vs ~25): per offset hop up, move over, then ONE line to
    T0 + offset - press along axis (1 mm below the floor contact) and read the axial press p (always approached
    from above, so the bias is consistent). On the floor the fin-ray gives a few N; over the bore the stud sinks and
    p stays ~0 (p = press minus a free-air read 0.5 mm above the floor, both after downward moves). Returns (offset, p) for the first p < p_hole (confirm with rs.guarded), else (None, None).
    Logs p per point; the floor's p map also shows slopes (a countersink side reads lower p)."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); d = -ax
    for off in offsets:
        T = np.array(T0, float).copy(); T[:3, 3] += hop * ax
        if not rs.line(arm, T, n=2, speed=0.015).get("ok"): log("hop refused"); break
        T[:2, 3] += off
        if not rs.line(arm, T, n=2, speed=0.015).get("ok"): log("shift refused", off); break
        T[:3, 3] -= (hop - 0.0005) * ax                     # free-air reference 0.5 mm above the floor, also
        if not rs.line(arm, T, n=2, speed=0.01).get("ok"): log("ref refused", off); break   # reached from above
        F0, _ = rs.force(arm, n=1)
        T[:3, 3] -= (0.0005 + press) * ax
        if not rs.line(arm, T, n=2, speed=0.01).get("ok"): log("press refused", off); break
        F, _ = rs.force(arm, n=1); p = float((np.asarray(F) - np.asarray(F0)) @ d)
        log(f"off {np.round(np.asarray(off) * 1e3, 1).tolist()} mm: p {p:+.2f} N")
        if p < p_hole: return np.asarray(off), p
    return None, None


def hex_offsets(r_max, pitch, first=(0.0, 0.0)):
    """Hex-grid xy offsets (m) within r_max, ordered by distance from `first` (the most likely position)."""
    k = int(np.ceil(r_max / pitch)) + 1; pts = []
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            p = pitch * np.array([i + 0.5 * j, j * np.sqrt(3) / 2])
            if np.linalg.norm(p) <= r_max + 1e-9: pts.append(p)
    return sorted(pts, key=lambda p: np.linalg.norm(p - np.asarray(first)))


def lean_from_top(fn, ins, cam="wrist1", r=0.09, z_lo=0.08, z_hi=0.235, bias=0.0095):
    """Standing-leg axis from ONE near-overhead wrist frame `fn` (e.g. arm1 hover (0.50,0.32,0.40) for insert A):
    median of leg points in 2 cm height slices within r of the insert xy `ins`, each shifted `bias` away from the
    camera (visible half-cylinder), line-fitted. Side views can't do this (no x, and once a wrong y sign).
    Returns (a (unit, up), point at z 0, tilt deg) or None."""
    rgb, d, meta, _ = rs.load_frame(fn); P, _ = rs.wrist_cloud(cam, rgb, d, meta)
    cam_xy = np.array(meta["pose"])[:2, 3]; rr = np.linalg.norm(P[:, :2] - np.asarray(ins)[:2], axis=1); pts = []
    for z0 in np.arange(z_lo, z_hi, 0.02):
        m = (rr < r) & (P[:, 2] > z0) & (P[:, 2] < z0 + 0.02)
        if m.sum() < 50: continue
        c = np.median(P[m], 0); h = cam_xy - c[:2]; h /= np.linalg.norm(h); pts.append(np.r_[c[:2] - bias * h, c[2]])
    if len(pts) < 3: return None
    pts = np.array(pts); zc = pts[:, 2] - pts[:, 2].mean()
    a = np.array([np.polyfit(zc, pts[:, 0], 1)[0], np.polyfit(zc, pts[:, 1], 1)[0], 1.0]); a /= np.linalg.norm(a)
    p = pts.mean(0); return a, p + a * (0.0 - p[2]) / a[2], float(np.degrees(np.arccos(a[2])))


def gradient_search(arm, axis, T0, start, best, step=0.0015, hop=0.0015, depth=0.012, drop=0.0025, iters=14, log=print):
    """Greedy contact-depth climb toward a socket/bore (use after hop_search finds a slope, e.g. the stud sliding down
    a rounded socket lip). T0 = first contact pose, start = xy offset (m) of the deepest known point with depth `best`
    (m below T0 along axis). Per iteration probes the 4 unvisited neighbours `step` away (hop up, shift, guarded
    descent) and moves to the deepest; stops on a jump >= drop over the current best (returns it), a plateau, or iters.
    *verified* led leg P from a flat first touch down a ~10 deg ramp to a ~2 mm pit (~20 s/probe). Returns (offset, depth)."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); T0 = np.asarray(T0, float)
    def depth_at(off):
        T = T0.copy(); T[:3, 3] += hop * ax
        if not rs._arrived(rs.line(arm, T, n=2, speed=0.015)): raise RuntimeError("hop refused")
        T[:2, 3] += off
        if not rs._arrived(rs.line(arm, T, n=2, speed=0.015)): raise RuntimeError("shift refused")
        rs.guarded(arm, -ax, hop + depth, step=0.001, jump=1.0, thresh=3.0, log=lambda *a: None)
        dz = float((T0[:3, 3] - rs.state()["T"][arm][:3, 3]) @ ax)
        log(f"off {np.round(np.asarray(off) * 1e3, 2).tolist()} mm: {dz * 1e3:+.1f} mm"); return dz
    key = lambda o: tuple(np.round(np.asarray(o) / step).astype(int))
    cur = np.asarray(start, float); seen = {key(cur): best}
    for _ in range(iters):
        cand = []
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o = cur + step * np.array(d)
            if key(o) in seen: continue
            dz = depth_at(o); seen[key(o)] = dz; cand.append((dz, o))
            if dz > best + drop: return o, dz
        if not cand: break
        dz, o = max(cand, key=lambda t: t[0])
        if dz <= best + 1e-4: break
        cur, best = o, dz
    return cur, best


def socket_walls(arm, axis, T0, start, dirs=((1, 0), (-1, 0), (0, 1), (0, -1)), hop=0.0015, dist=0.02, jump=1.0,
                 thresh=2.5, log=print):
    """Locate a socket by its WALL: T0 = pose where the held stud rests on the socket floor (commanded), start =
    xy offset (m) from T0 to begin each probe from. Per world direction: hop `hop` up along axis, go to T0+start,
    guarded lateral move (1 mm steps) until the stud hits the wall. The wall contacts lie on a circle of radius
    (socket - stud)/2 ~13 mm; returns (centre offset xy from T0 (m), [(dir, hit offset xy or None)]). Anchor the
    board first (lateral pushes slide it)."""
    hits = []; ax = np.asarray(axis, float)
    for d in dirs:
        T = T0.copy(); T[:3, 3] += hop * ax; T[:2, 3] += start
        if not rs.line(arm, T, speed=0.02).get("ok"): raise RuntimeError("socket_walls: move to start")
        dv = np.array([d[0], d[1], 0.0]); s, p, _ = rs.guarded(arm, dv, dist, step=0.001, jump=jump, thresh=thresh, log=lambda *a: None)
        hit = None if p is None else np.asarray(start) + s * dv[:2]; hits.append((d, hit))
        log(f"wall dir {d}: {'none' if hit is None else np.round(hit * 1000, 1)} mm (p {p})")
    P = np.array([h for _, h in hits if h is not None])
    if len(P) < 3: return None, hits
    A = np.c_[2 * P, np.ones(len(P))]; c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:2]   # circle fit
    return c, hits


def spiral_seat(arm, axis, T0, r_max=0.009, pitch=0.0015, seg=0.0015, dz=0.0, hop=0.002, p_drop=0.8, f_lat=9.0,
                p_max=12.0, r0=0.0, log=print):
    """*refuted (2026-10-03)*: pressed, the stud does NOT slide (lat force is spring-like, the fin-ray flexes): use hop_search.
    Find an insert's hex recess with the stud SLID over the face: from the touch pose T0 (insert_job's guarded stop,
    stud tip on the brass/wood), keep the leg pressed (fin-ray deep grasp ~2-3 N/mm) at T0 - dz along `axis` and walk
    an outward Archimedean spiral (ring spacing `pitch`) in `seg` steps. Stops when the axial press drops below
    p_drop (stud over the hole) or the lateral force rises by f_lat (stud caught on the hex edge), then confirms with
    a guarded descent along -axis. Returns (offset xy or None, drop m). ~2.5 s per step vs ~20 s per press_search
    point. Aborts (None) if the press exceeds p_max (a step up / jammed). r0: start the spiral at that radius (resume).
    Sliding friction alone reads lat ~4-6.5 N (I0, ~3 N press): f_lat 4 gave false candidates (drops ~1 mm)."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); d = -ax
    T = np.array(T0, float).copy(); T[:3, 3] += hop * ax
    if not rs.line(arm, T, n=2, speed=0.015).get("ok"): log("hop refused"); return None, 0.0
    F0, _ = rs.force(arm, n=1); F0 = np.asarray(F0)
    T[:3, 3] = np.array(T0)[:3, 3] - dz * ax
    if not rs.line(arm, T, n=2, speed=0.01).get("ok"): log("press refused"); return None, 0.0
    th, k = 2 * np.pi * r0 / pitch, 0
    while True:
        r = pitch * th / (2 * np.pi)
        if r > r_max: return None, 0.0
        off = np.array([r * np.cos(th), r * np.sin(th)])
        Tk = T.copy(); Tk[:2, 3] += off
        if not rs.line(arm, Tk, n=1, speed=0.01).get("ok"): log("step refused", off); return None, 0.0
        F = np.asarray(rs.force(arm, n=1)[0]) - F0; p = float(F @ d); lat = float(np.linalg.norm(F - (F @ ax) * ax))
        if k == 0: lat0 = lat
        log(f"off {np.round(off * 1e3, 1).tolist()} mm p {p:+.2f} lat {lat:.2f}")
        if p > p_max: log("press too high"); return None, 0.0
        if p < p_drop or lat - lat0 > f_lat:
            s, f, _ = rs.guarded(arm, d, 0.012, step=0.001, jump=1.5, thresh=4.0, log=lambda *x: None)
            drop = float((np.array(T0)[:3, 3] - rs.state()["T"][arm][:3, 3]) @ ax)
            log("candidate", np.round(off * 1e3, 1).tolist(), "drop mm", round(drop * 1e3, 1))
            if drop >= 0.005: return off, drop
            Tk2 = Tk.copy(); Tk2[:3, 3] += hop * ax          # not it: lift, back onto the spiral, keep going
            rs.line(arm, Tk2, n=2, speed=0.015); rs.line(arm, Tk, n=2, speed=0.01)
        k += 1; th += seg / max(r, seg)   # constant arc length per step (seg / r radians)


# moved from leg.py (refuted low-side-view reading)
def grid_crop(fn, A, out, h=40, S=6, du=10, cam="wrist2"):
    """Read-by-eye helper for low side views: nearest-upscaled crop (S x) around rs.project(A) shifted du px in u, with
    5 px grid lines (yellow every 10, labelled in ORIGINAL pixel coordinates). Returns (proj(A) px, J) with J rows =
    d(u, v) per mm of world x, y, z. Leg-minus-hole in mm: lstsq of the v rows over 2+ views (see leg_minus_hole)."""
    from PIL import Image, ImageDraw
    rgb, _, meta, _ = rs.load_frame(fn); A = np.asarray(A, float); p0 = rs.project(cam, meta, A[None])[0]
    J = np.array([rs.project(cam, meta, (A + e)[None])[0] - p0 for e in np.eye(3) * 1e-3])
    u0, v0 = p0.astype(int); u0 += du
    im = Image.fromarray(rgb).crop((u0 - h, v0 - h, u0 + h, v0 + h)).resize((2 * h * S,) * 2, Image.NEAREST); dr = ImageDraw.Draw(im)
    for k in range(0, 2 * h, 5):
        c = (255, 255, 0) if k % 10 == 0 else (90, 90, 90)
        dr.line([(k * S, 0), (k * S, 2 * h * S)], fill=c); dr.line([(0, k * S), (2 * h * S, k * S)], fill=c)
        if k % 10 == 0: dr.text((k * S + 2, 2), str(u0 - h + k), fill=c); dr.text((2, k * S + 2), str(v0 - h + k), fill=c)
    im.save(out); return p0, J

def stud_touch(arm, xy, z_top, clear=0.012, thresh=3.0, log=print):
    """REFUTED: at a safe ~2.5 N touch the coupled friction (~as big as the press) and moment noise put the contact
    line ~0.6 m off; mm accuracy would need ~20 N, which slips a deep grasp. Use a probe ring at the eccentricity instead.
    Find an off-axis (eccentric) stud by touch: put the held leg's measured end face (leg_axis.json) `clear` above
    a FLAT spot (xy, surface z_top), guarded-descend until the stud tip touches, and take the stud xy from the contact
    force line (rs.contact_line, ~1 mm). Re-saves leg_axis.json with the STUD TIP as the axis point, so align_pose /
    bore_descend then steer the stud itself onto the bore line. Lifts back `clear` afterwards. Returns the stud tip
    (world, at contact) or None (no clean vertical contact)."""
    a, e = leg.axis_line(arm); T = rs.state()["T"][arm].copy(); T[:3, 3] += np.r_[xy[0], xy[1], z_top + clear] - e
    if not rs.line_arrive(arm, T, tries=3).get("ok"): raise RuntimeError("stud_touch: approach failed")
    W0 = rs.wrench(arm)[0]
    z, p, _ = rs.guarded_down(arm, rs.state()["T"][arm][2, 3] - clear - 0.004, thresh=thresh, jump=1.5)
    W = rs.wrench(arm)[0]; r, dF = rs.contact_line(W, W0); Tc = rs.state()["T"][arm]
    log("stud_touch z", round(z, 4), "p", p, "dF", np.round(dF, 2).tolist(), "r", np.round(r, 4).tolist())
    ok = abs(dF[2]) > 2.0 and np.hypot(dF[0], dF[1]) < 0.6 * abs(dF[2])   # vertical, either sign convention
    tip = None
    if ok:
        tip = np.r_[Tc[:3, 3][:2] + r[:2], z_top]
        a_now, e_now = leg.axis_line(arm); leg.save_axis(arm, a_now, tip, note="stud tip by stud_touch")
        log("stud tip", np.round(tip, 4).tolist(), "off end-face axis mm", np.round((tip - e_now)[:2] * 1e3, 1).tolist())
    U = rs.state()["T"][arm].copy(); U[2, 3] += clear; rs.line(arm, U, n=2, speed=0.02)
    return tip
