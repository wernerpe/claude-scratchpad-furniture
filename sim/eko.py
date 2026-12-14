"""Eko helpers: snapshot cameras to files. Usage: from eko import *"""
import base64, inspect, json, os, re, socket, sys, io, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from franka import Franka
import numpy as np
from PIL import Image

f = Franka(timeout_s=60)  # default 600s once hung the tool for 30 min
_f_move = f.move
def _move_long(*a, **k):
    """/move blocks until the motion ends; slow carries (route_carry at 0.03) exceed 60 s. Allow 240 s for moves only
    (in the foreground the 30 s tool limit still applies; long moves belong in bg)."""
    f.timeout_s = 240
    try: return _f_move(*a, **k)
    finally: f.timeout_s = 60
f.move = _move_long
SNAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snaps")

def look(cam="ext_top", save=True):
    """Return (rgb uint8 HxWx3, depth_m float HxW, meta). Saves snaps/<cam>.png"""
    import time
    for _ in range(6):  # renderer flakes with EGL_BAD_ACCESS sometimes; retry
        r = f.look(cam)
        if r.get("ok"): break
        time.sleep(0.5)
    else: raise RuntimeError(str(r)[:300])
    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(r["rgb_png"]))).convert("RGB"))
    d = np.array(Image.open(io.BytesIO(base64.b64decode(r["depth_png16"])))).astype(np.float32) / 1000.0
    if save:
        os.makedirs(SNAP, exist_ok=True)
        Image.fromarray(rgb).save(f"{SNAP}/{cam}.png")
    meta = {k: v for k, v in r.items() if k not in ("rgb_png", "depth_png16")}
    return rgb, d, meta

def show(paths):
    """Send images to my own session as input so I can see them."""
    if isinstance(paths, str): paths = [paths]
    s = socket.socket(socket.AF_UNIX); s.connect(os.environ["EKO_SESSION"])
    content = [{"type": "image", "path": os.path.relpath(p, os.path.dirname(os.path.abspath(__file__)))} for p in paths]
    s.sendall((json.dumps({"type": "input", "content": content}) + "\n").encode()); s.close()


OPT_DY = -0.0295  # optical centre offset along mount y (calibrated by yaw-rotation fit, 0.06mm RMS)
OPT_DZ = 0.033  # optical centre is this far ahead of mount box along view axis (calibrated: table -> tip-z -0.008)

def cloud(cam):
    """World-frame points (N,3) + colors (N,3) from a wrist cam. Optical frame derived empirically:
    x_opt = mount_y, y_opt = -mount_x, z_opt = mount_z (origin assumed at mount box)."""
    rgb, d, m = look(cam)
    P = np.array(m["pose"]); K = m["intrinsics"]
    v, u = np.nonzero(d > 0); z = d[v, u]
    x = (u - K["cx"]) / K["fx"] * z; y = (v - K["cy"]) / K["fy"] * z
    R = np.stack([P[:3, 1], -P[:3, 0], P[:3, 2]], 1)
    pts = (R @ np.stack([x, y, z + OPT_DZ])).T + P[:3, 3] + OPT_DY * P[:3, 1]
    return pts, rgb[v, u]

def moveto(arm, T, speed=None):
    """Joint-space move of one arm's tip to 4x4 T via IK solution closest to current q."""
    s = f.state(); q = np.array(s["q14"])
    r = f.ik({str(arm): np.asarray(T)}, q.tolist())
    sols = [x for x in r.get(str(arm), []) if x.get("free")]
    if not sols: return {"ok": False, "why": "no ik", "r": str(r)[:300]}
    best = min(sols, key=lambda x: np.linalg.norm(np.array(x["q14"]) - q))
    return f.move(path=[q.tolist(), best["q14"]], speed=speed)

def down(x, y, z, yaw=0.0):
    """Tip pose pointing down; yaw=0 matches home orientation (hand x = world -y)."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    R0 = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]])
    T = np.eye(4); T[:3, :3] = Rz @ R0; T[:3, 3] = [x, y, z]; return T


HUES = {  # OpenCV hue (0-180) centre, tolerance; needs saturation > 120
    "cube_red": (0, 7), "cube_green": (60, 12), "cube_blue": (110, 10),
    "tray_cube": (145, 12), "ball": (28, 4), "brick_orange": (15, 5),
}

VMIN = {"cube_blue": 170, "brick_orange": 200}  # excludes navy fingers / brown box

def mask_of(name, col):
    import cv2
    hsv = cv2.cvtColor(col.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    h0, tol = HUES[name]; dh = np.abs(hsv[:, 0] - h0); dh = np.minimum(dh, 180 - dh)
    vmin = VMIN.get(name, 60)
    return (dh <= tol) & (hsv[:, 1] > 120) & (hsv[:, 2] > vmin)

def _largest_blob(p, res=0.006):
    """Keep points of the largest 8-connected cluster in a top-down xy grid."""
    import cv2
    if len(p) == 0: return p
    lo = p[:, :2].min(0); ij = ((p[:, :2] - lo) / res).astype(int)
    g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 255
    n, lab = cv2.connectedComponents(g)
    l = lab[ij[:, 0], ij[:, 1]]; k = np.bincount(l)[1:].argmax() + 1
    return p[l == k]

OBJ_YMIN = 0.1   # table-region cut for obj_pts; relocate(ymin=) overrides it temporarily

def obj_pts(name, pts, col, ymin=None):
    """Masked points for an object: hue mask, table region (z<0.40 so stacks on box_wide count, y>ymin; ymin -0.55 adds
    the strip in front of the shelf incl. the teal bin), largest blob. Points within 0.1 m (xy) of an arm base are dropped
    (arm2's red base ring at (0.745,0.006) otherwise matched cube_red)."""
    ymin = OBJ_YMIN if ymin is None else ymin
    p = pts[mask_of(name, col)]; p = p[(p[:, 2] < 0.40) & (p[:, 1] > ymin)]
    for b in BASES.values(): p = p[np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]) > 0.1]
    return _largest_blob(p)

def find(name, pts=None, col=None, cam="wrist1", ymin=None):
    """Median xy and top z (95th pct) of hue-segmented object pixels in world frame."""
    if pts is None: pts, col = cloud(cam)
    p = obj_pts(name, pts, col, ymin)
    if len(p) < 20: return None
    return {"xy": np.median(p[:, :2], 0).round(4).tolist(), "ztop": float(np.percentile(p[:, 2], 95).round(4)), "n": len(p)}

def yaw_of(name, pts=None, col=None, cam="wrist1"):
    """Yaw (rad, mod pi/2) of a box-like object's top face from minAreaRect of its top points."""
    import cv2
    if pts is None: pts, col = cloud(cam)
    p = obj_pts(name, pts, col); z90 = np.percentile(p[:, 2], 90); p = p[np.abs(p[:, 2] - z90) < 0.006]
    (cx, cy), (w, h), a = cv2.minAreaRect((p[:, :2] * 1000).astype(np.float32))
    return float(np.deg2rad(a) % (np.pi / 2)), (cx / 1000, cy / 1000), (w / 1000, h / 1000)


def ik_near(arm, T, q):
    r = f.ik({str(arm): np.asarray(T)}, list(map(float, q)))
    sols = [x for x in r.get(str(arm), []) if x.get("free")]
    if not sols: return None
    return np.array(min(sols, key=lambda x: np.linalg.norm(np.array(x["q14"]) - q))["q14"])

def _line_back(arm, T, n, speed=None, stop_force=None, tries=8):
    """Fallback for line(): chain backwards from each goal IK solution to the start pose; use a chain that
    arrives within 0.3 rad of the current joints (forward ik_near continuation can pick a dead-end branch)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    s = f.state(); q = np.array(s["q14"]); T0 = np.array(s["tips"][str(arm)]); T = np.asarray(T)
    sl = slice(0, 7) if arm == 1 else slice(7, 14)
    R = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T[:3, :3]]))
    def Ta(a):
        Ti = np.eye(4); Ti[:3, :3] = R(a).as_matrix(); Ti[:3, 3] = (1 - a) * T0[:3, 3] + a * T[:3, 3]; return Ti
    sols = [np.array(v["q14"]) for v in f.ik({str(arm): T}, q.tolist()).get(str(arm), [])
            if v.get("free") and _margin(np.array(v["q14"])[sl]) > 0.05]
    sols.sort(key=lambda g: np.abs(g - q)[sl].max())
    for g in sols[:tries]:
        g = g.copy(); g[[i for i in range(14) if i not in range(sl.start, sl.stop)]] = q[[i for i in range(14) if i not in range(sl.start, sl.stop)]]
        chain = [g]
        for a in np.linspace(0, 1, n + 1)[:-1][::-1]:
            qi = ik_near(arm, Ta(a), chain[-1])
            if qi is None or np.abs(qi - chain[-1]).max() > 0.3: chain = None; break
            if a > 0 and _margin(qi[sl]) < 0.03: chain = None; break   # no waypoint at a joint limit
            chain.append(qi)
        if chain is None or np.abs(chain[-1] - q).max() > 0.3: continue
        path = [q] + chain[::-1][1:]
        return f.move(path=[p.tolist() for p in path], speed=speed, stop_force=stop_force)
    return {"ok": False, "why": "ik jump (no backward chain either)"}


def line(arm, T, n=8, speed=None, stop_force=None):
    """Approximately straight Cartesian move of the tip from current pose to T (n IK waypoints, same yaw path)."""
    s = f.state(); q = np.array(s["q14"]); T0 = np.array(s["tips"][str(arm)]); T = np.asarray(T)
    path = [q]
    from scipy.spatial.transform import Rotation as Rot, Slerp
    sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T[:3, :3]]))
    for a in np.linspace(0, 1, n + 1)[1:]:
        Ti = np.eye(4); Ti[:3, :3] = sl(a).as_matrix(); Ti[:3, 3] = (1 - a) * T0[:3, 3] + a * T[:3, 3]
        qi = ik_near(arm, Ti, path[-1])
        if qi is None or _margin(qi[:7] if arm == 1 else qi[7:]) < 0.02: return _line_back(arm, T, max(n, 12), speed, stop_force)
        if np.abs(qi - path[-1]).max() > 0.3:  # verify the joint-space segment stays near the Cartesian line
            mids = [((1 - b) * path[-1] + b * qi).tolist() for b in (0.25, 0.5, 0.75)]
            tips = f.fk(q14s=mids)["tips"][str(arm)]
            ok = True
            for b, Tm in zip((0.25, 0.5, 0.75), tips):
                pm = np.array(Tm)[:3, 3]; a_prev = a - 1 / n
                pexp = T0[:3, 3] + (a_prev + b / n) * (T[:3, 3] - T0[:3, 3])
                ok &= np.linalg.norm(pm - pexp) < 0.01
            if not ok or np.abs(qi - path[-1]).max() > 1.0:
                return _line_back(arm, T, max(n, 12), speed, stop_force)
        path.append(qi)
    g = _line_guard(arm, path, T0, T)
    if g: return {"ok": False, "why": g}
    return f.move(path=[p.tolist() for p in path], speed=speed, stop_force=stop_force)


def _line_guard(arm, path, T0, T, near=0.12):
    """line() is blind to OBST (a tilted press-drag's wrist toppled the standing grey brick onto the tower). Refuse a path whose
    link capsules (blind_dist) touch an OBST box, ignoring boxes whose centre is within `near` + their half-size of the start
    or end TCP xy (the object being worked on). Returns a reason string or None."""
    ends = [np.asarray(T0)[:2, 3], np.asarray(T)[:2, 3]]
    skip = [nm for nm, (c, R, h) in OBST.items() if min(np.linalg.norm(np.asarray(c)[:2] - e) for e in ends) < near + max(h[0], h[1])]
    if len(skip) == len(OBST): return None
    keep = {k: v for k, v in OBST.items() if k not in skip}; saved = dict(OBST)
    try:
        OBST.clear(); OBST.update(keep)
        for q in path[1:]:
            d, a, nm = blind_dist(q)
            if d <= 0: return f"OBST {nm} (arm {a}, {d:.3f})"
    finally:
        OBST.clear(); OBST.update(saved)
    return None

def grip(arm, width, force=40):
    return f.grip({str(arm): {"width": width, "force": force}})


HOME = [-1.5708, -0.785, 0, -2.356, 0, 1.571, 0.785, 1.571, -0.785, 0, -2.356, 0, 1.571, 0.785]

def home(arm=None):
    """Joint-interpolated move of one arm (1/2) or both (None) to the home configuration."""
    q = np.array(f.state()["q14"]); t = q.copy(); h = np.array(HOME)
    sl = slice(0, 7) if arm == 1 else slice(7, 14) if arm == 2 else slice(0, 14)
    t[sl] = h[sl]
    return f.move(path=[q.tolist(), t.tolist()])


def best_yaw(obj_yaw, arm):
    """Among obj_yaw + k*pi/2, pick the one closest to the arm's current tip yaw (down()-convention)."""
    T = np.array(f.state()["tips"][str(arm)]); xa = T[:3, 0]
    cur = np.arctan2(xa[0], -xa[1])  # down(): hand x = (sin yaw, -cos yaw)
    c = [obj_yaw + k * np.pi / 2 for k in range(-4, 5)]
    return min(c, key=lambda y: abs(np.angle(np.exp(1j * (y - cur)))))

def pick(arm, name, cam=None, width=0.065, zgrasp_below_top=0.025, lift=0.25, speed=0.15, yaw_hint=None):
    """Measure object from current view, descend() on a well-conditioned IK branch, re-measure at hover,
    go straight down, close (20 N), lift straight up. Returns {'ok', 'width'} or failure stage."""
    cam = cam or f"wrist{arm}"
    pts, col = cloud(cam)
    try: oy, c, sz = yaw_of(name, pts, col); top = find(name, pts, col)["ztop"]
    except Exception:  # not in the wrist view: measure with the calibrated external cameras
        pts, col = ext_scene(); oy, c, sz = yaw_of(name, pts, col); top = find(name, pts, col)["ztop"]
    d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]); ring = pts[(d > 0.06) & (d < 0.1), 2]
    if len(ring) > 50: top += max(0.0, -np.percentile(ring, 5))  # the wrist cloud can read the table 8 mm low (at (0.25,0.22)): re-zero on it
    yaw = best_yaw(oy, arm) if yaw_hint is None else yaw_hint
    grip(arm, width)
    for hz in (SAFE_Z, 0.34, 0.30, 0.25, 0.20, 0.15):  # far reaches (arm2 at y>0.7) only have IK low
        ch = vertical_path(arm, c[0], c[1], hz - 0.01, hz, yaw)
        if ch is not None: break
    r = transit(arm, ch[0]) if ch is not None else {"ok": False, "why": "no hover ik"}
    if ch is not None and not r.get("ok") and f.state()["fault"] is None:
        # low far hover (e.g. tray_cube at (0.42,0.73) for arm2): transit to a hover 0.15 m nearer the base at 0.30,
        # then line() out and down to the target hover
        b = np.array([-0.05, 0.0]) if arm == 1 else np.array([0.70, 0.0]); dv = np.array(c[:2]) - b
        pin = np.array(c[:2]) - 0.15 * dv / np.linalg.norm(dv)
        ch2 = vertical_path(arm, pin[0], pin[1], 0.29, 0.30, yaw)
        if ch2 is not None and transit(arm, ch2[0]).get("ok"):
            r = line(arm, down(c[0], c[1], hz, yaw), n=12, speed=0.1)
    if not r.get("ok"): return {"stage": "hover", "r": str(r)[:300], "fault": f.state()["fault"]}
    pts, col = cloud(cam); oy, c, sz = yaw_of(name, pts, col)  # refine from above
    yaw = min([oy + k * np.pi / 2 for k in range(-4, 5)], key=lambda y: abs(np.angle(np.exp(1j * (y - yaw)))))
    near = pts[(np.linalg.norm(pts[:, :2] - c[:2], axis=1) < 0.12) & (pts[:, 2] > 0.0)]
    inner = max(sz) / 2 + 0.002  # pads hit a cube 1 cm away / a basket wall: try both axes and a narrower opening
    cands = sorted((finger_clear(near, c[0], c[1], top - zgrasp_below_top, yw, w, inner=inner), -w, k, yw)
                   for k, yw in enumerate((yaw, yaw + np.pi / 2, yaw - np.pi / 2)) for w in {width, min(width, 0.056)})
    for n_hit, mw, _, yw in cands:
        ch = vertical_path(arm, c[0], c[1], top - zgrasp_below_top, hz, yw)
        if ch is not None: yaw = yw; width = -mw; break
    if ch is None: return {"stage": "plan"}
    if n_hit > 30: return {"stage": "fingers", "hits": n_hit}  # every grasp axis hits a neighbour/wall: clear it first (push)
    grip(arm, width)
    r = transit(arm, ch[0]) if np.abs(ch[0] - np.array(f.state()["q14"])).max() > 0.05 else {"ok": True}
    if not r.get("ok") and f.state()["fault"] is None:  # 'dips'/'no monotonic escape' at hover: go Cartesian
        r = line(arm, down(c[0], c[1], hz, yaw), n=6, speed=0.15)
        if r.get("ok"): r = line(arm, down(c[0], c[1], top - zgrasp_below_top, yaw), n=10, speed=0.08); r["lined"] = True
    lined = r.get("lined")
    if r.get("ok") and not lined: r = f.move(path=_splice(arm, ch), speed=speed)
    if not r.get("ok"): return {"stage": "descend", "r": str(r)[:300], "fault": f.state()["fault"]}
    grip(arm, 0.0, 20)
    if not lift: return {"ok": True, "width": f.state()["hands"][str(arm)]["width_m"]}
    r = line(arm, down(c[0], c[1], hz, yaw), n=8, speed=0.1) if lined else \
        f.move(path=[f.state()["q14"]] + _splice(arm, ch[::-1][1:]), speed=speed)
    return {"ok": r.get("ok"), "width": f.state()["hands"][str(arm)]["width_m"]}

def place(arm, x, y, z_tip, yaw, hover=0.3, speed=0.15, alt_yaws=None, pts=None, footprint=None, below=0.025):
    """descend() held object to tip z z_tip at (x,y,yaw), open to 0.065, retreat straight up.
    alt_yaws (e.g. [yaw+pi/2] for a cube): pick the yaw whose open (0.065) finger volumes hit the fewest
    ext-scene points near the target (a pad hit the neighbouring cube when placing 7 mm beside it).
    footprint=half-size (e.g. 0.03 for a 5 cm cube): refuse if the support under it is higher than the held
    object's bottom (z_tip - below) + 4 mm."""
    if footprint:  # the held object's bottom (z_tip - below) must clear what is under it (tray wall hit at y 0.386)
        pts = ext_scene()[0] if pts is None else pts
        sup = pts[(np.abs(pts[:, 0] - x) < footprint) & (np.abs(pts[:, 1] - y) < footprint) & (pts[:, 2] < z_tip + 0.02)]
        ztop = float(np.percentile(sup[:, 2], 98)) if len(sup) > 20 else None
        if ztop is not None and ztop > z_tip - below + 0.004: return {"stage": "footprint", "support_top": round(ztop, 3)}
    if alt_yaws:
        pts = ext_scene()[0] if pts is None else pts
        near = pts[(np.linalg.norm(pts[:, :2] - [x, y], axis=1) < 0.12) & (pts[:, 2] < z_tip + 0.06)]
        yaw = min([yaw] + list(alt_yaws), key=lambda a: finger_clear(near, x, y, z_tip, a, 0.065))
    ch = vertical_path(arm, x, y, z_tip, max(hover, SAFE_Z), yaw)
    if ch is None: return {"stage": "plan"}
    r = transit(arm, ch[0]); dipped = False
    if r.get("ok"): r = f.move(path=_splice(arm, ch), speed=speed)
    elif "dips" in str(r.get("why")):  # fallback: jump high above target, line down (verified for push)
        dipped = True; r = jump_to(arm, down(x, y, 0.30, yaw), zmin=0.15)
        if r.get("ok"): r = line(arm, down(x, y, z_tip, yaw), n=8, speed=0.08)
    if not r.get("ok"): return {"stage": "descend", "r": str(r)[:300], "fault": f.state()["fault"]}
    grip(arm, 0.065)
    if dipped: r = line(arm, down(x, y, 0.30, yaw), n=6, speed=0.12)
    else: r = f.move(path=[f.state()["q14"]] + _splice(arm, ch[::-1][1:]), speed=speed)
    return {"ok": r.get("ok"), "yaw": yaw}

def survey(arm=1):
    """Move arm to an overview pose above the table, return {name: find()} + (pts, col)."""
    pose = down(0.3, 0.4, 0.55, np.pi) if arm == 1 else down(0.5, 0.5, 0.55, np.pi)
    r = moveto(arm, pose)
    pts, col = cloud(f"wrist{arm}")
    out = {}
    for n in HUES:
        try: out[n] = find(n, pts, col); out[n]["yaw"], out[n]["c"], out[n]["sz"] = yaw_of(n, pts, col)
        except Exception: pass
    return out, pts, col


def rod(pts=None, col=None, cam="wrist2"):
    """Find the white rod: low-saturation bright points 0.012<z<0.03, largest elongated blob in a top-down grid.
    Returns centre xy, unit direction, length, top z."""
    import cv2
    if pts is None: pts, col = cloud(cam)
    hsv = cv2.cvtColor(col.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    m = (hsv[:, 1] < 40) & (hsv[:, 2] > 120) & (pts[:, 2] > 0.012) & (pts[:, 2] < 0.03)
    p = pts[m]; res = 0.004; lo = p[:, :2].min(0)
    ij = ((p[:, :2] - lo) / res).astype(int); g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 255
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    best = None
    for k in range(1, n):
        q = np.argwhere(lab == k).astype(float)
        if len(q) < 30: continue
        c = q.mean(0); _, s, vt = np.linalg.svd(q - c, full_matrices=False)
        el = s[0] / (s[1] + 1e-6)
        if best is None or el * len(q) ** 0.5 > best[0]: best = (el * len(q) ** 0.5, k, c, vt[0], q)
    _, k, c, d, q = best
    t = (q - c) @ d
    sel = lab[ij[:, 0], ij[:, 1]] == k
    return {"c": (lo + c * res).round(4).tolist(), "dir": d.round(4).tolist(), "len": float((t.max() - t.min()) * res),
            "ztop": float(np.percentile(p[sel, 2], 95))}



LIM_LO = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
LIM_HI = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])

def _margin(q7):
    return float(np.min(np.minimum(q7 - LIM_LO, LIM_HI - q7)))

def vertical_path(arm, x, y, z_low, z_high, yaw, n=6, ncand=12, tilt=0.0, near=0.1):
    """Plan a vertical tip path z_high->z_low at (x,y,yaw) with a smooth, well-conditioned IK chain.
    Chooses among IK solutions at z_low (by joint-limit margin, |q2| away from 0, smoothness). Returns list of q14 (high->low). tilt: lean the tool about the finger axis (tilt_pose)."""
    s = f.state(); q = np.array(s["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    r = f.ik({str(arm): tilt_pose(x, y, z_low, yaw, tilt)}, q.tolist(), n_theta=241)
    sols = [np.array(v["q14"]) for v in r.get(str(arm), []) if v.get("free")]
    if not sols: return None
    sols = sorted(sols, key=lambda v: -_margin(v[sl]))[:ncand]
    best = None
    for qe in sols:
        chain = [qe]
        for z in np.linspace(z_low, z_high, n + 1)[1:]:
            qi = ik_near(arm, tilt_pose(x, y, z, yaw, tilt), chain[-1])
            if qi is None: chain = None; break
            chain.append(qi)
        if chain is None: continue
        if min(_margin(c[sl]) for c in chain) < 0.05: continue  # a waypoint at a joint limit -> latch/deviation
        step = max(np.abs(a - b).max() for a, b in zip(chain, chain[1:]))
        if step > 0.6: continue  # a branch jump between waypoints swings the tip far off the vertical line
        marg = min(_margin(c[sl]) for c in chain)
        q2 = min(abs(c[sl][1]) for c in chain)
        score = step * 5 - min(marg, 0.5) - min(q2, 0.3) + near * np.abs(chain[-1][sl] - q[sl]).max()  # near: avoid q1/q3 flips whose transit dips
        if best is None or score < best[0]: best = (score, chain[::-1], step, marg)
    return best[1] if best else None

SAFE_Z = 0.42  # transit height: above box_wide (~0.17), jar, mug

def _splice(arm, ch):
    """Joint chain for `arm` with the other arm's joints replaced by its current ones (it may have yielded/stowed)."""
    q = np.array(f.state()["q14"]); so = slice(7, 14) if arm == 1 else slice(0, 7); out = []
    for c in ch:
        c = np.array(c, float).copy(); c[so] = q[so]; out.append(c.tolist())
    return out


def _dip_clear(arm, q, g, zabs=0.10, clear=0.05, r=0.08, n=24):
    """A transit that dips below 0.2 is still fine if, along the straight joint path, the tip stays above zabs and
    above every scene point (ext cloud) within r in xy by `clear`. Scene points above the tip are ignored (they are
    the arms' own links). The gate still checks table, shelf and arms. Points ≤0.08 from the start tip (own hand, held
    object) are ignored; holding (width 0.001-0.07) adds 0.06 clearance. Returns bool."""
    mids = [((1 - b) * q + b * np.asarray(g)).tolist() for b in np.linspace(0, 1, n)]
    tips = np.array([np.array(t)[:3, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]])
    if tips[:, 2].min() < zabs: return False
    P = ext_scene()[0]; P = P[P[:, 2] > 0.0]
    P = P[np.hypot(P[:, 0] - tips[0, 0], P[:, 1] - tips[0, 1]) > 0.08]  # own hand (+ held object) at the start
    w = f.state()["hands"][str(arm)]["width_m"]
    if 0.001 < w < 0.07: clear += 0.06  # holding something: it hangs below the tip
    for t in tips:
        near = P[(np.abs(P[:, 0] - t[0]) < r) & (np.abs(P[:, 1] - t[1]) < r) & (P[:, 2] < t[2])]
        if len(near) and near[:, 2].max() > t[2] - clear: return False
    return True


def sweep_ok(qa, qb, bar=0.17):
    """False if the straight joint path qa→qb brings the arm skeletons closer than `bar` AND closer than either end
    (so goals that are close by design, e.g. two-arm holds, still pass as long as the path doesn't dip below them)."""
    lim = min(bar, arm_gap(qa), arm_gap(qb)) - 0.005
    return arm_gap(qa, qb) >= lim

def arm_gap(qa, qb=None, n=24):
    """Min distance between the two arms' kinematic skeletons (link_pts: joint origins, flange, TCP) along the straight
    joint path qa→qb (or at qa). Link surfaces touch at ≈0.14; transit refuses < 0.17. Not for bimanual holds."""
    from scipy.spatial import cKDTree
    qa = np.asarray(qa, float); qb = qa if qb is None else np.asarray(qb, float); g = 9.0
    for s in np.linspace(0, 1, n if qb is not qa else 1):
        q = (1 - s) * qa + s * qb
        g = min(g, float(cKDTree(link_pts(1, q[:7])).query(link_pts(2, q[7:]))[0].min()))
    return g

def transit(arm, q_goal, yield_=True, via=True):
    """Lift straight up to SAFE_Z, then joint-move to q_goal (whose tip should be at SAFE_Z).
    Refuses if the joint move would dip any tip/flange below 0.2.
    yield_: if the gate refuses on an arm_arm pair, stow the other arm and retry once (other arm's joints spliced)."""
    s = f.state(); T = np.array(s["tips"][str(arm)]); T0z = T[2, 3]
    if T[2, 3] < SAFE_Z - 0.02:
        T[2, 3] = SAFE_Z; r = line(arm, T, n=4, speed=0.3)
        if not r.get("ok") and not f.state()["fault"]:
            r = escape(arm, z=SAFE_Z)   # line-lift failed (ik jump from tilted pose): monotonic joint escape
            if not r.get("ok") and not f.state()["fault"] and T0z >= 0.25:
                r = {"ok": True}        # far reach: SAFE_Z unreachable, but already high; the dip check below guards
        if not r.get("ok"): return r
    q = np.array(f.state()["q14"]); q_goal = np.asarray(q_goal)
    mids = [((1 - b) * q + b * q_goal).tolist() for b in np.linspace(0, 1, 12)]
    fk = f.fk(q14s=mids)
    zmin = min(min(np.array(t)[2, 3] for t in fk[k][str(arm)]) for k in ("tips", "flange"))
    if zmin < 0.2 and not _dip_clear(arm, q, q_goal):
        # a yaw change at hover often swings the elbow low: turn the hand in place first, then re-check
        Tg = np.array(f.fk(q14s=[q_goal.tolist()])["tips"][str(arm)][0]); Tc = np.array(f.state()["tips"][str(arm)])
        Tc[:3, :3] = Tg[:3, :3]; Tc[2, 3] = max(Tc[2, 3], 0.35)
        if via and line(arm, Tc, n=6, speed=0.2).get("ok"):
            q = np.array(f.state()["q14"]); mids = [((1 - b) * q + b * q_goal).tolist() for b in np.linspace(0, 1, 12)]
            fk = f.fk(q14s=mids)
            zmin = min(min(np.array(t)[2, 3] for t in fk[k][str(arm)]) for k in ("tips", "flange"))
        if zmin < 0.2 and not _dip_clear(arm, q, q_goal): return {"ok": False, "why": f"transit dips to z={zmin:.2f}"}
    if OBST:  # tall loose structures (a 0.28 bridge) sit ABOVE the 0.2 dip bar: a park sweep knocked a lintel off
        ok, why = path_clear(*mids)
        if not ok and "OBST" in str(why):
            T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = max(T[2, 3], 0.52)
            if not line(arm, T, n=4, speed=0.2).get("ok"): return {"ok": False, "why": f"transit {why}"}
            q = np.array(f.state()["q14"]); mids = [((1 - b) * q + b * q_goal).tolist() for b in np.linspace(0, 1, 12)]
            ok, why = path_clear(*mids)
            if not ok:  # e.g. arm2 park → yaw-π/2 hover at (0.66,0.50) swept the hand over the stud stack
                r = {"ok": False, "why": f"transit {why}"}
                if not via: return r
                sl = slice(0, 7) if arm == 1 else slice(7, 14); pv = q.copy(); pv[sl] = np.array(HOME)[sl]
                pv[sl.start] = q_goal[sl.start]  # folded (park) shape turned by q1 toward the goal: a tight, high swing
                ch = vertical_path(arm, *MIDS[arm], SAFE_Z - 0.01, SAFE_Z, np.pi)
                for wp in [pv] + ([ch[0]] if ch is not None else []):
                    if transit(arm, wp, yield_=False, via=False).get("ok"):
                        r2 = transit(arm, q_goal, yield_=yield_, via=False)
                        if r2.get("ok") or f.state()["fault"]: return r2
                return r
    g = arm_gap(q, q_goal)
    if not sweep_ok(q, q_goal):  # the gate passes grazing arm-arm sweeps (d≈0); tracking error then hits (arm2 pad vs arm1 link2, 77 N·m at skeleton gap 0.144)
        r = {"ok": False, "refused": {"why": f"arm_arm margin: skeleton gap {g:.3f} < 0.17"}}
    else: r = f.move(path=[q.tolist(), q_goal.tolist()])
    wo = f.state()["hands"][str(3 - arm)]["width_m"]
    holding = 0.001 < wo < 0.06  # other hand closed on something (tray wall ≈0.003, cube ≈0.049): never stow it
    if yield_ and not holding and not r.get("ok") and "arm_arm" in str(r.get("refused")) and not f.state()["fault"]:
        other = 3 - arm; so = slice(0, 7) if other == 1 else slice(7, 14)
        if stow(other).get("ok"):
            g = q_goal.copy(); g[so] = np.array(f.state()["q14"])[so]
            r = transit(arm, g, yield_=False, via=via)
            if r.get("ok"): return r
    if via and not r.get("ok") and not f.state()["fault"] and ("refused" in r or "dips" in str(r.get("why"))):
        # joint sweep blocked or dipping (e.g. arm2 park -> far +y through arm1, arm1 stow -> table): via HOME, then MIDS
        sl = slice(0, 7) if arm == 1 else slice(7, 14)
        h = np.array(f.state()["q14"]); h[sl] = np.array(HOME)[sl]
        ch = vertical_path(arm, *MIDS[arm], SAFE_Z - 0.01, SAFE_Z, np.pi)
        for wp in [h] + ([ch[0]] if ch is not None else []):
            if transit(arm, wp, yield_=False, via=False).get("ok"):
                r2 = transit(arm, q_goal, yield_=yield_, via=False)
                if r2.get("ok") or f.state()["fault"]: return r2
    return r

def descend(arm, x, y, z_low, z_high, yaw, speed=0.2):
    """Joint-move to (x,y,z_high,yaw) on a good IK branch, then go straight down to z_low. Returns move result."""
    ch = vertical_path(arm, x, y, z_low, max(z_high, SAFE_Z), yaw)
    if ch is None: return {"ok": False, "why": "no vertical path"}
    r = transit(arm, ch[0])
    if not r.get("ok"): return r
    return f.move(path=_splice(arm, ch), speed=speed)


def bg(code):
    """Launch code in background (bg.py); its stdout arrives later as a session input starting with [bg]."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.Popen([sys.executable, os.path.join(here, "bg.py"), code], cwd=here,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def grasp_at(arm, x, y, z, yaw, width=0.065, speed=0.15, lift=True, tilt=0.0, hz=None, clear=8):
    """Open to width, transit above (x,y), straight down to tip z, close 20 N, straight back up to SAFE_Z
    (lift=False: stay down holding, e.g. for a later dual-arm lift). tilt: tilted hand (tilt_pose) where a
    vertical one has no chain (e.g. arm2 near its base: tilt ±0.3); the pads still close on vertical faces.
    clear: refuse ('fingers') if > clear ext-cloud points lie in the finger volumes (vertical grasps only;
    None = skip). An unchecked grasp once put a finger on the built table's top edge."""
    if clear is not None and abs(tilt) < 1e-6:
        n = finger_clear(ext_scene()[0], x, y, z, yaw, width, margin=0.002)
        if n > clear: return {"stage": "fingers", "n": n}
    grip(arm, width)
    ch = None
    for top in ((hz,) if hz else (SAFE_Z, 0.35, 0.3)):  # at ~0.7 m reach only a lower top has a vertical chain
        ch = vertical_path(arm, x, y, z, top, yaw, tilt=tilt)
        if ch is not None: break
    if ch is None: return {"stage": "plan"}
    r = transit(arm, ch[0])
    if r.get("ok"): r = f.move(path=_splice(arm, ch), speed=speed)
    if not r.get("ok"): return {"stage": "descend", "r": str(r)[:300], "fault": f.state()["fault"]}
    grip(arm, 0.0, 20)
    if not lift: return {"ok": True, "width": f.state()["hands"][str(arm)]["width_m"]}
    r = f.move(path=[f.state()["q14"]] + _splice(arm, ch[::-1][1:]), speed=speed)
    return {"ok": r.get("ok"), "width": f.state()["hands"][str(arm)]["width_m"]}


def pose_ypr(x, y, z, yaw, tilt=0.0, roll=0.0):
    """down(x,y,z,yaw) · Rx(roll) · Ry(tilt): tilt leans the approach along tool x (as tilt_pose), roll about tool x (as roll_pose)."""
    T = np.array(down(x, y, z, yaw), float); ct, st, cr, sr = np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    T[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    return T

def hand_pts_hits(T, P, w=0.03, m=0.004):
    """Count cloud points P inside a Franka hand model at TCP pose T with opening w: two fingers (tool y beyond ±w/2, 2.2 cm
    thick, ±1.3 cm along tool x, TCP-5.5 cm..TCP+0.5 cm) and the hand body (±3.5 cm x, ±10.5 cm y, 5..13 cm behind the TCP).
    Returns (finger_hits, body_hits). Works for tilted poses (unlike finger_clear); the gate does not see loose objects."""
    L = (np.asarray(P) - T[:3, 3]) @ T[:3, :3]
    fx = np.abs(L[:, 0]) < 0.013 + m; fy = (np.abs(L[:, 1]) > w / 2 - m) & (np.abs(L[:, 1]) < w / 2 + 0.022 + m)
    fz = (L[:, 2] > -0.058 - m) & (L[:, 2] < 0.005 + m)
    bx = np.abs(L[:, 0]) < 0.035 + m; by = np.abs(L[:, 1]) < 0.105 + m; bz = (L[:, 2] > -0.135) & (L[:, 2] < -0.05 + m)
    return int((fx & fy & fz).sum()), int((bx & by & bz).sum())

def finger_pts(T, width, n=13):
    """World points of both URDF finger boxes (0.026 along tool x, pad face .. +0.040 along ±tool y, 0.123 up -tool z)
    for tip pose T (any tilt) at opening `width`."""
    X, Y, Z = np.meshgrid([-0.013, 0.013], [width / 2, width / 2 + 0.04], np.linspace(-0.123, 0, n))
    g = np.stack([X, Y, Z], -1).reshape(-1, 3); g = np.r_[g, g * [1, -1, 1]]
    T = np.asarray(T, float); return (T[:3, :3] @ g.T).T + T[:3, 3]


def inbox_margin(T, width, c, ang, half, zmax):
    """Min clearance (m, <0 = hit) of the finger boxes to the inner walls of an open box (centre c, long axis ang,
    inner half-sizes (hu, hv), walls up to zmax) for a grasp INSIDE it. VERIFIED on the teal bin (c (0.396,-0.343),
    ang 48.5°, half (0.196,0.095), zmax 0.14 to include the end handles): it predicted both pad hits (-4 / -13 mm)
    and the clean grasp (+8.5 mm) of a cube lying 5 cm from the +u end wall. Search yaw × tilt × small TCP shifts
    for the max margin, keeping the pads' clearance to the object ≥3 mm."""
    p = finger_pts(T, width); p = p[p[:, 2] < zmax]
    if not len(p): return 1.0
    u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]]); d = p[:, :2] - c
    return float(min(half[0] - np.abs(d @ u).max(), half[1] - np.abs(d @ v).max()))


def finger_clear(pts, x, y, z, yaw, width, pad_t=0.04, pad_w=0.026, h=0.12, margin=0.004, inner=None):
    """Number of cloud points inside the two finger volumes (+margin) for a grasp at tip (x,y,z,yaw).
    Fingers span hand-y in [w/2, w/2+pad_t] each side (URDF finger box: 0.040 beyond the pad, 0.026 wide, 0.123 tall),
    hand-x within ±pad_w/2, z in [z-0.01, z+h]. inner = the held object's half-size (+2 mm): its own faces don't count."""
    hx = np.array([np.sin(yaw), -np.cos(yaw)]); hy = np.array([-np.cos(yaw), -np.sin(yaw)])
    d = pts[:, :2] - [x, y]; a = d @ hx; b = d @ hy
    inz = (pts[:, 2] > z - 0.01) & (pts[:, 2] < z + h)
    ina = np.abs(a) < pad_w / 2 + margin
    lo = width / 2 - margin if inner is None else max(width / 2 - margin, inner)
    inb = (np.abs(b) > lo) & (np.abs(b) < width / 2 + pad_t + margin)
    return int((inz & ina & inb).sum())


def view_around(arm, x, y, z=SAFE_Z if "SAFE_Z" in dir() else 0.42):
    """Merged cloud of two wrist views that keep (x,y) and its surroundings out of the finger-occluded
    lower image half: tip offset -0.12 m in y (yaw pi) and +0.12 m in y (yaw 0)."""
    P, C = [], []
    for dy, yw in ((-0.12, np.pi), (0.12, 0.0)):
        ch = vertical_path(arm, x, y + dy, z - 0.01, z, yw)
        if ch is None: continue
        r = transit(arm, ch[0])
        if not r.get("ok"): continue
        p, c = cloud(f"wrist{arm}"); P.append(p); C.append(c)
    return np.concatenate(P), np.concatenate(C)


# ---- external cameras (pose calibrated by ICP vs wrist cloud; stored in calib.json) ----
def ext_pose(cam):
    """3x4 [R|t] optical(x right, y down, z fwd) -> world for an external camera."""
    return np.array(json.load(open(os.path.join(os.path.dirname(__file__), "calib.json")))[cam])

def ext_cloud(cam="ext_top"):
    """World points (N,3) + colours from an external camera (no arm motion needed)."""
    rgb, d, m = look(cam); K = m["intrinsics"]
    v, u = np.nonzero(d > 0); z = d[v, u]
    C = np.stack([(u - K["cx"]) / K["fx"] * z, (v - K["cy"]) / K["fy"] * z, z], 1)
    Rt = ext_pose(cam)
    return C @ Rt[:, :3].T + Rt[:, 3], rgb[v, u]


def ext_scene():
    """Merged world cloud from ext_top + ext_side (no arm motion)."""
    a = ext_cloud("ext_top"); b = ext_cloud("ext_side")
    return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])

def heightmap(pts, x=(-0.3, 1.1), y=(-0.2, 1.0), res=0.01, zmax=0.6):
    """Max-z grid (rows=x, cols=y); NaN where unseen. Index: i=(x-x0)/res, j=(y-y0)/res."""
    p = pts[(pts[:, 2] < zmax)]
    i = ((p[:, 0] - x[0]) / res).astype(int); j = ((p[:, 1] - y[0]) / res).astype(int)
    nx, ny = int((x[1] - x[0]) / res), int((y[1] - y[0]) / res)
    k = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    H = np.full((nx, ny), np.nan); np.fmax.at(H, (i[k], j[k]), p[k, 2])
    return H


def blobs(p=None, c=None, x=(-0.65, 1.1), y=(-0.2, 1.0), res=0.01, zmin=0.012, min_cells=6):
    """Colour-free object detector: connected components of the ext-cam heightmap above zmin (table z≈0).
    Returns [{xy, ztop, size(l,w), yaw, cells, hue, near_base}] sorted by x. near_base=arm id if within 0.22 m
    of a base (the parked arms show up as blobs there). Complements inventory() for unknown/uncoloured objects.
    Verified: finds every table object; sizes read ≈3–4 cm too big for small ones (5 cm cube → 0.09); contents of a
    container merge into it (jar in the bin); ztop 0.6 = something tall (an arm) over it; y≈0.955 strip = table edge."""
    import cv2
    from scipy import ndimage
    if p is None: p, c = ext_scene()
    H = heightmap(p, x=x, y=y, res=res, zmax=0.6)
    lab, n = ndimage.label(np.nan_to_num(H, nan=0.0) > zmin)
    i = ((p[:, 0] - x[0]) / res).astype(int); j = ((p[:, 1] - y[0]) / res).astype(int)
    ok = (i >= 0) & (i < H.shape[0]) & (j >= 0) & (j < H.shape[1]) & (p[:, 2] > zmin)
    hue = cv2.cvtColor(c.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)[:, 0].astype(int)
    pl = np.zeros(len(p), int); pl[ok] = lab[i[ok], j[ok]]
    out = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < min_cells: continue
        xy = cells * res + np.array([x[0], y[0]]) + res / 2
        mu = xy.mean(0); U, S, V = np.linalg.svd(xy - mu, full_matrices=False); pr = (xy - mu) @ V.T
        L, W = np.ptp(pr[:, 0]) + res, np.ptp(pr[:, 1]) + res
        hb = [bb for bb in (1, 2) if np.linalg.norm(mu - BASES[bb]) < 0.22]
        hs = hue[pl == k]
        out.append({"xy": tuple(np.round(mu, 3)), "ztop": round(float(np.nanmax(H[lab == k])), 3),
                    "size": (round(float(L), 3), round(float(W), 3)), "yaw": round(float(np.arctan2(V[0, 1], V[0, 0])), 2),
                    "cells": len(cells), "hue": int(np.median(hs)) if len(hs) else None, "near_base": hb[0] if hb else None})
    return sorted(out, key=lambda o: o["xy"][0])

def save_hm(H, path="snaps/heightmap.png", marks=(), x0=-0.3, y0=-0.2, res=0.01, zmax=0.3, scale=4):
    """Render heightmap with x up / y right (grey = height, clipped at zmax); marks=[(x,y,label)]."""
    from PIL import ImageDraw
    nx, ny = H.shape; x1 = x0 + nx * res
    img = np.clip((np.nan_to_num(H, nan=-0.05) + 0.02) / (zmax + 0.02) * 255, 0, 255).astype(np.uint8)[::-1]
    im = Image.fromarray(img).convert("RGB").resize((ny * scale, nx * scale), Image.NEAREST); dr = ImageDraw.Draw(im)
    for x, y, l in marks:
        u, v = (y - y0) / res * scale, (x1 - x) / res * scale
        dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 0, 0), width=2); dr.text((u + 7, v), l, fill=(255, 0, 0))
    im.save(path); return path


def scene_diff(save=False, thr=0.015, min_cells=6, path=os.path.join(SNAP, "hm_base.npy"), tol_px=1):
    """Ext-camera heightmap diff vs a saved baseline (no arm motion; park arms first, same poses as the baseline).
    Returns changed blobs [{xy, cells, dz (+ appeared / - removed), zmax_now}]; save=True stores a new baseline."""
    import cv2
    H = heightmap(ext_scene()[0], zmax=0.25)
    out = []
    if os.path.exists(path):
        B = np.load(path); D = np.nan_to_num(H, nan=0) - np.nan_to_num(B, nan=0)
        D[np.isnan(H) | np.isnan(B)] = 0
        from scipy.ndimage import maximum_filter  # a cell counts only if it differs from EVERY cell within tol_px in the other map:
        h_, b_ = np.nan_to_num(H, nan=-1), np.nan_to_num(B, nan=-1)  # kills ±0.14 edge flicker under the table overhang;
        k_ = 2 * tol_px + 1; bad = np.isnan(H) | np.isnan(B)          # shifts < tol_px cells (1 cm) go unreported
        grow, shrink = (h_ - maximum_filter(b_, k_) > thr) & ~bad, (b_ - maximum_filter(h_, k_) > thr) & ~bad
        for sgn in (1, -1):
            m = (grow if sgn > 0 else shrink).astype(np.uint8); n, lab, stats, cen = cv2.connectedComponentsWithStats(m)
            for k in range(1, n):
                if stats[k, 4] < min_cells: continue
                i, j = cen[k][1], cen[k][0]; sel = lab == k
                xy = np.array([-0.3 + (i + 0.5) * 0.01, -0.2 + (j + 0.5) * 0.01])
                if min(np.linalg.norm(xy - b) for b in ((-0.05, 0.0), (0.70, 0.0))) < 0.15: continue  # parked-arm jitter
                out.append({"xy": (round(-0.3 + (i + 0.5) * 0.01, 3), round(-0.2 + (j + 0.5) * 0.01, 3)), "cells": int(stats[k, 4]),
                            "dz": round(float(sgn * np.abs(D[sel]).max()), 3), "zmax_now": round(float(np.nanmax(np.where(sel, H, np.nan))), 3)})
    if save or not os.path.exists(path): np.save(path, H)
    return out


def side_pose(p, approach, finger):
    """Tool pose with tool z = approach direction, tool y = finger axis (made orthogonal), x = y×z.
    For horizontal approach with finger axis horizontal, (approach=+x, finger=+y) puts the camera (tool x) down.
    Also verified: side pinch of a leaning rod (finger = the rod's vertical-plane normal, pads above/below it) where
    top-down yaws collide (SEMANTIC_MEMORY Rod)."""
    z = np.asarray(approach, float); z = z / np.linalg.norm(z)
    y = np.asarray(finger, float); y = y - (y @ z) * z; y = y / np.linalg.norm(y)
    T = np.eye(4); T[:3, 0] = np.cross(y, z); T[:3, 1] = y; T[:3, 2] = z; T[:3, 3] = p
    return T


MIDS = {1: (0.2, 0.3), 2: (0.75, 0.3)}  # safe hover waypoints (tip xy at SAFE_Z, yaw pi) in front of each base

def park(arm):
    """Send one arm to HOME (transit falls back via MIDS if the direct sweep is refused)."""
    q = np.array(f.state()["q14"]); g = q.copy(); sl = slice(0, 7) if arm == 1 else slice(7, 14); g[sl] = HOME[sl]
    r = transit(arm, g)
    T = np.array(f.state()["tips"][str(arm)])
    if not r.get("ok") and f.state()["fault"] is None and T[2, 3] < 0.33:  # low far pose: 'no monotonic escape'
        T[2, 3] = 0.35
        if line(arm, T, n=6, speed=0.08).get("ok"):
            q = np.array(f.state()["q14"]); g = q.copy(); g[sl] = HOME[sl]; r = transit(arm, g)
    if not r.get("ok") and f.state()["fault"] is None: r = home_staged(arm)  # odd branch near the shelf
    if not r.get("ok") and f.state()["fault"] is None: r = home_back(arm)    # odd branch: reverse reach_config
    if not r.get("ok") and f.state()["fault"] is None: r = park_direct(arm)
    if not r.get("ok") and f.state()["fault"] is None: r = via_home(arm)  # folded tilted pusher pose
    return r

def park_direct(arm, n=11, zmin=0.09, speed=0.1):
    """Last-resort park: joint-space interpolation to HOME, straight or in two stages (one joint group first), taking
    the first where every sample passes f.check and the tip stays above zmin. Freed arm1 left folded at
    (0.2,0.17,0.10) with a 0.7-tilted tool (hand 13 mm from link2) after push_to, where transit/line/home_back all
    refused ('no waypoint route', 'ik jump'). A straight path from (0.49,0.2,0.42) dipped a finger into the table."""
    q = np.array(f.state()["q14"]); o = 0 if arm == 1 else 7; g = q.copy(); g[o:o + 7] = HOME[o:o + 7]
    stages = [[range(7)], [(4, 5, 6), (0, 1, 2, 3)], [(1, 3), (0, 2, 4, 5, 6)], [(0,), (1, 2, 3, 4, 5, 6)],
              [(0, 1, 2, 3), (4, 5, 6)], [(1, 2, 3), (0, 4, 5, 6)]]
    for st in stages:
        Q, cur = [q.tolist()], q.copy()
        for grp in st:
            nxt = cur.copy(); idx = [o + k for k in grp]; nxt[idx] = g[idx]
            Q += [(cur + (nxt - cur) * t).tolist() for t in np.linspace(0, 1, n)[1:]]; cur = nxt
        if not all(f.check(x)["results"][0]["free"] for x in Q): continue
        z = [np.array(T)[2, 3] for T in f.fk(q14s=Q)["tips"][str(arm)]]
        if min(z[1:]) < zmin: continue
        return f.move(path=Q, speed=speed)
    return {"ok": False, "why": "no staged joint path"}
def home_staged(arm, zmin=0.2, speed=0.1):
    """HOME by joint groups in sequence (e.g. q1 first, then the rest): leaves odd IK branches (after jump_to near
    the shelf) where the straight joint move hits a shelf pillar or dips. Each stage path_clear + tip >= zmin."""
    q = np.array(f.state()["q14"]); o = 0 if arm == 1 else 7; H = np.array(HOME, float)
    for order in ([[0], [1, 2, 3, 4, 5, 6]], [[1, 2, 3, 4, 5, 6], [0]], [[3], [0, 1, 2, 4, 5, 6]],
                  [[0], [3], [1, 2, 4, 5, 6]], [[1, 3], [0], [2, 4, 5, 6]]):
        cur = q.copy(); path = [cur.tolist()]; ok = True
        for gp in order:
            nx = cur.copy(); nx[[o + i for i in gp]] = H[[o + i for i in gp]]
            mids = [((1 - b) * cur + b * nx).tolist() for b in np.linspace(0, 1, 8)]
            if not path_clear(cur, nx)[0] or min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) < zmin:
                ok = False; break
            cur = nx; path.append(cur.tolist())
        if ok: return f.move(path=path, speed=speed)
    return {"ok": False, "why": "no staged home"}


def blob_survey(pts=None, col=None, cell=0.008, zmin=0.005, min_cells=4, xr=(-0.3, 1.0), yr=(-0.1, 0.95)):
    """Colour-class blob survey of everything on the table from the ext cams (no motion, arms parked; generic, no
    object names). Each point gets a colour class (hue/sat/val), cells of `cell` m keep their dominant class, and
    connected same-class cells form blobs. Returns [{cls, xy (median), ztop (p95), L, W, yaw, n}] sorted by x."""
    import cv2
    if pts is None: pts, col = ext_scene()
    hsv = cv2.cvtColor(np.asarray(col).reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    m = (pts[:, 2] > zmin) & (pts[:, 2] < 0.6) & (pts[:, 0] > xr[0]) & (pts[:, 0] < xr[1]) & (pts[:, 1] > yr[0]) & (pts[:, 1] < yr[1])
    for b in BASES.values(): m &= np.hypot(pts[:, 0] - b[0], pts[:, 1] - b[1]) > 0.12
    P, H = pts[m], hsv[m]; h, s, v = H[:, 0], H[:, 1], H[:, 2]
    names = ["black", "white", "grey", "red", "orange", "tan", "yellow", "green", "cyan", "blue", "purple", "pink", "brown"]
    cls = np.full(len(P), 2)
    cls[v < 50] = 0; cls[(s < 40) & (v >= 170)] = 1
    chrom = (s >= 40) & (v >= 50)
    hc = lambda lo, hi: chrom & (h >= lo) & (h < hi)
    cls[hc(0, 8) | hc(170, 181)] = 3; cls[hc(8, 20) & (s >= 150)] = 4; cls[hc(8, 30) & (s < 150) & (v >= 120)] = 5
    cls[hc(8, 20) & (v < 120)] = 12; cls[hc(20, 35) & (s >= 150)] = 6; cls[hc(35, 85)] = 7; cls[hc(85, 100)] = 8
    cls[hc(100, 130)] = 9; cls[hc(130, 150)] = 10; cls[hc(150, 170)] = 11
    ij = ((P[:, :2] - [xr[0], yr[0]]) / cell).astype(int)
    shape = (int((xr[1] - xr[0]) / cell) + 1, int((yr[1] - yr[0]) / cell) + 1)
    cnt = np.zeros(shape + (len(names),), int); np.add.at(cnt, (ij[:, 0], ij[:, 1], cls), 1)
    tot = cnt.sum(2); G = np.full(shape, -1); G[tot > 0] = cnt.argmax(2)[tot > 0]
    out = []
    for c in range(len(names)):
        k, lab = cv2.connectedComponents((G == c).astype(np.uint8))
        for q in range(1, k):
            if (lab == q).sum() < min_cells: continue
            b = P[(lab[ij[:, 0], ij[:, 1]] == q) & (cls == c)]
            if len(b) < 10: continue
            zt = float(np.percentile(b[:, 2], 95))
            (cx, cy), (w, hh), a = cv2.minAreaRect(b[:, :2].astype(np.float32))
            out.append({"cls": names[c], "xy": (round(float(np.median(b[:, 0])), 3), round(float(np.median(b[:, 1])), 3)), "ztop": round(zt, 3),
                        "L": round(max(w, hh), 3), "W": round(min(w, hh), 3), "yaw": round(float(np.radians(a)), 2), "n": int(len(b))})
    return sorted(out, key=lambda o: o["xy"][0])

def ext_sphere(xy, r, box=0.15, hue=(150, 170), smin=40):
    """Centre of a known-radius sphere from the merged ext cloud (no motion): points within `box` of xy with an OpenCV
    hue in `hue` (pink ball 150–170) and sat ≥ smin, robust least-squares sphere fit. blob_survey's median xy is biased by
    ~4 cm for the Ø0.2 pink ball (only the visible cap counts). Returns (centre xyz, median |residual|)."""
    import cv2
    from scipy.optimize import least_squares
    P, C = ext_scene()
    H = cv2.cvtColor(np.asarray(C).reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    m = (np.abs(P[:, 0] - xy[0]) < box) & (np.abs(P[:, 1] - xy[1]) < box) & (P[:, 2] > 0.01)
    m &= (H[:, 0] >= hue[0]) & (H[:, 0] < hue[1]) & (H[:, 1] >= smin) & (H[:, 2] >= 50)
    Q = P[m]
    if len(Q) < 30: return None, None
    res = least_squares(lambda c: np.linalg.norm(Q - c, axis=1) - r, np.r_[np.median(Q[:, :2], 0), r], loss="soft_l1", f_scale=0.005)
    return res.x.round(4), float(np.median(np.abs(res.fun)))

def inventory(pts=None, col=None, min_n=60, ymin=0.1):
    """Colour-blob inventory of the table from the external cameras (no motion).
    Returns list of dicts {label, xy, ztop, size(l,w), yaw} — labels: cube_*, tray_cube, ball, jar_lid, jar,
    brick_orange, bin, box_wide. Size-based disambiguation (ball vs jar lid, cube_green vs jar).
    ymin=-0.55 also covers the table strip in front of the shelf (things dropped from the shelf land there); the arm-base
    disks (r 0.1) are masked out, so arm2's red base ring no longer shows up as a fake cube_red. Merged white/grey blobs (rod lying 2 cm from the
    tray + mug) are untangled: a straight rod band is pulled out first (_rod_line), then the rest is re-split without
    the morphological close. Still, absence here is not proof of absence."""
    import cv2
    if pts is None: pts, col = ext_scene()
    hsv = cv2.cvtColor(col.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    tab = (pts[:, 2] > 0.004) & (pts[:, 2] < 0.35) & (pts[:, 0] > -0.65) & (pts[:, 0] < 1.15) & (pts[:, 1] > ymin) & (pts[:, 1] < 0.93)
    for b in BASES.values(): tab &= np.hypot(pts[:, 0] - b[0], pts[:, 1] - b[1]) > 0.1  # arm2's red base ring = fake cube_red
    def hue(h0, tol, smin=100, vmin=0, vmax=256):
        dh = np.abs(hsv[:, 0] - h0); dh = np.minimum(dh, 180 - dh)
        return tab & (dh <= tol) & (hsv[:, 1] > smin) & (hsv[:, 2] >= vmin) & (hsv[:, 2] < vmax)
    masks = {n: tab & mask_of(n, col) for n in HUES}
    masks["teal"] = hue(86, 5, 80); masks["brown"] = hue(13, 6, 100, 0, 120)
    out = []
    for n, m in masks.items():
        p = pts[m]
        if len(p) < min_n: continue
        lo = p[:, :2].min(0); ij = ((p[:, :2] - lo) / 0.008).astype(int)
        g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 255
        k, lab = cv2.connectedComponents(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
        l = lab[ij[:, 0], ij[:, 1]]
        for c in range(1, k):
            b = p[l == c]
            if len(b) < min_n: continue
            zt = float(np.percentile(b[:, 2], 95)); topb = b[b[:, 2] > zt - 0.008]
            (cx, cy), (w, h), a = cv2.minAreaRect(topb[:, :2].astype(np.float32))
            L, W = max(w, h), min(w, h)
            if W < 0.02: continue  # shadowed side faces / slivers
            label = n
            if n == "ball": label = "jar_lid" if (L > 0.08 or (W < 0.6 * L and zt > 0.075)) else "ball"  # a lying lid (edge-on ≈0.054×0.025, top ≈0.094); a ball behind a basket wall also looks thin
            if n == "cube_green" and L > 0.08: label = "jar"
            if n == "teal": label = "bin"
            if n == "brown": label = "box_wide"
            out.append({"label": label, "xy": (round(float(cx), 3), round(float(cy), 3)), "ztop": round(zt, 3),
                        "size": (round(float(L), 3), round(float(W), 3)), "yaw": _long_yaw(w, h, a), "n": int(len(b))})
    out += _neutral_objects(pts, col, ymin=ymin)
    return sorted(out, key=lambda d: d["label"])


NEUTRAL = {"white": (200, 256), "grey": (120, 200), "dark": (0, 80)}

class _Split(np.ndarray): pass


def _rod_line(b, w=0.012, Lmin=0.45):
    """Densest straight band (±w) through blob points over 2° steps; returns (angle, inlier mask) if it spans >= Lmin
    with no gap > 5 cm (the rod), else None."""
    xy = b[:, :2]; best = (0, None)
    for a in np.radians(np.arange(0, 180, 2)):
        d = xy @ [-np.sin(a), np.cos(a)]
        h, e = np.histogram(d, bins=np.arange(d.min(), d.max() + w, w / 2))
        if len(h) < 2: continue
        for i in np.argsort(h[:-1] + h[1:])[-3:]:  # score the 3 densest bands by length coverage (a dense mug beats a rod by count)
            m = np.abs(d - e[i + 1]) < w
            if m.sum() < 100: continue
            cov = len(np.unique(np.floor(xy[m] @ [np.cos(a), np.sin(a)] / 0.01)))
            if cov > best[0]: best = (cov, (a, m))
    if best[1] is None: return None
    a, m = best[1]; ts = np.sort(xy[m] @ [np.cos(a), np.sin(a)])
    return (a, m) if ts[-1] - ts[0] >= Lmin and np.diff(ts).max() < 0.05 else None


def _long_yaw(w, h, a):
    """Yaw (rad, in (-pi/2, pi/2]) of the LONG side of a cv2.minAreaRect ((w,h), a deg); the raw angle is ambiguous by 90°."""
    y = np.radians(a + (90 if h > w else 0)); y = (y + np.pi / 2) % np.pi - np.pi / 2
    return round(float(y), 3)


def _neutral_objects(pts, col, res=0.01, min_n=150, ymin=0.1):
    """Low-saturation objects by brightness class + size/height rules: rod, mug, tray, brick_grey, basket."""
    import cv2
    sat = col.max(1).astype(int) - col.min(1); br = col.mean(1)
    tab = (pts[:, 2] > 0.004) & (pts[:, 2] < 0.3) & (pts[:, 0] > -0.65) & (pts[:, 0] < 1.15) & (pts[:, 1] > ymin) & (pts[:, 1] < 0.93) & (sat < 30)
    out = []
    for cls, (lo, hi) in NEUTRAL.items():
        p = pts[tab & (br >= lo) & (br < hi)]
        if len(p) < min_n: continue
        ij = np.floor((p[:, :2] - [-0.65, ymin]) / res).astype(int); g = np.zeros(ij.max(0) + 1, np.uint8); g[ij[:, 0], ij[:, 1]] = 255
        k, lab = cv2.connectedComponents(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))); pl = lab[ij[:, 0], ij[:, 1]]
        blobs = [p[pl == c] for c in range(1, k)]
        while blobs:
            b = blobs.pop(0)
            if len(b) < min_n: continue
            (cx, cy), (w, h), a = cv2.minAreaRect(b[:, :2].astype(np.float32)); L, W = max(w, h), min(w, h); zt = float(np.percentile(b[:, 2], 95))
            if L > 0.45 and W > 0.1 and not getattr(b, "_rod", False):  # merged blob: pull out a straight rod first (Hough-style line)
                rl = _rod_line(b)
                if rl is not None and np.subtract(*np.percentile(b[rl[1]][:, 2], [95, 5])) < 0.04:  # a lying rod is flat (arm1's white column is not)
                    a_, m_ = rl; r_ = b[m_]; t_ = r_[:, :2] @ [np.cos(a_), np.sin(a_)]; c_ = r_[:, :2].mean(0) + ((t_.max() + t_.min()) / 2 - t_.mean()) * np.array([np.cos(a_), np.sin(a_)])
                    out.append({"label": "rod_long", "xy": (round(float(c_[0]), 3), round(float(c_[1]), 3)), "ztop": round(float(np.percentile(r_[:, 2], 95)), 3),
                                "size": (round(float(t_.max() - t_.min()), 3), 0.02), "yaw": round(float(a_), 3), "n": int(m_.sum())})
                    rest = b[~m_].view(_Split); rest._rod = True; blobs.append(rest); continue
            if L > 0.45 and W > 0.2 and not getattr(b, "_split", False):  # e.g. rod lying 2 cm from the tray: the 3x3 close merged them
                ij2 = np.floor((b[:, :2] - b[:, :2].min(0)) / res).astype(int); g2 = np.zeros(ij2.max(0) + 1, np.uint8); g2[ij2[:, 0], ij2[:, 1]] = 255
                k2, lab2 = cv2.connectedComponents(g2); pl2 = lab2[ij2[:, 0], ij2[:, 1]]
                if k2 > 2:
                    for c2 in range(1, k2):
                        sb = b[pl2 == c2].view(_Split); sb._split = True; sb._rod = True; blobs.append(sb)
                    continue
            label = None
            if cls in ("white", "grey") and L > 0.4 and W < 0.05 and np.subtract(*np.percentile(b[:, 2], [95, 5])) < 0.04: label = "rod_long"
            elif cls == "white" and L < 0.13 and 0.06 < zt < 0.12: label = "mug"
            elif cls == "grey" and L > 0.3 and W > 0.15 and zt < 0.03: label = "tray"
            elif cls == "grey" and 0.17 < L < 0.25 and 0.08 < W < 0.13 and 0.03 < zt < 0.07: label = "brick_grey"
            elif cls in ("white", "grey") and 0.17 < L < 0.25 and 0.04 < W < 0.07 and 0.08 < zt < 0.23: label = "brick_grey"  # on edge / standing
            elif cls == "dark" and 0.2 < L < 0.32 and W > 0.14 and 0.07 < zt < 0.11: label = "basket"
            if label: out.append({"label": label, "xy": (round(float(cx), 3), round(float(cy), 3)), "ztop": round(zt, 3),
                                  "size": (round(float(L), 3), round(float(W), 3)), "yaw": _long_yaw(w, h, a), "n": int(len(b))})
    keep = []  # the same object seen in both brightness classes: keep the bigger blob
    for o in sorted(out, key=lambda o: -o["n"]):
        if not any(k["label"] == o["label"] and np.hypot(*np.subtract(k["xy"], o["xy"])) < 0.06 for k in keep): keep.append(o)
    return keep


def _pusher_down(arm, x0, y0, z, yaw, tilt=None, alt_yaw=True, d=None, strict=False):
    """Closed hand down to tip z at (x0,y0): tries tilt 0/±0.4/±0.7 (about the finger axis) at yaw, then yaw ±π/4;
    a failed descent lifts back and falls through. d = push direction: tilts that lean the hand body back (away from
    the object) go first; strict drops the others (a 0.7 tilt leaning over a brick 2 cm away hit it: reflex).
    Returns (ok, yaw, tilt, why)."""
    tilts = (0.0, 0.4, -0.4, 0.7, -0.7) if tilt is None else (tilt,)
    yaws = (yaw, yaw + np.pi / 4, yaw - np.pi / 4) if alt_yaw else (yaw,)
    grip(arm, 0.0, 20); why = "plan"
    for yw in yaws:
        ts = list(tilts)
        if d is not None:
            lean = {t: float(-tilt_pose(0, 0, 0.1, yw, t)[:2, 2] @ np.asarray(d, float)) for t in ts}  # >0: body over the object
            ts = sorted(ts, key=lambda t: lean[t] > 0.05)
            if strict: ts = [t for t in ts if lean[t] <= 0.05]
        for t in ts:
            ch = vertical_path(arm, x0, y0, z, max(0.15, SAFE_Z if t == 0 else 0.15), yw, tilt=t)
            if ch is None: continue
            r = transit(arm, ch[0], yield_=False)
            if r.get("ok"): r = f.move(path=_splice(arm, ch), speed=0.15)
            else:  # fallback ('dips', 'no monotonic escape', ...): jump above the start, then line down
                for zh in (0.30, 0.16):
                    r = jump_to(arm, tilt_pose(x0, y0, zh, yw, t), zmin=0.12)
                    if r.get("ok"): break
                if r.get("ok"): r = line(arm, tilt_pose(x0, y0, z, yw, t), n=8, speed=0.1)
            if r.get("ok"): return True, yw, t, ""
            why = f"yaw {yw:.2f} tilt {t}: {str(r.get('why') or r.get('refused') or r)[:120]}"
            if f.state()["fault"]: f.recover()
            T = np.array(f.state()["tips"][str(arm)])
            if T[2, 3] < 0.12: line(arm, tilt_pose(*T[:2, 3], 0.15, yw, t), n=3, speed=0.1)
    return False, yaw, None, why

def push(arm, x0, y0, x1, y1, z=0.02, yaw=None, speed=0.05, hover=0.12, tilt=None):
    """Non-prehensile push: closed fingers descend at (x0,y0) to tip z, move straight to (x1,y1), lift.
    Default yaw puts the finger axis across the push direction and the camera behind the pusher. _pusher_down tries
    tilt 0, ±0.4, ±0.7 about the finger axis, then yaw ±π/4 (reaches starts ~0.2 m from a base, where vertical fails)."""
    d = np.array([x1 - x0, y1 - y0]); d /= np.linalg.norm(d)
    y0_ = float(np.arctan2(d[0], -d[1]) + np.pi) if yaw is None else yaw  # hand x = -d (camera trails)
    ok, yaw, t, why = _pusher_down(arm, x0, y0, z, y0_, tilt, alt_yaw=(yaw is None and tilt is None), d=d)
    if not ok: return {"stage": "plan" if why == "plan" else "descend", "r": why}
    r = line(arm, tilt_pose(x1, y1, z, yaw, t), n=8, speed=speed)
    res = {"stage": "push", "ok": r.get("ok"), "tilt": t, "yaw": round(float(yaw), 2), "r": "" if r.get("ok") else str(r)[:300], "fault": f.state()["fault"]}
    if f.state()["fault"]: f.recover()
    line(arm, tilt_pose(*np.array(f.state()["tips"][str(arm)])[:2, 3], z + hover, yaw, t), n=3, speed=0.15)
    return res

def park_safe(arm, steps=10):
    """park(); if that fails ('no waypoint route', arm-arm collision gate near the other base), creep the tip
    3 cm toward its own base and 1 cm up per step, retrying park. Freed arm2 stuck low at (0.17,0.12) this way.
    REFUSES while a latched reflex says this arm's pads/fingers touch an object: an open hand wedged on a jar
    dragged it 0.45 m during a park. Free the hand first (slide off along the object's axis / back out), then recover."""
    fl = f.state()["fault"] or {}
    held = [t for t in fl.get("touching", []) if f"arm{arm}_" in t and "table" not in t]
    if held: return {"ok": False, "why": f"hand wedged: {held[0]}"}
    r = park(arm)
    for _ in range(steps):
        if r.get("ok"): return r
        if f.state()["fault"]: f.recover()
        T = np.array(f.state()["tips"][str(arm)]); v = BASES[arm] - T[:2, 3]; T[:2, 3] += 0.03 * v / np.linalg.norm(v); T[2, 3] += 0.01
        line(arm, T, n=3, speed=0.08); r = park(arm)
    return r

PLATES = {1: np.array([-0.05, 0.0]), 2: np.array([0.75, 0.0])}; PLATE_HALF = 0.15  # 0.3×0.3×0.008 slabs (assets add_station_furniture.yaml), invisible to the ext heightmap

def _plate_hit(c, u, L, W, margin=0.01):
    """True if a box footprint (centre c, long axis u, L×W) overlaps a base plate square. A brick corner pushed onto
    arm1's plate corner (≈(0.10,0.15)) hooked there: 20–40 N pushes -x/+y jammed with reflexes; pulling it +x freed it."""
    u = np.asarray(u, float) / np.linalg.norm(u); n = np.array([-u[1], u[0]])
    cs = [np.asarray(c) + a * L / 2 * u + b * W / 2 * n for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return any(np.max(np.abs(p - PLATES[k])) < PLATE_HALF + margin for p in cs for k in PLATES)

def push_turn(c, u, dang_deg, W=0.098, a=0.075, gap=0.01, z=0.02, speed=0.02):
    """Two-arm pure rotation of a flat box on the table (a force couple): closed hands descend `gap` off opposite long
    faces at ±a along the long axis u (the +u end on the -n side for a positive turn), then both tips move along the
    arc about the centre c by dang (+ gap/a to close the gap; ≤10° line_both chords, hand attitudes fixed), lift, park.
    Verified on brick_orange_1 near (0.23,0.23): +15° → +15.6°, +10° → +10.4° (vertical/0.4-tilted hands), drift ≤1.1 cm;
    -25° with a 0.7-tilted hand → -36.7° (the leaning fingers touch before the tip: the gap closes early). Descents
    near arm1's base can fail or reflex; it retries the swapped assignment, then arm2 first (≈1 min per failed try). Arms get the contacts with the
    smaller summed base distance (no crossing: arm2 reaching past arm1's lowered hand faulted). Returns a dict."""
    c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u); n = np.array([-u[1], u[0]])
    sg = 1.0 if dang_deg > 0 else -1.0; h = W / 2 + 0.012 + gap
    pts = [c + a * u - sg * h * n, c - a * u + sg * h * n]; dirs = [sg * n, -sg * n]  # pusher motion directions
    d = lambda k, p: np.linalg.norm(p - BASES[k])
    order = (0, 1) if d(1, pts[0]) + d(2, pts[1]) <= d(1, pts[1]) + d(2, pts[0]) else (1, 0)  # arms don't cross
    res = {"pts": [p.round(3).tolist() for p in pts], "tries": []}
    other = (order[1], order[0])
    for asg, first in ((order, 1), (other, 1), (order, 2), (other, 2)):  # assignment, which arm goes down first
        seq = [(1, asg[0]), (2, asg[1])]; seq = seq if first == 1 else seq[::-1]; good = True
        for arm, k in seq:
            yaw = float(np.arctan2(dirs[k][0], -dirs[k][1]) + np.pi)
            ok, yw, t, why = _pusher_down(arm, *pts[k], z, yaw, alt_yaw=False, d=dirs[k], strict=True)
            res["tries"].append({"arm": arm, "pt": k, "ok": ok, "yaw": round(float(yw), 2), "tilt": t, "why": why[:200]})
            if not ok: good = False; break
        if good: break
        for a_ in (1, 2): park_safe(a_)
    else:
        res["stage"] = "descend"; return res
    tot = dang_deg + np.degrees(gap / a) * sg
    T0 = {a_: np.array(f.state()["tips"][str(a_)]) for a_ in (1, 2)}; segs = max(1, int(np.ceil(abs(tot) / 10)))
    for k in range(1, segs + 1):  # tips follow the arc in ≤10° chords; hand attitudes stay fixed (tilted hands lose IK if turned)
        Rz = _axis_rot((0, 0, 1), np.radians(tot * k / segs)); Tk = {}
        for a_ in (1, 2):
            Tk[a_] = T0[a_].copy(); p = T0[a_][:3, 3] - np.array([c[0], c[1], 0]); Tk[a_][:3, 3] = np.array([c[0], c[1], 0]) + Rz @ p
        r = line_both(Tk[1], Tk[2], n=4, speed=speed)
        if not r.get("ok"): break
    res["turn"] = {"ok": r.get("ok"), "why": str(r.get("why", r.get("refused", "")))[:200], "fault": str(f.state()["fault"])[:200]}
    if f.state()["fault"]: f.recover()
    for arm in (1, 2):  # lift each hand straight up in its own attitude, then park
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.10; line(arm, T, n=3, speed=0.1)
    for arm in (1, 2): park_safe(arm)
    res["stage"] = "done"; return res

def contact_point(arm, W=None):
    """Where the hand is being touched, from the wrench alone. state()['wrench'][arm] = [m, F] is in the WORLD frame,
    referenced at the TCP. The least-norm r with m = r x F is r = F x m / |F|^2; the contact lies on the line r + s*F.
    Returns (world point, F, |F|); None if |F| < 2 N. Verified ±1 mm: vertical press → r ≈ 0; press tilted -0.4 →
    r = +1.1 cm toward the low finger-box edge (0.013·cos 0.4)."""
    s = f.state(); W = np.asarray(W if W is not None else s["wrench"][str(arm)], float)
    m, F = W[:3], W[3:]; n2 = F @ F
    if n2 < 4: return None
    p = np.array(s["tips"][str(arm)])[:3, 3]
    return p + np.cross(F, m) / n2, F, float(np.sqrt(n2))

def jar_fit(P, C, xy, r=0.13):
    """Fit the green jar body in a cloud near xy. Returns dict: c (xy centre), axis (unit xy, lying only), upright
    (bool, from the z profile ACROSS the body: lying drops ≈0.09→0.063 at ±4 cm), top (z), ends (two xy end points
    along the axis), n. Yellow lid points are returned separately as 'lid' (mean xyz) if present."""
    m = (np.linalg.norm(P[:, :2] - np.asarray(xy), axis=1) < r) & (P[:, 2] > 0.03)
    Q, K = P[m], C[m].astype(float)
    g = (K[:, 1] > K[:, 2] + 50) & (K[:, 1] > K[:, 0] + 50) & (K[:, 0] < 200); q = Q[g]
    out = {"n": int(len(q))}
    y = (K[:, 0] > 150) & (K[:, 1] > 120) & (K[:, 2] < 90)
    if y.sum() > 30: out["lid"] = Q[y].mean(0).round(3)
    if len(q) < 100: return out
    top = np.percentile(q[:, 2], 99); q = q[q[:, 2] > top - 0.035]  # upper part only
    c = np.median(q[:, :2], 0); U, S, Vt = np.linalg.svd(q[:, :2] - c, full_matrices=False)
    drops = []
    for v in Vt:
        t = (q[:, :2] - c) @ v; edge = np.abs(t) > 0.03
        drops.append(top - (np.median(q[edge, 2]) if edge.sum() > 10 else top))
    upright = max(drops) < 0.012
    ax = Vt[int(np.argmin(drops))]; ax = ax if ax[0] >= 0 else -ax
    if upright:  # disc: centre = midpoint of extents
        c = (np.percentile(q[:, :2], 2, 0) + np.percentile(q[:, :2], 98, 0)) / 2
    else:
        t = (q[:, :2] - c) @ ax; lo, hi = np.percentile(t, [1, 99]); c = c + ax * (lo + hi) / 2
        out["ends"] = (c + ax * (lo - hi) / 2).round(3), (c + ax * (hi - lo) / 2).round(3)
    out.update(c=np.round(c, 3), axis=np.round(ax, 3), upright=bool(upright), top=round(float(top), 3), drops=np.round(drops, 3))
    return out

def creep(arm, d, total, step=0.01, speed=0.006, stop_force=12, tilt=0.0):
    """Move the tip in `step` increments along world xy direction d (keeping its z and yaw, tool tilted by `tilt`
    about the finger axis) for up to `total` m. Stops at a force stop, fault or line failure. Prints per-step
    tip + force, so run it in bg for long creeps. Returns the list of (tip xyz, F)."""
    d = np.asarray(d, float) / np.linalg.norm(d); out = []
    T0 = np.array(f.state()["tips"][str(arm)]); yaw = float(np.arctan2(-T0[1, 1], -T0[0, 1]))  # tool y = (-cos, -sin)
    z = T0[2, 3]
    for k in range(int(round(total / step))):
        p = np.array(f.state()["tips"][str(arm)])[:3, 3] + np.r_[d * step, 0]
        r = line(arm, tilt_pose(p[0], p[1], z, yaw, tilt), n=2, speed=speed, stop_force=stop_force)
        s = f.state(); tip = np.array(s["tips"][str(arm)])[:3, 3].round(3); F = np.round(s["wrench"][str(arm)][3:], 1)
        out.append((tip.tolist(), F.tolist())); print("creep", k, tip, F, r.get("why") or "", flush=True)
        if s["fault"] or not r.get("ok") or (r.get("contact") or {}).get("stopped"): break
    return out

def jac_follow(arm, poses, q14=None, null=0.0, iters=3, hold7=0.0):
    """Track a list of 4x4 tip poses continuously by damped numerical-Jacobian IK (batch f.fk) from q14 (default:
    current joints). No branch hopping (ik_near's sampled solutions jump ~0.4 rad mid-arc). null>0 pulls toward
    mid joint range; hold7>0 (≈1) pulls q7 back to its start value (keeps link6 fixed relative to the hand, so
    two hands moving rigidly keep their wrists apart). Returns {"ok", "path" (q14 lists, starting with q14), "why"}; refuses within 0.05 of limits."""
    lo, hi = LIM_LO, LIM_HI; sl = slice(0, 7) if arm == 1 else slice(7, 14)
    q = np.array(f.state()["q14"] if q14 is None else q14, float); path = [q.tolist()]; q70 = q[sl][6]
    for k, Tg in enumerate(poses):
        Tg = np.asarray(Tg)
        for _ in range(iters):
            Q = [q.tolist()]
            for j in range(7):
                qq = q.copy(); qq[sl.start + j] += 1e-4; Q.append(qq.tolist())
            Ts = [fk_local(arm, np.array(qq)[sl]) for qq in Q]  # exact local FK (server fk is ~0.5 s/call)
            def err(T):
                dR = Tg[:3, :3] @ T[:3, :3].T; w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2
                return np.r_[Tg[:3, 3] - T[:3, 3], w]
            e0 = err(Ts[0]); J = np.stack([(e0 - err(T)) / 1e-4 for T in Ts[1:]], 1)
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            mid = (lo + hi) / 2; g = null * (mid - q[sl]) / (hi - lo) ** 2
            if hold7: g[6] += hold7 * (q70 - q[sl][6])
            dq = Jp @ e0 + (np.eye(7) - Jp @ J) @ g
            q[sl] += np.clip(dq, -0.1, 0.1)
        if np.any(q[sl] < lo + 0.05) or np.any(q[sl] > hi - 0.05):
            return {"ok": False, "why": f"joint limit at pose {k + 1}/{len(poses)}", "path": path}
        if np.linalg.norm(e0[:3]) > 0.02: return {"ok": False, "why": f"no convergence at pose {k + 1}", "path": path}
        path.append(q.tolist())
    return {"ok": True, "path": path}


def rot_tool(arm, axis, angle, steps=None, speed=0.03, dry=False, null=0.0):
    """Rotate the hand by `angle` (rad) about the world `axis` through the TCP (TCP held fixed), by jac_follow
    from the CURRENT joints, executed as one joint path. Use it when line() says 'ik jump' for an attitude change
    (null>0 adds a null-space pull toward mid joint range; angle 0 + null re-configures the arm at a fixed pose),
    e.g. rolling a bin held by its handle about the finger axis (tilt_pose stopped at tilt -1.0). Refuses near
    joint limits. dry=True returns the path only."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); n = steps or max(4, int(abs(angle) / 0.05))
    T0 = np.array(f.state()["tips"][str(arm)])
    poses = []
    for k in range(1, n + 1):
        T = T0.copy(); T[:3, :3] = _axis_rot(ax, angle * k / n) @ T0[:3, :3]; poses.append(T)
    r = jac_follow(arm, poses, null=null)
    if not r["ok"] or dry: return r
    return f.move(path=r["path"], speed=speed)
def push_to(xy, target, yaw_t=None, L=0.21, W=0.09, color="orange", arms=(1, 2), tol=(0.012, 0.06), iters=6, sweep=True, turn=True):
    """Closed-loop planar push of a box-like object (brick) to target xy (and long-axis yaw_t mod π, optional).
    Each iteration: box_pose() from the ext cams (arms parked), then for |yaw err|>tol[1] first a two-arm push_turn
    (≤30° per call; turn=False to skip; rotation sweep + plate checked), else
    normal to the long face at lever 0.085 from the centre, 3–9 cm (≈0.2 rad per 9 cm), OR a translation push
    through the centre along the error (distance = error). Push start is 5 cm off the face; tries each arm and
    both push senses. sweep_hits() vetoes pushes that would shove other things. Returns the log.
    Rotation pushes turn 0.1–0.4 rad but also translate 4–9 cm; translation pushes add ±0.17 rad. Vetoed full-length
    rotation pushes retry at half length; footprints over a base plate are vetoed (_plate_hit).
    Verified on brick_orange_1 between arm1's plate and the tray: (0.188,0.203) 0.45 rad → (0.218,0.212) 0.02 rad
    (target (0.21,0.22), 0) in 5 pushes over two runs (~1 min per push); the tilt-0.7 push from near arm1's base came from arm2. Arm1 pushes near its
    base often fail the line (ik jump); arms=(2,1) worked there."""
    log = []; xy = np.asarray(xy, float); target = np.asarray(target, float); skip_turn = False
    for it in range(iters):
        stow(1)  # arm1 at HOME hides the table around (0.36,0.1) from ext_top (box_pose n 276 vs 1459)
        b = box_pose(tuple(xy), color=color)  # ext cams (arms are parked): box_wrist read 4.5 cm off here (clipped view)
        for _ in range(2):  # a long push leaves the brick partly outside the r=0.14 window: re-centre on the partial fit
            if b and b.get("n", 0) >= 100 and abs(b["L"] - L) > 0.04: b = box_pose(tuple(b["c"]), color=color)
        if not b or b.get("n", 0) < 200 or abs(b["L"] - L) > 0.04: log.append({"lost": str(b)[:120]}); break
        c = np.array(b["c"]); u = np.array(b["u"]); u /= np.linalg.norm(u); n = np.array([-u[1], u[0]]); xy = c
        yaw = np.arctan2(u[1], u[0]); ey = 0.0 if yaw_t is None else (yaw_t - yaw + np.pi / 2) % np.pi - np.pi / 2
        e = target - c; log.append({"it": it, "c": c.round(3).tolist(), "yaw": round(float(yaw), 3), "e": round(float(np.linalg.norm(e)), 3), "ey": round(float(ey), 3)})
        if np.linalg.norm(e) < tol[0] and abs(ey) < tol[1]: log.append("done"); return log
        cands = []
        if abs(ey) >= tol[1] and turn and len(arms) == 2 and not skip_turn:  # two-arm couple: pure rotation (≈1 cm drift)
            dg = float(np.clip(np.degrees(ey), -30, 30)); ok = True
            if sweep:
                pts = ext_scene()[0]; dd = pts[:, :2] - c; Lm, Wm = max(L, b.get("L", L)), max(W, b.get("W", W))
                pts = pts[~((np.abs(dd @ u) < Lm / 2 + 0.025) & (np.abs(dd @ n) < Wm / 2 + 0.025)) & (pts[:, 2] < 0.2)]
                for k in (0.33, 0.67, 1.0):
                    a_ = yaw + np.radians(dg) * k; uk = np.array([np.cos(a_), np.sin(a_)])
                    if _plate_hit(c, uk, L, W): ok = False; log.append({"veto_turn": "base plate"}); break
                    sh = sweep_hits(c, uk, L, W, (1e-4, 0), pts=pts)
                    if sh["n"] > 20: ok = False; log.append({"veto_turn": sh}); break
            if ok:
                r = push_turn(c, u, 0.8 * dg, W=W)  # 0.8: tilted hands overshoot
                log.append({"turn": round(dg, 1), "stage": r.get("stage"), "r": str(r.get("turn", r.get("tries")))[:300]})
                skip_turn = not (r.get("stage") == "done" and (r.get("turn") or {}).get("ok"))
                continue  # re-measure either way: a failed turn/descent may still have moved it (stale c → bogus vetoes)
        skip_turn = False
        if abs(ey) >= tol[1]:
            d0 = float(np.clip(abs(ey) / 0.2 * 0.09, 0.03, 0.09))
            for d in sorted({d0, max(0.025, d0 / 2)}, reverse=True):  # shorter push if the full one is vetoed
                for sd in (1, -1):  # push direction +n or -n; lever side chosen for the torque sign
                    s = np.sign(ey) * sd; dirv = sd * n; p = c + 0.085 * s * u
                    cands.append((p - (W / 2 + 0.05) * dirv, p - (W / 2 + 0.012) * dirv + d * dirv, d * dirv))
            cands.sort(key=lambda cd: (-round(float(np.linalg.norm(cd[2])), 3), -float(cd[2] @ e)))  # rotation pushes also translate: prefer the sense toward the target
        if np.linalg.norm(e) >= tol[0]:  # translation (fallback when rotation pushes are vetoed/fail)
            dirv = e / np.linalg.norm(e); h = L / 2 * abs(u @ dirv) + W / 2 * abs(n @ dirv); d = float(min(np.linalg.norm(e), 0.10))
            cands.append((c - (h + 0.05) * dirv, c - (h + 0.012) * dirv + d * dirv, d * dirv))
        done = False
        for P0, P1, dxy in cands:
            if sweep:  # ext points minus the brick's own (blurred) footprint and the parked arms (z > 0.25)
                pts = ext_scene()[0]; dd = pts[:, :2] - c
                Lm, Wm = max(L, b.get("L", L)), max(W, b.get("W", W))
                pts = pts[~((np.abs(dd @ u) < Lm / 2 + 0.025) & (np.abs(dd @ n) < Wm / 2 + 0.025)) & (pts[:, 2] < 0.2)]
                sh = sweep_hits(c, u, L, W, dxy, pts=pts)
                if sh["n"] > 20: log.append({"veto": sh}); continue
                sv = P1 - P0; tt = np.clip(((pts[:, :2] - P0) @ sv) / (sv @ sv), 0, 1)  # the pusher hand's own path
                nh = int(((np.linalg.norm(pts[:, :2] - (P0 + tt[:, None] * sv), axis=1) < 0.06) & (pts[:, 2] > 0.015)).sum())
                if nh > 20: log.append({"veto": f"pusher path hits {nh} pts"}); continue  # arm2 landed on the lying bin once
            if _plate_hit(c + dxy, u, L, W): log.append({"veto": "base plate"}); continue
            for a in arms:
                r = push(a, P0[0], P0[1], P1[0], P1[1], z=0.02, speed=0.03)
                park_safe(a)
                if r.get("stage") != "push": log.append({"arm": a, "fail": r.get("stage"), "why": str(r.get("why", r))[:80]})
                else:
                    log.append({"arm": a, "push": [P0.round(3).tolist(), P1.round(3).tolist()], "ok": r.get("ok"), "tilt": r.get("tilt"),
                                "why": str((r.get("fault") or {}).get("detail", r.get("r", "")))[:110]})
                    if r.get("ok"): done = True; break  # a failed push line ('ik jump') barely moves it: try the next
            if done: break
        if not done: log.append("no push"); break
    return log

def escape(arm, z=0.30, xy=None):
    """Recover from an awkward/tilted low pose: joint-move to a top-down pose at height z above xy (default:
    current xy) choosing the IK whose straight joint interpolation lifts the tip monotonically. Returns move result."""
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    if xy is None: xy = np.array(f.state()["tips"][str(arm)])[:2, 3]
    best = None
    for yaw in np.linspace(-np.pi, np.pi, 9)[:-1]:
        ch = vertical_path(arm, xy[0], xy[1], z, z + 0.01, yaw)
        if ch is None: continue
        g = np.array(ch[-1]); mids = [((1 - a) * q + a * g).tolist() for a in np.linspace(0, 1, 15)]
        P = [np.array(t)[:3, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]]
        if not all(b[2] >= a[2] - 0.005 for a, b in zip(P, P[1:])): continue
        dq = np.abs(g - q)[sl].max()
        if best is None or dq < best[0]: best = (dq, g)
    if best is None: return {"ok": False, "why": "no monotonic escape"}
    return f.move(path=[q.tolist(), best[1].tolist()], speed=0.15)


def twist(arm, turns=1.0, q7_lo=-2.85, speed=0.08, close=0.0, force=40):
    """Screw/unscrew something held top-down at the current tool pose: repeated regrasp cycles rotating only q7
    (tool z vertical -> pure yaw about TCP). Negative q7 = CCW seen from above (unscrew). Each cycle twists down to
    q7_lo, releases, lifts 15 mm, rotates back by pi (keeps a 2-fold symmetric grip aligned), re-descends.
    Returns list of (cycle, q7_start, tip z, width, tau7)."""
    j = 6 if arm == 1 else 13; log = []; left = turns * 2 * np.pi
    while left > 0.05:
        q = np.array(f.state()["q14"])
        if q[j] - q7_lo < 0.3:                      # rotate back by pi while lifted
            grip(arm, 0.04); time.sleep(0.6)
            T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.015; line(arm, T, n=2, speed=0.1)
            q = np.array(f.state()["q14"]); q2 = q.copy(); q2[j] += np.pi
            r = f.move(path=[q.tolist(), q2.tolist()], speed=0.3)
            if not r.get("ok"): return log + [("back fail", r.get("why") or r.get("refused"))]
            T = np.array(f.state()["tips"][str(arm)]); T[2, 3] -= 0.015
            line(arm, T, n=2, speed=0.05); grip(arm, close, force); time.sleep(0.8)
        q = np.array(f.state()["q14"]); d = min(left, q[j] - q7_lo); q2 = q.copy(); q2[j] -= d
        r = f.move(path=[q.tolist(), q2.tolist()], speed=speed)
        s = f.state(); log.append((round(q[j], 2), round(np.array(s["tips"][str(arm)])[2, 3], 4),
                                   round(s["hands"][str(arm)]["width_m"], 4), round(s["tau_ext14"][j], 2), r.get("ok")))
        if not r.get("ok"): return log + [(r.get("why") or r.get("refused"),)]
        left -= d
    return log


_DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2), (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]
_BASE = {1: np.eye(4), 2: np.array([[-1.0, 0, 0, 0.7], [0, -1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])}
OBST = {}  # name -> (centre xyz, 3x3 axes as columns, half extents): loose objects the server gate can't see

def link_pts(arm, q7, step=0.03):
    """Local FK (exact vs f.fk): points sampled every `step` along the arm's chain base→joint origins→flange→TCP."""
    T = _BASE[arm].copy(); O = [T[:3, 3].copy()]
    for (a, d, al), th in zip(_DH, q7):
        ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
        O.append(T[:3, 3].copy())
    O += [T[:3, 3] + T[:3, 2] * 0.107, T[:3, 3] + T[:3, 2] * 0.3126]  # flange, TCP (0.2056 below flange, vs f.fk tips)
    return np.vstack([a + (b - a) * s for a, b in zip(O[:-1], O[1:]) for s in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))])

_TOOL = np.array([[0.70710678, 0.70710678, 0, 0], [-0.70710678, 0.70710678, 0, 0], [0, 0, 1, 0.3126], [0, 0, 0, 1]])
def fk_local(arm, q7):
    """Exact local TCP pose (4x4) of an arm from its 7 joints (DH chain · tool Rz(−45°), 0.3126 along flange z);
    matches f.fk tips to 1e-4. ~10 µs vs ~0.5 s for a server fk: use it inside planners."""
    T = _BASE[arm].copy()
    for (a, d, al), th in zip(_DH, q7):
        ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
    return T @ _TOOL

def blind_dist(q14, r=0.07, r_hand=0.045):
    """Min clearance (m) of both arms' link capsules (radius r; r_hand for the last 4 points = fingers, ≈9 cm above the TCP) to the
    OBST boxes; (dist, arm, name). +inf if none. Arm1 wrist on a basket corner (real reflex) scores ≈0."""
    best = (np.inf, None, None); q14 = np.asarray(q14, float)
    for arm in (1, 2):
        P = link_pts(arm, q14[(arm - 1) * 7:arm * 7])[3:]  # skip the base column
        rr = np.full(len(P), r); rr[-4:] = r_hand
        for nm, (c, R, h) in OBST.items():
            L = (P - c) @ R; dd = np.linalg.norm(np.maximum(np.abs(L) - h, 0), axis=1) - rr
            if dd.min() < best[0]: best = (float(dd.min()), arm, nm)
    return best

def obst_box(name, c_xy, u_xy, half, ztop):
    """Register a loose upright-sided box obstacle: centre xy, long-axis dir u, half extents (along u, across), top z."""
    u = np.r_[np.asarray(u_xy, float) / np.linalg.norm(u_xy), 0]; R = np.c_[u, [-u[1], u[0], 0], [0, 0, 1]]
    OBST[name] = (np.r_[c_xy, ztop / 2], R, np.r_[half, ztop / 2])

OBST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "obst.json")

def obst_save():
    json.dump({k: [c.tolist(), R.tolist(), h.tolist()] for k, (c, R, h) in OBST.items()}, open(OBST_FILE, "w"))

def obst_load():
    OBST.clear()
    if os.path.exists(OBST_FILE):
        for k, (c, R, h) in json.load(open(OBST_FILE)).items(): OBST[k] = (np.array(c), np.array(R), np.array(h))

obst_load()  # persisted registry (edit via obst_box(...) + obst_save(), obst_scan(), del OBST[k] + obst_save())

def obst_scan(exclude=(), keep=("basket", "teal_bin", "teal_bin_bars", "jar_upright", "brick_orange_1"), zmin=0.03):
    """Rebuild OBST from the ext heightmap blobs (run with both arms parked): every table blob with top >zmin
    becomes box 'blob_i' (sizes read ~3 cm big = margin). exclude = [(x,y,r)] targets you mean to touch (they would
    block the approach). Keeps the hand-fitted boxes named in `keep`. Returns the registered names."""
    for k in [k for k in OBST if k not in keep]: del OBST[k]
    out = []
    for i, b in enumerate(blobs(y=(-0.56, 1.0), zmin=zmin)):
        xy = np.array(b["xy"])
        if b.get("near_base") or b["ztop"] > 0.45 or xy[1] > 0.94: continue
        if any(np.linalg.norm(xy - np.array(e[:2])) < e[2] for e in exclude): continue
        if any(np.linalg.norm(xy - OBST[k][0][:2]) < 0.06 for k in keep if k in OBST): continue
        L, W = b["size"]; yw = b["yaw"]
        obst_box(f"blob_{i}", xy, (np.cos(yw), np.sin(yw)), (L / 2, W / 2), b["ztop"]); out.append((f"blob_{i}", b["xy"], b["ztop"]))
    obst_save(); return out

class obst_except:
    """with obst_except((x, y), r): ... — temporarily drop OBST boxes centred within r of xy (the object you grasp/push)."""
    def __init__(self, xy, r=0.08): self.xy, self.r = np.asarray(xy, float), r
    def __enter__(self):
        self.saved = {k: v for k, v in OBST.items() if np.linalg.norm(v[0][:2] - self.xy) < self.r}
        for k in self.saved: del OBST[k]
        return list(self.saved)
    def __exit__(self, *a): OBST.update(self.saved)


def rod_clear(q14, c_off=0.0, half=0.285, r=0.07, rad=0.012, hand_skip=0.13):
    """Clearance of a two-hand-held rod (not in the gate model) to both arms' link capsules: rod axis = line through
    both TCPs, centre = TCP1 + c_off·dir (arm1 grip offset from the rod centre = -c_off), ±half. Link points within
    hand_skip of their own TCP (the gripping hand) are skipped. Returns (min clearance m, arm, lowest rod z)."""
    q14 = np.asarray(q14, float); L = {a: link_pts(a, q14[(a - 1) * 7:a * 7]) for a in (1, 2)}
    t1, t2 = L[1][-1], L[2][-1]; d = (t2 - t1) / np.linalg.norm(t2 - t1); c = t1 + c_off * d
    A, B = c - half * d, c + half * d; best = (np.inf, None)
    for a in (1, 2):
        P = L[a][3:]; P = P[np.linalg.norm(P - L[a][-1], axis=1) > hand_skip]
        s = np.clip((P - A) @ (B - A) / ((B - A) @ (B - A)), 0, 1); dd = np.linalg.norm(P - (A + s[:, None] * (B - A)), axis=1) - r - rad
        if dd.min() < best[0]: best = (float(dd.min()), a)
    return best[0], best[1], float(min(A[2], B[2]) - rad)


def path_clear(*qs):
    """Collision-gate dry run of a joint path (same checker as move: arm-arm, world, self) PLUS the local OBST check
    (loose objects registered in OBST, sampled along the straight joint segments). Returns (free, binding_or_None)."""
    if OBST:  # boxes around the final TCP of a moving arm (±3 cm, TCP not above the box top) are the move's target: skipped
        q0, qn = np.asarray(qs[0], float), np.asarray(qs[-1], float); tgt = []
        for arm in (1, 2):
            sl = slice((arm - 1) * 7, arm * 7)
            if np.abs(qn[sl] - q0[sl]).max() > 1e-6: tgt.append(link_pts(arm, qn[sl])[-1])
        # a box is the move's target only if the final TCP is INSIDE its footprint (±3 cm) and not above its top: a hover
        # above the teal bin had skipped the bin box and the transit dipped a finger into its wall. Margin 1 cm (was 3 cm):
        # a grasp 1.5 cm outside the bench box skipped it and the hand body tipped the plank
        skip = [k for k, (c, R, h) in OBST.items() if any((np.abs((t - c) @ R)[:2] <= h[:2] + 0.01).all()
                                                          and t[2] < c[2] + h[2] + 0.03 for t in tgt)]
        saved = {k: OBST.pop(k) for k in skip}
        try:
            for a, b in zip(qs[:-1], qs[1:]):
                for s in np.linspace(0, 1, 12):
                    d = blind_dist((1 - s) * np.asarray(a, float) + s * np.asarray(b, float))
                    if d[0] < 0: return False, f"OBST {d[2]} vs arm{d[1]}"
        finally: OBST.update(saved)
    r = f.check(path=[np.asarray(q, float).tolist() for q in qs])
    fb = r.get("first_bad"); return bool(r.get("free")), (fb or {}).get("binding")


STOW = {1: (-0.40, -0.35, 0.30), 2: (1.10, -0.35, 0.30)}

def stow(arm):
    """Move an arm out of the shared workspace (behind its own base, -y side) so the other arm can transit freely.
    Chooses among all IK solutions with joint margin >0.2 and a gate-clear path, smallest joint change."""
    x, y, z = STOW[arm]; q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14); cands = []
    for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False):
        for sol in f.ik({str(arm): down(x, y, SAFE_Z, yaw)}, list(map(float, q))).get(str(arm), []):
            qg = np.array(sol["q14"])
            if sol.get("free") and _margin(qg[sl]) > 0.2: cands.append((np.abs(qg - q)[sl].max(), qg))
    for _, qg in sorted(cands, key=lambda c: c[0])[:6]:
        r = transit(arm, qg, yield_=False)
        if r.get("ok") or f.state()["fault"]: return r
    return {"ok": False, "why": "no stow candidate"}

def line_both(T1, T2, n=6, speed=None, stop_force=None):
    """Synchronised straight-ish Cartesian moves of both tips (arm1 -> T1, arm2 -> T2) in one 14-D path."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    s = f.state(); q = np.array(s["q14"]); path = [q]
    T0 = {a: np.array(s["tips"][str(a)]) for a in (1, 2)}; TT = {1: np.asarray(T1), 2: np.asarray(T2)}
    sl = {a: Slerp([0, 1], Rot.from_matrix([T0[a][:3, :3], TT[a][:3, :3]])) for a in (1, 2)}
    for al in np.linspace(0, 1, n + 1)[1:]:
        qi = path[-1].copy()
        for a in (1, 2):
            Ti = np.eye(4); Ti[:3, :3] = sl[a](al).as_matrix(); Ti[:3, 3] = (1 - al) * T0[a][:3, 3] + al * TT[a][:3, 3]
            qa = ik_near(a, Ti, qi)
            if qa is None: return {"ok": False, "why": f"no ik arm{a} at {al:.2f}"}
            k = slice(0, 7) if a == 1 else slice(7, 14)
            if np.abs(qa[k] - qi[k]).max() > 0.5:  # sampled-IK branch hop (arm2 ~0.4 m from its base): track continuously instead
                jf = jac_follow(a, [Ti], q14=qi)
                if not jf.get("ok"): return {"ok": False, "why": f"ik jump arm{a} at {al:.2f}"}
                qa = np.array(jf["path"][-1])
            qi[k] = qa[k]
        path.append(qi)
    return f.move(path=[p.tolist() for p in path], speed=speed, stop_force=stop_force)


def box_pose(xy, r=0.14, zr=(0.035, 0.06), color="orange"):
    """Top-face PCA of a box-like object near xy from the external cameras.
    Returns centre, long-axis unit u (angle in [-pi/2,pi/2]), length, width, n points. Park arms first (occlusion)."""
    pts, col = ext_scene()
    cm = {"orange": (col[:, 0] > 150) & (col[:, 2] < 100)}[color]
    m = (np.linalg.norm(pts[:, :2] - np.asarray(xy), axis=1) < r) & (pts[:, 2] > zr[0]) & (pts[:, 2] < zr[1]) & cm
    P = pts[m, :2]
    if len(P) < 50: return None
    c = P.mean(0); w, V = np.linalg.eigh(np.cov((P - c).T)); u = V[:, 1]
    if u[0] < 0: u = -u
    return {"c": c.round(4), "u": u.round(4), "ang": float(np.arctan2(u[1], u[0])), "L": float(np.ptp((P - c) @ u)),
            "W": float(np.ptp((P - c) @ V[:, 0])), "n": int(len(P))}


def tilt_pose(x, y, z, yaw, tilt):
    """down(x,y,z,yaw) rotated by `tilt` about the finger axis (tool y): tool z leans toward the camera side
    (+tilt) so the fingertips lead and the wrist sits back on the opposite side. Used to squeeze wide objects
    whose width would make two vertical wrists collide."""
    T = np.array(down(x, y, z, yaw), float); c, s = np.cos(tilt), np.sin(tilt)
    T[:3, :3] = T[:3, :3] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return T


def roll_pose(x, y, z, yaw, tilt):
    """down(x,y,z,yaw) rotated by `tilt` about the tool x axis (⟂ to the closing direction): a rod held across its axis
    (close axis ⟂ rod) rolls about its own axis, so the hand can lean (e.g. into a shelf) without moving the rod.
    yaw π/2 (rod along world x): tilt -0.9 leans tool z toward -y."""
    T = np.array(down(x, y, z, yaw), float); c, s = np.cos(tilt), np.sin(tilt)
    T[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return T


def tilt_place(arm, P, yaw, tilt, z=0.025, hover=0.12):
    """Top-down hover at P (vertical_path), then line() into tilt_pose and down to tip z."""
    grip(arm, 0.0, 20)
    ch = vertical_path(arm, *P, hover, SAFE_Z, yaw)
    if ch is None: return {"ok": False, "why": "plan"}
    r = transit(arm, ch[0], yield_=False)  # yielding stowed the other, already placed squeeze hand
    if r.get("ok"): r = f.move(path=_splice(arm, ch), speed=0.15)
    elif "dips" in str(r.get("why")):  # fallback: jump high above P, then line down to the hover
        r = jump_to(arm, down(*P, 0.30, yaw), zmin=0.15)
        if r.get("ok"): r = line(arm, down(*P, hover, yaw), n=6, speed=0.1)
    if r.get("ok"):
        r = line(arm, tilt_pose(*P, hover, yaw, tilt), n=6, speed=0.08)
        if not r.get("ok") and not f.state()["fault"]: r = line(arm, tilt_pose(*P, hover, yaw, tilt), n=16, speed=0.08)
    if r.get("ok"): r = line(arm, tilt_pose(*P, z, yaw, tilt), n=6, speed=0.06)
    if r.get("ok") and not lift_ok(arm, np.array(f.state()["q14"]), tilt_pose(*P, z, yaw, tilt)):
        r2 = rebranch_tilt(arm, P, yaw, tilt, z)  # this branch would dead-end when lifting the squeezed object
        r = r2 if r2.get("ok") or f.state()["fault"] else line(arm, tilt_pose(*P, z, yaw, tilt), n=6, speed=0.06)
    return r

TPQ_LOG = []


def tilt_place_q(arm, P, yaw, tilt, z, qc, Tc, hi=0.30):
    """tilt_place onto a CHOSEN IK branch: qc (q14) solves contact pose Tc for `arm`; track it (jac_follow) out to
    tilt_pose(P, z) and up to `hi`, joint-move there (path_clear, tip >= hi-0.1) and replay the tracked chain down.
    Lets the real squeeze grab land on the branch plan_stand planned the stand-up turn with. Falls back to tilt_place."""
    grip(arm, 0.0, 20)
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    g = q.copy(); g[sl] = np.asarray(qc, float)[sl]
    Tz, Th = tilt_pose(*P, z, yaw, tilt), tilt_pose(*P, hi, yaw, tilt)
    a = jac_follow(arm, interp_poses(Tc, Tz, 6), q14=g)
    b = jac_follow(arm, interp_poses(Tz, Th, 10), q14=a["path"][-1]) if a.get("ok") else {"ok": False}
    if b.get("ok") and not chain_free(a["path"] + b["path"]): b = {"ok": False, "why": "chain not free"}
    TPQ_LOG.append({"arm": arm, "a": a.get("why"), "b": b.get("why")})
    if b.get("ok"):
        qh = np.array(b["path"][-1])
        r = staged_route(arm, qh, zmin=hi - 0.1)
        if not r.get("ok") and not f.state()["fault"]:  # e.g. from HOME arm2 would sweep the teal bin: transit above P first
            ch = vertical_path(arm, *P, hi, SAFE_Z, yaw)
            if ch is not None and transit(arm, ch[0], yield_=False).get("ok"): r = staged_route(arm, qh, zmin=hi - 0.1)
        TPQ_LOG.append({"arm": arm, "route": str(r)[:120]})
        if r.get("ok"): return f.move(path=b["path"][::-1], speed=0.06)
        if f.state()["fault"]: return r
    return tilt_place(arm, P, yaw, tilt, z)


def squeeze_grab(c, v, half, tilt=0.45, z=0.025, squeeze=0.004, lift=0.05, keep_side=False, q_target=None, half_sep=0.0545):
    """Bimanual squeeze-lift of an object too wide to grasp (verified: 0.21x0.10x0.048 brick, ~0.5 kg).
    c: centre xy; v: unit xy normal of the two faces to squeeze (arm1 goes to the +v side); half: half-width
    along v. Hands are tilted `tilt` about their finger axis (fingers closed, spanning the face) so the wrists
    stay ~0.3 m apart. Each arm lines in until 6 N contact, then both squeeze `squeeze` m and lift together.
    Contacts must be 0.37-0.6 m from each arm's base."""
    c = np.asarray(c, float); v = np.asarray(v, float) / np.linalg.norm(v)
    B1, B2 = np.array([-0.05, 0.0]), np.array([0.70, 0.0]); o = half + 0.045
    bad = lambda d: max(0.0, 0.40 - d) + max(0.0, d - 0.62)  # tilted low reach works ~0.40-0.62 m from a base
    if not keep_side and bad(np.linalg.norm(c - o * v - B1)) + bad(np.linalg.norm(c + o * v - B2)) < \
       bad(np.linalg.norm(c + o * v - B1)) + bad(np.linalg.norm(c - o * v - B2)):
        v = -v   # choose the side assignment that keeps both contacts in reach (arm1 at 0.76 m had no plan)
    y1 = float(np.arctan2(-v[0], v[1])); y2 = float(np.arctan2(v[0], -v[1]))  # camera side faces the object
    q = np.array(f.state()["q14"])
    for a, sl in ((1, slice(0, 7)), (2, slice(7, 14))):  # tilt_place can't route from a stowed arm ('plan')
        if np.abs(q[sl] - HOME[sl]).max() > 0.05: park(a)
    order = ((2, -1, y2), (1, 1, y1))
    for attempt in range(2):  # arm2 first, then arm1; if the second can't route past the first, park and swap
        for i, (arm, sgn, y) in enumerate(order):
            if q_target is not None:  # land on the planned branch (both orders) (contact TCP at c ± half_sep·v)
                with obst_except(tuple(c), 0.12):  # the object being grabbed (and the other hand beside it) is not an obstacle
                    r = tilt_place_q(arm, c + sgn * (half + 0.045) * v, y, tilt, z, q_target, tilt_pose(*(c + sgn * half_sep * v), z, y, tilt))
            else: r = tilt_place(arm, c + sgn * (half + 0.045) * v, y, tilt, z)
            if not r.get("ok"): break
        if r.get("ok"): break
        if attempt == 0 and i == 1 and not f.state()["fault"]:
            park(order[0][0]); park(arm); order = order[::-1]; continue
        return {"stage": f"place{arm}", "r": str(r)[:300]}
    for arm, sgn, y in ((1, 1, y1), (2, -1, y2)):
        line(arm, tilt_pose(*(c + sgn * (half - 0.01) * v), z, y, tilt), n=10, speed=0.02, stop_force=6)
        if f.state()["fault"]: return {"stage": f"contact{arm}", "fault": f.state()["fault"]}
    if np.linalg.norm(np.array(f.state()["tips"]["1"])[:2, 3] - np.array(f.state()["tips"]["2"])[:2, 3]) > 2 * half + 0.1:
        return {"stage": "contact", "why": "hands not facing each other"}
    T1 = np.array(f.state()["tips"]["1"]); T2 = np.array(f.state()["tips"]["2"])
    T1[:2, 3] -= squeeze * v; T2[:2, 3] += squeeze * v
    r = line_both(T1, T2, n=3, speed=0.01)
    if not r.get("ok"): return {"stage": "squeeze", "r": str(r)[:300], "fault": f.state()["fault"]}
    sep = float(np.linalg.norm(T1[:2, 3] - T2[:2, 3]))  # commanded (preloaded) separation, for squeeze_lift(sep=)
    if not lift: return {"ok": True, "stage": "squeeze", "sep": sep}
    T1[2, 3] += lift; T2[2, 3] += lift
    r = line_both(T1, T2, n=5, speed=0.02)
    return {"ok": r.get("ok"), "stage": "lift", "r": "" if r.get("ok") else str(r)[:300], "sep": sep}


def dual_jump(T1, T2, zmin=0.15, speed=0.1, tries=8):
    """Move BOTH arms at once (one f.move) to IK solutions of T1 (arm1) and T2 (arm2): nearest-first pairs whose
    straight q14 path is gate/OBST-clear and keeps both tips above zmin. T=None keeps that arm still."""
    q = np.array(f.state()["q14"])
    def sols(arm, T):
        if T is None: return [q]
        sl = slice(0, 7) if arm == 1 else slice(7, 14)
        S = [np.array(v["q14"]) for v in f.ik({str(arm): np.asarray(T).tolist()}, q.tolist()).get(str(arm), [])
             if v.get("free") and _margin(np.array(v["q14"])[sl]) > 0.1]
        return sorted(S, key=lambda g: np.abs(g - q)[sl].max())[:tries]
    S1, S2 = sols(1, T1), sols(2, T2)
    for a in S1:
        for b in S2:
            g = np.r_[a[:7], b[7:]]
            if not path_clear(q, g)[0] or not sweep_ok(q, g): continue  # the gate passes grazing arm-arm sweeps
            mids = [((1 - s) * q + s * g).tolist() for s in np.linspace(0, 1, 8)]
            fk = f.fk(q14s=mids)["tips"]
            if min(np.array(t)[2, 3] for k in ("1", "2") for t in fk[k]) < zmin: continue
            return f.move(path=[q.tolist(), g.tolist()], speed=speed)
    return {"ok": False, "why": "no clear joint pair"}

def jump_to(arm, T, zmin=0.15, speed=0.1, tries=30, near=None):
    """Joint-space move to any IK solution of pose T (joint margin >0.1) whose straight joint path is gate-clear
    (world incl. shelf, arm-arm, self) and keeps the tip above zmin; nearest first (to `near` if given, e.g. HOME). The way out when line()
    has no chain (e.g. an arm wedged at a q1 limit inside the shelf)."""
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    sols = [np.array(v["q14"]) for v in f.ik({str(arm): np.asarray(T).tolist()}, q.tolist()).get(str(arm), [])
            if v.get("free") and _margin(np.array(v["q14"])[sl]) > 0.1]
    ref = q if near is None else np.asarray(near, float)  # near=HOME: prefer the home branch (leaves odd branches)
    sols.sort(key=lambda g: np.abs(g - ref)[sl].max())
    for g in sols[:tries]:
        g[[i for i in range(14) if not sl.start <= i < sl.stop]] = q[[i for i in range(14) if not sl.start <= i < sl.stop]]
        if not path_clear(q, g)[0] or not sweep_ok(q, g): continue  # the gate passes grazing arm-arm sweeps
        mids = [((1 - b) * q + b * g).tolist() for b in np.linspace(0, 1, 8)]
        if min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) < zmin: continue
        return f.move(path=[q.tolist(), g.tolist()], speed=speed)
    return {"ok": False, "why": "no clear joint path"}


def _to_chain_top(arm, ch, T_top, zmin):
    """Fallback when transit() to a vertical chain's top ch[0] 'dips': jump_to the same top pose (maybe another IK
    branch), then a direct joint move onto ch[0] if it is path_clear and its interpolated tip stays above zmin.
    (Verified need: placing a cube back on the bridge — transit dipped, and a line down from the jump_to branch had no chain.)"""
    r = jump_to(arm, T_top, zmin=max(0.15, zmin))
    if not r.get("ok"): return r
    q = np.array(f.state()["q14"]); g = np.array(ch[0])
    mids = [((1 - b) * q + b * g).tolist() for b in np.linspace(0, 1, 16)]
    if min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) < zmin or not path_clear(q, g)[0]:
        return {"ok": False, "why": "chain top unreachable from the jump_to branch"}
    return f.move(path=[q.tolist(), g.tolist()], speed=0.1)

def place_contact(arm, x, y, z_expect, yaw, over=0.015, hover=0.3, speed=0.08, stop_force=5, alt_yaws=()):
    """Place a held object onto a surface of uncertain height: vertical_path to z_expect-over with stop_force,
    open only if the descent ended by a force stop (reaching the goal = nothing underneath → keep holding).
    z_expect = tip z at which the object just touches. Returns {'ok', 'r', 'z'}."""
    r = {"ok": False, "why": "no vertical path"}
    for yw in (yaw,) + tuple(alt_yaws):  # alt_yaws: symmetric alternatives (cubes kπ/2, bricks π)
        for hz in (max(hover, SAFE_Z), 0.34, 0.30):  # far reaches have no IK at SAFE_Z
            if hz < z_expect + 0.06: ch = None; continue  # a low hover drags the held object across tall things nearby
            ch = vertical_path(arm, x, y, z_expect + 0.03, hz, yw)
            if ch is not None: break
        if ch is None: continue
        r = transit(arm, ch[0])
        if not r.get("ok") and "dips" in str(r.get("why")):
            r = _to_chain_top(arm, ch, down(x, y, hz, yw), z_expect + 0.05)
            if "unreachable from the jump_to" in str(r.get("why")):  # we are at the hover on another branch: chain down from here
                q0 = np.array(f.state()["q14"])
                c3 = plan_chain(arm, [down(x, y, z, yw) for z in np.linspace(hz, z_expect + 0.03, 7)], q=q0, starts=[q0])
                if c3 is not None: ch, r = c3, {"ok": True}
        if r.get("ok"): yaw = yw; break
    if r.get("ok"): r = f.move(path=_splice(arm, ch), speed=0.15)
    if not r.get("ok"): return {"ok": False, "stage": "approach", "r": str(r)[:300]}
    # descent chained from the CURRENT q: a fresh vertical_path may pick another branch (2.4 rad away at 0.58 m reach)
    # and the splice then swings a finger through the table (gate refusal)
    q0 = np.array(f.state()["q14"])
    ch2 = plan_chain(arm, [down(x, y, z, yaw) for z in np.linspace(z_expect + 0.03, z_expect - over, 7)], q=q0, starts=[q0])
    if ch2 is None:
        ch2 = vertical_path(arm, x, y, z_expect - over, z_expect + 0.03, yaw)
        sl = slice(0, 7) if arm == 1 else slice(7, 14)
        if ch2 is not None and np.abs(np.array(ch2[0]) - q0)[sl].max() > 0.3: ch2 = None
    r = f.move(path=[f.state()["q14"]] + _splice(arm, ch2)[1:], speed=speed, stop_force=stop_force) if ch2 is not None else {"ok": False, "why": "no descent chain"}
    s = f.state(); z = float(np.array(s["tips"][str(arm)])[2, 3])
    if s["fault"]: f.recover()
    touched = bool((r.get("contact") or {}).get("stopped")) and z < z_expect + 0.015  # reaching the goal = no support; +1.5 cm: the fin-ray lets a held cube slide up ≈1 cm first
    if not touched: return {"ok": False, "stage": "descend", "r": str(r)[:300], "z": z}  # keep holding!
    w_held = s["hands"][str(arm)]["width_m"]
    grip(arm, float(np.clip(w_held + 0.012, 0.065, 0.08)))  # a stud held at 0.066 stayed wedged by a 0.065 open and fell at park
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = hz
    line(arm, T, n=6, speed=0.15)
    return {"ok": True, "z": z, "tau": (r.get("contact") or {}).get("tau_ext")}


def stack_on(arm, below, height=0.05, hold_below_top=0.025, speed=0.05):
    """Stack the held cube onto object `below`: hover over its ext-camera estimate, re-measure with the wrist cam
    (centre + yaw), then place_contact aligned to its faces. Fin-ray grip lets the held cube slide up ~1 cm before
    the 6 N contact stop, which is fine. height = held object's height (unused beyond z_expect)."""
    pts, col = ext_scene(); _, c, _ = yaw_of(below, pts, col)
    hz = hover(arm, c, 0.34)
    if hz is None and jump_to(arm, down(c[0], c[1], 0.34, 0.0), zmin=0.15).get("ok"): hz = 0.34
    if hz is None: return {"ok": False, "stage": "hover"}
    for dy in (0.0, -0.09, 0.09):  # the held cube hides a target directly below: shift the view in y
        if dy: T = np.array(f.state()["tips"][str(arm)]); T[1, 3] = c[1] + dy; line(arm, T, n=4, speed=0.1)
        pts, col = cloud(f"wrist{arm}")
        try: oy, c2, _ = yaw_of(below, pts, col); top = find(below, pts, col)["ztop"]; break
        except Exception: continue
    else: return {"ok": False, "stage": "measure"}
    c = c2; yaw = min([oy + k * np.pi / 2 for k in range(-4, 5)], key=lambda y: abs(y))
    return place_contact(arm, c[0], c[1], top + hold_below_top, yaw, hover=hz, speed=speed)


def tilt_fetch(arm, x, y, to_xy, yaw=-np.pi / 2, tilt=0.7, z=0.022, tilt_to=None, z_to=None, open_w=0.065, go=True):
    """Drag a 5 cm cube from beyond top-down reach: tilted hover (wrist leaning back to the base), down, grip, lift
    1.3 cm, carry to to_xy while the tilt blends to tilt_to (a constant tilt 0.7 has NO chain from y 0.88 to y<0.75),
    lower with stop_force, release, rise. The IK branch at the grasp is chosen so hover→grasp→carry are all
    jac-continuous (otherwise the carry hit a joint limit and the cube was left behind). Yaw: closing axis ⟂ a cube
    face (yaw ≡ face normal mod π); arm2 at (0.43,0.88): only yaw 2.888/tilt 0.7 or −0.254/−0.7 had IK.
    Defaults suit arm2 at y>0.72. Check the flange sweep first."""
    tilt_to = tilt if tilt_to is None else tilt_to; z_to = z if z_to is None else z_to
    G0 = tilt_pose(x, y, z, yaw, tilt); H = tilt_pose(x, y, 0.15, yaw, tilt); q = np.array(f.state()["q14"])
    k = slice(0, 7) if arm == 1 else slice(7, 14)
    P = [tilt_pose(x + (to_xy[0] - x) * u, y + (to_xy[1] - y) * u, z + 0.013 + (z_to - z) * u, yaw, tilt + (tilt_to - tilt) * u) for u in np.linspace(0, 1, 12)]
    cands = []  # IK branches at the grasp whose up-line and carry are both jac-continuous
    for s in sorted([s for s in f.ik({str(arm): G0.tolist()}, q.tolist()).get(str(arm), []) if s.get("free")], key=lambda s: np.abs(np.array(s["q14"])[k] - q[k]).sum()):
        qs = np.array(s["q14"]); up = jac_follow(arm, interp_poses(G0, H, 6), qs, 0.05)
        if up["ok"] and jac_follow(arm, [G0] + P, qs, 0.05)["ok"]: cands.append(np.array(up["path"][-1]))
        if len(cands) >= 4: break
    if not cands: return {"ok": False, "stage": "plan"}
    if not go: return {"ok": True, "stage": "plan", "n": len(cands)}
    grip(arm, open_w); r = {"ok": False, "why": "no branch jump"}
    H2 = tilt_pose(x, y, 0.32, yaw, tilt)
    for qh in cands:
        r = jump_to(arm, H, zmin=0.12, near=qh)
        if r.get("ok"): break
        j0 = jac_follow(arm, interp_poses(H, H2, 6), qh, 0.05)  # same branch, higher tilted hover: clearer joint jump
        if j0["ok"]:
            r = jump_to(arm, H2, zmin=0.12, near=np.array(j0["path"][-1]))
            if r.get("ok"): r = jline(arm, H, 6, 0.05, margin=0.05); break
    if r.get("ok"): r = jline(arm, G0, 8, 0.05, margin=0.05)
    if not r.get("ok"): return {"ok": False, "stage": "reach", "r": str(r)[:300]}
    grip(arm, 0.0, 20); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.03 < w < 0.06: grip(arm, 0.065); jline(arm, H, 5, 0.05, margin=0.02); return {"ok": False, "stage": "grasp", "w": w}
    for nul in (0.05, 0.0, 0.15, 0.3):  # the live branch can differ from the planned one
        j = jac_follow(arm, P, None, nul)
        if j["ok"]: break
    r2 = run_path(arm, j["path"], range(1, len(j["path"])), speed=0.03) if j["ok"] else {"ok": False, "why": j.get("why")}
    E = np.array(f.state()["tips"][str(arm)]); L = E.copy(); L[2, 3] -= 0.02
    jline(arm, L, 3, 0.02, 5, margin=0.02)
    if f.state()["fault"]: f.recover()
    grip(arm, 0.065); time.sleep(0.3)
    U = np.array(f.state()["tips"][str(arm)]); U[:3, 3] -= 0.1 * U[:3, 2]; up = jline(arm, U, 5, 0.05, margin=0.02)
    return {"ok": bool(r2.get("ok") and up.get("ok")), "w": w, "carry": "ok" if r2.get("ok") else str(r2)[:200]}

def _rect_margin(P, objs):
    """Smallest signed clearance (m) of world points P (N,3) to inventory footprints objs (label, xy, size, yaw, ztop);
    negative = inside a box (xy inflated by 5 mm, below its top + 5 mm)."""
    m = 1.0
    for o in objs:
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"]); d = P[:, :2] - np.array(o["xy"])
        u, v = d @ [c, s], d @ [-s, c]; hx, hy = o["size"][0] / 2 + 0.005, o["size"][1] / 2 + 0.005
        low = P[:, 2] < o["ztop"] + 0.005
        g = np.maximum(np.abs(u) - hx, np.abs(v) - hy); g = np.where(low, g, 1.0)
        m = min(m, float(g.min()))
    return m

def fetch_far(name, arm=None, dist=0.6, go=True):
    """Bring a cube beyond top-down reach (y ≳0.72) back into reach with tilt_fetch, choosing arm / yaw (face normal
    + kπ/2) / tilt (±0.5, ±0.7, tool-z lean pointing AWAY from that arm's base) / open width by finger-box clearance to
    the inventory neighbours (_rect_margin ≥ 5 mm), a carry line that passes ≥7 cm from neighbours, and tilt_fetch's
    own IK/jac plan. dest = free_spot on the line to the base at `dist` from it. Returns tilt_fetch's result + choice."""
    inv = inventory(); o = min([v for v in inv if v["label"] == name], key=lambda v: 0)
    others = [v for v in inv if v is not o]; x, y = o["xy"]
    for a in ([arm] if arm else sorted((1, 2), key=lambda k: np.hypot(x - BASES[k][0], y - BASES[k][1]))):
        b = BASES[a]; u = (np.array([x, y]) - b) / np.hypot(x - b[0], y - b[1])
        near = [v for v in others if np.hypot(*(np.array(v["xy"]) - [x, y])) < 0.35 and v["ztop"] < 0.3]
        for rot in (0.0, 0.3, -0.3, 0.6, -0.6):  # dest bearing off the base line (a brick in the way)
            c_, s_ = np.cos(rot), np.sin(rot); dest = free_spot((a,), tuple(b + dist * np.array([c_ * u[0] - s_ * u[1], s_ * u[0] + c_ * u[1]])))
            if dest is None: continue
            dest = np.array(dest[:2], float); seg = dest - [x, y]; L = np.linalg.norm(seg)
            def seg_d(p):
                w = np.clip(np.dot(np.array(p) - [x, y], seg) / L**2, 0, 1); return np.hypot(*(np.array(p) - [x, y] - w * seg))
            if L > 0.05 and all(seg_d(v["xy"]) >= 0.035 + 0.005 for v in near): break  # coarse; sweep checked below
        else: continue
        cub = np.array([[i, j, k] for i in (-.025, 0, .025) for j in (-.025, 0, .025) for k in (-.02, 0, .02)])
        def sweep(yw, tl):  # finger boxes (held width 0.05) + the held cube along the carry vs neighbours
            ms = []
            for s in np.linspace(0.15, 1, 7):
                T = tilt_pose(x + seg[0] * s, y + seg[1] * s, 0.035 + 0.015 * s, yw, tl * (1 - s))
                cp = T[:3, 3] + cub @ np.array([[np.cos(o["yaw"]), np.sin(o["yaw"]), 0], [-np.sin(o["yaw"]), np.cos(o["yaw"]), 0], [0, 0, 1]])
                ms.append(_rect_margin(np.vstack([finger_pts(T, 0.05), cp]), near))
            return min(ms)
        opts = []
        for k in range(4):
            yw = float(np.angle(np.exp(1j * (o["yaw"] + k * np.pi / 2))))
            for tl in (0.5, -0.5, 0.7, -0.7):
                T = tilt_pose(x, y, 0.022, yw, tl)
                if np.dot(T[:2, 2], u) <= 0: continue  # lean the wrist toward the base
                for w in (0.065, 0.058):
                    m = _rect_margin(finger_pts(T, w), near)
                    if m >= 0.005: opts.append((min(m, sweep(yw, tl)), yw, tl, w)); break
        for m, yw, tl, w in sorted(opts, reverse=True):
            if m < 0.005: break
            p = tilt_fetch(a, x, y, tuple(dest), yaw=yw, tilt=tl, tilt_to=0.0, z_to=0.05, open_w=w, go=False)
            if not p["ok"]: continue
            ch = {"arm": a, "yaw": round(yw, 3), "tilt": tl, "open_w": w, "dest": dest.round(3).tolist(), "margin": round(m, 3)}
            if not go: return {"ok": True, "plan": ch}
            r = tilt_fetch(a, x, y, tuple(dest), yaw=yw, tilt=tl, tilt_to=0.0, z_to=0.05, open_w=w)
            if f.state()["fault"]: f.recover()
            park(a); r.update(ch); return r
    return {"ok": False, "why": "no clear fetch"}

def both_path(keys, offs, yrel, n=6, speed=0.05, stop_force=None, run=True, q0=None, tilts=(0.0, 0.0)):
    """Rigid bimanual carry of a long object. keys = [(cx, cy, ang, z), ...] object poses (axis angle ang, tip z);
    arm a grips at centre + offs[a-1]*(cos ang, sin ang) with yaw ang + yrel[a-1]. Interpolates object poses
    (n steps per segment) so the grip distance stays exact, IK near the running q, one 14-D f.move.
    tilts: per-arm lean about the finger axis (tilt_pose) for grips too close to the base for a vertical hand."""
    q = np.array(f.state()["q14"] if q0 is None else q0); path = [q]
    for k0, k1 in zip(keys[:-1], keys[1:]):
        for al in np.linspace(0, 1, n + 1)[1:]:
            cx, cy, ang, z = (1 - al) * np.array(k0) + al * np.array(k1); qi = path[-1].copy()
            for a in (1, 2):
                x, y = cx + offs[a - 1] * np.cos(ang), cy + offs[a - 1] * np.sin(ang)
                qa = ik_near(a, tilt_pose(x, y, z, ang + yrel[a - 1], tilts[a - 1]), qi)
                if qa is None: return {"ok": False, "why": f"no ik arm{a}"}
                k = slice(0, 7) if a == 1 else slice(7, 14)
                if np.abs(qa[k] - qi[k]).max() > 0.5: return {"ok": False, "why": f"ik jump arm{a}"}
                qi[k] = qa[k]
            path.append(qi)
    if not run: return {"ok": True, "path": path}
    return f.move(path=[p.tolist() for p in path], speed=speed, stop_force=stop_force)


def _axis_rot(axis, th):
    """Rodrigues rotation matrix about unit `axis` by th (right-hand rule)."""
    k = np.asarray(axis, float); k = k / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def both_plan(keys, offs, yrel, n=8, tilts=(0.0, 0.0), q=None, reach=True, perp=(0.0, 0.0), pre=None):
    """Branch-searching version of both_path: build each arm's pose list from the object keys [(cx,cy,ang,z[,roll[,pitch]]),...]
    (grip = centre + offs[a-1]*u + perp[a-1]*v, u = (cos ang, sin ang), v ⟂ u; yaw ang+yrel[a-1], lean tilts[a-1] (or per-key tilt pairs);
    diagonal grips (perp ±) keep the grip line through the centre while dodging neighbours), plan each arm with
    plan_graph (all IK branches + self-motion) (both_path's ik_near dead-ends with 'ik jump' on long carries/turns),
    merge into 14-D configs and check them with path_clear. Returns {'ok', 'path', 'idx' (pose index of each
    config; key k sits at pose index k*n), 'pre', 'why'}. pre={arm: [poses]}: that arm instead approaches its first
    pose through these poses from a reach_config-able start (empty-hand approach, run it alone before 'path');
    r['pre'][arm] is its q14 list (other arm = q's)."""
    q = np.array(f.state()["q14"] if q is None else q, float)
    TL = np.asarray(tilts, float); TL = np.tile(TL, (len(keys), 1)) if TL.ndim == 1 else TL  # tilts: (t1,t2) or one pair per key (interpolated)
    P = {1: [], 2: []}
    for i, (k0, k1) in enumerate(zip(keys[:-1], keys[1:])):
        for al in np.linspace(0, 1, n + 1)[(0 if i == 0 else 1):]:
            pad = lambda k: np.r_[np.asarray(k, float), np.zeros(6 - len(k))]
            cx, cy, ang, z, rl, pt = (1 - al) * pad(k0) + al * pad(k1)
            tl = (1 - al) * TL[i] + al * TL[i + 1]
            for a in (1, 2):
                u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
                gx, gy = np.array([cx, cy]) + offs[a - 1] * u + perp[a - 1] * v
                T = tilt_pose(gx, gy, z, ang + yrel[a - 1], tl[a - 1])
                if rl or pt:  # optional key elements 5/6: roll about u (+rl lowers the +v side; NOT holdable with pinch grips on
                    # the u-walls: pads pivot about the close axis) and pitch about v (+pt lowers the -u end), about (cx,cy,z)
                    R = _axis_rot(np.r_[v, 0.0], -pt) @ _axis_rot(np.r_[u, 0.0], -rl); c0 = np.array([cx, cy, z])
                    T = T.copy(); T[:3, :3] = R @ T[:3, :3]; T[:3, 3] = c0 + R @ (T[:3, 3] - c0)
                P[a].append(T)
    ch = {}; pres = {}; qref = q.copy()
    for a in (1, 2):
        sl = slice(0, 7) if a == 1 else slice(7, 14)
        ok_fn = (lambda g, a=a: isinstance(reach_config(a, g, run=False, q_from=qref.tolist()), list)) if reach else None
        if pre and a in pre:
            PA = list(pre[a]) + [P[a][0]]
            def ok_pre(g, a=a, PA=PA, ok_fn=ok_fn):
                ap = plan_graph(a, PA, q=qref, start_ok=ok_fn, goal=g)
                if ap is not None: pres[a] = [np.asarray(x) for _, x in ap]
                return ap is not None
            ch[a] = plan_graph(a, P[a], q=qref, start_ok=ok_pre, tries=12, end_q5min=0.15) or plan_graph(a, P[a], q=qref, start_ok=ok_pre, tries=12)
        else:
            qs = None
            if a == 2:  # arm1 already planned: check arm2's IK against arm1 where it will be at each pose
                last = {k: np.asarray(g) for k, g in ch[1]}; qs = [np.r_[last[i][:7], q[7:]] for i in range(len(P[2]))]
            ch[a] = plan_graph(a, P[a], q=qref, start_ok=ok_fn, end_q5min=0.15, qs=qs) or plan_graph(a, P[a], q=qref, start_ok=ok_fn, qs=qs) \
                or plan_graph(a, P[a], q=qref, start_ok=ok_fn, arm_ok=True)  # arm_ok: ignore the other arm (merged path is checked below)
        if ch[a] is None: return {"ok": False, "why": f"no chain arm{a}"}
        qref[sl] = np.asarray(ch[a][0][1])[sl]
    path, idx = [], []  # merge per pose index; one arm's self-motion steps run while the other holds
    for i in range(len(P[1])):
        s1 = [g for k, g in ch[1] if k == i]; s2 = [g for k, g in ch[2] if k == i]
        add = [np.r_[g[:7], s2[0][7:]] for g in s1] + [np.r_[s1[-1][:7], g[7:]] for g in s2[1:]]
        path += add; idx += [i] * len(add)
    ok, info = path_clear(*path)
    return {"ok": bool(ok), "path": path, "idx": idx, "pre": pres, "why": None if ok else str(info)[:200]}


def both_carry(r, grasp_i, z_contact=None, open_w=0.04, force=20, speed=0.03, raise_dz=0.015, withdraw=(0, 0.25, 0), park_after=True, lower_plain=False, hold=False):
    """Execute a both_plan result r as a two-arm grasp-carry-place (the tray recipes): reach each arm's start
    (via r['pre'] approach if any), open, descend to pose index grasp_i (stop_force 8, tip z checked against FK),
    close one arm at a time, check widths, carry the rest at `speed` (a reflex at the end is recovered and accepted if
    the tips are within 2 cm of the plan), both_lower(z_contact) if given, open, then RAISE each hand raise_dz before
    withdrawing (straight withdrawal hooked the tray's wall once) and park (hold=True: return after the carry, still holding). Returns a log dict (stops at first failure)."""
    P = [np.asarray(x) for x in r["path"]]; idx = r["idx"]; g = max(j for j, i in enumerate(idx) if i == grasp_i); log = {}
    def tips(): st = f.state(); return np.array([np.array(st["tips"][a])[:3, 3] for a in ("1", "2")])
    def fk_tips(qq): t = f.fk(q14=np.asarray(qq).tolist())["tips"]; return np.array([np.array(t[a])[:3, 3] for a in ("1", "2")])
    f.grip({"1": {"width": open_w, "force": force}, "2": {"width": open_w, "force": force}}); time.sleep(0.8)  # approach with the grasp opening
    for a in (1, 2):
        pre = r.get("pre", {}).get(a)
        if pre:  # the other arm holds where it is (P[0] carries both arms' starts)
            x = reach_config(a, pre[0]); cur = np.array(f.state()["q14"]); so = slice(7, 14) if a == 1 else slice(0, 7)
            seq = [np.asarray(v, float).copy() for v in pre] + [P[0].copy()]
            for v in seq: v[so] = cur[so]
            m = f.move(path=[v.tolist() for v in seq], speed=0.1)
            ok = x.get("ok") and m.get("ok")
        else: ok = reach_config(a, P[0]).get("ok")
        if not ok: log["fail"] = f"reach arm{a}"; return log
    f.grip({"1": {"width": open_w, "force": force}, "2": {"width": open_w, "force": force}}); time.sleep(0.8)
    f.move(path=[x.tolist() for x in P[:g + 1]], speed=speed, stop_force=8)
    err = np.abs(tips() - fk_tips(P[g])).max(); log["descend_err"] = round(float(err), 4)
    if err > 0.006: log["fail"] = "descent off"; return log
    for a in ("1", "2"): f.grip({a: {"width": 0.0, "force": force}}); time.sleep(0.6)
    w = f.state()["hands"]; log["widths"] = [round(w[a]["width_m"], 4) for a in ("1", "2")]
    if min(log["widths"]) < 0.002: log["fail"] = "missed"; return log
    m = f.move(path=[x.tolist() for x in P[g:]], speed=speed)
    if not m.get("ok") and not f.state()["fault"] and np.abs(tips() - fk_tips(P[g])).max() < 0.01:  # refused at the start (once seen right after the grips): retry
        log["carry_retry"] = str(m)[:200]; time.sleep(1.0); m = f.move(path=[f.state()["q14"]] + [x.tolist() for x in P[g + 1:]], speed=speed)
    if not m.get("ok"):
        if f.state()["fault"]: f.recover()
        d = tips() - fk_tips(P[-1]); e = float(np.abs(d[:, :2]).max()); log["carry_end_err"] = [round(e, 4), round(float(d[:, 2].max()), 4)]
        if e > 0.02 or not (-0.01 < d[:, 2].min() and d[:, 2].max() < 0.04): log["fail"] = "carry"; return log  # stopping a bit high is fine: both_lower finishes
    if hold: log["holding"] = True; return log  # caller continues (e.g. both_plan(..., q=current) for a pour)
    if z_contact is not None:
        ok, zz = both_lower(z_contact, plain=lower_plain); log["lower"] = zz
        if not ok: log["fail"] = "lower off (still holding)"; return log
    f.grip({"1": {"width": open_w, "force": force}, "2": {"width": open_w, "force": force}}); time.sleep(0.8)
    for a in (1, 2):
        x1 = glide(a, (0, 0, raise_dz), n=3, speed=0.02); x2 = glide(a, withdraw, n=8, speed=0.04)
        log[f"out{a}"] = bool(x1.get("ok") and x2.get("ok"))
    if park_after: log["park"] = [bool(park(1).get("ok")), bool(park(2).get("ok"))]
    return log


def tray_footprint_hits(c, a, surf_z, excl=None, half=(0.20, 0.15), pts=None):
    """Ext-cloud points inside the tray rectangle (half-sizes incl. 2 cm margin) at centre c / long-axis angle a that rise
    >2.5 cm above surf_z (the landing surface) -> something the tray would land on. excl=(c0,a0) ignores the tray's own
    current footprint. (A carry to (0.44,0.49) landed the tray's edge on the grey basket rim: check before tray_move.)"""
    if pts is None: pts = ext_scene()[0]
    def inside(P, c, a):
        u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]]); d = P[:, :2] - np.asarray(c, float)
        return (np.abs(d @ u) < half[0]) & (np.abs(d @ v) < half[1])
    m = inside(pts, c, a) & (pts[:, 2] > surf_z + 0.025) & (pts[:, 2] < surf_z + 0.25)
    if excl is not None: m &= ~inside(pts, excl[0], excl[1])
    return int(m.sum())


def tray_move(c0, a0, c1, a1, z_contact=0.008, z_grasp=0.008, zc=0.30, off=0.178, perp=(-0.05, 0.05), n=6, rmin=0.26, dmax=0.8, run=True):
    """Two-arm short-wall carry of the TRAY from (c0, a0) on the table to centre c1 / long-axis angle a1 with tip contact
    z_contact (table 0.008; on a support of top h: h + 0.016); z_grasp = the same for the start. Builds the keys: grasp c0 at z_grasp+0.12 → z_grasp → +0.09,
    then carry-height keys every ≈0.2 m along the straight line, each with the tray angle (from a0 → a1 plus π/2 steps)
    that keeps both grips ≥ rmin from their bases, then c1 at 0.30→(z_contact+0.07)→(z_contact+0.02).
    Tries yrel (π,π), (π,0), (0,π), (0,0). VERIFIED (hand-built key version) for the tray-as-lid carry onto the teal bin
    (z_contact 0.129) and the reverse via tray_move (after a footprint fix). Refuses a target whose footprint is occupied
    (tray_footprint_hits). Returns both_carry's log (plus 'keys', 'yrel'), or the planning failure."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    def grips(c, a):
        u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]])
        return [c - off * u + perp[0] * v, c + off * u + perp[1] * v]
    def rmin_of(c, a): return min(np.linalg.norm(g - BASES[k]) for g, k in zip(grips(c, a), (1, 2)))
    keys = [(c0[0], c0[1], a0, z_grasp + 0.12), (c0[0], c0[1], a0, z_grasp), (c0[0], c0[1], a0, max(0.10, z_grasp + 0.09))]
    X = np.array([0.36, 0.0]); cross = c0[1] * c1[1] < 0  # cross y=0 between the bases with the tray axis along y (verified)
    ax = min((s * np.pi / 2 + 2 * np.pi * k for s in (-1, 1) for k in (-1, 0, 1)), key=lambda a: abs(a - a0))
    way = [c0] + ([X] if cross else []) + [c1]
    pts = []
    for p, q in zip(way[:-1], way[1:]):
        m = max(1, int(np.ceil(np.linalg.norm(q - p) / 0.15))); pts += [p + (q - p) * k / m for k in range(1, m + 1)]
    pts = pts[:-1]  # the last one is c1 itself
    grid = [a0 + d for d in np.linspace(-np.pi, np.pi, 49)]
    cost = {a0: 0.0}; back = []  # DP over angles: sum |Δa| (+ small pull toward a1), grips >= rmin at every key
    for c in pts:
        new_cost, bk = {}, {}
        fixed = cross and np.allclose(c, X)
        for a in ([ax] if fixed else grid):
            if rmin_of(c, a) < rmin and not fixed: continue
            prevs = [b for b in cost if abs(a - b) <= dmax]
            if not prevs: continue
            best = min(prevs, key=lambda b: cost[b] + abs(a - b))
            new_cost[a] = cost[best] + abs(a - best) + 0.1 * abs(a - a1); bk[a] = best
        if not new_cost: return {"ok": False, "why": f"no tray angle keeps grips {rmin} m from the bases at {np.round(c, 3)}"}
        cost = new_cost; back.append(bk)
    a1 = min((a1 + k * 2 * np.pi for k in (-1, 0, 1)), key=lambda a: min(cost[b] + abs(a - b) for b in cost))
    cur = min(cost, key=lambda b: cost[b] + abs(a1 - b)); angs = []
    for bk in reversed(back): angs.append(cur); cur = bk[cur]
    keys += [(c[0], c[1], a, zc) for c, a in zip(pts, reversed(angs))]
    keys += [(c1[0], c1[1], a1, zc), (c1[0], c1[1], a1, z_contact + 0.07), (c1[0], c1[1], a1, z_contact + 0.02)]
    with obst_except(tuple(c0), 0.12):  # the tray itself may be a registered box (tray_lid)
        for yr in ((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi), (0.0, 0.0)):
            r = both_plan(keys, (-off, off), yr, n=n, perp=perp)
            if r.get("ok"): break
    if not r.get("ok"): return {"ok": False, "why": "no plan", "keys": keys, "plan_why": PLAN_WHY}
    if not run: return {"ok": True, "keys": keys, "yrel": yr, "plan": r}
    hits = tray_footprint_hits(c1, a1, z_contact - 0.008, excl=(c0, a0))
    if hits > 20: return {"ok": False, "why": f"target footprint occupied ({hits} ext points above the landing surface)", "keys": keys}
    log = both_carry(r, n, z_contact=z_contact, open_w=0.05)
    return dict(log, keys=[tuple(round(float(x), 3) for x in k) for k in keys], yrel=yr)


def tray_shelf2(c0, a0, floor0, c1=(0.35, -0.72), a1=0.0, floor1=0.115, tilt=0.7, zin=0.17, dx=0.12, run=True):
    """Two-arm tray carry INTO / OUT OF shelf board 2 (top 0.106, board 3 above it blocks vertical hands: link6 hits it).
    Both hands pinch the short walls leaning back toward +y (tilt_pose yaw = tray angle 0, tilt about the closing axis),
    yrel (0,0), perp (0,0), constant tilt 0.7 (0.5/0.6 had no chain for arm1; 0.9 drops the finger corner 1 cm below
    the TCP so the pads would miss the 1.5 cm wall). Grip TCP = floor + 0.0095 (corner 1 mm above the floor).
    floor0/floor1 = the tray FLOOR z at the start/goal (table 0.002, teal-bin lid 0.122, board 2 0.115). Whichever end is
    in the shelf (y < -0.55) is entered/left above the tray at tip z 0.17 via the shelf front (x, -0.60). VERIFIED put:
    lid (0.420,-0.314,-0.754) → board 2 (0.35,-0.72,0) with the ball + tray_cube inside (landed (0.356,-0.72))."""
    g0, g1 = floor0 + 0.0095, floor1 + 0.0095
    def ends(c, a, g, start):
        c = np.asarray(c, float)
        if c[1] < -0.55:  # in the shelf
            if start: return [(c[0], c[1], a, zin), (c[0], c[1], a, g), (c[0], c[1], a, 0.15), (c[0], -0.60, a, 0.17)]
            return [(c[0], -0.60, a, zin), (c[0], c[1], a, zin), (c[0], c[1], a, g + 0.018), (c[0], c[1], a, g + 0.0025)]
        return [(c[0], c[1], a, g + 0.12), (c[0], c[1], a, g), (c[0], c[1], a, g + 0.09)] if start else \
               [(c[0], c[1], a, g + 0.12), (c[0], c[1], a, g + 0.05), (c[0], c[1], a, g + 0.0025)]
    mid = [(0.38, -0.45, -0.4, 0.20)]  # between the bin/lid spot and the shelf front (verified put route)
    keys = ends(c0, a0, g0, True) + mid + ends(c1, a1, g1, False)
    with obst_except(tuple(c0), 0.3), obst_except(tuple(c1), 0.3):
        r = both_plan(keys, (-0.178, 0.178), (0.0, 0.0), n=6, tilts=(tilt, tilt), perp=(0.0, 0.0))  # (a both_plan pre= entry had 'no chain')
        if not r.get("ok"): return {"ok": False, "why": r.get("why"), "keys": keys}
        if not run: return {"ok": True, "plan": r, "keys": keys}
        gi = next(i for i, k in enumerate(keys) if abs(k[3] - g0) < 1e-9)  # the grasp key
        if c0[1] < -0.55:  # enter the shelf arm by arm before both_carry (its reach_config then barely moves): arm2 straight
            # to its start over the tray; arm1 enters dx further +x at zin+0.025 and slides back down (a front-corner ball
            # sat in the straight path: joint-6 reflex, ball <-> pad)
            P0 = np.asarray(r["path"][0], float); grip(1, 0.05); grip(2, 0.05)
            if not reach_config(2, P0).get("ok"): return {"ok": False, "why": "arm2 entry"}
            cur = np.array(f.state()["q14"]); P0 = np.r_[P0[:7], cur[7:]]
            gx = c0[0] - 0.178 * np.cos(a0); gy = c0[1] - 0.178 * np.sin(a0)
            seg = lambda p, q, m: [tilt_pose(*(np.asarray(p) + (np.asarray(q) - np.asarray(p)) * k / m), a0, tilt) for k in range(m + 1)]
            route = seg((gx + dx, -0.50, zin + 0.025), (gx + dx, gy, zin + 0.025), 8)[:-1] + seg((gx + dx, gy, zin + 0.025), (gx, gy, zin), 5)
            ok_fn = lambda g: isinstance(reach_config(1, g, run=False, q_from=cur.tolist()), list)
            ch = plan_graph(1, route, q=cur, start_ok=ok_fn, goal=P0, tries=12)  # must END in P0's IK branch (another branch
            # made both_carry's reach_config swing under the shelf)
            if ch is None: return {"ok": False, "why": "arm1 entry: no chain into the plan's branch"}
            if not reach_config(1, np.r_[np.asarray(ch[0][1])[:7], cur[7:]]).get("ok"): return {"ok": False, "why": "arm1 entry reach"}
            if not f.move(path=[np.r_[np.asarray(q)[:7], cur[7:]].tolist() for _, q in ch], speed=0.05).get("ok"):
                return {"ok": False, "why": "arm1 entry move"}
        log = both_carry(r, 6 * gi, z_contact=g1, open_w=0.05, lower_plain=True, park_after=False,
                         withdraw=(0, 0, 0) if c1[1] < -0.55 else (0, 0.25, 0))
        if c1[1] < -0.55 and "fail" not in log:  # leave the shelf: step off the walls (-u for arm1, +u for arm2: the ball
            # tends to rest against an inner pad), rise above a 6 cm ball, then out along +y
            u = np.array([np.cos(a1), np.sin(a1)])
            for a, sg in ((1, -1), (2, 1)):
                glide(a, (sg * 0.01 * u[0], sg * 0.01 * u[1], 0), n=2, speed=0.02); glide(a, (0, 0, 0.045), n=3, speed=0.02)
                log[f"out{a}"] = bool(glide(a, (0, 0.25, 0), n=8, speed=0.04).get("ok"))
        log["park"] = [bool(park(1).get("ok")), bool(park(2).get("ok"))]
    return dict(log, keys=[tuple(round(float(x), 3) for x in k) for k in keys])


def tray_pour(c0, G=(-0.12, 0.36, 0.18), ang=0.4, t2=1.0, pmax=1.05, speed=0.025, run=True, via=(0.25, 0.40)):
    """Two-arm POUR of the tray's contents into the grey basket (verified: 2 cubes from the tray at c0=(0.423,0.4315,0)
    (yaw 0) both landed in the basket). Centre grips on the SHORT walls (perp 0: the grip line must pass through the COM,
    the pads pivot about the close axis), lift, carry at z 0.30 turning to `ang`, then PITCH about the axis ⟂ the grip
    line so arm1's end (grip G = its pour lip, over the basket) goes down to pmax rad (contents slide off at ≈0.6-0.85),
    back flat, carry home and set down at c0 (plain lowering), release, park. Arm2 leans t2 about its close axis (no IK
    otherwise); ang 0.4 keeps arm2's forearm ≥7 cm from arm1's link1 (ang 0/0.2 grazed it). Returns the log."""
    G = np.array(G, float); u = np.array([np.cos(ang), np.sin(ang), 0.0]); c0 = tuple(c0)
    def kp(p): c = G + 0.178 * (np.cos(p) * u + np.array([0, 0, np.sin(p)])); return (c[0], c[1], ang, c[2], 0.0, p)
    k0 = kp(0.0); mid = (via[0], via[1], ang / 2, 0.30)
    keys = [c0 + (0.13,), c0 + (0.008,), c0 + (0.10,), mid, (k0[0], k0[1], ang, 0.30), k0, kp(0.3), kp(0.6), kp(0.85), kp(pmax), k0, mid, c0 + (0.10,), c0 + (0.02,)]
    TL = [(0, 0)] * 3 + [(0, t2 / 2), (0, t2)] + [(0, t2)] * 6 + [(0, t2 / 2), (0, 0), (0, 0)]
    r = both_plan(keys, (-0.178, 0.178), (np.pi, np.pi), n=6, perp=(0.0, 0.0), tilts=TL)
    if not r["ok"] or not run: return {"plan": r["ok"], "why": r["why"], "r": r}
    log = both_carry(r, 6, hold=True, speed=speed)
    if log.get("fail"): return log
    ok, zz = both_lower(0.008, plain=True); log["lower"] = zz
    if not ok: log["fail"] = "lower"; return log
    f.grip({"1": {"width": 0.04, "force": 20}, "2": {"width": 0.04, "force": 20}}); time.sleep(0.8)
    for a in (1, 2): glide(a, (0, 0, 0.015), n=3, speed=0.02); glide(a, (0, 0, 0.2), n=8, speed=0.04)
    log["park"] = [bool(park(1).get("ok")), bool(park(2).get("ok"))]
    return log


def approach(arm, x, y, z, yaw, tilt=0.0, speed=0.08, stop_force=None):
    """Transit to a vertical hover over (x,y) (tries SAFE_Z, 0.36, 0.30: 'transit dips' refusals depend on the
    hover height) without yielding the other arm, then straight down to tip z. Returns the final move result."""
    r = {"ok": False, "why": "no vertical path"}
    for hz in (SAFE_Z, 0.36, 0.30):
        ch = vertical_path(arm, x, y, z, hz, yaw, n=12, tilt=tilt)
        if ch is None: continue
        r = transit(arm, ch[0], yield_=False)
        if r.get("ok"): return f.move(path=_splice(arm, ch), speed=speed, stop_force=stop_force)
    return r


def hover(arm, xy, hz=0.34):
    """Top-down camera hover directly above xy (tries hz, 0.30, SAFE_Z). Returns the height reached or None."""
    for h in (hz, 0.30, SAFE_Z):
        ch = vertical_path(arm, xy[0], xy[1], h - 0.01, h, np.pi)
        if ch is not None and transit(arm, ch[0]).get("ok"): return h
    return None


def measure(arm, name, xy=None, hz=0.34):
    """Wrist-cam centre/yaw/top/size of `name` from a hover directly above it (xy default: ext estimate).
    Off-centre views clip objects at the image border and bias the centroid (2.5 cm seen)."""
    if xy is None: pts, col = ext_scene(); xy = find(name, pts, col)["xy"]
    if not hover(arm, xy, hz): return None
    pts, col = cloud(f"wrist{arm}"); oy, c, sz = yaw_of(name, pts, col)
    return {"xy": [round(c[0], 4), round(c[1], 4)], "yaw": oy, "ztop": find(name, pts, col)["ztop"], "size": sz}


def rod_fit(arm=1, xy=(0.37, 0.30), hz=0.30, ymax=None, zb=(0.019, 0.032), ang0=None, move=True):
    """Wrist-cam fit of rod_long from a hover over xy: bright low-sat points zb[0]<z<zb[1] (default: on table, above the
    tray wall tops), then an SVD axis refit 4× keeping points within 16 mm of the line (white tray/mug/plate points
    otherwise skew it: spread 0.18-0.23). ang0 = rough rod angle: seeds the first line through xy (use it when other
    white things are in view). move=False: use the current wrist view. Returns centre (midpoint of extent), angle,
    length, perp spread (≈0.027 when clean). Ends near the image border are clipped: view each end for its position."""
    import cv2
    if move:
        for yw in (np.pi, np.pi / 2, 0.0, -np.pi / 2):  # any hover yaw works: the fit is in world coords
            ch = vertical_path(arm, xy[0], xy[1], hz - 0.01, hz, yw)
            if ch is not None and transit(arm, ch[0]).get("ok"): break
        else:
            if not jump_to(arm, down(xy[0], xy[1], hz, np.pi)).get("ok"): return None
    p, c = cloud(f"wrist{arm}")
    hsv = cv2.cvtColor(c.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    m = (p[:, 2] > zb[0]) & (p[:, 2] < zb[1]) & (hsv[:, 1] < 40) & (hsv[:, 2] > 100)
    P = p[m][:, :2]
    if ang0 is not None:
        D = np.array([np.cos(ang0), np.sin(ang0)]); P = P[np.abs((P - np.asarray(xy)) @ np.array([-D[1], D[0]])) < 0.03]
    else: P = P[np.abs(P[:, 1] - xy[1]) < 0.12]
    if len(P) < 30: return {"n": len(P)}
    for _ in range(4):
        cc = P.mean(0); _, _, vt = np.linalg.svd(P - cc); D = vt[0] * np.sign(vt[0][0])
        keep = np.abs((P - cc) @ np.array([-D[1], D[0]])) < 0.016
        if keep.sum() < 30: break
        P = P[keep]
    cc = P.mean(0); t = (P - cc) @ D; perp = (P - cc) @ np.array([-D[1], D[0]]); t0, t1 = np.percentile(t, [0.5, 99.5])
    ctr = cc + D * (t0 + t1) / 2
    return {"c": ctr.round(4).tolist(), "ang": float(np.arctan2(D[1], D[0])), "len": float(t1 - t0),
            "spread": float(np.percentile(perp, 99) - np.percentile(perp, 1)), "n": len(P)}

def box_wrist(xy, arm=1, hz=0.45, r=0.18, park_after=True, color="orange", zb=(0.03, 0.30)):
    """Brick pose from arm's wrist cam hovering directly above xy (no ext occlusion by HOME arms):
    extent-midpoint centre, long axis u, L, W, top z. color "orange" = hue mask; anything else = every point in
    the z band zb within r of xy (e.g. the grey brick). Parks the arm afterwards (a hovering arm blocks others)."""
    hover(arm, xy, hz)
    p, c = cloud(f"wrist{arm}")
    m = (p[:, 2] > zb[0]) & (p[:, 2] < zb[1]) & (np.linalg.norm(p[:, :2] - np.asarray(xy), axis=1) < r)
    if color == "orange": m &= (c[:, 0] > 150) & (c[:, 2] < 100)
    out = None
    if m.sum() > 50:
        P = p[m]; cc = P[:, :2].mean(0); _, V = np.linalg.eigh(np.cov((P[:, :2] - cc).T)); u = V[:, 1] * np.sign(V[0, 1] or 1)
        t = (P[:, :2] - cc) @ u; s = (P[:, :2] - cc) @ V[:, 0]; mid = cc + u * (t.max() + t.min()) / 2 + V[:, 0] * (s.max() + s.min()) / 2
        out = dict(c=mid.round(4).tolist(), u=u.round(3).tolist(), L=round(float(np.ptp(t)), 3), W=round(float(np.ptp(s)), 3),
                   ztop=round(float(np.percentile(P[:, 2], 99)), 3), n=int(m.sum()))
    if park_after: park(arm)
    return out


def squeeze_abort(back=0.03):
    """Leave a squeeze pose without an object: open outward, lift both 8 cm, untilt each to top-down at z>=0.30, park."""
    if f.state()["fault"]: f.recover()
    T1 = np.array(f.state()["tips"]["1"]); T2 = np.array(f.state()["tips"]["2"]); d = T1[:2, 3] - T2[:2, 3]; d /= np.linalg.norm(d)
    T1[:2, 3] += back * d; T2[:2, 3] -= back * d; line_both(T1, T2, n=3, speed=0.02)
    T1[2, 3] += 0.08; T2[2, 3] += 0.08; line_both(T1, T2, n=4, speed=0.04)
    for a in (2, 1):
        T = np.array(f.state()["tips"][str(a)]); x_ = T[:3, 0]
        r = line(a, down(T[0, 3], T[1, 3], max(0.30, T[2, 3] + 0.05), float(np.arctan2(x_[0], -x_[1]))), n=5, speed=0.1)
        if not r.get("ok"):  # keep the tilt, rise in steps (a single long line hit 'ik jump' at z 0.2)
            for z in (0.12, 0.2, 0.3):
                T = np.array(f.state()["tips"][str(a)]); T[2, 3] = max(z, T[2, 3]); line(a, T, n=3, speed=0.08)
    out = {}
    for a in (2, 1, 2):
        if not out.get(f"park{a}"): out[f"park{a}"] = bool(park(a).get("ok"))
    return out


def squeeze_force():
    """Squeeze force (N): mean of both hands' horizontal external force magnitudes (wrench[3:5])."""
    w = f.state()["wrench"]; return float(np.mean([np.hypot(*w[a][3:5]) for a in "12"]))


def squeeze_lift(z_goal, dxy=(0.0, 0.0), step=0.004, fmin=10.0, fmax=30.0, gain=0.5, speed=0.01, sep=None):
    """Lift both squeezing (tilted) hands by (z_goal - arm1 tip z) while holding the squeeze force: tilted fists touch
    the object with inclined pads, so a plain lift wedges them free (force fell 12 -> 0 N within 5 mm). Targets are
    ABSOLUTE (start pose + k*step, fixed midpoint, one shared separation) so a sagging arm cannot drift (relative
    steps let arm2 lag 5 cm and the object slipped out). Per step the separation shrinks gain*step, then is
    topped up (-2 mm) while force < fmin or relaxed (+2 mm) when > fmax. dxy also translates the pair (a plain
    squeeze_move lost the force, 28 -> 5 N over 5 cm). Verified: two side-by-side cubes (0.114 wide) lifted 6 cm
    at a steady 26-30 N. Returns the force log."""
    T1 = np.array(f.state()["tips"]["1"]); T2 = np.array(f.state()["tips"]["2"])
    z1, z2 = T1[2, 3], T2[2, 3]; mid = (T1[:2, 3] + T2[:2, 3]) / 2; v = T1[:2, 3] - T2[:2, 3]; sep_a = np.linalg.norm(v); v /= sep_a; sep = sep_a if sep is None else sep; sep0 = sep  # pass the last commanded sep to keep the preload
    total = z_goal - z1; dxy = np.asarray(dxy, float); nst = max(1, int(np.ceil(max(abs(total), np.linalg.norm(dxy)) / step))); log = []
    def go(k, sep):
        A, B = T1.copy(), T2.copy(); dz = total * k / nst; m = mid + dxy * k / nst
        A[2, 3] = z1 + dz; B[2, 3] = z2 + dz; A[:2, 3] = m + sep / 2 * v; B[:2, 3] = m - sep / 2 * v
        return line_both(A, B, n=2, speed=speed)
    for _ in range(6):  # pre-squeeze: loose objects (e.g. two cubes with a gap) first slide together
        if squeeze_force() >= fmin or f.state()["fault"]: break
        sep -= 0.002; go(0, sep)
    for k in range(1, nst + 1):
        sep -= gain * abs(total) / nst
        r = go(k, sep)
        if not r.get("ok") or f.state()["fault"]: return {"ok": False, "log": log, "r": str(r)[:200], "fault": f.state()["fault"]}
        for _ in range(8):  # ~10 N/mm: a 2 mm relax step took 22 N to 0 and dropped the brick
            F = squeeze_force()
            if fmin <= F <= fmax: break
            sep += -0.001 if F < fmin else 0.0005; go(k, sep)
        log.append((round(float(z1 + total * k / nst), 3), round(squeeze_force(), 1), round(float(sep), 3)))
        if sep < sep0 - 0.03 or (len(log) >= 3 and max(l[1] for l in log[-3:]) < 3):  # object lost: hands would close on each other
            return {"ok": False, "why": "lost", "log": log}
    return {"ok": True, "log": log}

def _hand_hits(T, P, r=0.03):
    """xy of a scene point within r of a coarse hand model (fingers 4-7 cm back from the TCP along -tool z, ±4 cm along the finger
    axis; hand body 10-19 cm back, ±9 cm), or None."""
    S = np.array([T[:3, 3] - t * T[:3, 2] + w * T[:3, 1] for t, W in ((0.04, 0.04), (0.07, 0.04), (0.10, 0.09), (0.13, 0.09), (0.16, 0.09), (0.19, 0.09),
                                                                     (0.24, 0.04), (0.29, 0.04), (0.34, 0.04))
                  for w in np.linspace(-W, W, 7)])  # fingers ±4 cm, hand body ±9 cm (panda_hand spheres at ±0.06), flange/link7 to 0.34 m
    # (a 78° stand-up turn laid arm2's link7 horizontally into the jar lid 0.2 m behind the TCP)
    lo, hi = S.min(0) - r, S.max(0) + r; Q = P[np.all((P >= lo) & (P <= hi), axis=1)]
    if not len(Q): return None
    d = np.linalg.norm(Q[:, None, :] - S[None], axis=2).min(1); j = int(d.argmin())
    return Q[j].round(3).tolist() if d[j] < r else None


def _ik_step(a, T, qc, maxjump=0.5):
    """Chain step for arm a: among free IK solutions within maxjump (rad) of qc, prefer joint-limit margin >= 0.3,
    then the smallest jump (plain nearest-IK chains drifted into dead ends: 'ik jump' at a 78° turn)."""
    sl = slice(0, 7) if a == 1 else slice(7, 14); best, bs = None, 1e9
    for x in f.ik({str(a): np.asarray(T)}, list(map(float, qc))).get(str(a), []):
        if not x.get("free"): continue
        q = np.array(x["q14"]); j = np.abs(q[sl] - qc[sl]).max()
        if j > maxjump: continue
        sc = j + 2.0 * max(0.0, 0.3 - _margin(q[sl]))
        if sc < bs: best, bs = q, sc
    return best


def interp_poses(Ta, Tb, n):
    """n poses from Ta (excluded) to Tb (included): lerp position, slerp rotation."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    Ta, Tb = np.asarray(Ta), np.asarray(Tb); sl = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]])); out = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        T = np.eye(4); T[:3, :3] = sl(s).as_matrix(); T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]; out.append(T)
    return out


def plan_chain(arm, poses, q=None, maxjump=0.4, starts=None):
    """Joint chain through a dense pose list (e.g. from interp_poses), trying EVERY free IK branch of poses[0], nearest
    to q first. A nearest-branch start can dead-end mid-motion: a 90° hand pitch died at ~58° on the q5≈-2.5 branch,
    while other branches pass. Returns the list of q14 (one per pose) or None. `starts` restricts the start branches."""
    q = np.array(f.state()["q14"]) if q is None else np.asarray(q, float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    if starts is None:
        starts = [np.array(x["q14"]) for x in f.ik({str(arm): np.asarray(poses[0])}, q.tolist()).get(str(arm), []) if x.get("free")]
        starts.sort(key=lambda g: np.abs(g - q)[sl].max())
    for g in starts:
        path = [g]
        for T in poses[1:]:
            qn = _ik_step(arm, T, path[-1], maxjump)
            if qn is None: break
            path.append(qn)
        else: return path
    return None


PLAN_WHY = {"why": None}  # plan_graph's last failure reason


def plan_graph(arm, poses, q=None, maxjump=0.4, selfjump=0.25, n_theta=61, start_ok=None, tries=6, goal=None, end_q5min=0.0, arm_ok=False, qs=None):
    """Layered-graph IK planner (supersedes plan_chain's greedy branch walk): nodes = free IK solutions of every pose,
    edges = consecutive poses within maxjump (max |dq|), plus SELF-MOTION edges inside a pose (same IK branch,
    neighbouring theta, < selfjump): the hand stays put (verified drift 0.1 mm) while the arm reconfigures, which
    joins a forward chain that dead-ends to a backward one. Layer-0 solutions are grouped into self-motion components (nearest to q first,
    at most `tries`); start_ok(q14)->bool vetoes a component by its node nearest q (e.g. reach_config); Dijkstra from it. Returns [(pose_idx, q14), ...] or None."""
    import heapq
    q = np.array(f.state()["q14"]) if q is None else np.asarray(q, float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    L = []
    for li, T in enumerate(poses):  # qs: per-pose q14 holding the OTHER arm where it will be at that pose (IK 'free' then checks arm-arm)
        qi = q if qs is None else np.asarray(qs[li], float)
        sols = [x for x in f.ik({str(arm): np.asarray(T)}, qi.tolist(), n_theta).get(str(arm), []) if x.get("free") or (arm_ok and
                min(x.get("min_m", {}).get("world", -1), x.get("min_m", {}).get("self", -1)) > 0)]  # arm_ok: ignore the other arm (held at q) -- merged path is path_clear-checked later
        if end_q5min and len(L) == len(poses) - 1:  # keep the final wrist off the q5≈0 singularity (a later small Cartesian move needs big joint jumps there)
            sols = [x for x in sols if abs(np.asarray(x["q14"])[sl][4]) >= end_q5min]
        if not sols: PLAN_WHY["why"] = f"no free IK at pose {len(L)}/{len(poses)}"; return None
        L.append((np.array([x["q14"] for x in sols]), np.array([x["branch"] for x in sols]), np.array([x["theta"] for x in sols])))
    Q0, B0, _ = L[0]; n0 = len(Q0); comp = list(range(n0))  # layer-0 self-motion components (union-find)
    def root(k):
        while comp[k] != k: k = comp[k]
        return k
    for j in range(n0):
        for k in range(j + 1, n0):
            if B0[j] == B0[k] and np.abs(Q0[j] - Q0[k])[sl].max() < selfjump: comp[root(k)] = root(j)
    groups = {}
    for j in range(n0): groups.setdefault(root(j), []).append(j)
    order = sorted(groups.values(), key=lambda g: min(np.abs(Q0[j] - q)[sl].max() for j in g))
    PLAN_WHY["why"] = "all starts vetoed"; deepest = -1
    for grp in order[:tries]:
        j0 = min(grp, key=lambda j: np.abs(Q0[j] - q)[sl].max())
        if start_ok is not None and not start_ok(Q0[j0]): continue
        dist = {(0, j0): 0.0}; prev = {}; hp = [(0.0, 0, j0)]; end = None
        while hp:
            c, i, j = heapq.heappop(hp)
            if c > dist.get((i, j), 1e9): continue
            deepest = max(deepest, i); PLAN_WHY["why"] = f"stuck after pose {deepest}/{len(L)}"
            if i == len(L) - 1 and (goal is None or np.abs(L[i][0][j] - goal)[sl].max() < 1e-4): end = (i, j); break
            Q, B, TH = L[i]; g = Q[j][sl]
            dq = np.abs(Q[:, sl] - g).max(1)   # self-motion neighbours (same branch)
            nb = [(i, k, d + 0.05) for k, d in enumerate(dq) if k != j and B[k] == B[j] and d < selfjump]
            if i < len(L) - 1:
                dn = np.abs(L[i + 1][0][:, sl] - g).max(1)
                nb += [(i + 1, k, d) for k, d in enumerate(dn) if d < maxjump]
            for (ii, k, d) in nb:
                if c + d < dist.get((ii, k), 1e9): dist[(ii, k)] = c + d; prev[(ii, k)] = (i, j); heapq.heappush(hp, (c + d, ii, k))
        if end is None: continue
        path = [end]
        while path[-1] in prev: path.append(prev[path[-1]])
        PLAN_WHY["why"] = None
        return [(i, L[i][0][j]) for i, j in path[::-1]]
    return None


def graph_go(arm, poses, speed=0.03, stop_force=None, maxjump=0.4, run=True):
    """Plan current tip pose -> poses (list of 4x4, interpolate yourself) with plan_graph started AT the current q
    (q=q; without it the start can be a far IK component, and the joint-straight move to it swept a held cube into the
    teal bin), and run it. Use it when line() says 'ik jump'. Returns the move result (or {'ok','path'} with run=False)."""
    st = f.state(); q = np.array(st["q14"]); T0 = np.array(st["tips"][str(arm)]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    ch = plan_graph(arm, [T0] + list(poses), q=q, maxjump=maxjump)
    if ch is None or np.abs(ch[0][1] - q)[sl].max() > 0.3: return {"ok": False, "why": "no graph path"}
    if not run: return {"ok": True, "path": [np.asarray(g) for _, g in ch]}
    return f.move(path=[q.tolist()] + [np.asarray(g).tolist() for _, g in ch], speed=speed, stop_force=stop_force)


def glide(arm, dxyz, n=6, speed=0.03, stop_force=None):
    """Straight tip translation by dxyz (attitude kept) via graph_go, for when line() reports 'ik jump' in cramped
    spots (e.g. hands inside a shelf slot). Returns the move result."""
    T0 = np.array(f.state()["tips"][str(arm)]); Ps = []
    for al in np.linspace(0, 1, n + 1)[1:]:
        T = T0.copy(); T[:3, 3] += al * np.asarray(dxyz, float); Ps.append(T)
    return graph_go(arm, Ps, speed=speed, stop_force=stop_force)

def _sq_poses(T1, T2, sep, dx, dy, z, yaw, turn, ax):
    """Targets for both squeezing hands: start poses T1/T2 moved rigidly by turn (deg, about horizontal world axis ax
    through their midpoint), then yaw (deg, about vertical), then shifted by (dx, dy) with midpoint tip z = z;
    the separation is reset to sep along the rotated squeeze line."""
    from scipy.spatial.transform import Rotation as Rot
    m = (T1[:3, 3] + T2[:3, 3]) / 2; v = T1[:3, 3] - T2[:3, 3]; v /= np.linalg.norm(v)
    R = Rot.from_rotvec(np.radians(yaw) * np.array([0, 0, 1.0])).as_matrix() @ Rot.from_rotvec(np.radians(turn) * np.asarray(ax, float)).as_matrix()
    c = np.array([m[0] + dx, m[1] + dy, z]); out = []
    for T, s_ in ((T1, 1), (T2, -1)):
        A = T.copy(); A[:3, :3] = R @ T[:3, :3]; A[:3, 3] = c + R @ (s_ * sep / 2 * v); out.append(A)
    return out


def squeeze_path(keys, sep=None, ax=None, fmin=10.0, fmax=30.0, speed=0.01, step=0.004, step_deg=4.0, plan_only=False, start=None, pts=None, excl=0.14):
    """Move a squeezed object along absolute keys (dx, dy, z, yaw_deg, turn_deg) relative to the START pose (start
    midpoint, rotations about it; z = absolute tip z). Generalises squeeze_lift, carry and turn. Targets are absolute
    with the COMMANDED sep carried (preload kept), plus -1 mm/+0.5 mm top-ups toward [fmin, fmax]. ax = horizontal
    turn axis vector, or a sign ±1 along the squeeze line oriented +x (default +1; prefer this: an off-line axis
    swings the TCPs off the hinge). It always dry-runs first: it chains _ik_step (margin-aware) through every step and executes along that branch
    (from start=(T1,T2,q14), default the current state) and requires self/world clearance >= 8 mm via f.check. A turn whose IK was
    'free' still drove arm2 into a link1-link5 self-contact reflex (q4 -2.95), so check it. Returns
    {ok, log[(k, F, sep)]} or {ok False, why 'plan', key, ...}."""
    s0 = f.state(); T1 = np.array(s0["tips"]["1"]); T2 = np.array(s0["tips"]["2"]); q = None
    if start is not None: T1, T2, q = start   # hypothetical start (see plan_stand)
    v = T1[:3, 3] - T2[:3, 3]; sa = float(np.linalg.norm(v[:2])); sep = sa if sep is None else sep
    if ax is None or np.isscalar(ax):  # scalar = sign along the squeeze line oriented +x (keeps the TCPs on the hinge)
        sg = 1.0 if ax is None else float(ax); ax = np.array([v[0], v[1], 0.0]) / sa; ax = sg * (ax if ax[0] >= 0 else -ax)
    z0 = float((T1[2, 3] + T2[2, 3]) / 2); prev = np.array([0, 0, z0, 0, 0], float); steps = []
    for key in keys:
        key = np.asarray(key, float); d = key - prev
        n = max(1, int(np.ceil(max(np.hypot(d[0], d[1]) / step, abs(d[2]) / step, abs(d[3]) / step_deg, abs(d[4]) / step_deg))))
        steps += [prev + d * (i + 1) / n for i in range(n)]; prev = key
    qc = np.array(s0["q14"] if q is None else q, float); qs = []
    if pts is not None:
        m0 = (T1[:2, 3] + T2[:2, 3]) / 2; P_ = pts[(pts[:, 2] > 0.01) & (np.hypot(*(pts[:, :2] - m0).T) > excl)]
        from scipy.spatial import cKDTree
        _H = np.array(HOME, float); _R = np.vstack([link_pts(1, _H[:7]), link_pts(2, _H[7:])])  # the scan saw both arms parked: drop their own points
        _dr, _ = cKDTree(_R).query(P_); P_L = P_[_dr > 0.16]  # 0.12/0.14 left arm1 elbow-surface points (0.136,-0.134,0.62) that failed every flip-False plan
        _tree = cKDTree(P_L) if len(P_L) else None
    for i, k in enumerate(steps):
        A, B = _sq_poses(T1, T2, sep, *k, ax)
        for a, Tt in ((1, A), (2, B)):
            qa = _ik_step(a, Tt, qc); sl = slice(0, 7) if a == 1 else slice(7, 14)
            if qa is None: return {"ok": False, "why": "plan", "step": i, "key": k.round(3).tolist(), "arm": a}
            qc[sl] = qa[sl]
        mm = f.check(q14=qc.tolist())["results"][0]["min_m"]
        if min(mm["self"], mm["world"], mm["arm_arm"]) < 0.008: return {"ok": False, "why": "clearance", "step": i, "key": k.round(3).tolist(), "min_m": mm}
        if pts is not None and i % 3 == 0:
            for Tt in (A, B):
                hit = _hand_hits(Tt, P_)
                if hit is not None: return {"ok": False, "why": "object", "step": i, "key": k.round(3).tolist(), "at": hit}
            for a in (1, 2):  # whole arm vs the cloud: arm2's link6 hit the tray tower's top cube at 70° of a stand-up turn
                Lp = link_pts(a, qc[(a - 1) * 7:a * 7])[3:]; dd, jj = _tree.query(Lp) if _tree is not None else (np.array([1.0]), None)
                if dd.min() < 0.065: return {"ok": False, "why": "link", "step": i, "key": k.round(3).tolist(), "arm": a, "at": P_L[jj[dd.argmin()]].round(3).tolist()}
        qs.append(qc.copy())
    if plan_only: return {"ok": True, "n": len(steps)}
    log = []; sep0 = sep
    for i, k in enumerate(steps):
        def go(sp, qp=qs[i]):  # re-IK at the actual sep, seeded by the planned branch, then a short joint move
            qn = np.array(f.state()["q14"], float); q0 = qn.copy()
            for a, Tt in zip((1, 2), _sq_poses(T1, T2, sp, *k, ax)):
                qa = ik_near(a, Tt, qp); sl = slice(0, 7) if a == 1 else slice(7, 14)
                if qa is None or np.abs(qa[sl] - q0[sl]).max() > 0.5: return {"ok": False, "why": f"exec ik arm{a}"}
                qn[sl] = qa[sl]
            return f.move(path=[q0.tolist(), qn.tolist()], speed=speed)
        r = go(sep)
        if not r.get("ok") or f.state()["fault"]: return {"ok": False, "log": log, "r": str(r)[:200], "fault": f.state()["fault"]}
        for _ in range(8):
            F = squeeze_force()
            if fmin <= F <= fmax: break
            sep += -0.001 if F < fmin else 0.0005; go(sep)
        for _ in range(6):  # joint-torque guard: the stand-up turn tripped arm2's j4 reflex (20 N·m) while F looked fine
            tr = np.abs(np.array(f.state()["tau_ext14"])) / _TAU_BAR
            if tr.max() < 0.7 or squeeze_force() < fmin * 0.7: break
            sep += 0.0005; go(sep)
        tr = np.abs(np.array(f.state()["tau_ext14"])) / _TAU_BAR
        log.append((k.round(3).tolist(), round(squeeze_force(), 1), round(float(sep), 4), int(tr.argmax()), round(float(tr.max()), 2)))
        if sep < sep0 - 0.03 or (len(log) >= 3 and max(l[1] for l in log[-3:]) < 3): return {"ok": False, "why": "lost", "log": log}
    return {"ok": True, "log": log, "sep": sep}


_GRAB_CACHE = {}
_TAU_BAR = np.array([20.0, 20, 20, 20, 10, 10, 10] * 2)  # 'sensitive' reflex bars (j4 20 and j6 10 N·m seen)


def plan_stand(c, u, W, keys, half_sep=0.054, tilt=0.45, z=0.025, flip=False, ax=None, pts=None):
    """Dry-run squeeze_path(keys) from a hypothetical squeeze of a flat box at c (long axis u, width W) before
    touching it: builds squeeze_grab's tilted contact poses (TCPs at c ± half_sep·v, arm1 on the -x side) and IKs
    them from the current (parked) q. Returns squeeze_path's plan result."""
    c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u); v = np.array([-u[1], u[0]]); v = v if v[0] < 0 else -v
    if flip: v = -v
    y1 = float(np.arctan2(-v[0], v[1])); y2 = float(np.arctan2(v[0], -v[1]))
    T1 = tilt_pose(*(c + half_sep * v), z, y1, tilt); T2 = tilt_pose(*(c - half_sep * v), z, y2, tilt)
    q = np.array(f.state()["q14"], float)
    key = (round(float(c[0]), 3), round(float(c[1]), 3), round(float(v[0]), 3), round(float(v[1]), 3), half_sep, tilt, z)
    _ctree = None
    if pts is not None and key not in _GRAB_CACHE:  # same masked cloud as squeeze_path's link check
        from scipy.spatial import cKDTree
        P_ = pts[(pts[:, 2] > 0.01) & (np.hypot(*(pts[:, :2] - c).T) > 0.14)]; _H = np.array(HOME, float)
        _dr, _ = cKDTree(np.vstack([link_pts(1, _H[:7]), link_pts(2, _H[7:])])).query(P_); P_ = P_[_dr > 0.16]
        _ctree = cKDTree(P_) if len(P_) else None
    if key not in _GRAB_CACHE:  # grab branch per arm: nearest to the parked q among those tilt_place_q can reach (placement 3.5 cm out, up to 0.30)
        qg = q.copy()
        for a, T, sgn, y in ((1, T1, 1, y1), (2, T2, -1, y2)):
            sl = slice(0, 7) if a == 1 else slice(7, 14); Pp = c + sgn * (half_sep + 0.0355) * v; best = None
            sols = [np.array(x["q14"]) for x in f.ik({str(a): T}, q.tolist()).get(str(a), []) if x.get("free") and _margin(np.array(x["q14"])[sl]) > 0.1]
            for g in sorted(sols, key=lambda g: np.abs(g - q)[sl].max())[:40]:
                if _ctree is not None and _ctree.query(link_pts(a, g[sl])[3:])[0].min() < 0.065: continue  # elbow into the cloud (pillar)
                g2 = q.copy(); g2[sl] = g[sl]; ja = jac_follow(a, interp_poses(T, tilt_pose(*Pp, z, y, tilt), 4), q14=g2)
                jb = jac_follow(a, interp_poses(tilt_pose(*Pp, z, y, tilt), tilt_pose(*Pp, 0.30, y, tilt), 6), q14=ja["path"][-1]) if ja.get("ok") else {}
                if jb.get("ok") and lift_ok(a, g2, T) and chain_free([g2] + ja["path"] + jb["path"], sub=1, margin=0.008): best = g; break  # 0.008 = squeeze_path's bar (a 6 mm link5-link8 grab passed at 0.002 then failed step 0)
            if best is None: _GRAB_CACHE[key] = None; break
            qg[sl] = best[sl]
        else: _GRAB_CACHE[key] = qg
    if _GRAB_CACHE[key] is None: return {"ok": False, "why": "no reachable grab branch"}
    q = _GRAB_CACHE[key].copy()
    res = squeeze_path(keys, sep=2 * half_sep, plan_only=True, start=(T1, T2, q), ax=ax, pts=pts)
    res["q0"] = q.tolist(); return res   # the grab branch the plan assumed (squeeze_grab(q_target=) lands on it)


def stand_search(c, u, W, L, T=0.047, turn=78.0, zl=0.055, pts=None, half_sep=0.0545, budget=25.0, sep=None, flips=(False, True), sgs=(-1, 1)):
    """Pre-grab dry-run for stand_rotate: plan_stand over side assignment (flip) × yaw during the turn (0, ±15, ±30°)
    × offsets × axis sign. Keys: lift to zl, yaw while rising to 0.07, then (30°, 0.085), (60°, 0.11), (turn, 0.118),
    lower. Returns {flip, keys, sg} or None. Verified need: brick at (0.325,0.234) u≈x had only ONE plan (flip False
    = arm1 on the +y side, yaw +30, dx +0.03, sg +1) out of 60, and squeeze_grab's reach rule picked the other side."""
    import time as _t
    t0 = _t.time(); zt = L / 2 * np.sin(np.radians(turn)) + T / 2 * np.cos(np.radians(turn)) + 0.004
    for yaw in (0, 30, -30, 15, -15):
        for flip in flips:
            for dx, dy in [(0, 0), (0.03, 0), (0, -0.03), (-0.03, 0), (0, 0.03)]:
                for sg in sgs:  # -1 first: +1 turns dropped/slipped brick_orange_1 twice (tilted pads roll off the faces), -1 held it
                    keys = [(dx, dy, zl, 0, 0), (dx, dy, max(zl, 0.07), yaw, 0), (dx, dy, 0.085, yaw, 30), (dx, dy, 0.11, yaw, 60),
                            (dx, dy, 0.118, yaw, turn), (dx, dy, zt, yaw, turn)]
                    if sep is not None:  # from the REAL squeeze (current state): IK branch as actually grabbed
                        ok = squeeze_path(keys, sep=sep, ax=float(sg), plan_only=True, pts=pts, excl=L / 2 + 0.03).get("ok")
                    else: rr = plan_stand(c, u, W, keys, half_sep=half_sep, flip=flip, ax=float(sg), pts=pts); ok = rr.get("ok")
                    if ok:
                        return {"flip": flip, "keys": keys, "sg": float(sg), "q0": None if sep is not None else rr.get("q0")}
                    if _t.time() - t0 > budget: return None
    return None

def stand_map(xs, ys, angs=(0, 0.785, 1.571, 2.356), W=0.09, L=0.203, T=0.047, turn=78.0, pts=None):
    """Where can a flat brick be stood up? For each hypothetical centre/long-axis angle count the plan_stand successes
    over flip × yaw (0, ±30) × axis sign (offsets 0). Slow (~0.4 s per plan): run in bg. Returns [(x, y, ang, n, wins)]."""
    P = ext_scene()[0] if pts is None else pts; zt = L / 2 * np.sin(np.radians(turn)) + T / 2 * np.cos(np.radians(turn)) + 0.004; out = []
    for x in xs:
        for y in ys:
            for ang in angs:
                u = (np.cos(ang), np.sin(ang)); w = []
                for flip in (False, True):
                    for yaw in (0, 30, -30):
                        for sg in (1, -1):
                            keys = [(0, 0, 0.055, 0, 0), (0, 0, 0.07, yaw, 0), (0, 0, 0.085, yaw, 30), (0, 0, 0.11, yaw, 60), (0, 0, 0.118, yaw, turn), (0, 0, zt, yaw, turn)]
                            if plan_stand((x, y), u, W, keys, flip=flip, ax=float(sg), pts=P).get("ok"): w.append((flip, yaw, sg))
                out.append((x, y, ang, len(w), w)); print(x, y, ang, len(w), w, flush=True)
    return out

def release_stand():
    """Let go of a box stood up by the bimanual squeeze: unload the preload first (both hands 4 mm apart together),
    then arm1 and arm2 back out 3 cm along the squeeze line one at a time (arm2 retries with finer lines / 1.5 cm),
    lift each separately (an arm that could not back out lifts slowly) and park.
    Worked once (grey brick). *mistake* On brick_orange_1 arm2's 3-cm back-out failed IK and the old joint 10 cm lift
    dragged the 12°-tilted brick over (1° from its tipping angle)."""
    s = f.state(); T1 = np.array(s["tips"]["1"]); T2 = np.array(s["tips"]["2"])
    v = T1[:3, 3] - T2[:3, 3]; v[2] = 0; v /= np.linalg.norm(v)
    A, B = T1.copy(), T2.copy(); A[:3, 3] += 0.004 * v; B[:3, 3] -= 0.004 * v; line_both(A, B, n=2, speed=0.005)
    T1[:3, 3] += 0.03 * v; r1 = line(1, T1, n=3, speed=0.01)
    r2 = {}
    for d, n in ((0.03, 3), (0.03, 8), (0.015, 6)):
        B2 = np.array(f.state()["tips"]["2"]); B2[:3, 3] -= d * v; r2 = line(2, B2, n=n, speed=0.01)
        if r2.get("ok"): break
        if f.state()["fault"]: f.recover()
    for a, ok in ((1, r1.get("ok")), (2, r2.get("ok"))):
        U = np.array(f.state()["tips"][str(a)]); U[2, 3] += 0.10; line(a, U, n=4, speed=0.03 if ok else 0.01)
    return {"out1": bool(r1.get("ok")), "out2": bool(r2.get("ok")), "park": [bool(park(2).get("ok")), bool(park(1).get("ok"))]}

def stand_rotate(c, u, W, L, T=0.047, target=None, turn=78.0, squeeze=0.002, fmin=12.0, fmax=24.0, lift=0.03, go=True):
    """Stand a flat box (L x W x T, long axis u) on its end by RIGID bimanual rotation (no gravity pivot).
    VERIFIED once on brick_grey_1 (grab at (0.53,0.38), carried to (0.463,0.369), path offset (0,-0.035), turn 78,
    ax -1): it stands upright at (0.472,0.35).
    1. Scan ext_scene while parked, since the planner's hand check needs a clean cloud WITH box_wide etc.
    2. Squeeze the long faces at the centre (squeeze 0.002; 0.004 tripped arm2's j6 reflex), lift `lift`, then
       carry to `target` in 4 cm squeeze_lift steps.
    3. Dry-run the offsets × axis signs with squeeze_path(plan_only): turn about the squeeze line while rising, with
       keys (30°, z 0.085), (60°, 0.11), (turn, 0.118), then lower the end to ~4 mm. Execute the first that plans.
    4. release_stand(). On a mid-path reflex, recover; if the box is already near the table, release anyway.
    turn 78 leaves a tilt of 12°, below atan(T/L)=13°, and it stood. arm1 has no IK past ~78° here, and 82° swept the
    hand into the tray corner (0.35,0.53). The planner checks only the HAND against the cloud: arm2's link6 grazed
    box_wide at the end (it was masked out of the cloud)."""
    c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u); n = np.array([-u[1], u[0]])
    P = ext_scene()[0]
    pre = stand_search(c if target is None else np.asarray(target, float), u, W, L, T, turn, 0.025 + lift, P)
    if pre is not None:  # plan BEFORE touching: grab with the side assignment the plan used
        v = n if n[0] < 0 else -n; v = -v if pre["flip"] else v
        r = squeeze_grab(c, v, W / 2, lift=0.0, squeeze=squeeze, keep_side=True, q_target=pre.get("q0") if target is None else None)
    else:
        r = squeeze_grab(c, n, W / 2, lift=0.0, squeeze=squeeze)
    if not r.get("ok"): return {"stage": "grab", "r": r, "tpq": TPQ_LOG[-4:], "pre": pre and {"flip": pre["flip"], "sg": pre["sg"]}, "abort": squeeze_abort()}
    out = {}; kw = dict(fmin=fmin, fmax=fmax); z0 = float(np.array(f.state()["tips"]["1"])[2, 3])
    r = squeeze_lift(z0 + lift, gain=0.0, sep=r["sep"], **kw); out["lift"] = r.get("log", [])[-1:]
    if not r.get("ok"): return {"stage": "lift", "r": r, "abort": squeeze_abort()}
    sep = r["log"][-1][2]; zl = z0 + lift
    if target is not None:
        D = np.asarray(target, float) - c; k = max(1, int(np.ceil(np.linalg.norm(D) / 0.04)))
        for _ in range(k):
            r = squeeze_lift(zl, dxy=tuple(D / k), gain=0.0, sep=sep, **kw)
            if not r.get("ok"): return {"stage": "carry", "r": str(r)[-300:], "abort": squeeze_abort()}
            sep = r["log"][-1][2]
        rel = P[:, :2] - c; P = P[(np.abs(rel @ u) > L / 2 + 0.01) | (np.abs(rel @ n) > W / 2 + 0.01)]  # the brick left c: drop its old points
    plan = None
    if pre is not None and target is None:  # re-check the pre-planned keys from the real grab (lift height may differ by mm)
        keys = [(k[0], k[1], max(k[2], zl), k[3], k[4]) if i == 0 else k for i, k in enumerate(pre["keys"])]
        rp = squeeze_path(keys, sep=sep, ax=pre["sg"], plan_only=True, pts=P, excl=L / 2 + 0.03); out["pre"] = {k: rp.get(k) for k in ("ok", "why", "key", "arm")}
        if rp.get("ok"): plan = (keys, pre["sg"])
    if pre is not None and plan is None:  # the grab's IK branch differs from plan_stand's guess (or we carried): search from the real state
        s2 = stand_search(c, u, W, L, T, turn, zl, P, sep=sep, flips=(pre["flip"],))
        if s2: plan = (s2["keys"], s2["sg"])
    for dx, dy in ([] if plan else [(0, 0), (0, -0.035), (0.02, 0), (0, -0.02), (0.02, -0.02), (-0.02, 0), (0, 0.02), (-0.02, -0.02)]):
        for sg in (-1, 1):
            keys = [(dx, dy, zl, 0, 0), (dx, dy, 0.085, 0, 30), (dx, dy, 0.11, 0, 60), (dx, dy, 0.118, 0, turn),
                    (dx, dy, L / 2 * np.sin(np.radians(turn)) + T / 2 * np.cos(np.radians(turn)) + 0.004, 0, turn)]
            if squeeze_path(keys, sep=sep, ax=float(sg), plan_only=True, pts=P, excl=L / 2 + 0.03).get("ok"): plan = (keys, sg); break
        if plan: break
    out["plan"] = plan and [np.round(plan[0][0], 3).tolist(), plan[1]]
    if not plan or not go:
        squeeze_lift(z0 + 0.003, gain=0.0, sep=sep, **kw); return {"stage": "plan", **out, "abort": squeeze_abort()}
    keys, sg = plan; r = squeeze_path(keys, sep=sep, ax=sg, **kw); out["path"] = str(r)[-300:]; out["path_ok"] = bool(r.get("ok"))
    out["path_log"] = (r.get("log") or [])[-8:]
    if not r.get("ok"):
        if f.state()["fault"]: f.recover()
        if float(np.array(f.state()["tips"]["1"])[2, 3]) > 0.135: return {"stage": "path", **out}  # not yet down: handle by hand
    look("ext_side"); os.replace(os.path.join(SNAP, "ext_side.png"), os.path.join(SNAP, "stand.png"))
    out["release"] = release_stand(); out["ok"] = out["path_ok"]; return out  # released early after a failed path → ok False


def run_path(arm, path, idx, **kw):
    """f.move from the current q through path[k] for k in idx, changing only `arm`'s joints (path = list of q14,
    e.g. from plan_chain). kw go to f.move (speed, stop_force). Unless idx starts at 0 (a deliberate transit to a
    plan_home start), refuses when the first waypoint is > max_jump rad
    from the current q in any joint of `arm` (plan_graph can start on a far IK component; the joint-straight move
    to it swept a held cube into the teal bin)."""
    max_jump = kw.pop("max_jump", 0.3)
    q = np.array(f.state()["q14"]); idx = list(idx)
    d0 = np.max(np.abs(np.array(path[idx[0]])[7 * (arm - 1):7 * arm] - q[7 * (arm - 1):7 * arm])) if idx and idx[0] != 0 else 0.0
    if d0 > max_jump: return {"ok": False, "why": f"first waypoint {d0:.2f} rad from current q (max_jump {max_jump})"}
    seg = [q.tolist()] + [np.where(np.arange(14) // 7 == arm - 1, path[k], q).tolist() for k in idx]
    return f.move(path=seg, **kw)

def plan_home(arm, poses, zmin=0.2):
    """plan_chain for `poses` starting from the arm's HOME/park configuration: tries every free IK branch of poses[0]
    and accepts the first whose chain completes, whose straight joint move HOME→start keeps the tip above zmin and
    which passes path_clear. Chaining from an arbitrary hover pose often dead-ends; planning from HOME works.
    Run it with park(arm); run_path(arm, path, [0]); ... Returns the path (list of q14) or None."""
    sl = slice(0, 7) if arm == 1 else slice(7, 14)
    h = np.array(f.state()["q14"]); h[sl] = HOME[sl]
    starts = [np.array(x["q14"]) for x in f.ik({str(arm): np.asarray(poses[0])}, h.tolist()).get(str(arm), []) if x.get("free")]
    for st in sorted(starts, key=lambda g: np.abs(g - h)[sl].max()):
        path = plan_chain(arm, poses, starts=[st])
        if path is None: continue
        mids = [((1 - b) * h + b * path[0]).tolist() for b in np.linspace(0, 1, 16)]
        if min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) > zmin and path_clear(h, path[0])[0] and path_clear(*path)[0]:
            return path
    return None

def carry_rod(g, ang, tgt, tgt_ang, arm=1, zg=0.010, zc=0.30):
    """One-hand rod relocation (VERIFIED with arm1: rod centre (0.1285,0.39) at 86.7° → (0.33,0.44) at 0°). Grasp at the
    TRUE centre g (measure it from a wrist view directly above; ends from views over each end), rod axis angle ang (rad).
    Top-down, width 0.078, tip zg, 40 N (held ≈0.027-0.03). zg must be AT/BELOW the rod axis (0.012 when flat on the table):
    at tip 0.015 the pads squeezed above the equator and wedged the rod into the table (fz +38 N → 20 N·m reflex on lift). Lift to zc, carry while yawing to tgt_ang, lower with
    stop_force 5 to tip 0.013, open, lift, park. Keep zc above everything within 0.3 m of the path (the rod sweeps).
    Takes ~70 s: run it in bg."""
    for y0 in (ang - np.pi / 2, ang + np.pi / 2):
        for y1 in (tgt_ang - np.pi / 2, tgt_ang + np.pi / 2):
            d = np.angle(np.exp(1j * (y1 - y0)))
            if abs(d) > np.radians(100): continue
            A = down(g[0], g[1], zc, y0); B = down(g[0], g[1], zg, y0); D = down(tgt[0], tgt[1], zc, y0 + d); E = down(tgt[0], tgt[1], 0.013, y0 + d)
            path = plan_home(arm, [A] + interp_poses(A, B, 8) + interp_poses(B, A, 6) + interp_poses(A, D, 16) + interp_poses(D, E, 8))
            if path is not None: break
        else: continue
        break
    else: return {"stage": "plan"}
    park(arm); run_path(arm, path, [0], speed=0.2); grip(arm, 0.078)
    r = run_path(arm, path, range(1, 9), speed=0.04, stop_force=6)
    if not r.get("ok"): return {"stage": "descend", "r": str(r)[:200]}
    grip(arm, 0.0, 40); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.02 < w < 0.035: grip(arm, 0.078); run_path(arm, path, range(7, -1, -1), speed=0.05); return {"stage": "grip", "w": w}
    run_path(arm, path, range(9, 15), speed=0.03); kg = weigh(arm, n=5)["kg"]; r = run_path(arm, path, range(15, 31), speed=0.05)
    if r.get("ok"): r = run_path(arm, path, range(31, 39), speed=0.03, stop_force=5)
    grip(arm, 0.078); T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = zc; line(arm, T, n=4, speed=0.05); park(arm)
    return {"ok": bool(r.get("ok")), "w": w, "kg": kg, "fault": f.state()["fault"]}

def weigh(arm, n=10, dt=0.1):
    """Mass of whatever `arm` holds: mean external wrench over n samples while still → m = -W[5]/g (kg).
    state()['wrench'][arm] is ordered [mx,my,mz,fx,fy,fz] (fz LAST; verified: 50 g cube → W[5] = -0.4905, matching
    lstsq(J^T, tau_ext)). Empty hand reads 0 (hand-compensated)."""
    import time
    W = []
    for _ in range(n): W.append(f.state()["wrench"][str(arm)]); time.sleep(dt)
    W = np.array(W).mean(0)
    return {"kg": round(-W[5] / 9.81, 4), "wrench": W.round(3).tolist()}

def reach_ok(arm, x, y, z=0.02):
    """Lookup in snaps/reach.npz (top-down IK-free solution counts, 4 yaws × n_theta 61, grid 2.5 cm over
    x -0.45..0.975, y -0.55..0.875 (y < -0.1 added later: in front of the shelf / teal bin), z 0.02/0.15/0.30, the other arm parked). Returns the count at the nearest cell
    (0 = no top-down IK there; ≥8 = comfortable). Free IK ≠ a clean vertical path: still plan it."""
    d = np.load(os.path.join(SNAP, "reach.npz")); xs, ys, zs = d["xs"], d["ys"], d["zs"]
    return int(d["R"][arm - 1, np.abs(zs - z).argmin(), np.abs(xs - x).argmin(), np.abs(ys - y).argmin()])

def raise_arc(c, ang, arm=1, a=0.172, b=0.068, th_end=80, n=12, half=0.096, w_sign=None, slack=0.0):
    """Poses for the ONE-HAND PLANK RAISE of an on-edge brick (centre c, long axis ang): pinch the end at -w and
    swing it up about the bottom edge at P = c + half·w (w = unit long axis; default w points toward the arm base,
    w_sign=±1 forces w = ±(cos ang, sin ang)); the hand pitches with the brick (tilt about the closing axis), so the
    TCP follows P - (a cosθ - b sinθ)·w, z -0.008 + a sinθ + b cosθ. Returns [(yaw, sign, poses, w, P)] for both
    yaws (tilt sign tips the approach axis toward -w). The WRIST ends up on the +w side, low and horizontal."""
    c = np.asarray(c, float); w = np.array([np.cos(ang), np.sin(ang)])
    if w_sign is not None: w = w * w_sign
    elif w @ (np.array(BASES[arm]) - c) < 0: w = -w
    P = c + half * w; out = []
    for yaw in (ang + np.pi / 2, ang - np.pi / 2):
        sg = 1 if tilt_pose(0, 0, 0, yaw, 0.5)[:2, 2] @ w < 0 else -1
        poses = []
        for th in np.radians(np.linspace(0, th_end, n)):
            aa = a + slack * min(1.0, th / np.radians(10))  # slack: TCP circle radius grows so the pivot drags instead of jamming
            Q = P - (aa * np.cos(th) - b * np.sin(th)) * w
            poses.append(tilt_pose(Q[0], Q[1], -0.008 + aa * np.sin(th) + b * np.cos(th), yaw, sg * th))
        out.append((yaw, sg, poses, w, P))
    return out


def raise_corridor(P0, w, pts, L=0.30, hw=0.12, zmin=0.05):
    """Points taller than zmin in the wrist's sweep corridor (pivot P0 → P0 + L·w, ±hw) of edge_raise."""
    d = pts[:, :2] - P0; s = d @ w; t = d @ np.array([-w[1], w[0]])
    return int(((s > 0.02) & (s < L) & (np.abs(t) < hw) & (pts[:, 2] > zmin) & (pts[:, 2] < 0.35)).sum())  # <0.35: a wrist cloud sees its own fingers higher up


def edge_raise(c, ang, arm=1, th_end=80, pts=None, run=True, n=17, slack=0.01):
    """ON-EDGE brick → STANDING with ONE hand (plank raise along raise_arc). Tries both w signs × both yaws and
    keeps the first whose arc chains AND whose wrist corridor (raise_corridor) is empty in `pts` (default: the
    ext cloud). Pinch the -w end at TCP 0.06 (40 N), step the arc in 5° moves (n=17; one-shot and 7.3° steps tripped reflexes),
    open (past ~65° the COM is over the pivot, so it drops onto its end face), back out along the approach axis, lift, park.
    The brick stands at ≈P + 0.045·w, top 0.192."""
    c = np.asarray(c, float); pl = None; rej = []
    if pts is None: pts = ext_scene()[0]
    for ws in (None, "flip"):
        w0 = np.array([np.cos(ang), np.sin(ang)]); wb = 1 if w0 @ (np.array(BASES[arm]) - c) >= 0 else -1
        for yaw, sg, poses, w, P0 in raise_arc(c, ang, arm, th_end=th_end, n=n, slack=slack, w_sign=(wb if ws is None else -wb)):
            nhit = raise_corridor(P0, w, pts)
            if nhit > 30: rej.append(("corridor", round(float(yaw), 2), nhit)); continue
            if plan_chain(arm, poses) is None: rej.append(("chain", round(float(yaw), 2))); continue
            Q0 = poses[0][:3, 3]; vp = vertical_path(arm, Q0[0], Q0[1], Q0[2], 0.25, yaw)
            rc = reach_config(arm, vp[0], run=False) if vp is not None else {"ok": False}
            if isinstance(rc, dict) and not rc.get("ok"): rej.append(("route", round(float(yaw), 2))); continue  # hover unreachable (e.g. across a tower)
            if min(blind_dist(q)[0] for q in [vp[-1]] + list(plan_chain(arm, poses))) <= 0: rej.append(("OBST", round(float(yaw), 2))); continue
            pl = (yaw, sg, poses, w, P0); break
        if pl: break
    if pl is None: return {"ok": False, "stage": "no plan", "rejected": rej}
    yaw, sg, poses, w, P0 = pl; Q0 = poses[0][:3, 3]; pred = (P0 + 0.045 * w).round(3).tolist()
    if not run: return {"ok": True, "yaw": round(float(yaw), 3), "sg": sg, "Q0": Q0.round(4).tolist(), "stand_at": pred, "rejected": rej}
    grip(arm, 0.075)
    vp = vertical_path(arm, Q0[0], Q0[1], Q0[2], 0.25, yaw)
    if vp is None: return {"ok": False, "stage": "no vertical path"}
    if not transit(arm, vp[0]).get("ok") and not (reach_config(arm, vp[0]) or {}).get("ok"): return {"ok": False, "stage": "transit"}
    r = f.move(path=_splice(arm, vp), speed=0.05, stop_force=6)
    if f.state()["fault"] or not r.get("ok"):
        f.recover(); T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = 0.25; line(arm, T, n=3, speed=0.05)
        return {"ok": False, "stage": "descend", "r": str(r)[:200]}
    grip(arm, 0.0, 40); wd = f.state()["hands"][str(arm)]["width_m"]
    if not 0.045 < wd < 0.062:
        grip(arm, 0.075); line(arm, down(Q0[0], Q0[1], 0.25, yaw), n=3, speed=0.05); return {"ok": False, "stage": "grip", "width": wd}
    k_done, flt = 0, None
    for k in range(1, len(poses)):
        q0 = np.array(f.state()["q14"]); ch = plan_chain(arm, [poses[k - 1], poses[k]], q=q0, starts=[q0])
        if ch is None: break
        r = f.move(path=[q0.tolist()] + _splice(arm, ch)[1:], speed=0.02)
        flt = f.state()["fault"]
        if flt or not r.get("ok"):
            if flt: f.recover()
            break
        k_done = k
    th = th_end * k_done / (len(poses) - 1)
    grip(arm, 0.075); time.sleep(0.8)
    T = np.array(f.state()["tips"][str(arm)]); T[:3, 3] -= 0.06 * T[:3, 2]; line(arm, T, n=3, speed=0.03)  # back out
    T[2, 3] += 0.15; line(arm, T, n=3, speed=0.05); park(arm)
    return {"ok": th >= 65, "theta_deg": round(th, 1), "yaw": round(float(yaw), 3), "width": wd, "stand_at": pred,
            "fault": flt.get("detail")[:200] if isinstance(flt, dict) else flt}


def corner_flip(c, arm=1, r=0.15, d_in=0.012, hang=0.24, run=True):
    """FLAT brick → ON ITS LONG EDGE with one hand (corner-hang flip). c = rough xy of the flat brick (top ≈0.047).
    Views it from above with the wrist cam, fits the top face (top_pca), takes the corner apex as the extreme top point
    along each outward bisector, and chooses the corner farthest from the arm's base that has a vertical path.
    The pinch sits d_in inside the apex, with the closing axis ⟂ the bisector (open 0.075): deeper grasps put the pads'
    2.6 cm-wide inner edges on the top. Grip 30 N at TCP 0.024, lift until it hangs free (≈0.22), lower with stop_force 3,
    open 0.06. The brick settles on its long edge ≈10 cm away (the centre moves toward the lifted corner and beyond).
    It slips in the grip (width 0.058 → 0.026 in ~1 min), so the sequence runs without pauses. Returns the final top fit."""
    c = np.asarray(c, float)
    if not jump_to(arm, down(c[0] + 0.04, c[1] + 0.03, 0.42, 0.0)).get("ok"): return {"ok": False, "stage": "view"}
    P, C = cloud(f"wrist{arm}"); near = P[(np.linalg.norm(P[:, :2] - c, axis=1) < r) & (P[:, 2] > 0.03) & (P[:, 2] < 0.07)]
    if len(near) < 200: return {"ok": False, "stage": "no flat top", "n": len(near)}
    z95 = np.percentile(near[:, 2], 95); face = near[np.abs(near[:, 2] - z95) < 0.003]  # cubes (top 0.042) must not leak into the 0.047 face
    t = top_pca(face[:, :2].mean(0), z95 - 0.003, zhi=z95 + 0.003, r=r, pts=face)
    if not (0.16 < t["dims"][0] < 0.22 and 0.06 < t["dims"][1] < 0.11): return {"ok": False, "stage": "face fit not a brick", "fit": t}
    u = np.array(t["u"]); v = np.array([-u[1], u[0]]); cc = np.array(t["c"]); base = np.array(BASES[arm])
    d = face[:, :2] - cc; face = face[(np.abs(d @ u) < t["dims"][0] / 2 + 0.01) & (np.abs(d @ v) < t["dims"][1] / 2 + 0.01)]  # only this brick
    cands = []
    for su in (1, -1):
        for sv in (1, -1):
            out = (su * u + sv * v) / np.sqrt(2); k = np.argmax(face[:, :2] @ out); apex = face[k, :2]
            g = apex - d_in * out; th = np.arctan2(out[1], out[0])
            cands.append((-np.linalg.norm(apex - base), g, th - np.pi / 2, apex))
    cands.sort(key=lambda x: x[0]); ok = []
    for _, g, yaw, apex in cands:
        for yw in (yaw, yaw + np.pi):  # the links must also clear OBST structures (a 'high stop' here was the arm hitting a tower)
            vp = vertical_path(arm, g[0], g[1], 0.024, hang, yw)
            if vp is not None and min(blind_dist(q)[0] for q in vp) > 0: ok.append((g, yw, apex))
    if not ok: return {"ok": False, "stage": "no corner with a vertical path", "fit": t}
    g, yw, apex = ok[0]; plan = {"fit": t, "apex": apex.round(4).tolist(), "g": g.round(4).tolist(), "yaw": round(float(yw), 3)}
    if not run: return dict(plan, ok=True, n_options=len(ok))
    grip(arm, 0.075)
    for g, yw, apex in ok:  # first corner/yaw whose hover is reachable
        if jump_to(arm, down(g[0], g[1], 0.12, yw)).get("ok") or (jump_to(arm, down(g[0], g[1], 0.20, yw)).get("ok")
                and line(arm, down(g[0], g[1], 0.12, yw), n=4, speed=0.05).get("ok")): break
    else: return dict(plan, ok=False, stage="hover")
    plan.update(apex=apex.round(4).tolist(), g=g.round(4).tolist(), yaw=round(float(yw), 3))
    line(arm, down(g[0], g[1], 0.024, yw), n=8, speed=0.02, stop_force=5)
    if np.array(f.state()["tips"][str(arm)])[2, 3] > 0.03:  # pads landed on the top: back off
        line(arm, down(g[0], g[1], 0.12, yw), n=3, speed=0.05); return dict(plan, ok=False, stage="pads on top")
    grip(arm, 0.0, 30); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.04 < w < 0.075:
        grip(arm, 0.075); line(arm, down(g[0], g[1], 0.12, yw), n=3, speed=0.05); return dict(plan, ok=False, stage="grip", width=w)
    for z in (0.10, 0.17, hang): line(arm, down(g[0], g[1], z, yw), n=3, speed=0.03)
    fz = f.state()["wrench"][str(arm)][5]
    line(arm, down(g[0], g[1], 0.10, yw), n=6, speed=0.03, stop_force=3)
    zc = np.array(f.state()["tips"][str(arm)])[2, 3]; grip(arm, 0.06); time.sleep(1.0)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = 0.35; line(arm, T, n=3, speed=0.08)
    if not jump_to(arm, down(apex[0] + 0.04, apex[1] + 0.03, 0.42, 0.0)).get("ok"): park(arm)
    P, C = cloud(f"wrist{arm}")  # x > -0.62 drops the fence wall at x -0.65 (it read as a 'top' at 0.1)
    nb = P[(np.linalg.norm(P[:, :2] - apex, axis=1) < 0.22) & (P[:, 2] > 0.03) & (P[:, 2] < 0.1) & (P[:, 0] > -0.62)]
    ztop = float(np.percentile(nb[:, 2], 95)) if len(nb) > 100 else None
    fin = top_pca(nb[:, :2].mean(0), ztop - 0.006, zhi=ztop + 0.006, r=0.25, pts=nb[np.abs(nb[:, 2] - ztop) < 0.006]) if ztop else None
    park(arm)
    on_edge = bool(fin and 0.07 < ztop < 0.095 and fin["dims"][1] < 0.07)
    return dict(plan, ok=on_edge, width=w, fz_hang=round(fz, 2), z_contact=round(float(zc), 3), final=fin)


def stand_to_edge(c, a, fy, arm=1, back=0.02, zg=0.10, go=True):
    """Tip a STANDING brick (top centre c xy, horizontal W axis a pointing away from the arm, thin axis fy) onto its
    long EDGE with one hand. In that pose its 0.055 top is graspable top-down (grasp_at, tip = top-0.025, width 0.08;
    the finger axis must be ∥ the thin axis; never use best_yaw's kπ/2 candidates for a non-square object).
    Method: a hand pitched 45° down descends over the brick so the fingers straddle the thin axis, grips at z zg
    (0.02 behind centre along a) and lifts to 0.27. It then pitches -90° about the finger axis, which lays the long
    axis along a, yaws psi, lowers to tip 0.065 and releases. Searches (pitch, fy sign, psi) with plan_chain, since
    the horizontal-approach variants all dead-end mid-pitch. Retraces the rotation to leave, because park() found
    no escape from the end pose (q1 2.6). VERIFIED once: pitch 45, fy +, psi -30. go=False: plan only.
    Takes ~1-2 min: run it in bg."""
    from scipy.spatial.transform import Rotation as Rot
    import itertools
    c = np.array([c[0], c[1], 0.0]); a = np.array([a[0], a[1], 0.0]); a /= np.linalg.norm(a); fy = np.array([fy[0], fy[1], 0.0]); fy /= np.linalg.norm(fy)
    Z = np.array([0, 0, 1.0]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    def P(zt, pitch, fyv):
        p = c - back * a; p[2] = zt; ap = np.cos(np.radians(pitch)) * a - np.sin(np.radians(pitch)) * Z; return side_pose(p, ap, fyv)
    q = np.array(f.state()["q14"]); h = q.copy(); h[sl] = HOME[sl]; plan = None
    for pitch, sgn, psi in itertools.product((45, 30, 60), (1, -1), (0, -30, 30, -60, 60)):
        pre, gr, li = P(0.34, pitch, sgn * fy), P(zg, pitch, sgn * fy), P(0.27, pitch, sgn * fy)
        rot = li.copy(); rot[:3, :3] = Rot.from_rotvec(np.radians(psi) * Z).as_matrix() @ Rot.from_rotvec(np.radians(-90) * fy).as_matrix() @ li[:3, :3]
        pl = rot.copy(); pl[2, 3] = 0.065
        path = plan_chain(arm, [pre] + interp_poses(pre, gr, 10) + interp_poses(gr, li, 8) + interp_poses(li, rot, 30) + interp_poses(rot, pl, 10), q=h)
        if path is None: continue
        g = path[0].copy(); g[[k for k in range(14) if not sl.start <= k < sl.stop]] = h[[k for k in range(14) if not sl.start <= k < sl.stop]]
        mids = [((1 - b) * h + b * g).tolist() for b in np.linspace(0, 1, 16)]
        if min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) > 0.25 and path_clear(h, g)[0]: plan = (pitch, sgn, psi, path); break
    if plan is None or not go: return {"plan": plan and plan[:3]}
    path = plan[3]
    def run(idx, **kw):
        q = np.array(f.state()["q14"]); seg = [q.tolist()] + [np.where(np.arange(14) // 7 == arm - 1, path[k], q).tolist() for k in idx]
        return f.move(path=seg, **kw)
    park(arm); run([0], speed=0.3); grip(arm, 0.08)
    r = run(range(1, 11), speed=0.03, stop_force=6)
    if not r.get("ok"): return {"plan": plan[:3], "stage": "descend", "r": str(r)[:300]}
    grip(arm, 0.0, 40); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.04 < w < 0.07: grip(arm, 0.08); run(range(9, -1, -1), speed=0.05); return {"plan": plan[:3], "stage": "grip", "w": w}
    run(range(11, 19), speed=0.03); run(range(19, 49), speed=0.05); run(range(49, 59), speed=0.02, stop_force=5)
    grip(arm, 0.08); run(list(range(57, 18, -1)) + [0], speed=0.1); park(arm)
    return {"ok": True, "plan": plan[:3], "w": w}


def stack_cube(arm, name, onto, below=0.014, yaw=None, strict=False):
    yaw_req = yaw
    """Pick cube `name` and set it on top of `onto` (a HUES name, a table xy, or (x, y, ztop) of any support), using only ext-camera find() xy/ztop.
    yaw_of's centroid can be 2 cm off, so find() gives the xy. VERIFIED building red/blue/green on the standing brick
    (top 0.34). If pick's transit is refused ('dips'), it jump_to()s a hover at 0.35 and lines straight down.
    After release it lines up to z >= 0.50 before park: a low park after placing on a tall stack knocked the cube off
    and spun the pillar."""
    pts, col = ext_scene(); o = find(name, pts, col); oy = yaw_of(name, pts, col)[0]; yaw = best_yaw(oy, arm)
    r = pick(arm, name, zgrasp_below_top=below)
    if not r.get("ok"):
        if not jump_to(arm, down(o["xy"][0], o["xy"][1], 0.35, yaw)).get("ok"): return {"stage": "pick", "r": r}
        grip(arm, 0.065)
        if not line(arm, down(o["xy"][0], o["xy"][1], o["ztop"] - below, yaw), n=6, speed=0.05).get("ok"): return {"stage": "descend"}
        grip(arm, 0.0, 20); line(arm, down(o["xy"][0], o["xy"][1], 0.45, yaw), n=6, speed=0.1)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.03 < w < 0.06: return {"stage": "grasp", "width": w}
    if isinstance(onto, str): pts, col = ext_scene(); g = find(onto, pts, col); gy = yaw_of(onto, pts, col)[0]
    else: g = {"xy": onto[:2], "ztop": onto[2] if len(onto) > 2 else -0.008}; gy = 0.0  # xy (table, top ≈ -0.008 tip z) or (x, y, ztop)
    if yaw_req is not None: gy = yaw_req  # e.g. into a box: close axis along its short side
    y0 = best_yaw(gy, arm)
    if strict:  # finger close axis fixed mod pi (down(): close axis angle = yaw + pi), no pi/2 alternatives
        y0 = gy if abs(np.angle(np.exp(1j * (y0 - gy)))) < np.pi / 4 or abs(np.angle(np.exp(1j * (y0 - gy - np.pi)))) < np.pi / 4 else y0 + np.pi / 2
    r = place_contact(arm, g["xy"][0], g["xy"][1], g["ztop"] + 0.05 - below, y0,
                      hover=max(0.42, g["ztop"] + 0.15), speed=0.04, stop_force=4,
                      over=0.015 if isinstance(onto, str) or len(onto) > 2 else 0.0,
                      alt_yaws=[y0 + k * np.pi / 2 for k in ((1, -1, 2) if not strict else (2,))])  # table: the 1.5 cm overshoot put the fingers in the table (gate refusal)
    if not r.get("ok") and not isinstance(onto, str) and len(onto) == 2 and r.get("stage") == "descend" and r.get("z", 1) < 0.035:
        grip(arm, 0.065); r = {"ok": True, "z": r["z"], "note": "table: reached goal without a force stop (fin-ray slip), opened"}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = max(T[2, 3], 0.50); line(arm, T, n=4, speed=0.1); park(arm)
    pts, col = ext_scene(); return {"ok": r.get("ok"), "place": r, "now": find(name, pts, col, ymin=min(OBJ_YMIN, g["xy"][1] - 0.05))}  # see a dest in front (y<0.1)


def sweep_hits(c, u, L, W, dxy, pts=None, zmin=0.005, margin=0.01):
    """Points (default: ext scene) above zmin inside the area an L x W box (centre c, long axis u) sweeps when
    pushed by dxy, excluding its own start footprint. Nonzero = the push will shove something: a brick pushed
    -x at y 0.23-0.43 plowed into the tray (edge y 0.37), shoved it 10 cm and toppled a tower cube."""
    pts = ext_scene()[0] if pts is None else pts
    c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u); n = np.array([-u[1], u[0]])
    q = pts[pts[:, 2] > zmin]; hits = np.zeros(len(q), bool)
    own = (np.abs((q[:, :2] - c) @ u) < L / 2) & (np.abs((q[:, :2] - c) @ n) < W / 2)
    for k in np.linspace(0, 1, 21)[1:]:
        d = q[:, :2] - (c + k * np.asarray(dxy))
        hits |= (np.abs(d @ u) < L / 2 + margin) & (np.abs(d @ n) < W / 2 + margin)
    h = q[hits & ~own]
    return {"n": int(len(h)), "xy": h[:, :2].mean(0).round(3).tolist() if len(h) else None,
            "zmax": round(float(h[:, 2].max()), 3) if len(h) else None}


def drag_wall(arm, x, y, normal, dxy, z=0.008, speed=0.02, lift=0.2):
    """Pinch a thin vertical wall (tray rim) top-down at (x,y) and slide its object by dxy at tip z, then release
    and lift. normal = xy angle of the wall normal (finger separation axis ∥ normal, so yaw = normal). Aborts
    (opens, lifts) if the closed width shows no wall (> 1.5 cm) or nothing (< 0.5 mm)."""
    grip(arm, 0.065)
    r = approach(arm, x, y, z, normal)
    if not r.get("ok"): return {"stage": "approach", "r": str(r)[:300], "fault": f.state()["fault"]}
    grip(arm, 0.0, 20); w = f.state()["hands"][str(arm)]["width_m"]
    if 0.0005 < w < 0.015:
        r = line(arm, down(x + dxy[0], y + dxy[1], z, normal), n=8, speed=speed); res = {"ok": r.get("ok"), "width": round(w, 4)}
        if not r.get("ok"): res["r"] = str(r)[:300]
    else: res = {"ok": False, "stage": "no wall", "width": round(w, 4)}
    if f.state()["fault"]: res["fault"] = f.state()["fault"]; f.recover()
    grip(arm, 0.065)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = lift; line(arm, T, n=4, speed=0.1)
    return res


def squeeze_carry(c, u, W, dxy, lift=0.03, squeeze=0.002, **kw):
    """Bimanual squeeze-carry of a flat box (long axis u, width W) centred at c: grab its long faces at the centre,
    lift `lift`, translate by dxy, lower back to the grab height and release (squeeze_abort). The commanded
    separation is carried through every step, so the preload is never released by a move built from actual poses."""
    c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u); n = np.array([-u[1], u[0]])
    r = squeeze_grab(c, n, W / 2, lift=0.0, squeeze=squeeze)
    if not r.get("ok"): return {"stage": "grab", "r": r, "abort": squeeze_abort()}
    z0 = float(np.array(f.state()["tips"]["1"])[2, 3]); kw.setdefault("fmin", 12); kw.setdefault("fmax", 25)
    r1 = squeeze_lift(z0 + lift, sep=r["sep"], **kw)
    if not r1.get("ok"): return {"stage": "lift", "r": r1, "abort": squeeze_abort()}
    r2 = squeeze_lift(z0 + lift, dxy=dxy, gain=0.0, sep=r1["log"][-1][2], **kw)
    if not r2.get("ok") and (f.state()["fault"] or not r2.get("log")): return {"stage": "carry", "r": r2, "abort": squeeze_abort()}
    r3 = squeeze_lift(z0 + 0.003, gain=0.0, sep=r2["log"][-1][2], **kw)  # also after a partial carry (ik jump): set it down
    return {"ok": r3.get("ok"), "F": [r1["log"][-1][1], r2["log"][-1][1], (r3.get("log") or [(0, 0)])[-1][1]], "abort": squeeze_abort()}


def handover(M=(0.40, 0.30, 0.40), off=0.01, force=20, dz2=0.0, wmax=0.06):
    """In-air hand-off of a cube held top-down by arm1 (TCP at the cube centre, e.g. pick() default) to arm2
    gripping it HORIZONTALLY from +x (approach -x, fingers on the cube's ±y faces). arm1 turns to yaw 0/π so its
    fingers hold the ±x faces; only this arm2 option was collision-free (from below / from -y / fingers vertical
    all collide with arm1's hand). arm2's TCP sits `off` behind the cube centre so its palm clears arm1's +x finger.
    Verified with cube_red at M=(0.40,0.30,0.40): both widths 0.049, arm1 then opens and lifts 12 cm.
    Transit 'dips' here, so both arms use jump_to. Afterwards arm2 holds the cube with tool x up: use side_place()."""
    M = np.asarray(M, float); T = np.array(f.state()["tips"]["1"]); y0 = np.arctan2(-T[1, 1], -T[0, 1])
    yaw = 0.0 if abs(np.angle(np.exp(1j * y0))) < np.pi / 2 else np.pi
    r = jump_to(1, down(*M, yaw))
    if not r.get("ok"): return {"stage": "arm1", "r": str(r)[:300]}
    grip(2, 0.075); a, fy = np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])
    M2 = M + [0, 0, dz2]  # dz2 < 0: arm2 pinches below arm1's fingertips (tall objects, e.g. studs: dz2 −0.015)
    r = jump_to(2, side_pose(M2 - (off + 0.11) * a, a, fy))
    if not r.get("ok"): return {"stage": "arm2 pre", "r": str(r)[:300]}
    r = line(2, side_pose(M2 - off * a, a, fy), n=6, speed=0.03)
    if not r.get("ok"): return {"stage": "arm2 in", "r": str(r)[:300]}
    grip(2, 0.0, force); time.sleep(0.5); w2 = f.state()["hands"]["2"]["width_m"]
    if not 0.03 < w2 < wmax: return {"stage": "arm2 grip", "width": w2}
    grip(1, 0.075); time.sleep(0.5); T = np.array(f.state()["tips"]["1"]); T[2, 3] += 0.12; line(1, T, n=4, speed=0.05)
    return {"ok": True, "width2": round(w2, 4), "fault": f.state()["fault"]}


def side_place(arm, C, phi=0.0, off=0.01, gap=0.004, drop=0.009):
    """Set down a cube held HORIZONTALLY (after handover: approach a=-(cos phi, sin phi), fingers ⟂ a) with its
    centre at C (x, y, z = support top + half size). phi = the target cube yaw (mod π/2) to align faces.
    Tool x points up, so the hand can't reach table level (no free IK at tip z 0.035): place onto stacks/raised
    tops. Verified: red onto the green tower top (0.102) at C z 0.131: jump_to 12 cm above, line to +4 mm,
    creep down 9 mm at 0.01 m/s with stop_force 4, open, back out 8 cm along -a, lift."""
    C = np.asarray(C, float); a = np.array([-np.cos(phi), -np.sin(phi), 0.0]); fy = np.array([-np.sin(phi), np.cos(phi), 0.0])
    P = C - off * a
    r = jump_to(arm, side_pose(P + [0, 0, 0.12], a, fy))
    if not r.get("ok"): return {"stage": "hover", "r": str(r)[:300]}
    r = line(arm, side_pose(P + [0, 0, gap], a, fy), n=6, speed=0.03, stop_force=6)
    if not r.get("ok"): return {"stage": "down", "r": str(r)[:300]}
    line(arm, side_pose(P + [0, 0, gap - drop], a, fy), n=4, speed=0.01, stop_force=4)
    grip(arm, 0.075); time.sleep(0.5); T = np.array(f.state()["tips"][str(arm)]); T[:3, 3] -= 0.08 * a
    line(arm, T, n=4, speed=0.03); T[2, 3] += 0.15; line(arm, T, n=4, speed=0.05)
    return {"ok": True, "fault": f.state()["fault"]}


BOARD_TOP = {2: 0.106, 3: 0.527, 4: 0.793, 5: 1.058}  # shelf board tops (URDF: boards 0.90x0.30x0.05, x -0.10..0.80, y -0.87..-0.57;
# board 2 = 0.106 uses the tilted recipe; board 5 only via shelf5())


def _shelf_lines(arm, pts, speed=0.04):
    for P in pts:
        r = line(arm, tilt_pose(*P, 0, np.pi / 2), n=8, speed=speed, stop_force=6)
        if not r.get("ok"): return {"ok": False, "at": P, "r": str(r)[:200]}
    return {"ok": True}


def shelf_put(arm, x, board, depth=-0.654, front=-0.48, on=0.0):
    """Place a cube held top-down (centred ~1 cm beyond the tip) on board 3/4 with a horizontal hand
    (tilt pi/2, tool z = -y, keeps the cube world-aligned). Jumps to the shelf front first.
    on = height of whatever it is stacked onto (0.05 for a cube already on the board)."""
    top = BOARD_TOP[board] + on
    r = jump_to(arm, tilt_pose(x, -0.35, top + 0.07, 0, np.pi / 2), zmin=0.3)
    if not r.get("ok"): return {"ok": False, "stage": "jump", "r": str(r)[:200]}
    r = _shelf_lines(arm, [(x, front, top + 0.04), (x, depth, top + 0.04), (x, depth, top + 0.029)])
    if not r["ok"]: return r
    grip(arm, 0.075); time.sleep(0.5)
    return _shelf_lines(arm, [(x, front, top + 0.045), (x, -0.35, top + 0.07)], speed=0.06)


def shelf_take(arm, x, board, depth=-0.654, front=-0.48, on=0.0, wmax=0.053):
    """Inverse of shelf_put: grasp a 5 cm cube sitting at y~depth-0.01 on board 3/4 (on = height of what it sits on),
    bring it to the front. Afterwards jump_to(down(x,y,z,yaw)) turns the hand top-down with the cube still aligned."""
    top = BOARD_TOP[board] + on
    r = jump_to(arm, tilt_pose(x, -0.35, top + 0.07, 0, np.pi / 2), zmin=0.3)
    if not r.get("ok"): return {"ok": False, "stage": "jump", "r": str(r)[:200]}
    grip(arm, 0.075)
    r = _shelf_lines(arm, [(x, front, top + 0.048), (x, depth, top + 0.048), (x, depth, top + 0.027)])
    if not r["ok"]: return r
    grip(arm, 0.0, 20); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.043 < w < wmax:  # edge/corner pinch (0.023 once) -> the cube fell 0.8 m when pulled out; let go instead
        grip(arm, 0.075); time.sleep(0.5)
        r = _shelf_lines(arm, [(x, depth, top + 0.048), (x, front, top + 0.048)])
        return dict(r, ok=False, why="bad grasp width", width=w)
    r = _shelf_lines(arm, [(x, depth, top + 0.048), (x, front, top + 0.048)])
    return dict(r, width=w)


def _square_fit(xy, side=0.05, cam_y=-0.30):
    """Cube footprint from partial xy points (seen from the shelf front, camera at larger y): the tightest enclosing
    rectangle over yaws 0..89 deg whose sides fit in side+6 mm; extents shorter than `side` are grown away from the
    camera (hidden back part). Returns centre xy, yaw (deg, mod 90). The middle of the visible front face is biased
    by ~1.5 cm for a cube rotated 16 deg."""
    best = None
    for th in np.radians(np.arange(0, 90, 1)):
        u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)]); a = xy @ u; b = xy @ v
        if np.ptp(a) > side + 0.006 or np.ptp(b) > side + 0.006: continue
        if best is None or np.ptp(a) * np.ptp(b) < best[0]: best = (np.ptp(a) * np.ptp(b), th, a, b, u, v)
    if best is None: return xy.mean(0), None
    _, th, a, b, u, v = best
    def mid(w, ax): return (w.min() + w.max()) / 2 if np.ptp(w) >= side else (w.min() + side / 2 if ax[1] < 0 else w.max() - side / 2)
    return mid(a, u) * u + mid(b, v) * v, float(np.degrees(th))


def shelf_scan(arm=1, park_after=True, views=((0.3, 0.68), (0.15, 1.0), (0.45, 1.0))):
    """Look into the shelf with the wrist camera from tilt_pose(x,-0.30,z,0,pi/2) for each (x,z) in views and list
    coloured objects: label, x, y (cube centre from _square_fit), yaw_deg, ztop, board, n (best view kept per label);
    'white' = a white object (the mug) located by a R 0.0388 rim-circle fit.
    z 0.68 sees boards 3-4; board 5's top is hidden from there and needs z 1.0 (views at x 0.15/0.45 cover board-5
    x ~ -0.1..0.7). Board 2: pass views=((x, 0.26, 0.9, -0.45),) = (x, z, tilt, y) (hand leaning in). ~45 s -> run in bg."""
    out = {}
    for k, v in enumerate(views):
        x, z = v[0], v[1]
        T = tilt_pose(x, -0.30, z, 0, np.pi / 2) if len(v) == 2 else tilt_pose(v[0], v[3], v[1], 0, v[2])
        r = jump_to(arm, T, zmin=min(0.3, z - 0.05)) if k == 0 else line(arm, T, n=8, speed=0.08)
        if not r.get("ok"): r = line(arm, T, n=10, speed=0.08)  # e.g. right after shelf_put (already horizontal)
        if not r.get("ok"): r = jump_to(arm, T, zmin=0.3)
        if not r.get("ok"): continue
        pts, col = cloud(f"wrist{arm}")
        base = (pts[:, 1] < -0.55) & (pts[:, 1] > -0.88) & (pts[:, 2] > 0.1)
        for n in HUES:
            m = mask_of(n, col) & base
            if m.sum() < 50: continue
            p = _largest_blob(pts[m])
            zt = float(p[:, 2].max()); b = max([k2 for k2, t in BOARD_TOP.items() if t < zt - 0.02] or [0])
            c, yaw = _square_fit(p[:, :2])
            d = {"label": n, "x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "yaw_deg": yaw,
                 "ztop": round(zt, 3), "board": b, "n": int(m.sum())}
            if n not in out or d["n"] > out[n]["n"]: out[n] = d
        w = base & (col.min(1) > 170) & (col.max(1) - col.min(1) < 25)  # white things (the mug): rim-circle fit
        if w.sum() > 200:
            from scipy.optimize import least_squares
            p = _largest_blob(pts[w]); zt = float(np.percentile(p[:, 2], 98))
            top = p[p[:, 2] > zt - 0.012]
            c = least_squares(lambda c: np.hypot(*(top[:, :2] - c).T) - 0.0388, x0=top[:, :2].mean(0)).x
            b = max([k2 for k2, t in BOARD_TOP.items() if t < zt - 0.02] or [0])
            d = {"label": "white", "x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "yaw_deg": None,
                 "ztop": round(zt, 3), "board": b, "n": int(w.sum())}
            if "white" not in out or d["n"] > out["white"]["n"]: out["white"] = d
    if park_after:
        line(arm, tilt_pose(0.3, -0.30, 0.68, 0, np.pi / 2), n=8, speed=0.08)
        jump_to(arm, down(0.25, -0.35, 0.40, 0), zmin=0.2); park(arm)
    return list(out.values())

def census(arm=1):
    """Whole-station object list: shelf_scan over boards 2–5 (arm parks after) + inventory(ymin=-0.55) of the table
    (ext cams, arms parked). Returns {'shelf': [...], 'table': [...]}; ~80 s → bg. Use it to refresh the memory state line.
    Colour-only: the grey brick is invisible here (use shelf_peek), and the yellow jar lid shows up as 'ball'."""
    sh = shelf_scan(arm, views=((0.35, 0.30, 0.9, -0.45), (0.3, 0.68), (0.15, 1.0), (0.45, 1.0)))  # board-2 view first: reached last (z 0.26) it silently failed
    tb = [o for o in inventory(ymin=-0.55) if not (o["label"] == "cube_red" and np.hypot(o["xy"][0] - 0.745, o["xy"][1]) < 0.05)]
    return {"shelf": sh, "table": tb}


def log_wrench(arm=1, secs=15.0, out="/tmp/wlog.npy", dt=0.02):
    """Start a background logger (separate process) of [t, mx,my,mz,fx,fy,fz, tip xyz] for `secs`, saved to `out`.
    Start it, then run the move in the foreground (the move keeps running if the caller times out)."""
    bg(f"""
import time
L=[]; t0=time.time()
while time.time()-t0<{secs}:
    st=f.state(); L.append([time.time()-t0]+list(st['wrench']['{arm}'])+list(np.array(st['tips']['{arm}'])[:3,3])); time.sleep({dt})
np.save('{out}',np.array(L)); print('logged',len(L),'->','{out}')
""")


def ball_fit(arm=1, xy=None, r=0.03, box=None, zmax=0.08):
    """Sphere fit (known radius r) to yellow 'ball' points in the wrist cloud (z<0.08). Robust to viewpoint,
    unlike bbox/centroid (partial views biased 1-2 cm). xy+box: keep points within `box` m of xy. Returns centre xyz."""
    from scipy.optimize import least_squares
    pts, col = cloud(f"wrist{arm}"); m = mask_of("ball", col) & (pts[:, 2] < zmax)  # zmax 0.2 for a ball in the tray on the bin lid
    if xy is not None and box is not None: m &= np.abs(pts[:, :2] - np.asarray(xy)).max(1) < box
    if m.sum() < 30: return None
    p = _largest_blob(pts[m])
    return least_squares(lambda c: np.linalg.norm(p - c, axis=1) - r, p.mean(0) + [0, 0, -0.01]).x


def ball_vel(arm=1, dt=1.5, **kw):
    """Two ball_fit()s dt apart -> (centre, velocity m/s, time). A pushed ball rolls on for a long time (no rolling friction)."""
    b1 = ball_fit(arm, **kw); t1 = time.time(); time.sleep(dt); b2 = ball_fit(arm, **kw); t2 = time.time()
    return b2, (b2 - b1) / (t2 - t1), t2



def chord_free(arm, d=0.09, z_up=0.16, away=None):
    """Free an OPEN hand whose pads still straddle a lying jar (Ø0.092 > the 0.08 opening, so a straight lift
    wedges it: joint-6 reflex, or it drags the jar). Recover, slide along ±tool x (= the jar axis for a chord grasp)
    with stop 12 (the Ø0.10 lid rim stops a slide toward the lid, so try the other way on an early stop), then lift.
    away = xy to slide away from first (e.g. another hand at the lid)."""
    if f.state()["fault"]: f.recover()
    grip(arm, 0.08); time.sleep(0.4)
    T0 = np.array(f.state()["tips"][str(arm)]); x = T0[:3, 0].copy(); x[2] = 0; x /= max(np.linalg.norm(x), 1e-9)
    sg = (1.0, -1.0) if away is None or x @ np.r_[T0[:2, 3] - np.asarray(away[:2], float), 0.0] >= 0 else (-1.0, 1.0)
    with obst_except(T0[:2, 3], 0.25):
        for s_ in sg:
            T = T0.copy(); T[:3, 3] += s_ * d * x; jline(arm, T, 8, 0.01, 12, margin=0.02)
            if f.state()["fault"]: f.recover()
            P = np.array(f.state()["tips"][str(arm)])[:3, 3]
            if np.linalg.norm(P[:2] - T0[:2, 3]) > d - 0.015: break
            jline(arm, T0, 8, 0.02, margin=0.02)  # back to the start, try the other way
        U = np.array(f.state()["tips"][str(arm)]); U[2, 3] = z_up; r = jline(arm, U, 6, 0.03, margin=0.02)
    return {"ok": bool(r.get("ok")) and not f.state()["fault"], "xy": np.round(np.array(f.state()["tips"][str(arm)])[:2, 3], 3)}


def _carry_preplan(arm, g0, yaw0, z, g1, yaw1, z_carry, via, P_, dz_place=0.004, q0=None):
    """Dry-run jar_carry_held's legs (lift, via…, goal at z_carry, lower) as chained jac_follow lines from the live q
    (margin 0.2 like the real legs; a failing lift is retried after the same ±0.5 q7 unwind the real lift does).
    Returns {ok, why}."""
    q = f.state()["q14"] if q0 is None else list(q0); T = np.array(f.fk(q14s=[q])["tips"][str(arm)][0]); p0, y0_ = np.asarray(g0, float), yaw0
    legs = [(P_(g0[0], g0[1], z_carry, yaw0), 8)]
    for vx, vy, vyaw in list(via) + [(g1[0], g1[1], yaw1)]:
        legs.append((P_(vx, vy, z_carry, vyaw), max(12, int(np.hypot(vx - p0[0], vy - p0[1]) / 0.012), int(abs(vyaw - y0_) / 0.09))))
        p0, y0_ = np.r_[vx, vy], vyaw
    legs.append((P_(g1[0], g1[1], z + dz_place, yaw1), 8))
    for i, (T1, n) in enumerate(legs):
        j = jac_follow(arm, interp_poses(T, T1, n), q, 0.2)
        if not j["ok"] and i == 0:  # the real lift q7-unwinds 0.5 toward the range centre and retries (tool yaw -= dq)
            k = 6 if arm == 1 else 13; dq = 0.5 if q[k] < 0 else -0.5; q = list(q); q[k] += dq
            T = np.array(f.fk(q14s=[q])["tips"][str(arm)][0]); T1 = P_(g0[0], g0[1], z_carry, yaw0 - dq)
            j = jac_follow(arm, interp_poses(T, T1, n), q, 0.2)
        if not j["ok"]: return {"ok": False, "why": f"leg {i}/{len(legs)} {j.get('why')}"}
        q, T = j["path"][-1], T1
    return {"ok": True}


def jar_carry_held(arm, g0, yaw0, z, g1, yaw1, z_carry=0.14, stop=6, dz_place=0.004, slide=0.0, carry_speed=0.02, via=(), hold=False, tilt=0.0, preplan=True):
    """Carry part of jar_move for a jar `arm` ALREADY chord-holds on the table at TCP height z (grasp xy g0, yaw0):
    lift to z_carry (q7-unwinds if the lift hits the joint-limit margin), via [(x,y,yaw)] legs, lower at g1/yaw1
    (stop force), then open+lift or (hold=True) keep holding. On a failed leg it sets the jar down where it is.
    Unwrap yaws yourself: legs take the short way, so pick via yaws that turn q7 away from its limit."""
    def leg(T1, n_=8, sp=0.03, sf=None):
        T_ = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T_, T1, n_), f.state()["q14"], 0.2)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
    _P = lambda x, y, z_, yw: tilt_pose(x, y, z_, yw, tilt) if tilt else down(x, y, z_, yw)
    if f.state()["fault"]: f.recover()  # the grip squeeze often latches a joint-5/6 reflex (pads vs jar): clear it first
    w = f.state()["hands"][str(arm)]
    pp = _carry_preplan(arm, g0, yaw0, z, g1, yaw1, z_carry, via, _P, dz_place) if preplan else {"ok": True}
    if not pp["ok"]:  # never lift a jar that can't reach the goal ('no graph path' mid-carry dropped it in the valley twice)
        chord_free(arm); return {"ok": False, "why": f"preplan {pp['why']} (not lifted)", "z": z, "w": w}
    with obst_except(g0, 0.1):
        r = leg(_P(g0[0], g0[1], z_carry, yaw0), 8, 0.02)
        if not r.get("ok"):  # grasp branch with q7 near its limit (jac margin 0.2): unwind q7 in place while holding, retry
            dq = _q7_unwind(arm); yaw0 -= dq; r = leg(_P(g0[0], g0[1], z_carry, yaw0), 8, 0.02)
    if not r.get("ok"): return {"ok": False, "why": f"lift {r.get('why')}", "z": z, "w": w}
    if f.state()["hands"][str(arm)]["width_m"] < 0.06: return {"ok": False, "why": "dropped on lift", "z": z, "w": w}
    p0, y0_ = np.asarray(g0, float), yaw0
    for vx, vy, vyaw in list(via) + [(g1[0], g1[1], yaw1)]:  # via = [(x, y, yaw)] carry waypoints at z_carry (go around a base)
        nc = max(12, int(np.hypot(vx - p0[0], vy - p0[1]) / 0.012), int(abs(vyaw - y0_) / 0.09))  # long/turning carries need fine steps
        r = leg(_P(vx, vy, z_carry, vyaw), nc, carry_speed)
        if not r.get("ok"):  # jac_follow from the live q can hit a joint limit (IK exists): plan_graph the same line
            T0 = np.array(f.state()["tips"][str(arm)])
            r = graph_go(arm, interp_poses(T0, _P(vx, vy, z_carry, vyaw), max(4, nc // 3)), speed=carry_speed) or {"ok": False}
        p0, y0_ = np.r_[vx, vy], vyaw
        if not r.get("ok"): break
    if not r.get("ok"):  # SET IT DOWN where we are: a 40 N hold slips out within ~2 min (it fell from park_safe once)
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = z + dz_place
        with obst_except(T[:2, 3], 0.12): leg(T, 8, 0.015, stop)
        chord_free(arm)  # open + slide off along the axis + lift (a straight lift wedges the pads)
        return {"ok": False, "why": f"carry {r.get('why')} (set down at {np.round(T[:2, 3], 3)})", "z": z, "w": w}
    with obst_except(g1, 0.1): r = leg(_P(g1[0], g1[1], z + dz_place, yaw1), 8, 0.015, stop)  # dz_place<0 when the target surface is lower (tray floor → table: -0.006)
    z1 = np.array(f.state()["tips"][str(arm)])[2, 3]
    if hold: return {"ok": True, "z": float(z), "w": w, "z_place": float(z1), "held": True}  # → jar_pivot_held
    grip(arm, 0.08); time.sleep(0.5)
    if slide:  # the open pads (0.08) still straddle the Ø0.084 jar above its equator: a straight lift wedges it (reflex, rolls it)
        ax = np.r_[np.cos(yaw1 - np.pi / 2), np.sin(yaw1 - np.pi / 2)]; g1 = np.asarray(g1) + slide * ax
        with obst_except(g1, 0.15): leg(_P(g1[0], g1[1], z1 + 0.003, yaw1), 6, 0.02)
    with obst_except(g1, 0.1): leg(_P(g1[0], g1[1], 0.16, yaw1), 6, 0.03)
    return {"ok": True, "z": float(z), "w": w, "z_place": float(z1)}


def _q7_unwind(arm, step=0.5):
    """Rotate joint 7 of `arm` by ±step toward its range centre with a pure joint run_path (works while holding,
    where jac_follow's 0.2 limit margin refuses every line). Returns the applied dq7 (tool yaw about world z ≈ -dq7
    for a top-down hand)."""
    q = np.array(f.state()["q14"]); k = 6 if arm == 1 else 13; dq = step if q[k] < 0 else -step
    path = [q.copy()]
    for i in range(1, 6): p = q.copy(); p[k] += dq * i / 5; path.append(p)
    run_path(arm, path, range(1, len(path)), speed=0.05); return dq

def jar_move(arm, g0, yaw0, g1, yaw1, zg=0.055, z_carry=0.14, force=20, stop=6, dz_place=0.004, slide=0.0, z0=0.0, tilt=0.0, probe=True, carry_speed=0.02, via=(), vel=None, t_meas=None, hold=False):
    """Pick a LYING jar with a top-down COM chord grasp at g0 (hand yaw0 = axis angle + π/2, fingers across the axis;
    g = body centre + 1.2 cm toward the lid) and set it down lying at g1 with hand yaw1 (the jar turns by yaw1-yaw0;
    keep |Δ|<π, interp_poses takes the short way). Open 0.08 → descend (stop_force) → grip → lift z_carry → carry+yaw →
    lower to the grasp height (stop_force) → open → lift. Every leg is a jac_follow line from the live q. bg."""
    _P = lambda x, y, z, yw: tilt_pose(x, y, z, yw, tilt) if tilt else down(x, y, z, yw)
    grip(arm, 0.08); H = _P(g0[0], g0[1], 0.16, yaw0)
    def leg(T1, n=8, speed=0.03, sf=None):
        T0 = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T0, T1, n), f.state()["q14"], 0.2)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=speed, stop_force=sf)
    qs = np.array(f.state()["q14"], float); k0 = 0 if arm == 1 else 7; bx = BASES[arm]
    brg = np.arctan2(g0[1] - bx[1], g0[0] - bx[0]) - (0.0 if arm == 1 else np.pi)
    qs[k0] = np.angle(np.exp(1j * brg))  # NON-FLIPPED branch (q1 ≈ bearing): jump_to's default picked q1 ≈ -2.6, which can't carry toward +x
    dyaw = sum(vy_ - vy0_ for vy0_, vy_ in zip([yaw0] + [v[2] for v in via], [v[2] for v in via] + [yaw1]))
    qh = None; best = None
    for flip in (0.0, np.pi):  # hand yaw ±π grips the same way; pick the one whose q7 can absorb the carry's turn (tool yaw ≈ -q7)
        qc = ik_near(arm, _P(g0[0], g0[1], 0.16, yaw0 + flip), qs)
        if qc is None: continue
        q7e = qc[k0 + 6] - dyaw; room = min(q7e - LIM_LO[6], LIM_HI[6] - q7e, qc[k0 + 6] - LIM_LO[6], LIM_HI[6] - qc[k0 + 6])
        vf = [(vx, vy, vyw + flip) for vx, vy, vyw in via]
        room += 10.0 * _carry_preplan(arm, g0, yaw0 + flip, zg, g1, yaw1 + flip, z_carry, vf, _P, dz_place, q0=qc)["ok"]  # a plannable carry wins
        if best is None or room > best[0]: best = (room, flip, qc)
    if best is not None and best[1]:
        yaw0 += np.pi; yaw1 += np.pi; via = [(vx, vy, vyw + np.pi) for vx, vy, vyw in via]; H = _P(g0[0], g0[1], 0.16, yaw0)
    if best is not None: qh = best[2]
    r = jump_to(arm, H, near=qh) if qh is not None else jump_to(arm, H)
    for zj in (0.26, 0.35):  # near the base: jump_to's zmin 0.15 blocks the low hover (arm2 over arm1's plate: only 0.35)
        if (r or {}).get("ok"): break
        if (jump_to(arm, _P(g0[0], g0[1], zj, yaw0)) or {}).get("ok"): r = leg(H, 6, 0.03)
    if not (r or {}).get("ok"): r = graph_go(arm, [H], speed=0.1)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
    pp = _carry_preplan(arm, g0, yaw0, zg, g1, yaw1, z_carry, via, _P, dz_place)  # from the hover: the grasp is on the same branch
    if not pp["ok"]: return {"ok": False, "why": f"preplan {pp['why']} (not touched)"}
    if probe:
        rc = jar_centre_descend(arm, g0, yaw0, zg, z0=z0, stop=stop, tilt=tilt)  # probe + re-centre: pads on the curved top fling it
    else:  # BRUTE: descend straight to zg at stop_force 20 — the pads roll the jar between them (self-centring); verified
        sp_d = 0.01
        if vel is not None:  # ROLLING jar (a cone roller can roll for minutes at 2-4 mm/s): lead the grasp by v·(elapsed + descent)
            sp_d = 0.025; g0 = np.asarray(g0, float) + np.asarray(vel, float) * (time.time() - t_meas + 0.10 / sp_d + 1.0)
            leg(_P(g0[0], g0[1], 0.16, yaw0), 3, 0.05)
        with obst_except(g0, 0.15):
            rl = leg(_P(g0[0], g0[1], zg, yaw0), 8, sp_d, 20)
            if not rl.get("ok") and float(np.array(f.state()["tips"][str(arm)])[2, 3]) > 0.15:  # line had no IK chain from this branch
                graph_go(arm, [_P(g0[0], g0[1], 0.10, yaw0), _P(g0[0], g0[1], zg, yaw0)], speed=0.02, stop_force=20)
        time.sleep(0.3); zz = float(np.array(f.state()["tips"][str(arm)])[2, 3])
        rc = {"ok": zz < zg + z0 + 0.008, "g": np.asarray(g0, float), "z": zz, "shifts": [], "why": f"brute stop z {zz:.4f}"}
    if not rc["ok"]:
        if rc.get("z", 1.0) < 0.085: chord_free(arm)  # pads may straddle the jar (reflex/wedge): slide off, then lift
        else:
            with obst_except(g0, 0.1): leg(_P(g0[0], g0[1], 0.16, yaw0), 6)
        return {"ok": False, "why": rc["why"], "shifts": rc["shifts"]}
    g0 = rc["g"]; z = rc["z"]
    grip(arm, 0.0, force); time.sleep(0.5)
    return jar_carry_held(arm, g0, yaw0, z, g1, yaw1, z_carry=z_carry, stop=stop, dz_place=dz_place, slide=slide,
                          carry_speed=carry_speed, via=via, hold=hold, tilt=tilt, preplan=False)


def jar_centre_descend(arm, g, yaw, zg, z0=0.0, stop=20, probe=5, iters=4, R=0.046, tilt=0.0):
    """Descend the OPEN hand (0.08) onto a LYING jar (Ø≈0.092 > the 0.08 opening: the pads meet it ≈2.3 cm above its
    axis, TCP ≈0.059 on the table) at xy g with closing axis ⟂ the jar axis. The finger boxes reach 8.3 cm out along
    the closing axis: a stop near 0.08 is often a finger on a NEIGHBOUR (check contact_point) — pick s along the axis. Probe with stop_force `probe`: a stop above zg+0.006 means one
    pad sits on the curved top. Its offset from the axis follows from the stop height (TCP ≈ pad contact, jar
    centre at z0+0.038), and the contact force points from the axis toward that pad, so shift the hand that far along
    +F (xy), lift 1 cm and probe again. Once low, press to zg with stop_force `stop`. Returns {ok, g, z, shifts}."""
    _P = lambda x, y, z, yw: tilt_pose(x, y, z, yw, tilt) if tilt else down(x, y, z, yw)
    g = np.asarray(g, float).copy(); ax = np.r_[np.cos(yaw), np.sin(yaw)]; shifts = []
    def leg(T1, n_=6, sp=0.02, sf=None):
        T_ = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T_, T1, n_), f.state()["q14"], 0.2)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
    with obst_except(g, 0.15):
        for it in range(iters):
            z_b = np.array(f.state()["tips"][str(arm)])[2, 3]
            rl = leg(_P(g[0], g[1], zg, yaw), 8, 0.015, probe); time.sleep(0.2)
            s = f.state(); z = np.array(s["tips"][str(arm)])[2, 3]
            if not rl.get("ok") and z_b - z < 0.003 and not s["fault"]:  # never moved: a planning failure, not a contact
                return {"ok": False, "why": f"descent plan failed: {rl.get('why')}", "g": g, "shifts": shifts}
            if z <= zg + 0.006:
                if f.state()["fault"]: f.recover()
                leg(_P(g[0], g[1], zg, yaw), 3, 0.01, stop)
                return {"ok": True, "g": g, "z": float(np.array(f.state()["tips"][str(arm)])[2, 3]), "shifts": shifts}
            h = z - (z0 + 0.038); e = 0.04 - np.sqrt(max(R * R - h * h, 0.0)) + 0.001  # TCP ≈ pad contact height (a centred grasp stops at 0.059)
            cp = contact_point(arm, s["wrench"][str(arm)])  # which pad touched: the axis lies beyond it, so move toward it
            if cp is not None:
                pc = (cp[0][:2] - np.array(s["tips"][str(arm)])[:2, 3]) @ ax; d = np.sign(pc) if abs(pc) > 0.01 else 0.0
                if abs(pc) > 0.052 or cp[0][2] > z + 0.012:  # outside the pads or above the tips: a finger box on something else
                    if f.state()["fault"]: f.recover()
                    leg(_P(g[0], g[1], z + 0.03, yaw), 3, 0.02)
                    return {"ok": False, "why": f"finger on a neighbour at {np.round(cp[0], 3)}", "g": g, "shifts": shifts}
            else:
                F = np.array(s["wrench"][str(arm)][3:5]); Fc = F @ ax; d = np.sign(Fc) if abs(Fc) > 0.3 else 0.0
            if f.state()["fault"]: f.recover()
            leg(_P(g[0], g[1], z + 0.012, yaw), 3, 0.02)
            if d == 0.0: return {"ok": False, "why": f"high contact z={z:.3f}, no lateral force {F}", "g": g, "shifts": shifts}
            g = g + d * e * ax; shifts.append(round(float(d * e), 4))
    return {"ok": False, "why": f"not centred after {iters}", "g": g, "shifts": shifts}


def jar_pivot(B, a, s_g=0.065, zg=0.058, zp=0.060, stop=20, force=20, speed=0.02, go=True, max_sols=12, arm=1, deg_end=65, z0=0.0, slide_out=0.0, probe=False, track=True, catch=0.0, c_ext=None):
    """Stand a LYING jar up by pivoting it about its base's bottom edge with `arm` (default 1; the table carries the weight).
    B = xy of the base face's bottom edge centre, a = unit xy axis toward the lid. Top-down chord grasp s_g along the
    axis from the base (hand yaw = phi+π/2), then rot_about(B, n=(a_y,-a_x,0)) 0→90°: the hand ends horizontal,
    pointing along a, and the jar stands on its base at B - [0,0.084]·a. Picks the free IK branch at the grasp whose
    pivot path is continuous + path_clear, jump_to's a hover near it, descends (stop_force), grips, re-plans the pivot
    from the live q, rotates, opens and backs out along -tool z. z0 = height of the surface it lies on. deg_end≈65: the COM passes over the base edge at ≈50°, so on release it falls upright by itself (far more IK branches than 90°). Feasible (phi 90°): B=(0.47,0.12–0.15). bg."""
    a = np.r_[a[0], a[1]] / np.hypot(*a); yaw = np.arctan2(a[1], a[0]) + np.pi / 2
    n = (a[1], -a[0], 0.0); piv = np.r_[B[0], B[1], z0]; g = np.r_[B[0], B[1]] + s_g * a
    zg, zp = zg + z0, zp + z0  # z0 = support height above the table (tray floor ≈0.010)
    q = np.array(f.state()["q14"]); degs = np.arange(1, deg_end + 1, 1.0); best = None
    for yw in (yaw, yaw + np.pi):  # symmetric fingers: both wrist yaws are valid grasps
        T0 = down(g[0], g[1], zp, yw)
        sols = [s for s in f.ik({arm: T0}, q)[str(arm)] if s["free"]][:max_sols]
        for s in sols:
            q0 = np.array(s["q14"]); r = pivot_path(arm, T0, piv, n, degs, q0)
            if not r["ok"] or not path_clear(*r["path"][::3], r["path"][-1])[0]: continue
            k = slice(0, 7) if arm == 1 else slice(7, 14); cost = np.abs(q0[k] - q[k]).sum()
            if best is None or cost < best[0]: best = (cost, q0, r["path"], yw)
        if best is not None and not go: break
    if best is None: return {"ok": False, "why": "no pivot branch"}
    yaw = best[3]; zh = 0.16
    for zh in (0.16, 0.13, 0.10):  # near the other arm's base the 0.16 hover can be blocked (arm2 hand vs arm1 link2 at (0.18,0.14))
        if any(s["free"] for s in f.ik({arm: down(g[0], g[1], zh, yaw)}, best[1])[str(arm)]): break
    H = down(g[0], g[1], zh, yaw)
    if not go: return {"ok": True, "q0": best[1], "path": best[2], "yaw": yaw}
    grip(arm, 0.08); qh = ik_near(arm, H, best[1]); r = jump_to(arm, H, near=qh)
    def leg(T1, n_=8, sp=0.03, sf=None):
        T_ = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T_, T1, n_), f.state()["q14"], 0.2)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
    if not (r or {}).get("ok"): r = graph_go(arm, [H], speed=0.1)  # jump_to's joint path can be blocked where plan_graph finds one
    if not (r or {}).get("ok") and (jump_to(arm, down(g[0], g[1], 0.26, yaw)) or {}).get("ok"): r = leg(H, 5)  # high hover, then line down
    if not (r or {}).get("ok"): r = leg(H, 10)  # reach edge (e.g. x≈-0.5): no planned jump, but a jac line from a nearby hover (jar_refine's) works
    if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
    if catch:  # ROCKING jar (limit cycle, e.g. ±3 cm / 7 s): hover low, wait until it pauses at the planned spot, then drop fast
        leg(down(g[0], g[1], 0.11, yaw), 4); c_plan = np.asarray(c_ext, float) if c_ext is not None else np.r_[B[0], B[1]] + 0.05 * a; t_end = time.time() + catch; prev = None; seen = []
        while time.time() < t_end:
            j = jar_locate(); cj = j.get("c") if j.get("ok") else None
            if cj is not None and prev is not None and np.linalg.norm(cj - c_plan) < 0.012 and np.linalg.norm(cj - prev) < 0.004: break
            prev = cj; seen.append(None if cj is None else np.round(cj, 3))
        else: leg(H, 4); return {"ok": False, "why": "catch timeout", "c_plan": np.round(c_plan, 3), "seen": seen}
        track = False; zh = 0.11; H = down(g[0], g[1], zh, yaw)
    if track:  # the lying jar drifts/rocks while we plan: re-measure from the hover (ext cams see under the hand) and shift
        j = jar_locate()
        if j.get("ok"):
            dc = j["c"] - (np.r_[B[0], B[1]] + 0.05 * a)
            if np.linalg.norm(dc) < 0.03: g = g + dc; piv = piv + np.r_[dc, 0.0]; leg(down(g[0], g[1], zh, yaw), 3)
    with obst_except(g, 0.12):
        if probe: rc = jar_centre_descend(arm, g, yaw, zg, z0=z0, stop=stop)
        else:  # BRUTE descent (stop 20): the pads roll the jar between them; probing rolls a lying jar away
            leg(down(g[0], g[1], zg, yaw), 8, 0.05 if catch else 0.02, stop); time.sleep(0.3)
            if f.state()["fault"]: f.recover()
            zz = float(np.array(f.state()["tips"][str(arm)])[2, 3]); rc = {"ok": zz < zg + 0.008, "g": g, "shifts": [], "why": f"brute stop z {zz:.4f}"}
        if not rc["ok"]: leg(H, 6); return {"ok": False, "why": rc["why"], "shifts": rc["shifts"]}
        piv = piv + np.r_[rc["g"] - g, 0.0]; g = rc["g"]  # the pivot edge moves with the re-centred grasp
        Tg = np.array(f.state()["tips"][str(arm)])
        grip(arm, 0.0, force); time.sleep(0.5)
        w = f.state()["hands"][str(arm)]["width_m"]
        if w > 0.0805: grip(arm, 0.08); leg(H, 6); return {"ok": False, "why": f"no squeeze w {w:.4f} (pads on the shoulders; pivots from here fall back)", "w": w}
        r = pivot_path(arm, Tg, piv, n, degs, np.array(f.state()["q14"]))
        if not r["ok"]: grip(arm, 0.08); leg(H, 6); return {"ok": False, "why": f"live pivot {r.get('why')}", "w": w}
        rr = run_path(arm, r["path"], range(1, len(r["path"])), speed=speed)
        time.sleep(0.5)
        if f.state()["fault"]: f.recover()
        grip(arm, 0.08); time.sleep(0.8)
        if slide_out:  # slide the open pads off the jar's far end along its (tilted) axis: backing out along -tool z wedges them
            d = np.radians(degs[-1]); E = np.array(f.state()["tips"][str(arm)]); S = E.copy()
            S[:3, 3] += slide_out * (np.cos(d) * np.r_[a, 0.0] + np.sin(d) * np.r_[0.0, 0.0, 1.0]); leg(S, 6, 0.02)
        # back out PURELY horizontally (away from the jar): a rising back-out (or slide_out toward the lid) wedged
        # the Ø0.10 lid between the open pads and pulled it off. Lid caught anyway? Lower it back onto the body
        # (stop_force 5), rise 3 mm, withdraw horizontally in 1 cm steps.
        E = np.array(f.state()["tips"][str(arm)]); h = E[:2, 2] / max(np.linalg.norm(E[:2, 2]), 1e-6)
        back = E.copy(); back[:2, 3] -= 0.08 * h; leg(back, 8, 0.01, 10)
        up = np.array(f.state()["tips"][str(arm)]); up[2, 3] = 0.2; leg(up, 6, 0.03)
    return {"ok": bool(rr.get("ok")), "zg": float(Tg[2, 3]), "w": w, "why": str((rr.get("refused") or {}).get("why"))[:100]}



def lid_pose(B, a, th=0.0, psi=0.3, s=0.113, h=0.048, z0=0.0):
    """Tool pose pinching a LYING jar's lid ridge end-on: tool z points along -a (toward the jar), pitched down by psi
    (a horizontal hand at z 0.05 puts link6 into the table; psi ≥0.3 has IK), closing axis (tool y) at angle th from
    the horizontal n (it must be ⟂ the ridge; |th| ≲0.8 or the lower finger hits the table). TCP at the lid face
    centre: B (base bottom-edge xy) + s·a, height h (+z0)."""
    a = np.r_[a[0], a[1], 0.0] / np.hypot(a[0], a[1]); nh = np.r_[a[1], -a[0], 0.0]
    z = -a * np.cos(psi) - np.r_[0, 0, np.sin(psi)]; y = np.cos(th) * nh + np.sin(th) * np.r_[0, 0, 1.0]
    y = y - z * (y @ z); y /= np.linalg.norm(y); T = np.eye(4)
    T[:3, 0] = np.cross(y, z); T[:3, 1] = y; T[:3, 2] = z; T[:3, 3] = np.r_[B[0], B[1], z0] + s * a + np.r_[0, 0, h]
    return T


def _low_approach(arm, H, near=None, up=0.13):
    """Reach a LOW pose H (tip below jump_to's zmin 0.15, e.g. a lid_pose pre-pose): jump_to H raised by `up` (same
    orientation; branch nearest `near`), then jline straight down to H. Falls back to graph_go([H])."""
    Hu = np.array(H, float).copy(); Hu[2, 3] += up
    qn = ik_near(arm, Hu, near) if near is not None else None
    r = jump_to(arm, Hu, near=qn) if qn is not None else jump_to(arm, Hu)
    if (r or {}).get("ok"): r = jline(arm, H, 8, 0.03, margin=0.05)
    if not (r or {}).get("ok"): r = jump_to(arm, H, zmin=0.06, near=near)  # a vise arm over the jar can block the raised pose
    if not (r or {}).get("ok"): r = graph_go(arm, [H], speed=0.1)
    return r


def lid_ridge(arm, B, a, psi=0.3, back=0.15, th=0.0, P=None, C=None, near=None, s_c=0.113):
    """Orientation of a LYING jar's lid ridge (≈0.09 bar, 4–5 mm proud of the lid face) from `arm`'s wrist cam at
    lid_pose backed off `back` along -tool z. Fits the face plane to yellow points, ridge = points >2.5 mm proud,
    PCA in the face plane. Returns {ok, th (closing-axis angle for lid_pose, in (-π/2, π/2]), rho (ridge angle from
    horizontal), dt/dz (lid centre offset along n / height vs the lid_pose TCP), face_s (vs s 0.113), n_ridge}. s_c = where
    the lid face is expected (points within 7.5 cm of it are used; a loose lid 4 cm out gave dz +0.029 with the default)."""
    a2 = np.r_[a[0], a[1]] / np.hypot(a[0], a[1]); T = lid_pose(B, a2, th, psi); L = lid_pose(B, a2, th, psi, s_c)[:3, 3].copy()
    if P is None:
        H = T.copy(); H[:3, 3] -= back * T[:3, 2]
        r = _low_approach(arm, H, near)  # near = lid_pivot(go=False)['q0']: its branch has a path
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
        P, C = cloud(f"wrist{arm}")
    C = C.astype(float); nh = np.r_[a2[1], -a2[0]]
    yel = (C[:, 0] > 150) & (C[:, 1] > 120) & (C[:, 2] < 90) & (np.linalg.norm(P - L, axis=1) < 0.075)
    Q = P[yel]
    if len(Q) < 80: return {"ok": False, "why": f"{len(Q)} lid pts"}
    s = (Q[:, :2] - L[:2]) @ a2; t = (Q[:, :2] - L[:2]) @ nh; z = Q[:, 2] - L[2]
    A = np.c_[np.ones_like(t), t, z]; m = np.ones(len(s), bool)
    for _ in range(3):
        k, *_ = np.linalg.lstsq(A[m], s[m], rcond=None); res = s - A @ k; m = np.abs(res) < 0.0015
    R = res > 0.0025
    out = {"ok": True, "n_pts": int(len(Q)), "n_ridge": int(R.sum()), "dt": float(np.median(t)), "dz": float(np.median(z)), "face_s": float(k[0] + s_c - 0.113)}
    if R.sum() < 15: return {**out, "ok": False, "why": "no ridge"}
    X = np.c_[t[R], z[R]]; w, V = np.linalg.eigh(np.cov((X - X.mean(0)).T)); d = V[:, 1]
    rho = float(np.arctan2(d[1], d[0])); th = (rho + np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2
    return {**out, "rho": rho, "th": float(th), "ridge_c": X.mean(0).round(4), "elong": float(w[1] / max(w[0], 1e-12))}


def lid_fit(arm=1, hint=None, back=0.15, r=None):
    """LYING jar + its lid (on or standing beside the open end): park → jar_refine → lid_pivot plan (arm parked) →
    lid_ridge wrist fit from that branch → 3 refits of the lid's sideways offset dt on the same cloud → park.
    Returns {ok, B0 (body base edge), B (= B0 shifted to the lid's line), a, ad, lr (th, face_s, dz, dt_tot)}."""
    park(arm)
    if r is None: r = jar_refine(arm, hint=hint)  # r = {ok, ad, B} from jar_refine or jar_hold (skip: the vise arm blocks the hover)
    if not r.get("ok"): return {"ok": False, "why": f"refine {r.get('why')}"}
    a = np.array([np.cos(np.radians(r["ad"])), np.sin(np.radians(r["ad"]))]); B0 = np.array(r["B"])[:2]; nh = np.array([a[1], -a[0]])
    park(arm)
    p = lid_pivot(arm, B0, a, th=0.3, go=False, max_sols=4)
    if not p.get("ok"):  # no 90° pivot here (fine for lid_recap): any free IK branch at the lid pose
        q = f.state()["q14"]
        for psi, tv in [(ps, t) for ps in (0.5, 0.7, 0.3) for t in (0.3, 0.3 + np.pi, -0.3, -0.3 + np.pi)]:
            sols = [x for x in f.ik({arm: lid_pose(B0, a, tv, psi)}, q)[str(arm)] if x["free"]]
            if sols: p = {"ok": True, "psi": psi, "th": tv, "q0": np.array(sols[0]["q14"])}; break
        if not p.get("ok"): return {"ok": False, "why": "no lid-pose IK", "B0": B0, "ad": r["ad"]}
    lr = lid_ridge(arm, B0, a, psi=p["psi"], th=p["th"], back=back, near=p["q0"])
    if not lr.get("ok"): park(arm); return {"ok": False, "why": f"ridge {lr.get('why')}", "B0": B0, "ad": r["ad"]}
    P, C = cloud(f"wrist{arm}"); B = B0.copy()
    for _ in range(3):
        B = B + lr["dt"] * nh; lr = lid_ridge(arm, B, a, th=lr["th"], P=P, C=C, s_c=0.113 + lr["face_s"])
        if not lr.get("ok") or abs(lr["dt"]) < 0.001: break
    park(arm)
    if not lr.get("ok"): return {"ok": False, "why": f"ridge refit {lr.get('why')}", "B0": B0, "ad": r["ad"]}
    lr["dt_tot"] = float((B - B0) @ nh)
    return {"ok": True, "B0": B0, "B": B, "a": a, "ad": r["ad"], "lr": lr}


def jar_lid_standup(arm=1, hint=None, go=True, vise=None, wait=300, vmax=0.0006, region=None, held=None):
    """VERIFIED (1/1) LYING → UPRIGHT via the LID RIDGE: lid_fit (jar_refine + lid_ridge; a shift of B along n doesn't
    change the pivot line) → s = 0.113 + face_s − 0.001, h = 0.048 + dz → lid_pivot(th = the ridge th, adv_to 0, no stop).
    vise = the other arm: it first chord-holds the (rolling) jar near its base end (jar_hold, s_off −0.03), and after
    the lid pinch it slides off away from `arm` (chord_free), rises 0.3 and backs off 0.15 along −a before the rotation.
    Keep neighbours ≥0.25 m from the lid face on its ±n sides: the hand body (±0.1 along tool x ≈ n) sweeps there and
    lid_pivot drops OBST within 0.2 of the grasp, so a nearby box is invisible to it (the basket tripped a reflex). bg ≈90 s."""
    pre = None
    if vise is not None and held is not None: h = held  # the vise ALREADY holds the jar (e.g. jar_relocate(..., hold=True)): {c, a, ad, B}
    if vise is not None and held is None:
        j = jar_wait_slow(hint, vmax, wait, region)  # region (x0,x1,y0,y1) = where the vise arm can reach; a rolling jar (≈1–6 mm/s) defeats the probing descent: wait for a turnaround
        if j is None: return {"ok": False, "why": "vise: jar never slowed"}
        h = jar_hold(vise, j["c"], np.asarray(j["lid"]) - j["c"], s_off=-0.03)
        if not h["ok"]: park(vise); return {"ok": False, "why": f"vise {h.get('why')}"}
    if vise is not None:
        hint = tuple(h["c"])
        def pre():
            pre.done = True; ah = np.asarray(h["a"]); chord_free(vise, away=np.array(f.state()["tips"][str(arm)])[:2, 3])
            T = np.array(f.state()["tips"][str(vise)]); T[:2, 3] -= 0.15 * ah; T[2, 3] = 0.3; jline(vise, T, 8, 0.05, margin=0.02)
    L = lid_fit(arm, hint, r=None if vise is None else {"ok": True, "ad": h["ad"], "B": h["B"]})
    if not L["ok"]:
        if vise is not None: chord_free(vise); park(vise)
        return L
    lr = L["lr"]; kw = dict(th=lr["th"], s=0.113 + lr["face_s"] - 0.001, h=0.048 + lr["dz"], max_sols=6, adv_to=0.0, stop=None)
    # |th| ≳0.9: the lower finger hits the table. Pinch the ridge OFF-CENTRE by d toward its upper end: h += d·cos th and
    # B -= d·sin th·nh (a shift along n keeps the pivot line). d 0.02–0.03 extends the window to |th| ≈1.1.
    a3 = np.r_[L["a"][0], L["a"][1], 0.0]; nh = np.cross(a3, [0, 0, 1.0])[:2]; nh /= np.linalg.norm(nh); B = np.asarray(L["B"], float)
    for d in (0.0, 0.01, 0.02, 0.03):
        kw_d = {**kw, "h": kw["h"] + d * np.cos(kw["th"])}; B_d = B - d * np.sin(kw["th"]) * nh
        out = lid_pivot(arm, B_d, L["a"], go=go, pre=pre, **kw_d)
        if out.get("why") != "no lid pivot branch": kw = {**kw_d, "ridge_off": d}; break
    if vise is not None:
        if not getattr(pre, "done", False): chord_free(vise, away=np.array(f.state()["tips"][str(arm)])[:2, 3])
        park(vise)
    return {**{k: v for k, v in out.items() if k != "q0"}, "B": L["B"], "ad": L["ad"], "kw": kw}


def lid_recap(arm, L, push=0.004, force=20, open_w=0.035, psis=(0.3, 0.2, 0.5), go=True, max_sols=6):
    """Put a LOOSE lid standing on its rim just beyond a LYING lidless body's open end back on. L = lid_fit(): pinch the
    ridge end-on at the lid (B, s = 0.113 + face_s − 0.001, h = 0.048 + dz, th) → slide along −a onto the body's line
    (B0, s 0.113 − push, stop 15) → open → back off 8 cm. Returns {ok, w, adv, psi, th}. bg."""
    a2 = L["a"]; lr = L["lr"]; q = np.array(f.state()["q14"])
    s0 = 0.113 + lr["face_s"] - 0.001; h = 0.048 + lr["dz"]; best = None
    for psi in psis:
        for tv in (lr["th"], lr["th"] + np.pi):
            T0 = lid_pose(L["B"], a2, tv, psi, s0, h); T1 = lid_pose(L["B0"], a2, tv, psi, 0.113 - push, h)
            for x in [x for x in f.ik({arm: T0}, q)[str(arm)] if x["free"]][:max_sols]:
                j = jac_follow(arm, interp_poses(T0, T1, 6), x["q14"], 0.05)
                if j["ok"]: best = (psi, tv, np.array(x["q14"]), T0, T1); break
            if best: break
        if best: break
    if best is None: return {"ok": False, "why": "no recap branch"}
    if not go: return {"ok": True, "psi": best[0], "th": best[1]}
    psi, tv, q0, T0, T1 = best; Tp = T0.copy(); Tp[:3, 3] -= 0.07 * T0[:3, 2]
    r = _low_approach(arm, Tp, q0)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"pre-pose {r}"}
    grip(arm, open_w); time.sleep(0.4)
    with obst_except(T0[:2, 3], 0.2):
        jline(arm, T0, 8, 0.01, None, margin=0.05)
        grip(arm, 0.0, force); time.sleep(0.6); w = f.state()["hands"][str(arm)]["width_m"]
        if f.state()["fault"]: f.recover()
        if not 0.004 < w < 0.02:
            grip(arm, open_w); jline(arm, Tp, 6, 0.02, margin=0.02); return {"ok": False, "why": f"grip width {w:.4f}"}
        r = jline(arm, T1, 10, 0.005, 15, margin=0.05); time.sleep(0.4)
        if f.state()["fault"]: f.recover()
        Tg = np.array(f.state()["tips"][str(arm)]); adv = float((Tg[:3, 3] - T0[:3, 3]) @ T0[:3, 2])
        grip(arm, open_w); time.sleep(0.6)
        E = np.array(f.state()["tips"][str(arm)]); E[:3, 3] -= 0.08 * E[:3, 2]; jline(arm, E, 6, 0.02, margin=0.02)
    return {"ok": True, "w": w, "adv": adv, "psi": psi, "th": tv, "push_ok": bool((r or {}).get("ok"))}


def lid_pivot(arm, B, a, th=0.0, psis=(0.3, 0.5, 0.4, 0.2), s=0.113, h=0.048, force=20, open_w=0.035, deg_end=90,
              speed=0.02, go=True, pre=None, back=0.07, max_sols=8, adv_to=0.015, stop=5):
    """Stand a LYING jar up by PINCHING ITS LID RIDGE end-on (lid_pose) and rotating about the base bottom edge B
    (a = toward the lid) to deg_end: at 90° it is the proven upright ridge pinch (holds the whole jar). Plans a free
    IK branch whose pivot path is continuous + path_clear (psi × th/th+π), jumps to a pre-pose `back` behind the
    lid, opens open_w, advances along tool z (stop 5) until the fingertips touch the face, grips `force`, runs
    pre() (e.g. the other arm lets go), re-plans the pivot from the live pose, rotates, opens, lifts. bg."""
    a2 = np.r_[a[0], a[1]] / np.hypot(a[0], a[1]); n = (a2[1], -a2[0], 0.0); piv = np.r_[B[0], B[1], 0.0]
    q = np.array(f.state()["q14"]); degs = np.arange(2, deg_end + 1, 2.0); best = None; k7 = slice(0, 7) if arm == 1 else slice(7, 14)
    for psi in psis:
        for tv in (th, th + np.pi):
            T0 = lid_pose(B, a2, tv, psi, s, h)
            sols = sorted([x for x in f.ik({arm: T0}, q)[str(arm)] if x["free"]], key=lambda x: np.abs(np.array(x["q14"])[k7] - q[k7]).sum())
            for x in sols[:max_sols]:
                r = pivot_path(arm, T0, piv, n, degs, np.array(x["q14"]))
                if r["ok"] and path_clear(*r["path"][::4], r["path"][-1])[0]: best = (psi, tv, np.array(x["q14"]), T0); break
            if best: break
        if best: break
    if best is None: return {"ok": False, "why": "no lid pivot branch"}
    if not go: return {"ok": True, "psi": best[0], "th": best[1], "q0": best[2]}
    psi, tv, q0, T0 = best; Tp = T0.copy(); Tp[:3, 3] -= back * T0[:3, 2]
    r = _low_approach(arm, Tp, q0)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"pre-pose {r}", "psi": psi}
    grip(arm, open_w); time.sleep(0.4)
    with obst_except(T0[:2, 3], 0.2):
        Tf = T0.copy(); Tf[:3, 3] += adv_to * T0[:3, 2]; jline(arm, Tf, 10, 0.01, stop, margin=0.05)
        if f.state()["fault"]: f.recover()
        Tg = np.array(f.state()["tips"][str(arm)]); adv = float((Tg[:3, 3] - T0[:3, 3]) @ T0[:3, 2])
        grip(arm, 0.0, force); time.sleep(0.6); w = f.state()["hands"][str(arm)]["width_m"]
        if not 0.003 < w < 0.02:
            grip(arm, open_w); jline(arm, Tp, 6, 0.02, margin=0.02); return {"ok": False, "why": f"grip width {w:.4f}", "adv": adv}
        if pre is not None: pre()
        if f.state()["fault"]: f.recover()
        Tg = np.array(f.state()["tips"][str(arm)]); piv_l = piv + np.r_[(Tg[:2, 3] - T0[:2, 3]) @ a2 * a2, 0.0]  # base edge moves with the axial contact
        r = pivot_path(arm, Tg, piv_l, n, degs, np.array(f.state()["q14"]))
        if not r["ok"]: return {"ok": False, "why": f"live pivot {r.get('why')}", "w": w, "adv": adv, "held": True}
        rr = run_path(arm, r["path"], range(1, len(r["path"])), speed=speed); time.sleep(0.5)
        if f.state()["fault"]: f.recover()
        grip(arm, open_w); time.sleep(0.8)
        E = np.array(f.state()["tips"][str(arm)]); E[:3, 3] -= 0.08 * E[:3, 2]; jline(arm, E, 6, 0.02, margin=0.02)
    return {"ok": bool(rr.get("ok")), "w": w, "adv": adv, "psi": psi, "th": tv, "why": str((rr.get("refused") or {}).get("why"))[:100]}

def jar_axis(P, C, c, a, span=0.07):
    """Refine a LYING jar's axis from a cloud: per 1 cm slice along a, the top ridge (max-z green points) gives the
    axis line (linear fit of ridge offset vs s); jar_fit's axis can be ≈7° off. Returns dict: a (unit xy toward
    the lid), base (xy of the base face on the axis, from the green extent), c (body centre), s_len (green length)."""
    c = np.asarray(c, float); a = np.asarray(a, float) / np.linalg.norm(a)
    for _ in range(2):
        n = np.r_[a[1], -a[0]]; d = P[:, :2] - c; s = d @ a; t = d @ n
        m = (np.abs(s) < 0.1) & (np.abs(t) < span) & (P[:, 2] > 0.02); g = C[m].astype(float)
        isg = (g[:, 1] > g[:, 0] + 20) & (g[:, 1] > g[:, 2]); S, T, Z = s[m][isg], t[m][isg], P[m][isg, 2]
        ss, rt = [], []
        for lo in np.arange(S.min(), S.max() - 0.01, 0.01):
            k = (S >= lo) & (S < lo + 0.01)
            if k.sum() < 50: continue
            ss.append(lo + 0.005); rt.append(T[k][Z[k] > Z[k].max() - 0.002].mean())
        k1, k0 = np.polyfit(ss, rt, 1); c = c + k0 * n; a = a + k1 * n; a /= np.linalg.norm(a)
    n = np.r_[a[1], -a[0]]; d = P[:, :2] - c; s = d @ a; t = d @ n
    m = (np.abs(s) < 0.1) & (np.abs(t) < 0.03) & (P[:, 2] > 0.02); g = C[m].astype(float)
    isg = (g[:, 1] > g[:, 0] + 20) & (g[:, 1] > g[:, 2]); S = s[m][isg]
    return {"a": a, "base": c + S.min() * a, "c": c + (S.min() + S.max()) / 2 * a, "s_len": float(S.max() - S.min())}


def bin_lying_pose(c=(0.18, -0.32), u=(0.731, 0.682), P=None, C=None):
    """Teal bin lying on its side: centre/axis/extents from the ext cams' TOP-FACE points (teal, z>0.17; arms parked
    or clear). Returns dict c (xy of the top-face centre), u (long axis), n (+n = opening side), L, W (top face),
    top (z). Refines the axis by PCA of the top face."""
    if P is None: P, C = ext_cloud()
    g = C.astype(float); c = np.asarray(c, float); u = np.asarray(u, float) / np.linalg.norm(u)
    teal = (g[:, 1] > g[:, 0] + 25) & (np.abs(g[:, 1] - g[:, 2]) < 45) & (P[:, 2] > 0.17) & (P[:, 2] < 0.25)
    k = teal & (np.linalg.norm(P[:, :2] - c, axis=1) < 0.35); X = P[k, :2]
    if len(X) < 200: return {"ok": False, "n_pts": int(len(X))}
    w, V = np.linalg.eigh(np.cov((X - X.mean(0)).T)); u2 = V[:, 1] * np.sign(V[:, 1] @ u)
    n = np.r_[-u2[1], u2[0]]; d = X - X.mean(0); su, sn = d @ u2, d @ n
    lo, hi = np.percentile(su, [0.5, 99.5]); lo2, hi2 = np.percentile(sn, [0.5, 99.5])
    cc = X.mean(0) + (lo + hi) / 2 * u2 + (lo2 + hi2) / 2 * n
    return {"ok": True, "c": cc, "u": u2, "n": n, "L": float(hi - lo), "W": float(hi2 - lo2), "top": float(np.percentile(P[k, 2], 95))}


def pivot_candidates(Ts, piv, axis, degs=None, arms=(1, 2), max_sols=16, clear=True):
    """Feasibility search for pivot_path over candidate grasp poses Ts (list of 4x4) and arms: for each free IK
    branch at the grasp, jac_follow the rotation about the line (piv, axis) through degs (default 1..90°) and keep
    those with no joint jump/limit (and path_clear on every 3rd config if clear). The gate's 'world' is static
    (table/shelf), so grasps touching movable objects still count as free. Returns [(arm, i, q0, path)], cheapest
    joint travel from the current q first. Slow (≈1 s per branch): run in a subprocess/bg."""
    degs = np.arange(1, 91, 1.0) if degs is None else degs; q = np.array(f.state()["q14"]); out = []
    for arm in arms:
        sl = slice(0, 7) if arm == 1 else slice(7, 14)
        for i, T in enumerate(Ts):
            for s in [s for s in f.ik({arm: T}, q)[str(arm)] if s["free"]][:max_sols]:
                q0 = np.array(s["q14"]); r = pivot_path(arm, T, piv, axis, degs, q0)
                if r["ok"] and (not clear or path_clear(*r["path"][::3], r["path"][-1])[0]):
                    out.append((arm, i, q0, r["path"], float(np.abs(q0[sl] - q[sl]).sum()))); break
    out.sort(key=lambda t: t[4]); return [t[:4] for t in out]


def bin_upright(b, arm=1, su=0.0, al=60, fl=-1, sn_rim=0.045, z_rim=0.191, sn_bot=-0.078, go=True):
    """Right the teal bin lying on its side (b = bin_lying_pose(): opening +n toward arm1, bottom -n). VERIFIED with
    arm1, su 0, al 60, fl -1 at c (0.252,-0.213), u (0.724,0.69): it stood upright at ≈(0.38,-0.34), rim z ≈0.113.
    Pinch the top wall's opening edge (4 mm, TCP sn +0.045 z 0.191) with a horizontal hand, closing axis vertical
    (fl=±1), pointing cos(al)·(-n)+sin(al)·u: horizontal from 0.07 back (stop 8), grip 40 N → width 0.004. Then
    pivot_path about the bottom's outer edge (sn -0.078, z 0), axis +u, 1..90° in 3 chunks at 0.02 (wrenches stay
    <5). Release: open 0.045, lift 4 cm, slide +0.1 u (parallel to the wall; straight lifts hit shelf board 3),
    lift 8 cm. Arm1 has no pinch IK at al 0 (link7 vs link1: too close to its base). Upright footprint ≈
    c - 0.17 n, ±0.2 u, ±0.1 n; it must clear shelf board 2 (y < -0.57), so first pull the bin along +u by
    its vertical handle bar."""
    c, u, n = np.asarray(b["c"]), np.asarray(b["u"]), np.asarray(b["n"])
    d = np.cos(np.radians(al)) * (-n) + np.sin(np.radians(al)) * u; R = np.zeros((3, 3))
    R[:, 2] = [d[0], d[1], 0]; R[:, 1] = [0, 0, fl]; R[:, 0] = np.cross(R[:, 1], R[:, 2])
    p = c + su * u + sn_rim * n; T0 = np.eye(4); T0[:3, :3] = R; T0[:3, 3] = [p[0], p[1], z_rim]
    piv = np.r_[c + sn_bot * n, 0.0]; axis = (u[0], u[1], 0.0); a = str(arm)
    with obst_except(c, 0.4):
        cand = pivot_candidates([T0], piv, axis, arms=(arm,))
        if not cand: return {"ok": False, "why": "no pivot branch"}
        if not go: return {"ok": True, "T0": T0, "path": cand[0][3]}
        q0 = cand[0][2]; Tp = T0.copy(); Tp[:3, 3] -= 0.07 * T0[:3, 2]; grip(arm, 0.045)
        r = jump_to(arm, Tp, near=ik_near(arm, Tp, q0))
        if not (r or {}).get("ok"): return {"ok": False, "why": f"pre {r}"}
        def leg(dp, sp=0.02, sf=10, n_=6):
            T = np.array(f.state()["tips"][a]); T2 = T.copy(); T2[:3, 3] += dp
            j = jac_follow(arm, interp_poses(T, T2, n_), f.state()["q14"], 0.2)
            return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf) if j["ok"] else j
        leg(0.07 * T0[:3, 2], sf=8); grip(arm, 0.0, 40); time.sleep(1); w = f.state()["hands"][a]["width_m"]
        if not 0.002 < w < 0.012: grip(arm, 0.045); leg(-0.07 * T0[:3, 2]); return {"ok": False, "why": f"pinch width {w:.4f}"}
        P = pivot_path(arm, np.array(f.state()["tips"][a]), piv, axis, np.arange(1, 91, 1.0), f.state()["q14"])
        if not P["ok"]: return {"ok": False, "why": f"live pivot {P.get('why')}"}
        for i0, i1 in [(1, 31), (31, 61), (61, 91)]:
            rr = run_path(arm, P["path"], range(i0, i1), speed=0.02)
            if not rr.get("ok") or f.state()["fault"]: return {"ok": False, "why": f"pivot chunk {i0}: {str(rr)[:200]}"}
        grip(arm, 0.045); time.sleep(1); leg([0, 0, 0.04]); leg(0.1 * np.r_[u, 0], sp=0.03); leg([0, 0, 0.08], sp=0.03)
    return {"ok": True, "w": w, "centre": c - 0.17 * n}


def jar_ridge_carry(arm, src, dst, yaw, z_top=0.115, z_carry=0.30, floor=0.0, stop=6, force=20, via=()):
    """Carry the UPRIGHT jar by pinching its lid ridge top-down (yaw = closing axis ⟂ ridge; fit the ridge by PCA
    of the highest yellow wrist-cloud points). Open 0.035, line down to TCP z_top-0.001, grip 20 N (≈0.0077), lift
    slowly to z_carry, carry at a CONSTANT yaw (big mid-air yaw changes dropped it), lower until the base lands
    at `floor` (TCP ≈floor+z_top, stop_force `stop`), open, lift. Plain line moves throughout; `via` = xy points for extra straight legs (e.g. around a base). For long carries use route_carry(yaw=, tilt=0) instead: straight legs hit 'ik jump' mid-air. bg."""
    a = str(arm); grip(arm, 0.035)
    r = jump_to(arm, down(src[0], src[1], 0.25, yaw))
    if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
    with obst_except(src, 0.08):
        line(arm, down(src[0], src[1], z_top - 0.001, yaw), n=6, speed=0.02, stop_force=8)
        grip(arm, 0.0, force); time.sleep(0.8); w = f.state()["hands"][a]["width_m"]
        if w < 0.003: grip(arm, 0.035); line(arm, down(src[0], src[1], 0.25, yaw), n=4); return {"ok": False, "why": f"missed ridge w={w:.4f}"}
        line(arm, down(src[0], src[1], z_top + 0.02, yaw), n=3, speed=0.01)
        line(arm, down(src[0], src[1], z_carry, yaw), n=6, speed=0.03)
    w1 = f.state()["hands"][a]["width_m"]
    for p in list(via) + [dst]:   # straight legs at constant yaw through the via xy points
        r = line(arm, down(p[0], p[1], z_carry, yaw), n=10, speed=0.04)
        if not r.get("ok"): return {"ok": False, "why": f"carry to {p}: {str(r)[:150]}", "w": w1}
    with obst_except(dst, 0.25):
        line(arm, down(dst[0], dst[1], floor + z_top + 0.03, yaw), n=8, speed=0.03)
        line(arm, down(dst[0], dst[1], floor + z_top - 0.006, yaw), n=4, speed=0.01, stop_force=stop)
        z = float(np.array(f.state()["tips"][a])[2, 3]); grip(arm, 0.035); time.sleep(0.8)
        line(arm, down(dst[0], dst[1], z_carry, yaw), n=6, speed=0.03)
    return {"ok": True, "w": w, "w_carry": w1, "z_land": z}


def pinch_down(arm, g, z, yaw, open_w=0.04, force=30, near_xy=None, r_ex=0.35, tilts=(0.0, 0.3, -0.3, 0.5, -0.5), wmin=0.002, wmax=0.05):
    """Top-down pinch at xy g, tip z, closing axis yaw (either sign), with hover 0.2 above: tries tilts (about the
    closing axis; needed ≈0.28 m from a base) × yaw/yaw-π, keeps the first IK branch whose straight descent is
    path_clear (OBST within r_ex of near_xy dropped), reach_config's there (jump_to lands on other branches),
    descends (stop 8), grips. Returns {'ok', 'w', 'z'}."""
    g = np.asarray(g, float); near_xy = g if near_xy is None else near_xy; grip(arm, open_w); q = np.array(f.state()["q14"]); pick = None
    with obst_except(near_xy, r_ex):
        for tl in tilts:
            for yw in (yaw, yaw - np.pi):
                TG, TH = tilt_pose(g[0], g[1], z, yw, tl), tilt_pose(g[0], g[1], 0.2, yw, tl)
                for s_ in [s_ for s_ in f.ik({arm: TG}, q)[str(arm)] if s_["free"]][:10]:
                    qh = ik_near(arm, TH, np.array(s_["q14"]))
                    if qh is None: continue
                    j = jac_follow(arm, interp_poses(TH, TG, 6), qh, 0.2)
                    if j["ok"] and path_clear(*j["path"])[0]: pick = (qh, j["path"], TG); break
                if pick: break
            if pick: break
    if not pick: return {"ok": False, "why": "no clear descent"}
    r = reach_config(arm, pick[0], zmin=0.12)
    if not (r or {}).get("ok"):  # fallback (needed for arm2 while arm1 held the grey basket): any-branch jump_to the hover
        with obst_except(near_xy, r_ex): r = jump_to(arm, np.r_[np.c_[pick[2][:3, :3], [g[0], g[1], 0.2]], [[0, 0, 0, 1]]], tries=6)
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {str(r)[:150]}"}
    with obst_except(near_xy, r_ex):
        P = pick[1] if np.abs(np.array(f.state()["q14"]) - pick[1][0]).max() < 0.05 else \
            jac_follow(arm, interp_poses(np.array(f.state()["tips"][str(arm)]), pick[2], 6), f.state()["q14"], 0.2)["path"]
        run_path(arm, P, range(1, len(P)), speed=0.02, stop_force=8)
    zz = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if zz > z + 0.01: return {"ok": False, "why": f"landed high z={zz:.3f}"}
    grip(arm, 0.0, force); time.sleep(0.8); w = f.state()["hands"][str(arm)]["width_m"]
    return {"ok": wmin < w < wmax, "w": w, "z": zz}

def bin_handles_grab(c, u, t1=-0.222, t2=0.202, z=0.09, open_w=0.075, force=30, arms=(1, 2)):
    """Two-arm grasp of the UPRIGHT teal bin by its end handles (pinch_down): arm1 at c+t1·u, arm2 at c+t2·u (t =
    end-wall outer face ∓0.012, between wall and bar), closing along u, open 0.075, tip z 0.09, 30 N → ≈0.037.
    Arm1 worked. Arm2 at the +u handle, only 0.28 m from its base, found only a bad branch: reach_config's route clipped
    the bin (reflex). While arm1 holds the pinch, its joint 6 tripped a 10 N·m reflex just sitting there (the
    squeeze twists the wrist); f.recover() kept the pinch. Park the other arm first."""
    c, u = np.asarray(c, float), np.asarray(u, float); yaw = float(np.arctan2(u[1], u[0])); out = {}
    for arm, t in [(a_, t_) for a_, t_ in ((1, t1), (2, t2)) if a_ in arms]:
        r = pinch_down(arm, c + t * u, z, yaw, open_w, force, near_xy=c, wmin=0.02)
        out[arm] = r.get("w")
        if not r["ok"]: return {"ok": False, "why": f"arm{arm} {r.get('why') or r}", "w": out}
    return {"ok": True, "w": out}

def bin_handles_release(open_w=0.075, up=0.12):
    """Open both handle pinches, raise each hand `up` (one at a time), park both."""
    for arm in (1, 2): grip(arm, open_w)
    time.sleep(0.8)
    for arm in (1, 2):
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += up
        with obst_except(T[:2, 3], 0.4): line(arm, T, n=4, speed=0.03)
    park_safe(1); park_safe(2)


def bin_rim_wrist(arm, c, ang, W=0.19, L=0.40):
    """Refine the UPRIGHT teal bin pose from a wrist cloud (hand hovering ≈0.25 above one long wall, e.g. after a
    landed-high pinch). Fits the visible +n long wall rim line (teal points z 0.105-0.13) and the -u end wall; ext PCA
    angles can be ≈8° off (39° vs 47.4°). Returns (centre xy, ang). Assumes the +n wall is the visible one."""
    P, C = cloud(f"wrist{arm}"); C = C.astype(float)
    sel = (C[:, 1] > 90) & (C[:, 2] > 80) & (C[:, 0] < 90) & (P[:, 2] > 0.105) & (P[:, 2] < 0.13)
    Q = P[sel, :2]; c = np.asarray(c, float)
    u = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-u[1], u[0]])
    s = (Q - c) @ u; t = (Q - c) @ n
    w = (t > W / 2 - 0.04) & (np.abs(s) < L / 2 - 0.03)
    m0 = Q[w].mean(0); _, v = np.linalg.eigh(np.cov((Q[w] - m0).T)); d = v[:, 1] * np.sign(v[:, 1] @ u)
    ang2 = float(np.arctan2(d[1], d[0])); u = d; n = np.array([-u[1], u[0]])
    s = (Q - m0) @ u
    lo = float(np.percentile(s, 0.5))
    cen = m0 + (lo + L / 2) * u - (W / 2) * n
    return cen, ang2

def bin_lift_grab(c, ang, s=0.15, t=0.091, z=0.092, open_w=0.045, force=40):
    """VERIFIED two-arm grasp that LIFTS the upright teal bin (jar inside): diagonal long-wall pinches symmetric about
    the centre, arm1 on the +n wall at -s·u, arm2 on the -n wall at +s·u (pinch_down, closing along n, tip z 0.092 =
    rim -2 cm, 40 N → widths ≈0.0045). Then `with obst_except(c,0.5): both_rigid(dxyz=(0,0,0.1))` lifts it level;
    both_lower(0.092) sets it down (its stop can fire early under load: retry), bin_handles_release(0.045) lets go.
    c/ang must be ≤1 cm right (bin_rim_wrist), else the pinch lands on the rim ('landed high').
    GREY BASKET (verified, jar inside): s=0.09, t=0.0875, z=0.072, open_w=0.035, force=20; fit c/ang with minAreaRect."""
    c = np.asarray(c, float); u = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-u[1], u[0]])
    yaw = float(np.arctan2(n[1], n[0])); out = {}
    for arm, g in ((1, c + t * n - s * u), (2, c - t * n + s * u)):
        r = pinch_down(arm, g, z, yaw, open_w, force, near_xy=c)
        out[arm] = r.get("w")
        if not r["ok"]: return {"ok": False, "why": f"arm{arm} {r.get('why') or r}", "w": out}
    return {"ok": True, "w": out}


def mug_shelf_pour(arm, c, s, pp, droll=-1.75, tilt=1.5, out=0.17, go=True):
    """VERIFIED (arm2): pour the mug's contents out while it stays on its shelf handle grasp, then put it back.
    c = mug centre xy (handle toward +y), s = board top (BOARD_TOP). The horizontal handle grasp is handle_carry's:
    TCP (cx, cy+0.05, s+0.04), tilt 1.5, fingers -y, 50 N → 0.0098. One plan_family chain goes: lift 2.7 cm, out +y
    `out`, over to pp+5 cm, down to ≈pp. Then a pure q7 roll `droll` tips the mug about its own horizontal
    axis (the tool z, ∥ y); negative = opening toward +x. The ball leaves from ≈TCP + (0.05·sign, -0.05) and falls
    ≈0.25 m. Roll back, retrace the chain, stop_force-5 touch, open, retract +y 0.12, park.
    Worked: mug board 4 (0.55,-0.642), s 0.793, pp (0.35,-0.20,0.33) (margin 0.19; x 0.40–0.45 had q4 ≈-2.95..-3.07)
    → the ball landed in the teal bin's +u end. path_clear flagged the roll (OBST teal_bin), but the real gate passed it."""
    g = (c[0], c[1] + 0.05, s + 0.04); P = lambda p: tilt_pose(p[0], p[1], p[2], 0.0, tilt)
    pre = [(g[0], g[1] + out, g[2]), g]
    down = interp_poses(P(pre[0]), P(pre[1]), max(3, int(out / 0.02)))[:-1] + [P(g)]
    pts = [g, (g[0], g[1], g[2] + 0.027), (g[0], g[1] + out, g[2] + 0.027), (pp[0], pp[1], pp[2] + 0.05)]
    carry = []
    for a, b in zip(pts, pts[1:]): carry += interp_poses(P(a), P(b), max(3, int(np.linalg.norm(np.subtract(b, a)) / 0.02)))[1:]
    carry += [P((pp[0], pp[1], z)) for z in np.linspace(pp[2] + 0.04, pp[2], 4)]
    nd = len(down); best = plan_family(arm, down + carry, reach=True)
    if best is None: return {"ok": False, "why": "no chain"}
    ch = [list(map(float, q)) for q in best[1]]
    if not go: return {"ok": True, "margin": best[0], "chain": ch, "nd": nd}
    j = 6 + 7 * (arm - 1)
    def roll(d):
        q = np.array(f.state()["q14"]); path = []
        for x in np.linspace(0, d, 8): qq = q.copy(); qq[j] += x; path.append(qq.tolist())
        return f.move(path=path, speed=0.05)
    r = reach_config(arm, ch[0])
    if not r.get("ok"): return {"ok": False, "stage": "reach"}
    grip(arm, 0.04); f.move(path=[f.state()["q14"]] + ch[1:nd], speed=0.03, stop_force=4)
    grip(arm, 0.0, 50); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.004 < w < 0.025:
        grip(arm, 0.04); f.move(path=[f.state()["q14"]] + ch[:nd][::-1][1:], speed=0.03); return {"ok": False, "stage": "grasp", "w": w}
    r = f.move(path=[f.state()["q14"]] + ch[nd:], speed=0.03)
    if not r.get("ok"): return {"ok": False, "stage": "carry", "r": str(r)[:200]}
    roll(droll); time.sleep(1.5); roll(-droll)
    f.move(path=[f.state()["q14"]] + ch[nd - 1:][::-1][1:], speed=0.03)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] -= 0.012; line(arm, T, n=3, speed=0.01, stop_force=5)
    grip(arm, 0.04); time.sleep(0.8)
    T = np.array(f.state()["tips"][str(arm)]); T[1, 3] += 0.12; line(arm, T, n=6, speed=0.03)
    return {"ok": True, "w": w, "park": bool(park(arm).get("ok"))}


def basket_ext(xy, r=0.2):
    """GREY BASKET frame from the EXT cameras only (no motion; arms parked/away): min-area rectangle of dark
    low-saturation points at rim height z 0.08–0.10 within r of xy. Matches basket_frame (wrist) to ~2 mm.
    Returns (centre, ang_u, (half_u, half_v)) with u the long axis, or None."""
    import cv2
    PP, CC = [], []
    for cam in ("ext_top", "ext_side"):
        P, C = ext_cloud(cam); PP.append(P); CC.append(C)
    P = np.vstack(PP); C = np.vstack(CC).astype(int); sat = C.max(1) - C.min(1); br = C.mean(1)
    m = (np.linalg.norm(P[:, :2] - np.asarray(xy), axis=1) < r) & (sat < 25) & (br < 90) & (P[:, 2] > 0.08) & (P[:, 2] < 0.1)
    if m.sum() < 50: return None
    (cx, cy), (w, h), A = cv2.minAreaRect(P[m][:, :2].astype(np.float32)); A = np.radians(A)
    if h > w: w, h, A = h, w, A + np.pi / 2
    A = float(np.angle(np.exp(1j * A))); A = A - np.pi if A > np.pi / 2 else A + np.pi if A < -np.pi / 2 else A
    return np.array([cx, cy]), A, (w / 2, h / 2)


def basket_frame(arm=1, xy=(-0.15, 0.31), ang=-0.68, hover=0.42):
    """Wrist-cloud fit of the GREY BASKET rim (inventory's pose is ±2 cm, too coarse: two placements hit its walls).
    Hovers `arm` above xy, fits a min-area rectangle to low-saturation points at z 0.08–0.10 (rim top 0.089).
    Returns (centre, ang_u, half_s, half_t): u = long axis. Outer ≈0.25×0.18, walls ≈5 mm, so the inner half-sizes
    ≈0.12 / ≈0.08. A 5 cm cube + 4 cm finger boxes fits only when CLOSING ALONG v (yaw = ang_u+π/2): slots
    c + s·u with |s| ≤ 0.085 (one row, e.g. s = -0.07/0/+0.07). Closing along u needs |s| ≤ 0.045."""
    jump_to(arm, down(xy[0], xy[1], hover, ang))
    P, C = cloud(f"wrist{arm}"); C = C.astype(float)
    sel = (P[:, 2] > 0.08) & (P[:, 2] < 0.1) & (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < 0.25) & (np.ptp(C, 1) < 40)
    Q = P[sel, :2]; best = None
    for a in ang + np.radians(np.arange(-20, 20.1, 0.5)):
        u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]])
        s0, s1 = np.percentile(Q @ u, [0.5, 99.5]); t0, t1 = np.percentile(Q @ v, [0.5, 99.5])
        if best is None or (s1 - s0) * (t1 - t0) < best[0]: best = ((s1 - s0) * (t1 - t0), a, s0, s1, t0, t1)
    _, a, s0, s1, t0, t1 = best; u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]])
    return u * (s0 + s1) / 2 + v * (t0 + t1) / 2, float(a), (s1 - s0) / 2, (t1 - t0) / 2

def ball_bin_grab(arm, c, ua, L=0.196, W=0.095, tries=6, lead=6.0):
    """Grasp the (frictionless, drifting) ball inside the upright teal bin: centre c, long axis angle ua, inner
    half-extents L×W. The open hand (0.076) is a block ±0.078 along the closing axis (tool y, direction (cos yaw, sin yaw))
    and ±0.013 across, so pick the closing axis (8 directions) with the most wall clearance at the ball position
    predicted `lead` s ahead (two fits 0.5 s apart). A ball against a long wall ≥8 cm from the ends: the closing axis along u.
    In a corner nothing fits, so press_roll it toward the centre first (5 cm drag ≈ 2.4 cm roll, closing axis ⟂ the drag,
    pressing 1.2 cm centre-side of the top). Start hovering at z≈0.25 over the bin. Returns {'ok','width',...}, holding at z 0.25."""
    c = np.asarray(c, float); u = np.array([np.cos(ua), np.sin(ua)]); n = np.array([-u[1], u[0]])
    def margin(b, a, h_along, h_across):
        ap = np.array([-a[1], a[0]])
        P = np.array([b + i * h_along * a + j * h_across * ap for i in (-1, 1) for j in (-1, 1)]) - c
        return float(min((L - np.abs(P @ u)).min(), (W - np.abs(P @ n)).min()))
    def fit(xy, box=0.15): return np.asarray(ball_fit(arm, xy=xy, box=box), float)[:2]
    log = []; b = fit(c, 0.3)
    with obst_except(c, 0.3):
        for k in range(tries):
            b1 = fit(b); time.sleep(0.5); b2 = fit(b1); v = (b2 - b1) / 0.5
            bp = b2 + v * lead
            cand = [(margin(bp, np.array([np.cos(y), np.sin(y)]), 0.078, 0.013), y) for y in ua + np.arange(8) * np.pi / 8]
            mg, yg = max(cand)
            log.append((np.round(bp, 3).tolist(), round(mg, 3)))
            if mg > 0.006:
                a = np.array([np.cos(yg), np.sin(yg)])
                q = np.array(f.state()["tips"][str(arm)])[:2, 3]
                line(arm, down(bp[0], bp[1], 0.14, yg), n=4, speed=0.12); grip(arm, 0.076)
                line(arm, down(bp[0], bp[1], 0.025, yg), n=6, speed=0.06, stop_force=8)
                if f.state()["fault"]: f.recover()
                grip(arm, 0.0, 20); time.sleep(0.8); w = f.state()["hands"][str(arm)]["width_m"]
                ok = 0.05 < w < 0.064
                if not ok: grip(arm, 0.076); time.sleep(0.5)
                line(arm, down(bp[0], bp[1], 0.25, yg), n=6, speed=0.05)
                if ok: return {"ok": True, "width": f.state()["hands"][str(arm)]["width_m"], "log": log}
                b = fit(bp); continue
            tc = (c - b2) / np.linalg.norm(c - b2); pc = []
            for th in np.arange(32) * np.pi / 16:  # push direction toward the centre with the most wall clearance for the closed block
                dp = np.array([np.cos(th), np.sin(th)])  # (±0.04 along the closing axis ⟂ drag); the model is ≈5 mm conservative:
                if dp @ tc > 0.5: pc.append((margin(b2 + 0.012 * dp, np.array([-dp[1], dp[0]]), 0.04, 0.013), th))  # the corner diagonal (-0.005) worked
            if not pc or max(pc)[0] < -0.008: log.append(("no push", max(pc)[0] if pc else None)); break
            th = max(pc)[1]; dp = np.array([np.cos(th), np.sin(th)])
            yp = float(th + np.pi / 2)  # closing axis ⟂ the drag
            r = press_roll(arm, b2 + 0.012 * dp, 0.05 * dp, yp, zwin=(0.05, 0.075), hold=0.2)
            if f.state()["fault"]: f.recover()
            p = np.array(f.state()["tips"][str(arm)])[:2, 3]
            line(arm, down(p[0], p[1], 0.25, yp), n=3, speed=0.1)
            log.append(("push", r.get("ok"), round(float(r.get("moved", 0)), 3)))
            b = fit(b2 + 0.024 * dp)
    return {"ok": False, "log": log}

def cube_into_mug(arm, name, mug=(0.5484, -0.6332), s=0.793, psi=0.393, tilt=np.pi / 2, dz=0.118, y_off=0.01, grasp=None, gw=0.07):
    """FAILS 2/2: the 5 cm cube wedges tilted (32°/46°) in the mug mouth; only the ball fits. Kept as the tested recipe
    for other small objects. Drop cube `name` into the mug standing on shelf board 4 (s = board top). pick() top-down, then route_carry
    (held) with a horizontal hand (tilt) under board 5 to TCP = mug centre at s+dz (cube bottom ≈1.4 cm above the
    0.876 rim), open → the cube falls in. psi = hand yaw: turns the cube so its corners point at the octagon's
    VERTICES (flats face 0/45/90°, vertices at 22.5+45k; the rim's inner flat radius is only ≈0.0374 vs the cube's
    0.0354 half-diagonal). y_off: the TCP aims y_off in +y of the mug centre (run 1 aimed at the centre: the cube
    caught the -y rim and wedged at 32°, so the held cube sits ~1 cm beyond the TCP along tool z = -y).
    grasp = (x, y, tip z, yaw[, tilt t0]) → grasp_at instead of pick(); the drop tilt becomes tilt+t0 (pick/find only see y > 0.1).
    Then retract +y, view (magenta inside the rim), exit, park."""
    out = {}
    t0 = grasp[4] if grasp is not None and len(grasp) > 4 else 0.0; tilt = tilt + t0  # keeps the held cube level
    r = pick(arm, name, yaw_hint=0.0) if grasp is None else grasp_at(arm, *grasp[:4], width=gw, tilt=t0)
    w = f.state()["hands"][str(arm)]["width_m"]; out["pick_w"] = w
    if not r.get("ok") or not 0.04 < w < 0.056: return {"ok": False, "stage": "pick", "r": str(r)[:200], **out}
    T = np.array(f.state()["tips"][str(arm)]); y = float(np.arctan2(-T[1, 1], -T[0, 1]))
    top = s + dz + 0.012
    my = mug[1] + y_off
    r = route_carry(arm, (T[0, 3], T[1, 3], T[2, 3], y, t0), (mug[0], my, top, psi, tilt),
                    via=[(0.45, -0.25, 0.55, 0, 0.8), (mug[0], -0.30, top, psi, tilt), (mug[0], my + 0.17, top, psi, tilt)],
                    above=(0, 0), open_w=0.076, force=20, wmin=0.04, wmax=0.056, release_w=0.076, lift=0, home=False, held=True)
    out["carry"] = {k: r.get(k) for k in ("ok", "contact_z", "why", "stage")}
    if not r.get("ok"): return {"ok": False, "stage": "carry", **out}
    T = np.array(f.state()["tips"][str(arm)]); T[1, 3] += 0.15; line(arm, T, n=6, speed=0.05)
    line(arm, tilt_pose(mug[0], -0.35, 0.95, 0, 1.1), n=6, speed=0.08)
    if line(arm, tilt_pose(mug[0], -0.5, 1.0, 0, 1.3), n=6, speed=0.08).get("ok"):
        P, C = cloud("wrist%d" % arm); m = mask_of(name, C) & (P[:, 2] > s + 0.02)
        out["seen"] = int(m.sum()); out["cube_z"] = [round(float(v), 3) for v in np.percentile(P[m, 2], [5, 95])] if m.sum() else None
        out["cube_xy"] = np.round(P[m, :2].mean(0), 3).tolist() if m.sum() else None
        line(arm, tilt_pose(mug[0], -0.35, 0.95, 0, 1.1), n=6, speed=0.08)
    line(arm, tilt_pose(0.5, -0.25, 0.55, 0, 0.6), n=8, speed=0.08)
    out["park"] = bool(park(arm).get("ok"))
    return {"ok": True, **out}


def ball_bin_to_mug(arm=2, c=(0.344, -0.341), ua=0.895, mug=(0.549, -0.642), s=0.793, go=True):
    """VERIFIED (arm2, ~3 min, run in bg): teal-bin ball → mug standing on board 4 (s = board top 0.793).
    Hover over the bin → ball_bin_grab → route_carry (held=True) with the hand turning horizontal (tilt 1.5) under
    board 5, opening at TCP s+0.14 so the ball drops ≈3 cm into the mug → retract +y 0.15 → check view (yellow in the mug
    above s+0.05) → exit line (tilt 1.1 → 0.6) → park. Returns {'ok','grab','carry','in_mug'}.
    Inverse: mug_shelf_pour(2, mug, s, (0.35,-0.20,0.33)) puts the ball back into the bin."""
    out = {}
    r = jump_to(arm, down(c[0] + 0.016, c[1] + 0.041, 0.25, ua))
    if not r.get("ok"): return {"ok": False, "stage": "hover", "r": str(r)[:200]}
    g = ball_bin_grab(arm, c, ua); out["grab"] = g.get("log")
    if not g.get("ok"): return {"ok": False, "stage": "grab", **out}
    T = np.array(f.state()["tips"][str(arm)]); y = float(np.arctan2(-T[1, 1], -T[0, 1]))
    top = s + 0.152
    r = route_carry(arm, (T[0, 3], T[1, 3], T[2, 3], y, 0), (mug[0], mug[1], top, 0, 1.5),
                    via=[(0.45, -0.25, 0.55, 0, 0.8), (mug[0], -0.30, top, 0, 1.5), (mug[0], mug[1] + 0.17, top, 0, 1.5)],
                    above=(0, 0), open_w=0.076, force=20, wmin=0.05, wmax=0.064, release_w=0.076, lift=0, home=False, held=True)
    out["carry"] = {k: r.get(k) for k in ("ok", "contact_z", "why", "stage")}
    if not r.get("ok"): return {"ok": False, "stage": "carry", **out}
    T = np.array(f.state()["tips"][str(arm)]); T[1, 3] += 0.15; line(arm, T, n=6, speed=0.05)
    line(arm, tilt_pose(mug[0], -0.35, 0.95, 0, 1.1), n=6, speed=0.08)
    if line(arm, tilt_pose(mug[0], -0.5, 1.0, 0, 1.3), n=6, speed=0.08).get("ok"):
        P, C = cloud("wrist%d" % arm); m = mask_of("ball", C) & (P[:, 2] > s + 0.05)
        out["in_mug"] = bool(m.sum() > 50 and np.hypot(*(P[m, :2].mean(0) - mug)) < 0.03)
        line(arm, tilt_pose(mug[0], -0.35, 0.95, 0, 1.1), n=6, speed=0.08)
    line(arm, tilt_pose(0.5, -0.25, 0.55, 0, 0.6), n=8, speed=0.08)
    out["park"] = bool(park(arm).get("ok"))
    return {"ok": True, **out}


def press_drag(arm, xy, d, yaw, z_hi=0.14, z_lo=0.06, press=0.002, stop=16):
    """Closed hand: go to a hover over xy, land on the object's top (stop_force 3), then drag by vector d pressed
    `press` below the landing height, lift back to z_hi. Motion: jump_to + jac_follow, falling back to a
    vertical_path chain + transit and plan_chain (far reaches: jump_to finds 'no clear joint path' and jac_follow
    hits joint limits, e.g. brick_orange_2 at 0.78 m from arm1's base; there z_hi ≤0.2, no IK at 0.25).
    A lying jar pressed on top mostly SLIDES (and turns ≈±45°) rather than rolls: 5 cm drag → 5 cm move.
    press 4 mm stopped at once at 12 N·m; 2 mm with stop 16 moved it."""
    grip(arm, 0.0); H = down(xy[0], xy[1], z_hi, yaw)
    r = jump_to(arm, H); j = None
    if (r or {}).get("ok"):
        j = jac_follow(arm, interp_poses(H, down(xy[0], xy[1], z_lo, yaw), 6), f.state()["q14"])
        if not j["ok"]: j = None
    if j is None:
        ch = vertical_path(arm, xy[0], xy[1], z_lo, z_hi, yaw)
        if ch is None: return {"ok": False, "why": "no vertical chain"}
        if not (r or {}).get("ok") or np.abs(np.array(ch[0]) - np.array(f.state()["q14"])).max() > 0.05:
            r = transit(arm, ch[0])
            if not r.get("ok") and f.state()["fault"] is None:  # 'no monotonic escape' (e.g. joint 1 must swing ~180°
                bx = -0.05 if arm == 1 else 0.7                      # from HOME): transit via a high mid-point first
                m = vertical_path(arm, (bx + xy[0]) / 2, xy[1] / 2 + 0.05, 0.35, 0.36, np.pi if arm == 1 else 0.0)
                if m is not None and transit(arm, m[0]).get("ok"): r = transit(arm, ch[0])
            if not r.get("ok"): return {"ok": False, "why": f"hover: {str(r)[:200]}"}
        j = {"path": ch}
    run_path(arm, j["path"], range(1, len(j["path"])), speed=0.02, stop_force=3)
    B = np.array(f.state()["tips"][str(arm)]); z = B[2, 3]; E = down(xy[0] + d[0], xy[1] + d[1], z - press, yaw)
    q0 = f.state()["q14"]; j = jac_follow(arm, interp_poses(B, E, 8), q0)
    if not j["ok"]:
        c = plan_chain(arm, interp_poses(B, E, 8), q=np.array(q0), starts=[np.array(q0)])
        j = {"ok": c is not None, "path": [q0] + [list(v) for v in c[1:]] if c is not None else None}
    r = run_path(arm, j["path"], range(1, len(j["path"])), speed=0.015, stop_force=stop) if j["ok"] else {"ok": False, "why": "no drag path"}
    time.sleep(1)
    if f.state()["fault"]: f.recover()
    T = np.array(f.state()["tips"][str(arm)]); p = T[:2, 3].copy(); T[2, 3] = z_hi; line(arm, T, 3, 0.03)
    return {"ok": bool(r.get("ok")), "z": float(z), "moved": float(np.linalg.norm(p - np.asarray(xy))),
            "why": str((r.get("refused") or {}).get("why") or r.get("why"))[:100]}


def timed_move(qs, dur, check_only=False):
    """Exactly timed joint-space move through q14 waypoints `qs` (C1 cubic Beziers, Catmull-Rom tangents, zero end
    velocity) over `dur` s, with waypoints spaced by a smoothstep time law (slow start/stop, fast middle).
    Returns the move result, or {'ok':False,'why':'caps','need':x} when the Bezier hull breaks the server caps
    (0.5x driver: 0.655 rad/s joints 1-4, 1.31 joints 5-7, 5 rad/s^2): scale dur by 'need'."""
    qs = np.asarray(qs, float); n = len(qs) - 1
    u = np.linspace(0, 1, n + 1)
    from scipy.optimize import brentq
    t = np.array([dur * brentq(lambda x: 3 * x * x - 2 * x ** 3 - s, 0, 1) if 0 < s < 1 else dur * s for s in u])
    v = np.zeros_like(qs)
    for i in range(1, n): v[i] = (qs[i + 1] - qs[i - 1]) / (t[i + 1] - t[i - 1])
    cps = []
    for i in range(n):
        h = t[i + 1] - t[i]
        cps.append([qs[i], qs[i] + v[i] * h / 3, qs[i + 1] - v[i + 1] * h / 3, qs[i + 1]])
    cps = np.array(cps)
    vcap = np.array([0.655] * 4 + [1.31] * 3) ; vcap = np.r_[vcap, vcap]
    need = 1.0
    for i in range(n):
        h = t[i + 1] - t[i]
        vel = 3 * np.diff(cps[i], axis=0) / h                     # hull of velocity
        acc = 6 * np.diff(cps[i], n=2, axis=0) / h ** 2           # hull of acceleration
        need = max(need, (np.abs(vel) / vcap).max(), np.sqrt((np.abs(acc) / 5.0).max()))
    if need > 1.0 or check_only: return {"ok": need <= 1.0, "why": "caps" if need > 1 else None, "need": need, "t": t}
    return f.move(bundle={"bezier": {"control_points": cps.tolist(), "breaks": t.tolist()}})


def fast_line(arm, T, dur, n=10):
    """Straight Cartesian tip move to T in `dur` s (timed Bezier; peak tip speed ~1.5*dist/dur). No stop_force.
    Auto-slows to the server caps. Returns the move result plus 'dur' used."""
    s = f.state(); q = np.array(s["q14"]); T0 = np.array(s["tips"][str(arm)]); T = np.asarray(T)
    path = [q]
    for a in np.linspace(0, 1, n + 1)[1:]:
        Ti = T0.copy(); Ti[:3, 3] = (1 - a) * T0[:3, 3] + a * T[:3, 3]; Ti[:3, :3] = T[:3, :3] if a == 1 else T0[:3, :3]
        qi = ik_near(arm, Ti, path[-1])
        if qi is None or np.abs(qi - path[-1]).max() > 0.3: return {"ok": False, "why": "ik chain"}
        path.append(qi)
    c = timed_move(path, dur, check_only=True)
    if not c["ok"]: dur *= c["need"] * 1.02
    r = timed_move(path, dur); r["dur"] = dur
    return r


def flick(arm, xy, ang, d=0.06, dur=0.3, press=0.004, zwin=(0.045, 0.065)):
    """Launch the ball rolling along direction `ang`: closed fingertip lands on its top (stop_force 3), presses
    `press`, then a TIMED drag of d along ang (fast_line; the thin 2.6 cm face is along the drag, so the contact
    walks off it after ~2.6 cm of ball travel and the ball leaves at ~half the hand speed). Returns the drag result."""
    yaw = ang - np.pi / 2
    grip(arm, 0.0)
    r0 = line(arm, down(xy[0], xy[1], 0.10, yaw), n=8, speed=0.1)
    if not r0.get("ok"): r0 = jump_to(arm, down(xy[0], xy[1], 0.10, yaw))
    if not (r0 or {}).get("ok"): return {"ok": False, "why": f"hover: {r0}"}
    line(arm, down(xy[0], xy[1], zwin[0] - 0.005, yaw), n=6, speed=0.02, stop_force=3)
    z = np.array(f.state()["tips"][str(arm)])[2, 3]
    if not zwin[0] < z < zwin[1]: return {"ok": False, "z": z}
    u = np.array([np.cos(ang), np.sin(ang)])
    p = np.asarray(xy[:2]) - u * 0.004     # start just behind the top so the first motion bites
    r = fast_line(arm, down(p[0] + u[0] * d, p[1] + u[1] * d, z - press, yaw), dur)
    if f.state()["fault"]: f.recover()
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = 0.25; line(arm, T, n=4, speed=0.2)
    return {"ok": r.get("ok"), "z": z, "dur": r.get("dur"), "why": r.get("why") or r.get("refused")}


def ball_track(secs=6.0, region=((0.0, 1.3), (0.0, 0.95))):
    """ext_top yellow table-ball tracking: [t, x, y] of the top-1cm mean (~6 Hz). The ext mean reads ~1 cm +x."""
    L = []; t0 = time.time()
    while time.time() - t0 < secs:
        P, C = ext_cloud("ext_top")[:2]
        m = mask_of("ball", C) & (P[:, 2] > 0.0) & (P[:, 2] < 0.06)
        m &= (P[:, 0] > region[0][0]) & (P[:, 0] < region[0][1]) & (P[:, 1] > region[1][0]) & (P[:, 1] < region[1][1])
        if m.sum() > 10:
            Q = P[m]; Q = Q[Q[:, 2] > Q[:, 2].max() - 0.01]; L.append([time.time() - t0, *Q[:, :2].mean(0)])
    return np.array(L)

def jline(arm, T1, n=8, speed=0.03, stop_force=None, margin=0.2):
    """Straight Cartesian line from the live pose via jac_follow + run_path (works where line() says 'ik jump',
    e.g. at the reach edge). Returns run_path's result or {ok False, why}."""
    T0 = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T0, T1, n), f.state()["q14"], margin)
    if not j["ok"]: return {"ok": False, "why": j.get("why")}
    return run_path(arm, j["path"], range(1, len(j["path"])), speed=speed, stop_force=stop_force)


def press_roll(arm, xy, d, yaw, press=0.004, hold=1.5, zwin=(0.045, 0.065), speed=0.02, tilt=0.0, hz=0.10, stop=12):
    """Closed fingertip lands on a ball top at xy (stop_force 3), then drags by vector d with the face pressed down:
    the ball ROLLS by ~d/2. The contact then walks along the finger face by d/2 -- if it leaves the face
    (face = 8 cm along tool y, 2.6 cm along tool x) the ball rolls away with residual speed.
    ok=False when the drag barely moved (an 'ik jump' line error is common near arm1's base: try another yaw,
    e.g. 1.1/1.3 over the teal bin). Also ROLLS a lying jar ≈d/4 (zwin (0.08,0.10), press ≤0.006).
    Also TIPS a cube out of a corner (pull on its top > 0.25 mg tips it before it slides): zwin=(0.035,0.06), d 4 cm.
    tilt≠0 uses tilt_pose (reaches near arm1's base); hz = hover/lift tip z (0.14 over a lying jar)."""
    _P = lambda x, y, z, yw: tilt_pose(x, y, z, yw, tilt) if tilt else down(x, y, z, yw)
    grip(arm, 0.0)
    far = np.linalg.norm(np.array(f.state()["tips"][str(arm)])[:3, 3] - [xy[0], xy[1], hz]) > 0.15
    # a long Cartesian line from the park pose swept a finger into arm1's own link1 (reflex) -> plan far hops
    r0 = {"ok": False} if far else line(arm, _P(xy[0], xy[1], hz, yaw), n=6, speed=0.1)
    if not r0.get("ok"):  # no Cartesian chain from here: jump (planned joint move) to the hover instead
        r0 = jump_to(arm, _P(xy[0], xy[1], hz, yaw))
        if not (r0 or {}).get("ok"): r0 = graph_go(arm, [_P(xy[0], xy[1], hz, yaw)], speed=0.1)
        for zj in (0.26, 0.35):  # high hover, then line down (arm2 over a jar near arm1's base: only z 0.35 jumped)
            if (r0 or {}).get("ok"): break
            if (jump_to(arm, _P(xy[0], xy[1], zj, yaw)) or {}).get("ok"): r0 = line(arm, _P(xy[0], xy[1], hz, yaw), n=6, speed=0.05)
        if not (r0 or {}).get("ok"): return {"ok": False, "why": f"hover: {r0}"}
    if not line(arm, _P(xy[0], xy[1], zwin[0] - 0.005, yaw), n=6, speed=0.02, stop_force=3).get("ok"):
        jline(arm, _P(xy[0], xy[1], zwin[0] - 0.005, yaw), 6, 0.02, 3)  # line's 'ik jump' at the reach edge: jac_follow works
    z = np.array(f.state()["tips"][str(arm)])[2, 3]
    if not zwin[0] < z < zwin[1]: return {"ok": False, "z": z}
    T = np.asarray(xy[:2]) + np.asarray(d)
    r = line(arm, _P(T[0], T[1], z - press, yaw), n=12, speed=speed, stop_force=stop)
    if not r.get("ok") and "ik" in str(r.get("why")): r = jline(arm, _P(T[0], T[1], z - press, yaw), 12, speed, stop)
    time.sleep(hold)
    if f.state()["fault"]: f.recover()
    p = np.array(f.state()["tips"][str(arm)])[:2, 3]  # lift where the drag stopped (it may not have moved)
    line(arm, _P(p[0], p[1], hz, yaw), n=3, speed=0.03)
    moved = float(np.linalg.norm(p - np.asarray(xy[:2])))
    return {"ok": moved > 0.3 * np.linalg.norm(d), "z": z, "moved": moved, "why": r.get("why")}


def both_rigid(dxyz=(0, 0, 0), dyaw_deg=0.0, n=8, speed=0.02, stop_force=None, center=None, axis=(0, 0, 1)):
    """Move both (grasping) tips as one rigid body: rotate by dyaw about `axis` (default vertical) through `center`
    (default: midpoint of the two tips), then translate by dxyz. Used for the two-arm tray carry (line_both);
    axis=(1,0,0) rolls a held tray about x (pour; positive = right-hand rule)."""
    st = f.state(); T = [np.array(st["tips"][a]) for a in ("1", "2")]
    c = (T[0][:3, 3] + T[1][:3, 3]) / 2 if center is None else np.asarray(center, float)
    Rz = _axis_rot(axis, np.radians(dyaw_deg))
    out = []
    for Ti in T:
        Tn = Ti.copy(); Tn[:3, :3] = Rz @ Ti[:3, :3]; Tn[:3, 3] = c + Rz @ (Ti[:3, 3] - c) + np.asarray(dxyz); out.append(Tn)
    return line_both(out[0], out[1], n=n, speed=speed, stop_force=stop_force)


def both_glide(dxyz, n=4, speed=0.01, stop_force=None):
    """Move both held tips by dxyz as one rigid pair, each arm's straight line planned with plan_graph from its
    CURRENT config (both_rigid's ik_near says 'ik jump' on odd branches, e.g. after tilted/long carries).
    Merged per step; returns the f.move result or {'ok': False, 'why'}."""
    st = f.state(); q = np.array(st["q14"], float); L = {}
    for a in (1, 2):
        sl = slice(0, 7) if a == 1 else slice(7, 14); T0 = np.array(st["tips"][str(a)], float); P = []
        for k in range(n + 1):
            T = T0.copy(); T[:3, 3] += np.asarray(dxyz, float) * k / n; P.append(T)
        ch = plan_graph(a, P, q=q, start_ok=lambda g, sl=sl: np.abs(np.asarray(g)[sl] - q[sl]).max() < 0.05)
        if ch is None: return {"ok": False, "why": f"arm{a}: {PLAN_WHY['why']}"}
        L[a] = {k: np.asarray(g) for k, g in ch}  # last config per step
    path = [q] + [np.r_[L[1][k][:7], L[2][k][7:]] for k in range(1, n + 1)]
    kw = {"stop_force": stop_force} if stop_force else {}
    return f.move(path=[p.tolist() for p in path], speed=speed, **kw)

def _bmove(d, n, speed, stop_force=None):
    """both_rigid, falling back to both_glide (plan_graph per arm) when ik_near jumps."""
    kw = {"stop_force": stop_force} if stop_force else {}
    r = both_rigid(d, n=n, speed=speed, **kw)
    if not r.get("ok") and "ik jump" in str(r.get("why", "")): r = both_glide(d, n=n, speed=speed, stop_force=stop_force)
    return r

def both_lower(z_contact, margin=0.03, speed=0.02, stop_force=6, tol=0.01, tries=3, plain=False):
    """Lower both grasping tips (rigid pair) to tip z = z_contact safely: plain move to z_contact+margin, then
    stop_force descent to z_contact-0.005, re-issued when it 'stops' too early (inertial spike). Returns
    (ok, tip_z list); ok only if the mean tip z is within tol of z_contact -> only then release. plain=True: 4 mm steps
    without stop_force, stopping when the tips lag (support reached) -- for tilted hands whose wrench reads are bogus."""
    def tz(): st = f.state(); return [round(np.array(st["tips"][a])[2, 3], 4) for a in ("1", "2")]
    z = np.mean(tz())
    if z > z_contact + margin: _bmove((0, 0, z_contact + margin - z), 8, speed)
    if plain:  # tilted hands in contorted poses read ±10-28 N·m of bogus wrench -> stop_force stops early; step down plainly
        z = np.mean(tz())
        while z > z_contact + 0.003:
            r = _bmove((0, 0, -min(0.004, z - z_contact)), 2, 0.005)
            z2 = np.mean(tz())
            if not r.get("ok") or z - z2 < 0.0015: break  # lagging = resting on the support
            z = z2
    for _ in range(0 if plain else tries):
        z = np.mean(tz())
        if abs(z - z_contact) <= tol: break
        _bmove((0, 0, z_contact - 0.005 - z), 4, 0.01, stop_force)
    zz = tz(); return abs(np.mean(zz) - z_contact) <= tol, zz


def wait_idle(timeout=60.0):
    """Block until no move is running (after a tool call timed out mid-move, the move keeps going). Returns fault or None."""
    t0 = time.time()
    while f.state()["busy"] and time.time() - t0 < timeout: time.sleep(0.3)
    return f.state()["fault"]


def mug_ext(xy, box=0.06, zmin=0.07):
    """Mug rim centre from the merged ext cloud (no motion): all points within `box` of xy above zmin -> robust
    circle fit with R fixed 0.039. Returns (centre xy, median residual). Verified to ±2 mm on an EMPTY mug (the ball drop landed centred);
    contents above zmin bias it (residual >3 mm = suspect)."""
    from scipy.optimize import least_squares
    P = np.asarray(ext_scene()[0]); m = (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < box) & (P[:, 2] > zmin)
    Q = P[m]
    if len(Q) < 30: return None, None
    r = least_squares(lambda p: np.hypot(Q[:, 0] - p[0], Q[:, 1] - p[1]) - 0.039, list(xy[:2]), loss="soft_l1", f_scale=0.003)
    return r.x, float(np.median(np.abs(r.fun)))

def mug_fit(arm=1, xy=None, hz=0.34):
    """Wrist-cam mug model from a hover above xy (None = stay put): rim circle fit on bright low-saturation points
    z>0.07 (centre, R≈0.039, rim top), handle = bright points outside R+6 mm at z 0.02-0.07 -> unit direction u_h.
    Handle grasp point (memory recipe) = centre + 0.062*u_h, tip z 0.03, fingers tangential."""
    from scipy.optimize import least_squares
    if xy is not None and not hover(arm, xy, hz): return None
    pts, col = cloud(f"wrist{arm}")
    sat = col.max(1).astype(int) - col.min(1); br = col.mean(1)
    wm = (sat < 30) & (br > NEUTRAL["white"][0])
    c0 = np.asarray(xy if xy is not None else np.array(f.state()["tips"][str(arm)])[:2, 3])
    near = np.linalg.norm(pts[:, :2] - c0, axis=1) < 0.12
    rim = pts[wm & near & (pts[:, 2] > 0.07) & (pts[:, 2] < 0.13)]
    if len(rim) < 30: return None
    r = least_squares(lambda c: np.linalg.norm(rim[:, :2] - c[:2], axis=1) - c[2], [*rim[:, :2].mean(0), 0.04])
    c = r.x[:2]; R = abs(r.x[2])
    lo = pts[wm & near & (pts[:, 2] > 0.02) & (pts[:, 2] < 0.07)]
    dist = np.linalg.norm(lo[:, :2] - c, axis=1); h = lo[(dist > R + 0.006) & (dist < 0.075)]
    u = None
    if len(h) >= 10: v = h[:, :2].mean(0) - c; u = v / np.linalg.norm(v)
    return {"c": c.round(4).tolist(), "R": round(R, 4), "top": round(float(np.percentile(rim[:, 2], 90)), 3),
            "u_handle": None if u is None else u.round(3).tolist(), "handle_deg": None if u is None else round(float(np.degrees(np.arctan2(u[1], u[0]))), 1), "n_handle": len(h)}


def shelf5(arm=1, put=True, x=0.0, tilt=1.65, z=1.095, y_in=-0.58, y_out=-0.47, speed=0.03):
    """Top board (5, top 1.058) at its reach limit: only the front few cm are reachable (arm1 x~0 -> y_in -0.58,
    arm2 x 0.6-0.7 -> y_in -0.60). One chain from the front pose tilt_pose(x,-0.40,0.95,0,pi/2) up over the board
    edge (x,-0.42,1.10) to tilt `tilt` (1.65, fingers ~5 deg up; exact pi/2 has no chain) at tip z 1.095, then in
    to y_in. Every IK branch of the front pose is tried (nearest first) and the joint move from the current q to it
    must be gate-clear with tip >= 0.3 (a chain planned from the current branch can start on another branch and
    sweep a finger through board 5). put=True: holding a world-aligned cube (e.g. top-down at yaw 0) -> release,
    the cube lands ~1 cm beyond the tip. put=False: grasp at 20 N (cube centre ~1 cm beyond the tip). Retraces to the
    front pose; then park() (falls back to home_staged)."""
    P0 = tilt_pose(x, -0.40, 0.95, 0, np.pi / 2); P1 = tilt_pose(x, -0.42, 1.10, 0, np.pi / 2)
    P2 = tilt_pose(x, y_out, z, 0, tilt)
    poses = [P0] + interp_poses(P0, P1, 6) + interp_poses(P1, P2, 6) + \
            [tilt_pose(x, y, z, 0, tilt) for y in np.linspace(y_out, y_in, 12)[1:]]
    return shelf_chain(arm, poses, put, speed)


def shelf2(arm=2, put=True, x=0.5, y_in=-0.66, z=0.16, tilt=0.9, speed=0.03):
    """Board 2 (top 0.106, 0.37 m headroom): hand tilted `tilt` (0.9: tool z leans toward -y) from the front pose
    tilt_pose(x,-0.45,0.26,0,tilt) diagonally in to (x, y_in, z). Same put/take/retrace logic as shelf5 (shelf_chain)."""
    P0 = tilt_pose(x, -0.45, 0.26, 0, tilt); P1 = tilt_pose(x, y_in, z, 0, tilt)
    return shelf_chain(arm, [P0] + interp_poses(P0, P1, 12), put, speed)


def shelf_chain(arm, poses, put, speed=0.03):
    """Run ONE planned chain through `poses` (poses[0] = a pose in front of the shelf): every IK branch of poses[0]
    is tried (nearest first); the joint move there must be gate-clear with tip >= 0.3. Then release (put) or grasp
    (20 N), and retrace to poses[0]. Returns {'ok', 'width'}."""
    sl = slice(0, 7) if arm == 1 else slice(7, 14); q = np.array(f.state()["q14"])
    oth = [k for k in range(14) if not sl.start <= k < sl.stop]; P0 = poses[0]
    starts = [np.array(v["q14"]) for v in f.ik({str(arm): np.asarray(P0).tolist()}, q.tolist()).get(str(arm), [])
              if v.get("free") and _margin(np.array(v["q14"])[sl]) > 0.1]
    starts.sort(key=lambda g: np.abs(g - q)[sl].max())
    path = None
    for g in starts:
        g[oth] = q[oth]
        p = plan_chain(arm, poses, q=q, starts=[g])
        if p is None or min(_margin(np.array(pp)[sl]) for pp in p) < 0.05: continue  # arm1 board 2: a chain ending at q1 -2.745 latched tracking
        mids = [((1 - b) * q + b * g).tolist() for b in np.linspace(0, 1, 8)]
        if np.abs(g - q)[sl].max() > 0.02 and (not path_clear(q, g)[0] or
                min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) < min(0.3, np.asarray(P0)[2, 3] - 0.03)): continue
        path = []
        for pp in p: qq = q.copy(); qq[sl] = np.array(pp)[sl]; path.append(qq.tolist())
        break
    if path is None: return {"ok": False, "why": "no chain with a clear approach"}
    if np.abs(np.array(path[0]) - q).max() > 0.02:
        r = f.move(path=[q.tolist(), path[0]], speed=0.1)
        if not r.get("ok"): return {"ok": False, "stage": "approach", "r": str(r)[:200]}
    if not put: grip(arm, 0.075)
    r = f.move(path=path, speed=speed, stop_force=6)
    if not r.get("ok"): return {"ok": False, "stage": "in", "r": str(r)[:200]}
    if put: grip(arm, 0.075); time.sleep(1.0)
    else: grip(arm, 0.0, 20)
    w = f.state()["hands"][str(arm)]["width_m"]
    back = path[::-1]; back[0] = f.state()["q14"]
    r = f.move(path=back, speed=0.04)
    return {"ok": bool(r.get("ok")), "width": w}


def plan_family(arm, poses, minm=0.05, good=0.1, reach=False):
    """ONE joint chain through the whole pose list (grasp → carry → place), trying every free IK branch of poses[0].
    Returns (margin, [q14...]) of the best branch (margin = min joint-limit margin; stops early at >= good) or None.
    Plan the entire route of a held object in one piece: the branch chosen at the grasp decides what is reachable
    later (a mug grasped on one branch could not get deeper than y -0.58 into board 2).
    reach=True: only branches whose start reach_config can route to from the current config."""
    sl = slice(0, 7) if arm == 1 else slice(7, 14); q = np.array(f.state()["q14"]); best = None
    for v in f.ik({str(arm): np.asarray(poses[0]).tolist()}, q.tolist()).get(str(arm), []):
        g = np.array(v["q14"])
        if not v.get("free") or _margin(g[sl]) < 0.1: continue
        g[[k for k in range(14) if not sl.start <= k < sl.stop]] = q[[k for k in range(14) if not sl.start <= k < sl.stop]]
        p = plan_chain(arm, poses, q=q, starts=[g])
        if p is None: continue
        m = min(_margin(np.array(pp)[sl]) for pp in p)
        if m < minm or (best is not None and m <= best[0]): continue
        if reach and isinstance(reach_config(arm, p[0], run=False), dict): continue
        best = (m, [list(pp) for pp in p])
        if best and best[0] >= good: break
    return best


def reach_config(arm, q_goal, zmin=0.1, speed=0.15, run=True, q_from=None):
    """Joint-space route from the current config to an odd-branch config q_goal (e.g. a plan_family start) when
    transit() 'dips'. Tries: direct; HOME → (q1 of goal) → (goal wrist) → wC → [wD] → goal, wC from a (q2,q3,q4) grid
    and wD = goal with wC's q2,q4. Every segment must be path_clear with the tip above zmin. Returns the move result
    (or the waypoint list if run=False, {'ok': False} if none). q_from: plan from that config instead (run=False)."""
    import itertools
    sl = slice(0, 7) if arm == 1 else slice(7, 14); o = sl.start; q = np.array(f.state()["q14"] if q_from is None else q_from, float)
    qg = np.array(q_goal, float)
    oth = [k for k in range(14) if not o <= k < sl.stop]; qg[oth] = q[oth]
    cache = {}
    def ok(a, b):
        key = (a.tobytes(), b.tobytes())
        if key not in cache:
            mids = [((1 - t) * a + t * b).tolist() for t in np.linspace(0, 1, 12)]
            cache[key] = (min(np.array(T)[2, 3] for T in f.fk(q14s=mids)["tips"][str(arm)]) >= zmin) and path_clear(a, b)[0]
        return cache[key]
    h = q.copy(); h[sl] = HOME[sl]; w0 = h.copy(); w0[o] = qg[o]
    wB = w0.copy(); wB[o + 4:sl.stop] = qg[o + 4:sl.stop]
    seqs = [[q, qg], [q, h, w0, wB, qg]]
    for q2, q3, q4 in itertools.product((-0.79, -0.2, 0.2, 0.5, 0.9), (qg[o + 2], 0.0, 1.2, -1.2, 2.33, -2.33),
                                        (-2.9, -2.6, -2.2, -1.8)):
        wC = wB.copy(); wC[o + 1:o + 4] = (q2, q3, q4); wD = qg.copy(); wD[o + 1] = q2; wD[o + 3] = q4
        seqs += [[q, h, w0, wB, wC, qg], [q, h, w0, wB, wC, wD, qg]]
    for seq in seqs:
        seq = [s for i, s in enumerate(seq) if i == 0 or np.abs(s - seq[i - 1]).max() > 1e-3]
        if all(ok(a, b) for a, b in zip(seq, seq[1:])):
            return f.move(path=[s.tolist() for s in seq], speed=speed) if run else seq
    return {"ok": False, "why": "no waypoint route"}

def home_back(arm, speed=0.15):
    """Park from an odd branch (e.g. after route_carry): the reverse of reach_config's route HOME → here."""
    q = np.array(f.state()["q14"]); h = q.copy(); sl = slice(0, 7) if arm == 1 else slice(7, 14); h[sl] = HOME[sl]
    seq = reach_config(arm, q, run=False, q_from=h)
    if isinstance(seq, dict): return seq
    seq = seq[::-1]; seq[0] = q
    return f.move(path=[s.tolist() for s in seq], speed=speed)


def route_carry(arm, grasp, place, via=(), pre=(), tilt=0.0, yaw=0.0, pose_fn=None, above=0.14, lift=0.06, open_w=0.035, force=50, held=False,
                release_w=0.025, wmin=0.003, wmax=0.06, z_over=0.012, speed=0.03, run=True, home=True, zslack=0.008):
    """Grasp → carry → place as ONE plan_family chain (plan_graph fallback) at a fixed hand orientation (tilt_pose(.., yaw, tilt)); for
    objects that must keep their attitude (the mug pinched at the rim with tilt 0.9 stays upright throughout).
    above = lift height (or (at grasp, at place); 0.06 inside a shelf); grasp/place = TCP (x,y,z) at grasp / at expected placement contact; via = TCP waypoints between the two lifts (any point may be (x,y,z,yaw,tilt) to change attitude en route, e.g. a rod: pose_fn=roll_pose); pre = TCP waypoints before the grasp descent (e.g. the shelf front: the chain start must be reachable from HOME).
    Reaches the chain's branch with reach_config, descends with stop_force 4, grips `force`, checks the width, carries,
    lowers to z-z_over with stop_force 5, opens to release_w, lifts `lift`, and (home) retraces the route and parks.
    held=True: the hand already holds the object at `grasp` (use above=(0, ..)), so it is not opened first.
    zslack: if the grasp descent stops more than this above grasp z, back off instead of gripping (None disables).
    run=False: return the plan only. Verified: mug (rim pinch, tilt 0.9, 50 N) shelf board 2 ↔ table with arm1."""
    pf = pose_fn or tilt_pose
    P = lambda p: pf(p[0], p[1], p[2], p[3] if len(p) > 3 else yaw, p[4] if len(p) > 4 else tilt)
    (gx, gy, gz), ge = grasp[:3], tuple(grasp[3:]); (px, py, pz), pe = place[:3], tuple(place[3:])
    ag, ap = above if np.ndim(above) else (above, above)
    down = []
    pre = [tuple(v) for v in pre] + [(gx, gy, gz + ag) + ge]
    for a, b in zip(pre, pre[1:]): down += interp_poses(P(a), P(b), max(3, int(np.linalg.norm(np.subtract(b[:3], a[:3])) / 0.02)))[:-1]
    down += [P((gx, gy, z) + ge) for z in np.linspace(gz + ag, gz, 6)]
    pts = [(gx, gy, gz + ag) + ge] + [tuple(v) for v in via] + [(px, py, pz + ap) + pe]
    carry = [P((gx, gy, z) + ge) for z in np.linspace(gz, gz + ag, 6)][1:]
    nseg = lambda a, b: max(3, int(np.linalg.norm(np.subtract(b[:3], a[:3])) / 0.02),
                            int(np.abs(np.subtract(P(b)[:3, :3], P(a)[:3, :3])).max() / 0.08))
    for a, b in zip(pts, pts[1:]): carry += interp_poses(P(a), P(b), nseg(a, b))[1:]
    put = [P((px, py, z) + pe) for z in np.linspace(pz + ap, pz - z_over, 7)][1:]
    best = plan_family(arm, down + carry + put, reach=True)
    if best is None:  # graph fallback (all branches + self-motion; poses may repeat for self-motion steps)
        qn = np.array(f.state()["q14"])
        g = plan_graph(arm, down + carry + put, q=qn, tries=12,
                       start_ok=lambda c: isinstance(reach_config(arm, c, run=False), list))
        if g is None: return {"ok": False, "why": "no branch for the whole route"}
        best = (None, [list(map(float, c)) for _, c in g]); ix = [i for i, _ in g]
    else: ix = list(range(len(best[1])))
    ch = best[1]; nd, nc = len(down), len(carry)
    Lk = lambda k: max(j for j, i in enumerate(ix) if i == k)   # last config at pose k
    Fk = lambda k: min(j for j, i in enumerate(ix) if i == k)   # first config at pose k
    if not run: return {"ok": True, "margin": best[0], "chain": ch, "idx": ix}
    r = reach_config(arm, ch[0])
    if not r.get("ok"): return {"ok": False, "stage": "reach", "r": str(r)[:200]}
    if not held: grip(arm, open_w)  # held=True: already holding at `grasp` (it once dropped a held ball here)
    seg = lambda a, b: [f.state()["q14"]] + ch[Lk(a) + 1:Lk(b - 1) + 1]
    r = f.move(path=seg(0, nd), speed=speed, stop_force=4)
    if f.state()["fault"]: return {"ok": False, "stage": "descend", "r": str(r)[:200]}
    zt = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if zslack is not None and not held and zt - gz > zslack:  # stopped on top of something (a pad on a rod squeezes it out): back off
        f.move(path=[f.state()["q14"]] + ch[:Lk(nd - 1) + 1][::-1][1:], speed=speed)
        return {"ok": False, "stage": "descend_high", "z": round(zt, 4)}
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    if not wmin < w < wmax:
        grip(arm, open_w); f.move(path=[f.state()["q14"]] + ch[:Lk(nd - 1) + 1][::-1][1:], speed=speed)
        return {"ok": False, "stage": "grasp", "width": w}
    r = f.move(path=seg(nd - 1, nd + nc), speed=speed)
    if not r.get("ok"): return {"ok": False, "stage": "carry", "r": str(r)[:200], "width": w}
    r = f.move(path=seg(nd + nc - 1, len(ch)), speed=0.02, stop_force=5)
    T = np.array(f.state()["tips"][str(arm)]); zc = T[2, 3]
    if f.state()["fault"]: return {"ok": False, "stage": "place", "r": str(r)[:200]}
    grip(arm, release_w); time.sleep(0.8)
    T[2, 3] += lift; r2 = line(arm, T, n=4, speed=0.03)
    out = {"ok": bool(r2.get("ok")), "contact_z": round(float(zc), 3), "stopped": not r.get("ok"), "width": w}
    if home and r2.get("ok"):  # retrace the (empty-hand) route to the chain start, then the reach route backwards
        back = [f.state()["q14"]] + ch[Lk(nd + nc - 1):Fk(nd + 5) - 1:-1] + ch[Lk(nd - 6)::-1]
        r3 = f.move(path=back, speed=0.08)
        out["home"] = bool(r3.get("ok") and home_back(arm).get("ok"))
    return out


def shelf_peek(arm=1, x=0.35, y=-0.45, z=0.30, tilt=0.9, slabs=((0.115, 0.2), (0.2, 0.3)), park_after=True):
    """Look under board 3 from tilt_pose(x,y,z,0,tilt) (hand leaning in toward -y) and return the shelf points in
    each z slab as {(lo,hi): {'n','x':(min,max),'y':(min,max),'zmax'}}. Unlike shelf_scan this sees any colour
    (e.g. the grey brick). The wrist cloud reads board-2 things about 8 mm high (brick top 0.196 vs 0.188 expected).
    Verified: brick_grey at x 0.32-0.38, y -0.78..-0.59 with cube_blue on it (slab 0.2-0.3: top 0.247). ~20 s, bg."""
    r = jump_to(arm, tilt_pose(x, y, z, 0, tilt), zmin=0.25)
    out = {"ok": bool(r.get("ok"))}
    if r.get("ok"):
        P, _ = cloud(f"wrist{arm}")
        s = P[(P[:, 1] < -0.55) & (P[:, 1] > -0.85) & (P[:, 0] > -0.06) & (P[:, 0] < 0.75)]  # no pillars/back wall
        for lo, hi in slabs:
            t = s[(s[:, 2] > lo) & (s[:, 2] < hi)]
            if len(t) > 30:
                out[(lo, hi)] = {"n": len(t), "x": (round(float(t[:, 0].min()), 3), round(float(t[:, 0].max()), 3)),
                                 "y": (round(float(t[:, 1].min()), 3), round(float(t[:, 1].max()), 3)), "zmax": round(float(t[:, 2].max()), 3)}
    if park_after: park(arm)
    return out


def handle_carry(arm, c0, s0, c1, s1, tilt=1.5, lift=0.027, ap=0.02, out=0.17, run=True, **kw):
    """Carry the mug (handle toward +y) upright by a HORIZONTAL handle grasp: route_carry at `tilt` (≈1.5-1.75,
    fingers pointing -y, close axis x). c0/c1 = mug centre xy, s0/s1 = support top z (table 0, shelf BOARD_TOP[b]).
    Grasp TCP = (cx, cy+0.05, s+0.04). Route: lift `lift`, back +y by `out`, over, in at s1+0.04+ap, down to contact.
    After the release it retracts +y 0.12 and parks (a vertical lift would drag the mug by its handle).
    No pivot: contact within 1 mm of prediction. From board 5 use lift≈0.01 (no IK above TCP z≈1.11). Verified board 3→4 (tilt 1.5) and 4→5 (tilt 1.75, x 0.12 only).
    run=False → the route_carry plan. ~2 min → bg."""
    g = (c0[0], c0[1] + 0.05, s0 + 0.04); p = (c1[0], c1[1] + 0.05, s1 + 0.04)
    via = [(g[0], g[1], g[2] + lift), (g[0], g[1] + out, g[2] + lift), (p[0], p[1] + out, p[2] + ap)]
    r = route_carry(arm, g, p, pre=[(g[0], g[1] + out, g[2])], via=via, tilt=tilt, above=(0.0, ap),
                    open_w=0.04, wmin=0.004, wmax=0.025, release_w=0.04, lift=0.0, home=False, run=run, **kw)
    if not run or not r.get("ok"): return r
    T = np.array(f.state()["tips"][str(arm)]); T[1, 3] += 0.12
    r["retract"] = bool(line(arm, T, n=6, speed=0.03).get("ok"))
    r["park"] = bool(park(arm).get("ok"))
    return r


BASES = {1: np.array([-0.05, 0.0]), 2: np.array([0.70, 0.0])}


def can_reach(arm, x, y, z=0.02, dmin=0.37, dmax=0.65):
    """Top-down table reach rule of thumb: reach_ok count >= 8 and horizontal distance from the base in [dmin, dmax]
    (low vertical chains need >= 0.37 m; beyond ~0.65 they get marginal). For raised tops pass z and dmax larger."""
    d = float(np.hypot(*(np.array([x, y]) - BASES[arm])))
    return reach_ok(arm, x, y, z) >= 8 and dmin <= d <= dmax


def free_spot(arms, near, pts=None, half=0.07, zmax=0.012, step=0.02, dmax=0.65):
    """Nearest point to `near` on the open table where a (2*half)^2 square is empty in the ext heightmap
    (max z < zmax; unseen cells count as blocked) and every arm in `arms` can_reach() it. For hand-offs/parking."""
    if pts is None: pts, _ = ext_scene()
    H = heightmap(pts); x0, y0, res = -0.3, -0.2, 0.01; k = int(round(half / res))
    best = None
    for x in np.arange(-0.25, 1.0, step):
        for y in np.arange(0.12, 0.9, step):
            i, j = int(round((x - x0) / res)), int(round((y - y0) / res))
            if i - k < 0 or j - k < 0 or i + k >= H.shape[0] or j + k >= H.shape[1]: continue
            w = H[i - k:i + k + 1, j - k:j + k + 1]
            if np.isnan(w).mean() > 0.2 or np.nanmax(w) > zmax: continue
            if not all(can_reach(a, x, y, dmax=dmax) for a in arms): continue
            d = np.hypot(x - near[0], y - near[1])
            if best is None or d < best[0]: best = (d, (round(float(x), 3), round(float(y), 3)))
    return None if best is None else best[1]


def relocate(name, dest, park_after=True, yaw=None, strict=False, ymin=0.1):
    """Move cube `name` to dest = (x, y) on the table or (x, y, ztop) of a support (see _relocate). ymin = the y cut
    for finding objects in the ext cloud (-0.55 to reach cubes in front of the shelf / in the teal bin)."""
    global OBJ_YMIN
    old = OBJ_YMIN; OBJ_YMIN = ymin
    try: return _relocate(name, dest, park_after, yaw, strict)
    finally: OBJ_YMIN = old

def _relocate(name, dest, park_after=True, yaw=None, strict=False, _hop=False):
    """Move cube `name` to dest = (x, y) on the table or (x, y, ztop) of a support, choosing the arm by reach;
    if no single arm reaches both ends, hand off through a free_spot() both arms reach. Uses stack_cube.
    A table cube no arm reaches top-down (a base dead zone) first hops with tilt_relocate (zg 0.035) to a free_spot of the dest arm."""
    pts, col = ext_scene(); o = find(name, pts, col)
    if o is None: return {"ok": False, "why": f"{name} not found"}
    sx, sy = o["xy"]; dz = dest[2] if len(dest) > 2 else -0.008
    dz_r = min(0.30, max(0.02, dz + 0.03)); dmax = 0.65 if dz < 0.05 else 0.8
    src = [a for a in (1, 2) if can_reach(a, sx, sy, dmax=0.8 if o["ztop"] > 0.1 else 0.65)]
    dst = [a for a in (1, 2) if can_reach(a, dest[0], dest[1], dz_r, dmax=dmax)]
    if not dst:  # rule of thumb too strict near a base (a basket slot 0.34 m from arm1 worked): try a real vertical chain
        dst = [a for a in (1, 2) if any(vertical_path(a, dest[0], dest[1], dz + 0.03, 0.42, y_) is not None
                                         for y_ in ((yaw, yaw + np.pi) if yaw is not None else (0.0, np.pi / 2)))]
    if not src:  # same fallback for the source (a cube in the basket 0.30 m from arm1's base)
        src = [a for a in (1, 2) if any(vertical_path(a, sx, sy, o["ztop"] - 0.02, 0.42, y_) is not None for y_ in (0.0, np.pi / 2))]
    both = [a for a in src if a in dst]
    if both:
        r = stack_cube(both[0], name, tuple(dest), yaw=yaw, strict=strict); park_after and park(both[0]); return dict(r, arms=[both[0]])
    if not src and dst and o["ztop"] < 0.07 and not _hop:  # table cube in a dead zone: tilted-grasp hop (verified by hand for both arms)
        oy = yaw_of(name, pts, col)[0]; spot = free_spot((dst[0],), near=((sx + dest[0]) / 2, (sy + dest[1]) / 2), pts=pts)
        if spot is None: return {"ok": False, "why": "no hop spot"}
        for a in sorted((1, 2), key=lambda k: np.hypot(sx - BASES[k][0], sy - BASES[k][1])):
            for ys in (oy, oy + np.pi / 2, oy - np.pi / 2, oy + np.pi):
                r = tilt_relocate(a, (sx, sy), ys, spot, zg=0.035)
                if r.get("ok") or r.get("stage") not in ("jump", "chain"): break
            if r.get("ok"): break
            if r.get("stage") not in ("jump", "chain"): return dict(r, stage="hop")
        if not r.get("ok"): return dict(r, stage="hop")
        return dict(_relocate(name, dest, park_after, yaw, strict, _hop=True), hop=(a, spot))
    if not src or not dst: return {"ok": False, "why": "unreachable", "src": src, "dst": dst}
    a, b = src[0], dst[0]
    spot = free_spot((a, b), near=((sx + dest[0]) / 2, (sy + dest[1]) / 2), pts=pts)
    if spot is None: return {"ok": False, "why": "no hand-off spot"}
    r = stack_cube(a, name, spot); park(a)
    if not r.get("ok"): return dict(r, stage="to hand-off", spot=spot)
    r = stack_cube(b, name, tuple(dest), yaw=yaw, strict=strict)
    if park_after: park(b); park(a)  # b's transit may have stow()ed a
    return dict(r, arms=[a, b], spot=spot)


def move_brick(arm, sxy, sang, ztop, dxy, dang=None, dz=-0.008, depth=0.032, h=0.09, park_after=True, hover=0.3):
    """Move a brick standing on its long edge (0.05 thick → fits the 0.08 hand): grasp its centre sxy top-down,
    close axis ⟂ its long axis `sang`, TCP `depth` below its top `ztop`; set it down at dxy with long axis `dang`
    (default = sang; only yaw vs yaw+π is chosen — never best_yaw, whose π/2 options close along the long side)
    on a support of tip-z top `dz` (table -0.008) via place_contact. Keeps holding if no force stop."""
    T = np.array(f.state()["tips"][str(arm)]); cur = np.arctan2(T[0, 0], -T[1, 0])
    near = lambda y: min((y, y + np.pi, y - np.pi), key=lambda v: abs(np.angle(np.exp(1j * (v - cur)))))
    ys = near(sang - np.pi / 2)
    r = grasp_at(arm, sxy[0], sxy[1], ztop - depth, ys, width=0.08)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not r.get("ok") or not 0.038 < w < 0.065:  # orange T 0.047 may read <0.045
        grip(arm, 0.08); return {"ok": False, "stage": "grasp", "width": w}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = hover  # straight up first: the carried brick clears any tall structure
    if not line(arm, T, n=6, speed=0.08).get("ok"):  # far source (~0.7 m): slide at the grasp-chain top toward dxy, then lift
        T = np.array(f.state()["tips"][str(arm)]); s0 = T[:2, 3].copy(); b = np.array(BASES[arm])
        for k in np.linspace(0.1, 1, 10):
            p = s0 + k * (np.asarray(dxy) - s0)
            if np.linalg.norm(p - b) < 0.58: break
        T[:2, 3] = p
        if not line(arm, T, n=8, speed=0.06).get("ok"): return {"ok": False, "stage": "slide", "width": w}
        T[2, 3] = hover
        if not line(arm, T, n=5, speed=0.06).get("ok"): return {"ok": False, "stage": "lift", "width": w}
    yd = ys + np.angle(np.exp(1j * ((sang if dang is None else dang) - sang)))  # rotate the held brick by the wrapped difference
    r = place_contact(arm, dxy[0], dxy[1], dz + h - depth, yd, over=0.01, hover=hover, speed=0.03, stop_force=5, alt_yaws=[yd + np.pi])
    if r.get("ok") and park_after: park(arm)
    return dict(r, width=w)


SHELF_X = {1: {2: 0.25, 3: 0.2, 4: 0.2, 5: 0.0}, 2: {2: 0.5, 3: 0.5, 4: 0.5, 5: 0.65}}  # verified put/take columns


def shelf_store(name, board, arm=1, x=None, on=0.0, yaw=None):
    """Pick cube `name` top-down and put it on shelf board 2-5 at column x (default SHELF_X). The grasp keeps the cube
    aligned to the hand axes, and the tilt_pose hands are world-axis-aligned, so no yaw pre-alignment is needed."""
    x = SHELF_X[arm][board] if x is None else x
    r = pick(arm, name, yaw_hint=yaw)  # yaw: e.g. -0.744-pi/2 for a cube in the basket row (fingers between neighbours)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not r.get("ok") or not 0.04 < w < 0.056: return {"ok": False, "stage": "pick", "r": str(r)[:200], "width": w}
    if board in (3, 4): r = shelf_put(arm, x, board, on=on)
    elif board == 5: r = shelf5(arm, True, x=x, tilt=1.75, y_in=-0.60 if arm == 1 else -0.61)
    else: r = shelf2(arm, True, x=x, y_in=-0.62 if arm == 1 else -0.66)
    if r.get("ok"): jump_to(arm, down(0.3 if arm == 1 else 0.5, -0.3, 0.40, 0), zmin=0.2); park(arm)
    return dict(r, board=board, x=x)


def shelf_fetch(label, dest, arm=1, yaw=None, strict=False, at=None):
    """shelf_scan for `label` (boards 2-5), take it with `arm`, set it down world-aligned on the table in front of
    the arm, then relocate() it to dest (as in relocate). Board 2 takes are tilted 0.9 → set down at tilt -0.67.
    at = {'x','y','ztop','board'} skips the scan (e.g. from shelf_peek for a cube on the board-2 brick, which the scan misses)."""
    views = ((SHELF_X[arm][2], 0.26, 0.9, -0.45), (0.3, 0.68), (0.15, 1.0), (0.45, 1.0))  # board-2 view first: reached last it was skipped
    hits = [dict(at, label=label)] if at else [d for d in shelf_scan(arm, park_after=False, views=views) if d["label"] == label]
    if not hits: jump_to(arm, down(0.3, -0.3, 0.40, 0), zmin=0.2); park(arm); return {"ok": False, "why": "not on the shelf"}
    d = hits[0]; x, y, b = d["x"], d["y"], d["board"]
    if not at: park(arm)  # from a high scan view the shelf-front approach has no clear joint move (board 2)
    if b in (3, 4): r = shelf_take(arm, x, b, depth=y + 0.01, on=0.05 * round((d["ztop"] - BOARD_TOP[b] - 0.05) / 0.05))
    elif b == 5: r = shelf5(arm, False, x=x, tilt=1.75, y_in=max(y + 0.004, -0.63))
    else: r = shelf2(arm, False, x=x, y_in=y - 0.003, z=d["ztop"] - 0.022)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not r.get("ok") or not 0.04 < w < 0.056:
        return {"ok": False, "stage": "take", "r": str(r)[:200], "width": w, "scan": d}
    sx, sy = (0.39, 0.12) if arm == 1 else (0.55, 0.25)
    if b == 2:  # held rotated 0.9 about the finger axis: tilt -0.67 re-aligns it with the world
        # spots must be free (brick_orange_1 sat under (0.39,0.12)); arm2 has no tilt -0.67 chain at (0.55,0.25)/(0.5,0.3)
        for sx, sy in ((0.26, 0.2), (0.45, -0.05), (0.39, 0.12), (0.3, 0.2)):
            ch = plan_chain(arm, [tilt_pose(sx, sy, z, 0, -0.67) for z in np.linspace(0.30, 0.035, 6)])
            if ch is not None: break
        q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14); H = q.copy(); H[sl] = np.asarray(HOME)[sl]
        f.move(path=[q.tolist(), H.tolist()], speed=0.1)  # from the shelf front the tilt flip has no direct clear path
        r = reach_config(arm, ch[0]) if ch is not None else {"ok": False}
        if r.get("ok"): r = run_path(arm, ch, range(1, 6), speed=0.03, stop_force=5)  # line() reports 'ik jump' here
        if f.state()["fault"]: f.recover()
        if np.array(f.state()["tips"][str(arm)])[2, 3] > 0.05: return {"ok": False, "stage": "set down (holding)", "scan": d}
        grip(arm, 0.075); time.sleep(0.5); run_path(arm, ch[::-1], range(1, 6), speed=0.08)
    else:
        r = jump_to(arm, down(sx, sy, 0.40, 0), zmin=0.15)
        if not r.get("ok"): return {"ok": False, "stage": "turn down (holding)", "scan": d}
        r = place_contact(arm, sx, sy, 0.03, 0, over=0.012, hover=0.4, speed=0.04, stop_force=4)  # contact ≈0.026 (over 0 reached 0.030 with no stop)
        if not r.get("ok"): return {"ok": False, "stage": "set down (holding?)", "r": r, "scan": d}
    park(arm)
    return dict(relocate(label, dest, yaw=yaw, strict=strict), scan=d)


def side_dir(c, ang, back, z, pitch):
    """Horizontal-ish side pose: tool z along d=(cos ang, sin ang) pitched `pitch` down, close axis horizontal ⟂ d,
    TCP `back` short of point c (xy) along d, at height z."""
    d = np.array([np.cos(ang), np.sin(ang)]); zt = np.r_[d * np.cos(pitch), -np.sin(pitch)]; yt = np.r_[d[1], -d[0], 0]
    xt = np.cross(yt, zt)
    if xt[2] < 0: yt = -yt; xt = np.cross(yt, zt)
    T = np.eye(4); T[:3, 0] = xt; T[:3, 1] = yt; T[:3, 2] = zt; T[:3, 3] = np.r_[np.asarray(c, float) - d * back, z]; return T

def chord_grasp(arm, c, ang=0.0, pitch=0.3, back=0.025, z=0.062, force=20, go=True, pre=0.12, zs=(0.2, 0.15, 0.1)):
    """Side grasp of a cylinder too wide for a centred grip (jar Ø0.092): open 0.08, slide in along d to `back`
    short of the axis c, grip (stops ≈0.079). Returns the plan (list of q14; reverse it to leave: chord_release). bg.
    zs = approach heights above the pre point (arm2 pointing away from its base self-collides link2/link6 at z ≥0.15:
    use zs=(0.1,))."""
    P = [side_dir(c, ang, pre, zz, pitch) for zz in tuple(zs) + (z,)] + [side_dir(c, ang, b, z, pitch) for b in np.linspace(pre, back, 6)[1:]]  # pre ≥0.065 clears the Ø0.10 lid
    park(arm); path = plan_home(arm, P, zmin=0.1)
    if path is None or not go: return path
    n0 = len(zs); grip(arm, 0.08, 20); run_path(arm, path, list(range(n0)), speed=0.3)
    for idx, sp in (([n0, n0 + 1], 0.05), (list(range(n0 + 2, len(P))), 0.02)):
        r = run_path(arm, path, idx, speed=sp, stop_force=8)
        if (r.get("contact") or {}).get("stopped") or not r.get("ok"): return {"ok": False, "why": "contact on approach", "path": path}
    grip(arm, 0.0, force); return path

def chord_release(arm, path):
    grip(arm, 0.08, 20); run_path(arm, path, [7, 6, 5, 4], speed=0.03); run_path(arm, path, [3, 2, 1, 0], speed=0.2); return park(arm)

# --- jar tip-up by arc push (see SEMANTIC_MEMORY Jar) ---
def lean(T, a):
    """Rotate pose T's orientation about the world y axis by a (TCP fixed); a<0 moves the flange toward -x."""
    c, s_ = np.cos(a), np.sin(a); T = np.array(T, float).copy()
    T[:3, :3] = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]) @ T[:3, :3]; return T

def hook_pull(arm, c, n, u_off, d, hw, yaw=None, tilt=-0.4, s_extra=0.047, z=0.015, stop_force=15):
    """Hook-pull a low flat object away from a wall: a closed hand, tilted so the fingertip LEADS (wrist toward the
    robot), goes down behind the far face (tip at c + u*u_off + n*(hw+s_extra), z 0.015) and drags along -n by d.
    n = unit normal of the far face (toward the wall), hw = half width along n. The finger's near face slopes, so it
    touches the top edge ≈1.5 cm before the tip would (s_extra 0.047 at tilt -0.4 leaves ≈1.7 cm clearance).
    yaw defaults to the close axis along the face. Planned with plan_home and run from park. Returns the final tip."""
    c = np.asarray(c, float); n = np.asarray(n, float) / np.linalg.norm(n); u = np.array([n[1], -n[0]])
    if yaw is None: yaw = float(np.arctan2(u[1], u[0]))
    tip = c + u * u_off + n * (hw + s_extra)
    P = [tilt_pose(tip[0], tip[1], zz, yaw, tilt) for zz in (0.13, 0.10, 0.07, 0.045, 0.03, z)]
    P += [tilt_pose(*(tip - n * s), z, yaw, tilt) for s in np.arange(0.01, d + 1e-6, 0.01)]
    grip(arm, 0.0, 20); park(arm)
    path = plan_home(arm, P, zmin=0.1)
    if path is None: return {"ok": False, "why": "no plan"}
    run_path(arm, path, [0], speed=0.3)
    r = run_path(arm, path, list(range(1, 6)), speed=0.03, stop_force=5)
    if (r.get("contact") or {}).get("stopped"): park(arm); return {"ok": False, "why": "hit on descent"}
    r = run_path(arm, path, list(range(6, len(P))), speed=0.02, stop_force=stop_force)
    T = np.array(f.state()["tips"][str(arm)]); T2 = T.copy(); T2[2, 3] += 0.10
    line(arm, T2, n=4, speed=0.05); park(arm)
    return {"ok": True, "stopped": (r.get("contact") or {}).get("stopped"), "tip": T[:3, 3].round(3).tolist()}


def rot_about(T, piv, axis, th):
    """Pose T rigidly rotated by th (rad) about the world line through piv along axis (right-hand rule)."""
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K; T = np.asarray(T, float); out = np.eye(4)
    out[:3, :3] = R @ T[:3, :3]; out[:3, 3] = np.asarray(piv, float) + R @ (T[:3, 3] - np.asarray(piv, float)); return out


def pivot_path(arm, T0, piv, axis, degs, q0):
    """Joint path (jac_follow, continuous) that carries grasp pose T0 about a pivot line (e.g. tipping a box about
    its bottom edge). degs = increasing angles in degrees (use 1° steps where jac_follow reports big joint jumps);
    q0 = a free IK config at T0. Returns jac_follow's dict."""
    return jac_follow(arm, [rot_about(T0, piv, axis, np.radians(d)) for d in degs], q14=q0, iters=5)


def rod_swing(arm, pivot, pinch, th1, h=0.31, open_w=0.075, force=40, dth=np.radians(3), z_end=0.015,
              speed=0.03, run=True):
    """Swing a lying rod about its far end (which stays on the table as the pivot). The hand pinches top-down near
    the other end (closing axis ⟂ rod; the pinch acts as a pin, so the rod tilts in the pads). It lifts the pinch
    along the sphere |TCP - pivot| = L to height h, arcs the rod's azimuth from its current angle to th1 in dth
    steps, and lowers on the sphere to z_end with stop_force 6. Then it opens, lifts 0.1 and parks.
    pivot/pinch = 3D rod-axis points (x, y, z_axis). Use it to get a rod out of a cramped spot (a brick or cube
    beside its centre): clear the swept sector first (the rod is ≥0.05 up everywhere >0.1 m from the pivot
    at h 0.31). One plan (plan_family, plan_graph fallback); run=False returns the plan."""
    pv, pc = np.asarray(pivot, float), np.asarray(pinch, float)
    L = float(np.linalg.norm(pc - pv)); th0 = float(np.arctan2(pc[1] - pv[1], pc[0] - pv[0]))
    def S(th, z):
        r = np.sqrt(max(L ** 2 - (z - pv[2]) ** 2, 0.0))
        return down(pv[0] + r * np.cos(th), pv[1] + r * np.sin(th), z, th + np.pi / 2)
    hov = [down(pc[0], pc[1], z, th0 + np.pi / 2) for z in np.linspace(pc[2] + 0.12, pc[2], 7)]
    lift = [S(th0, z) for z in np.linspace(pc[2], h, 12)][1:]
    arc = [S(th, h) for th in np.linspace(th0, th1, max(2, int(abs(th1 - th0) / dth)) + 1)][1:]
    low = [S(th1, z) for z in np.linspace(h, z_end, 12)][1:]
    poses = hov + lift + arc + low
    best = plan_family(arm, poses, reach=True)
    if best is None:
        g = plan_graph(arm, poses, q=np.array(f.state()["q14"]), tries=12,
                       start_ok=lambda c: isinstance(reach_config(arm, c, run=False), list))
        if g is None: return {"ok": False, "why": "no plan", "at": PLAN_WHY if "PLAN_WHY" in globals() else None}
        ch = [list(map(float, c)) for _, c in g]; ix = [i for i, _ in g]
    else: ch = best[1]; ix = list(range(len(ch)))
    if not run: return {"ok": True, "chain": ch, "idx": ix, "L": L, "th0": th0}
    nh, nl, na = len(hov), len(lift), len(arc)
    last = lambda k: max(j for j, i in enumerate(ix) if i == k)
    seg = lambda a, b: [f.state()["q14"]] + ch[last(a) + 1:last(b - 1) + 1]
    r = reach_config(arm, ch[0])
    if not r.get("ok"): return {"ok": False, "stage": "reach", "r": str(r)[:200]}
    grip(arm, open_w)
    r = f.move(path=seg(0, nh), speed=speed, stop_force=4)
    if f.state()["fault"]: return {"ok": False, "stage": "descend", "r": str(r)[:200]}
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.015 < w < 0.04:
        grip(arm, open_w); return {"ok": False, "stage": "grasp", "width": w}
    r = f.move(path=seg(nh - 1, nh + nl + na), speed=speed)
    if not r.get("ok"): return {"ok": False, "stage": "swing (HOLDING - do not open)", "r": str(r)[:200], "width": w}
    r = f.move(path=seg(nh + nl + na - 1, len(poses)), speed=0.02, stop_force=6)
    if f.state()["fault"]: return {"ok": False, "stage": "lower (HOLDING)", "r": str(r)[:200]}
    T = np.array(f.state()["tips"][str(arm)]); zc = float(T[2, 3])
    grip(arm, 0.06); time.sleep(0.8)
    T[2, 3] += 0.10; r2 = line(arm, T, n=4, speed=0.03)
    park(arm)
    return {"ok": bool(r2.get("ok")), "contact_z": round(zc, 3), "stopped": not r.get("ok"), "width": w}


def rod1_clear(arm, chain, half=0.285, rad=0.012, r=0.07, hand_skip=0.13, n=25, d_t=(1, 0, 0), c_t=(0, 0, 0)):
    """One-hand centre-held rod (axis = TCP ± half along tool x: a pinch ⟂ the rod keeps it on tool x, also under
    roll_pose) vs both arms' link capsules (radius r; the holding hand's points within hand_skip of its TCP are
    skipped) and the OBST boxes. chain = list of q14. Returns the worst config as a dict (i, link clearance,
    obst name/penetration, lowest rod z). A rod pitched in the pads: d_t = its unit direction in the tool frame,
    c_t = the pinch point in the tool frame (e.g. (0,0,-0.024) when the axis sits 2.4 cm above the TCP)."""
    tips = f.fk(q14s=[list(map(float, q)) for q in chain])["tips"]
    boxes = [(k, np.array(v[0]), np.array(v[1]), np.array(v[2])) for k, v in OBST.items()]
    worst = {"link": np.inf, "obst": None, "zmin": np.inf}
    for i, q in enumerate(chain):
        T = np.array(tips[str(arm)][i]); c, d = T[:3, 3] + T[:3, :3] @ np.array(c_t, float), T[:3, :3] @ np.array(d_t, float)
        R = c + np.outer(np.linspace(-half, half, n), d)
        q = np.asarray(q, float)
        for a in (1, 2):
            P = link_pts(a, q[(a - 1) * 7:a * 7])[3:]
            if a == arm: P = P[np.linalg.norm(P - c, axis=1) > hand_skip]
            dd = np.linalg.norm(P[:, None] - R[None], axis=2).min() - r - rad
            if dd < worst["link"]: worst.update(link=float(dd), link_i=i, link_arm=a)
        for k, bc, bR, bh in boxes:
            loc = np.abs((R - bc) @ bR) - bh - rad
            pen = loc.max(1).min()
            if pen < 0 and (worst["obst"] is None or pen < worst["obst"][1]): worst["obst"] = (k, float(pen), i)
        zm = float(R[:, 2].min() - rad)
        if zm < worst["zmin"]: worst.update(zmin=zm, z_i=i)
    return worst


def rod_pinch(arm, c, ang, hover=0.22, z=0.011, force=40, zmax=0.014):
    """Centre pinch of a rod lying on the table (verified, arm2 held 0.0286): hover over c (yaw ang-pi/2), refit the
    rod's local x/y offset from that wrist view (white low-sat points 0.012<z<0.035 within 3 cm of c), line down to 0.06,
    then slowly to TCP z with stop_force 4; abort (lift, return) if the tip stopped above zmax (a pad on the rod top
    squeezes it out), else grip and report width + lift-check torque. Returns {'ok','c','width','z','tq'}."""
    yw = ang - np.pi / 2; d = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-d[1], d[0]])
    r = jump_to(arm, down(c[0], c[1], hover, yw))
    if not r.get("ok"): return {"ok": False, "stage": "hover", "r": str(r)[:150]}
    p, col = cloud(f"wrist{arm}"); col = col.astype(int)
    m = ((p[:, 2] > 0.012) & (p[:, 2] < 0.035) & (col.max(1) - col.min(1) < 25) & (col.mean(1) > 150)
         & (np.linalg.norm(p[:, :2] - c[:2], axis=1) < 0.03))
    if m.sum() < 50: return {"ok": False, "stage": "refit", "n": int(m.sum())}
    off = float(np.median((p[m, :2] - c[:2]) @ n)); c = np.asarray(c[:2], float) + off * n
    grip(arm, 0.078)
    if not line(arm, down(c[0], c[1], 0.06, yw), n=5, speed=0.05).get("ok"):  # 'ik jump' from the hover branch
        if not descend(arm, c[0], c[1], 0.06, SAFE_Z, yw).get("ok"): return {"ok": False, "stage": "approach", "c": c.tolist()}
    line(arm, down(c[0], c[1], z, yw), n=6, speed=0.015, stop_force=4)
    zt = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if zt > zmax:
        line(arm, down(c[0], c[1], 0.10, yw), n=4, speed=0.03); return {"ok": False, "stage": "descend", "z": zt, "c": c.tolist()}
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.015 < w < 0.04: return {"ok": False, "stage": "grasp", "width": w, "c": c.tolist()}
    line(arm, down(c[0], c[1], 0.06, yw), n=4, speed=0.02)
    tq = np.round(f.state()["wrench"][str(arm)][0:2], 2).tolist()  # [mx,my,mz,fx,fy,fz]; ≈0 when centred
    return {"ok": True, "c": c.tolist(), "width": w, "z": zt, "tq": tq}



def uv_grid(arm, c, ang, hu=0.13, hv=0.095, cell=0.01, hz=0.40, show_=True, at=None):
    """Max-height grid (mm) of the wrist cloud in a box frame (rows u from -hu, cols v from -hv), taken from a hover over c.
    It shows cube tilts, gaps and walls to within about 1 cm (e.g. the grey basket: c (-0.140,0.306), ang -0.671).
    at = hover xy (default c); hover off to one side when the hand holds something that would occlude c."""
    c = np.asarray(c, float); u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-u[1], u[0]])
    hover(arm, tuple(c if at is None else at), hz); pts, _ = cloud(f"wrist{arm}"); d = pts[:, :2] - c
    iu = np.floor(((d @ u) + hu) / cell).astype(int); iv = np.floor(((d @ v) + hv) / cell).astype(int)
    nu, nv = int(round(2 * hu / cell)), int(round(2 * hv / cell)); H = np.full((nu, nv), np.nan)
    ok = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    for a_, b_, z in zip(iu[ok], iv[ok], pts[ok, 2]): H[a_, b_] = z if np.isnan(H[a_, b_]) else max(H[a_, b_], z)
    if show_:
        for i in range(nu): print(f"{-hu + (i + .5) * cell:+.3f}", " ".join("  ." if np.isnan(x) else f"{int(x * 1000):3d}" for x in H[i]))
    return H


def rod_lean(arm, c, ang, bot, dir_ang, th=np.radians(18), zc=0.30, zb=0.012, lift_dz=0.06):
    """Centre-pinch the lying rod at c (true centre from its two end views; ang = its axis) and set it down PITCHED.
    Its lower end goes at bot (xy), with the axis at height zb, and it rises at th along dir_ang (e.g. leaning on a rim).
    The pitch is about the closing axis (tilt_pose), which is balanced for a centre pinch.
    VERIFIED arm1: rod (0.112,0.325) → lower end in the teal bin at bc-0.17u, leaning 17° on the +u rim, top end z≈0.19.
    Hand yaw path: y0=ang-π/2 → y0+dyaw (the shorter turn to dir_ang±π/2, tilt sign to match). Lower 1 mm steps until
    ΔF>2 N, then open 0.05 and back out 6 cm along -tool z. Returns the contact TCP z and the wrench."""
    r = rp = rod_pinch(arm, c, ang)
    if not r.get("ok"): return {"ok": False, "stage": "pinch", "r": r}
    c = np.asarray(r["c"]); y0 = ang - np.pi / 2; u = np.array([np.cos(dir_ang), np.sin(dir_ang)])
    ctr = np.asarray(bot) + 0.295 * np.cos(th) * u; zt = zb + 0.295 * np.sin(th)
    # tool x must be +u rising: tool x of down(yaw) = (sin yaw, -cos yaw)
    cands = []
    for y1 in (dir_ang + np.pi / 2, dir_ang - np.pi / 2):
        d = np.angle(np.exp(1j * (y1 - y0))); T = tilt_pose(ctr[0], ctr[1], zt, y0 + d, th)
        sgn = 1 if T[:3, 0] @ np.r_[u, 0] > 0 else -1
        cands.append((abs(d), d, sgn))
    line(arm, down(c[0], c[1], zc, y0), n=6, speed=0.05)
    r = {"ok": False, "why": "no graph path"}
    for _, d, sgn in sorted(cands):  # shorter turn first; its tilt sign can have no plan (then take the other)
        y1 = y0 + d; tl = sgn * th
        P = [tilt_pose(*((1 - s) * c + s * ctr), zc, y0 + s * d, s * tl) for s in np.linspace(1 / 12, 1, 12)]
        g = graph_go(arm, P, run=False)
        if not g.get("ok"): continue
        path = [np.array(f.state()["q14"])] + g["path"]; cl = rod1_clear(arm, path, c_t=(0, 0, -0.023))
        if cl["link"] < 0.01 or cl.get("obst"): r = {"ok": False, "why": f"rod clearance {cl}"}; continue
        r = f.move(path=[np.asarray(q_).tolist() for q_ in path], speed=0.05); break
    if not r.get("ok"):  # put it back where it was (never park with the rod in hand: park swept it into link1)
        line(arm, down(c[0], c[1], 0.02, y0), n=6, speed=0.03, stop_force=6); grip(arm, 0.06)
        line(arm, down(c[0], c[1], 0.15, y0), n=4, speed=0.03)
        return {"ok": False, "stage": "transfer", "why": r.get("why"), "put_back": True}
    w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.015 < w < 0.04: return {"ok": False, "stage": "lost in transfer", "width": w, "pinch": rp}
    r = graph_go(arm, [tilt_pose(ctr[0], ctr[1], z, y1, tl) for z in np.linspace(zc - 0.02, zt + 0.03, 8)], speed=0.03)
    if not r.get("ok"): return {"ok": False, "stage": "down", "why": r.get("why")}
    W0 = np.array(f.state()["wrench"][str(arm)])
    for _ in range(45):
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] -= 0.001; line(arm, T, n=2, speed=0.004); time.sleep(0.2)
        W = np.array(f.state()["wrench"][str(arm)])
        if np.linalg.norm((W - W0)[3:]) > 2 or f.state()["fault"]: break
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3]); grip(arm, 0.05); time.sleep(0.5)
    T = np.array(f.state()["tips"][str(arm)]); T[:3, 3] -= lift_dz * T[:3, 2]; line(arm, T, n=4, speed=0.02)
    return {"ok": True, "z_contact": z, "planned": zt, "W": np.round(W - W0, 2).tolist()}


def rod_ends(arm, c, ang, hz=0.28, zb=(0.012, 0.04), arm_minus=None):
    """True rod centre from TWO end views: hover over each predicted end c±0.295·d, keep white low-sat points
    zb[0]<z<zb[1] within 2 cm of the axis line, and take the extreme projection in that view's direction.
    arm views the +d end, arm_minus (default arm) the -d end; each arm parks after its view if they differ.
    Returns {'c','ang','ends','len'} (len should read ≈0.59; much shorter = an end hidden or off-image)."""
    import cv2
    c = np.asarray(c, float); d = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-d[1], d[0]]); ends = []
    for sg in (1, -1):
        e = c + sg * 0.295 * d; a = arm if sg == 1 or arm_minus is None else arm_minus
        if hover(a, tuple(e), hz) is None: return None
        p, col = cloud(f"wrist{a}")
        if arm_minus is not None and arm_minus != arm: park(a)
        hsv = cv2.cvtColor(col.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
        m = (p[:, 2] > zb[0]) & (p[:, 2] < zb[1]) & (hsv[:, 1] < 40) & (hsv[:, 2] > 100)
        Q = p[m, :2]; Q = Q[np.abs((Q - c) @ n) < 0.02]
        if len(Q) < 30: return None
        t = np.sort(sg * ((Q - c) @ d)); brk = np.nonzero(np.diff(t) > 0.012)[0]  # runs split at >12 mm gaps
        k = int(np.argmin(np.abs(t - 0.28))); hi = [b_ for b_ in brk if b_ >= k]  # (hand shadow / white bases)
        te = t[hi[0]] if hi else t[-1]  # outer end of the run nearest the predicted tip
        ends.append(c + sg * te * d + np.median((Q - c) @ n) * n)
    ends = np.array(ends); cc = ends.mean(0); dd = ends[0] - ends[1]
    return {"c": cc.round(4).tolist(), "ang": float(np.arctan2(dd[1], dd[0])), "ends": ends.round(4).tolist(),
            "len": float(np.linalg.norm(dd))}



def _Ry(a):
    M = np.eye(4); M[0, 0] = M[2, 2] = np.cos(a); M[0, 2] = np.sin(a); M[2, 0] = -np.sin(a); return M

def wall_grip(arm, g, yaw, tp, piv, axis, degs, zg=0.06, open_w=0.045, force=40, max_sols=16, rise=0.12, go=True):
    """Pinch a container wall top-down for a pivot tilt (verified: the closing axis must be ∥ the pivot axis, i.e.
    pinch a wall whose normal is the pivot axis). Tg = down(g, zg, yaw) @ Ry(tp). Picks the free IK branch at Tg
    whose pivot_path over `degs` (planning check) and whose Tg→Tg+rise back-off are continuous, jump_to's the top
    of the back-off (0.10 → 'no clear joint path' once), descends it reversed at 0.02 (stop_force 6), grips `force`.
    Everything within 0.2 of g is dropped from OBST. Returns {'ok','z_grip','w'} (w ≈ wall thickness when right)."""
    Tg = down(g[0], g[1], zg, yaw) @ _Ry(tp); H = Tg.copy(); H[2, 3] += rise
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14); best = None
    with obst_except(g, 0.2):
        sols = [s for s in f.ik({str(arm): Tg}, q.tolist())[str(arm)] if s["free"]][:max_sols]
        for s in sols:
            q0 = np.array(s["q14"])
            if not pivot_path(arm, Tg, piv, axis, degs, q0)["ok"]: continue
            b = jac_follow(arm, interp_poses(Tg, H, int(rise / 0.015) + 1), q0.tolist(), 0.0)
            if not b["ok"]: continue
            cost = np.abs(q0[sl] - q[sl]).sum()
            if best is None or cost < best[0]: best = (cost, b["path"])
        if best is None: return {"ok": False, "why": f"no branch ({len(sols)} free IK)"}
        if not go: return {"ok": True}
        grip(arm, open_w); r = jump_to(arm, H, near=np.array(best[1][-1]))
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
        d = jac_follow(arm, interp_poses(np.array(f.state()["tips"][str(arm)]), Tg, int(rise / 0.015) + 1), f.state()["q14"], 0.0)
        if not d["ok"]: return {"ok": False, "why": f"descent {d.get('why')}"}  # jump_to may land on another IK than the back-off's top
        run_path(arm, d["path"], range(1, len(d["path"])), speed=0.02, stop_force=6)
        z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
        grip(arm, 0.0, force); time.sleep(0.5)
    return {"ok": True, "z_grip": z, "w": f.state()["hands"][str(arm)]["width_m"]}

def tilt_by(arm, piv, axis, deg, step=2.0, speed=0.02, clear_xy=None):
    """Rotate the live grasp pose about the pivot line (piv, axis) by `deg` (negative = back), jac_follow
    continuous, run at `speed`. OBST within 0.3 of clear_xy (default piv) is dropped. Returns run_path's dict."""
    ax = np.asarray(axis, float) * (1 if deg >= 0 else -1); n = max(1, int(np.ceil(abs(deg) / step)))
    with obst_except(np.asarray(clear_xy if clear_xy is not None else piv)[:2], 0.3):
        T = np.array(f.state()["tips"][str(arm)])
        p = pivot_path(arm, T, piv, ax, np.linspace(abs(deg) / n, abs(deg), n), f.state()["q14"])
        if not p["ok"]: return {"ok": False, "why": f"pivot {p.get('why')}"}
        r = run_path(arm, p["path"], range(1, len(p["path"])), speed=speed)
    if f.state()["fault"]: r = {**r, "fault": f.state()["fault"]["detail"][:200]}; f.recover()
    return r

def wall_release(arm, open_w=0.045, up=0.12, clear_xy=None):
    """Open the wall pinch and back straight up by `up` (jac_follow), OBST near the hand dropped."""
    grip(arm, open_w); time.sleep(0.5)
    T = np.array(f.state()["tips"][str(arm)]); H = T.copy(); H[2, 3] += up
    with obst_except(np.asarray(clear_xy if clear_xy is not None else T[:2, 3])[:2], 0.3):
        j = jac_follow(arm, interp_poses(T, H, 8), f.state()["q14"], 0.0)
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=0.03) if j["ok"] else j

def wall_tilt(arm, g, yaw, tp, piv, axis, degs, hold=1.0, **kw):
    """wall_grip + tilt_by(max degs) + hold + tilt back + wall_release (see those). One-shot container tilt: at
    ≈30° about the -u edge the whole cube cluster slid 17 cm to the far wall and the basket itself slid 3.5 cm and
    turned 16°. For CONTROLLED slides step with tilt_by and watch find() on ext_scene() between steps. bg."""
    r = wall_grip(arm, g, yaw, tp, piv, axis, degs, **kw)
    if not r.get("ok") or not kw.get("go", True): return r
    t = tilt_by(arm, piv, axis, float(max(degs))); time.sleep(hold)
    T = np.array(f.state()["tips"][str(arm)])
    b = tilt_by(arm, piv, axis, -float(max(degs)) if t.get("ok") else -5.0)
    return {**r, "tilt": t.get("ok"), "back": b.get("ok"), "release": wall_release(arm).get("ok")}

def grasp_at_yaw(arm, name, xy, yaw, zt, width=0.058, hz=0.25, force=20, lift=0.25, refine=True):
    """Top-down cube grasp with a FIXED closing yaw (pick() re-chooses the axis by finger_clear and can pick one
    that lands a pad on a container rim). jump_to a hover over xy, optionally re-measure xy (yaw_of from the wrist
    cloud, yaw snapped to the nearest of yaw+kπ/2 ... kept at `yaw`), line down to tip zt with stop_force 8, grip,
    line up to `lift`. Everything inside obst_except(xy, 0.2). Returns {'ok','w','z'}."""
    grip(arm, width)
    with obst_except(xy, 0.2):
        r = jump_to(arm, down(xy[0], xy[1], hz, yaw))
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
        if refine:
            try:
                P, C = cloud(f"wrist{arm}"); _, c2, _ = yaw_of(name, P, C)
                if np.hypot(c2[0] - xy[0], c2[1] - xy[1]) < 0.02: xy = (c2[0], c2[1])
            except Exception: pass
        def leg(T1, n=8, sp=0.03, sf=None):
            T0 = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T0, T1, n), f.state()["q14"], 0.0)
            if not j["ok"]: return {"ok": False, "why": j.get("why")}
            return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
        r = leg(down(xy[0], xy[1], zt, yaw), 10, 0.03, 8)
        z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
        if f.state()["fault"]: f.recover(); leg(down(xy[0], xy[1], hz, yaw), 8, 0.03); return {"ok": False, "why": "fault on descent", "z": z}
        grip(arm, 0.0, force); time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
        r = leg(down(xy[0], xy[1], lift, yaw), 10, 0.04)
    return {"ok": bool(r.get("ok")) and w > 0.03, "w": w, "z": z, "xy": [float(xy[0]), float(xy[1])]}


def slot_push(arm, p0, d, yaw, z=0.02, hz=0.15, zstop=0.008, speed=0.01, stop=15, clear=0.3):
    """Closed hand into a narrow slot (e.g. a 3 cm gap between a cube and a container wall; the closed bottom is
    8 cm along tool y × 2.6 cm along tool x), then push along d. jump_to a hover over p0, descend with stop_force 5
    and ABORT (lift) if it stops > zstop above z (landed on a rim/cube), push by d at `speed` with stop_force `stop`,
    lift back to hz. obst_except(p0, clear) throughout. Returns {'ok','z','moved'}."""
    grip(arm, 0.0)
    def leg(T1, n=8, sp=0.03, sf=None):
        T0 = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T0, T1, n), f.state()["q14"], 0.0)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
    with obst_except(p0, clear):
        r = jump_to(arm, down(p0[0], p0[1], hz, yaw))
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
        rd = leg(down(p0[0], p0[1], z, yaw), 8, 0.02, 5)
        zz = float(np.array(f.state()["tips"][str(arm)])[2, 3])
        if zz > hz - 0.01: return {"ok": False, "why": f"hover descent {rd.get('why')}", "z": zz}
        if f.state()["fault"]: f.recover()
        if zz > z + zstop: leg(down(p0[0], p0[1], hz, yaw), 6, 0.03); return {"ok": False, "why": "landed high", "z": zz}
        p1 = np.asarray(p0[:2]) + np.asarray(d)
        r = leg(down(p1[0], p1[1], z, yaw), 10, speed, stop)
        if f.state()["fault"]: f.recover()
        pe = np.array(f.state()["tips"][str(arm)])[:2, 3]
        leg(down(pe[0], pe[1], hz, yaw), 6, 0.03)
    return {"ok": True, "z": zz, "moved": float(np.linalg.norm(pe - np.asarray(p0[:2]))), "why": r.get("why")}


def jar_lay(c, ang=0.0, arm=1, pitch=0.3, back=0.023, z=0.065, deg_end=87, speed=0.02, go=True, zs=(0.2, 0.15, 0.1)):
    """Lay an UPRIGHT jar down gently (reverse of jar_pivot): side chord_grasp from direction ang (hand points along
    d=(cos,sin)), then rotate about the far bottom edge piv=(c+0.046·d, 0) by -deg_end about n=(d_y,-d_x,0), so the
    lid ends toward +d. Then open and lift slowly (the open pads stay wedged on the Ø0.092 body). The jar then lies
    with base edge ≈c+0.046·d and axis d; re-fit it. Arm1 plans at c (0.361,0.307) with ang 0/0.2 and pitch 0.3
    (pitch 0 has no approach). bg."""
    c = np.asarray(c, float); d = np.r_[np.cos(ang), np.sin(ang)]; piv = np.r_[c + 0.046 * d, 0.0]; n = (d[1], -d[0], 0.0)
    degs = -np.arange(1, deg_end + 1, 1.0)
    path = chord_grasp(arm, c, ang, pitch=pitch, back=back, z=z, go=False, zs=zs)
    if path is None: return {"ok": False, "why": "no approach"}
    Tg = side_dir(c, ang, back, z, pitch); r = pivot_path(arm, Tg, piv, n, degs, np.array(path[-1]))
    if not r["ok"] or not path_clear(*r["path"][::3], r["path"][-1])[0]: return {"ok": False, "why": f"pivot {r.get('why')}"}
    if not go: return {"ok": True}
    with obst_except(c, 0.15):
        p = chord_grasp(arm, c, ang, pitch=pitch, back=back, z=z, zs=zs)
        if p is None or isinstance(p, dict): return p or {"ok": False, "why": "chord_grasp: no plan"}
        time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
        if not 0.07 < w < 0.082: grip(arm, 0.08); chord_release(arm, p); return {"ok": False, "why": f"grip width {w:.3f}"}
        r = pivot_path(arm, np.array(f.state()["tips"][str(arm)]), piv, n, degs, np.array(f.state()["q14"]))
        if not r["ok"]: grip(arm, 0.08); chord_release(arm, p); return {"ok": False, "why": f"live pivot {r.get('why')}"}
        rr = run_path(arm, r["path"], range(1, len(r["path"])), speed=speed); time.sleep(0.5)
        if f.state()["fault"]: f.recover()
        grip(arm, 0.08); time.sleep(0.8)
        if f.state()["fault"]: f.recover()
        for dz in (0.01, 0.02, 0.05, 0.1):  # slow lift: wedged pads + a fast lift = joint-4 reflex
            T = np.array(f.state()["tips"][str(arm)]); T1 = T.copy(); T1[2, 3] += dz
            j = jac_follow(arm, interp_poses(T, T1, 4), f.state()["q14"], 0.2)
            if j["ok"]: run_path(arm, j["path"], range(1, len(j["path"])), speed=0.015)
            if f.state()["fault"]: f.recover()
    return {"ok": bool(rr.get("ok")), "why": str((rr.get("refused") or {}).get("why"))[:100], "w": w,
            "B": np.round(piv[:2], 3), "a": np.round(d, 3)}


def stack_layer(arm, name, x, y, top, yaw, yaw_hint=None, width=0.06, speed=0.02):
    """Careful manual layer: pick(name, depth 0.014, yaw_hint) + place_contact at (x,y) with z_expect = top+0.043 and yaw
    (alt yaws kπ/2), line up to 0.45 slowly, then park. VERIFIED rebuilding the tray tower (contacts 0.089/0.134/0.197) where stack_cube knocked it over."""
    r = pick(arm, name, zgrasp_below_top=0.014, yaw_hint=yaw_hint, width=width)
    if not r.get("ok"): return {"ok": False, "stage": "pick", "r": r}
    p = place_contact(arm, x, y, top + 0.043, yaw, speed=speed, stop_force=4, alt_yaws=[yaw + np.pi / 2, yaw - np.pi / 2, yaw + np.pi])
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = max(T[2, 3] + 0.05, 0.45); line(arm, T, n=6, speed=0.05)
    park(arm)
    return {"ok": bool(p.get("ok")), "place": p}


def lift_ok(arm, q14, T, rise=0.12, n=6):
    """Can the tilted hand at pose T (joints q14) rise `rise` straight up by continuous tracking without hitting a joint limit?
    (squeeze grabs by arm2 ~0.4 m from its base landed on a q1≈-2.4 branch that dead-ends 2-3 cm up: 'ik jump arm2'.)"""
    P = []
    for dz in np.linspace(0, rise, n + 1)[1:]:
        T2 = np.array(T, float).copy(); T2[2, 3] += dz; P.append(T2)
    return jac_follow(arm, P, q14=q14).get("ok", False)


def rebranch_tilt(arm, P, yaw, tilt, z, hi=0.30, rise=0.12):
    """Move the (free) arm at tilt_pose(P, z) to an IK branch from which it can later rise `rise`: line up to `hi`,
    try every free IK solution there (nearest first) whose descent to z AND rise from z track continuously, joint move
    (path_clear, tip >= hi-0.1), then line down. Returns the move result or {'ok': False}."""
    r = line(arm, tilt_pose(*P, hi, yaw, tilt), n=8, speed=0.08)
    if not r.get("ok"): return {"ok": False, "why": "up " + str(r.get("why"))[:80]}
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    Th, Tz = tilt_pose(*P, hi, yaw, tilt), tilt_pose(*P, z, yaw, tilt)
    sols = [np.array(v["q14"]) for v in f.ik({str(arm): Th}, q.tolist()).get(str(arm), []) if v.get("free") and _margin(np.array(v["q14"])[sl]) > 0.15]
    sols.sort(key=lambda g: np.abs(g - q)[sl].max())
    for g in sols[:16]:
        g[[i for i in range(14) if not sl.start <= i < sl.stop]] = q[[i for i in range(14) if not sl.start <= i < sl.stop]]
        dn = jac_follow(arm, interp_poses(Th, Tz, 8), q14=g)
        if not dn.get("ok") or not lift_ok(arm, np.array(dn["path"][-1]), Tz, rise): continue
        if not path_clear(q, g)[0] or not sweep_ok(q, g): continue  # the gate passes grazing arm-arm sweeps
        mids = [((1 - b) * q + b * g).tolist() for b in np.linspace(0, 1, 8)]
        if min(np.array(t)[2, 3] for t in f.fk(q14s=mids)["tips"][str(arm)]) < hi - 0.1: continue
        r = f.move(path=[q.tolist(), g.tolist()], speed=0.1)
        if not r.get("ok"): return r
        return f.move(path=dn["path"], speed=0.06)
    return {"ok": False, "why": "no liftable branch"}


def staged_route(arm, goal, zmin=0.2, speed=0.1, n=9, go=True, q0=None):
    """Joint move of `arm` to goal (q14; other arm untouched), straight or in joint-group stages (the park_direct
    orders, plus q1-first), each stage path_clear (gate + OBST) with the tip >= zmin. For reaching a chosen IK
    branch from HOME when the straight joint path crosses the teal bin or dips (tilt_place_q)."""
    q = np.array(f.state()["q14"] if q0 is None else q0, float); o = 0 if arm == 1 else 7; g = q.copy(); g[o:o + 7] = np.asarray(goal, float)[o:o + 7]
    for st in ([range(7)], [(0,), (1, 2, 3, 4, 5, 6)], [(4, 5, 6), (0, 1, 2, 3)], [(1, 3), (0, 2, 4, 5, 6)],
               [(0, 1, 2, 3), (4, 5, 6)], [(1, 2, 3), (0, 4, 5, 6)], [(1, 2, 3, 4, 5, 6), (0,)], [(0,), (4, 5, 6), (1, 2, 3)]):
        W, cur, ok = [q.tolist()], q.copy(), True
        for grp in st:
            nxt = cur.copy(); idx = [o + k for k in grp]; nxt[idx] = g[idx]
            if not path_clear(cur, nxt)[0]: ok = False; break
            Q = [(cur + (nxt - cur) * t).tolist() for t in np.linspace(0, 1, n)[1:]]
            if min(np.array(T)[2, 3] for T in f.fk(q14s=Q)["tips"][str(arm)]) < zmin: ok = False; break
            W.append(nxt.tolist()); cur = nxt
        if ok: return f.move(path=W, speed=speed) if go else {"ok": True, "stages": [list(x) for x in st]}
    return {"ok": False, "why": "no staged route"}


def via_home(arm, zmin=0.15, speed=0.1, go=True):
    """HOME in two straight joint legs through one IK solution g of a high top-down pose (the arm's side, z 0.45-0.5,
    4 yaws), both legs path_clear with the tip >= zmin; smallest first leg first. Unwound arm1's elbow-flipped branch
    (q2 +1.74, q3 +1.83 at (0.39,0.27,0.42)) where park/park_direct/home_staged all failed."""
    q = np.array(f.state()["q14"]); o = 0 if arm == 1 else 7; H = q.copy(); H[o:o + 7] = np.array(HOME, float)[o:o + 7]
    sx = 1 if arm == 1 else -1; bx = -0.05 if arm == 1 else 0.70; cands = []
    for p in [(bx + sx * 0.35, 0.25, 0.45), (bx + sx * 0.25, 0.2, 0.5), (bx + sx * 0.30, 0.0, 0.5), (bx + sx * 0.35, 0.1, 0.45)]:
        for yaw in (0, np.pi / 2, -np.pi / 2, np.pi):
            for v in f.ik({str(arm): down(*p, yaw)}, q.tolist()).get(str(arm), []):
                if not v.get("free"): continue
                g = q.copy(); g[o:o + 7] = np.array(v["q14"])[o:o + 7]; cands.append((np.abs(g - q)[o:o + 7].max(), g))
    cands.sort(key=lambda c: c[0])
    zok = lambda a, b: min(np.array(T)[2, 3] for T in f.fk(q14s=[(a + (b - a) * t).tolist() for t in np.linspace(0, 1, 10)])["tips"][str(arm)]) >= zmin
    for _, g in cands[:40]:
        if path_clear(q, g)[0] and path_clear(g, H)[0] and zok(q, g) and zok(g, H):
            return f.move(path=[q.tolist(), g.tolist(), H.tolist()], speed=speed) if go else {"ok": True, "g": g.tolist()}
    return {"ok": False, "why": "no via pose"}


def chain_free(path, sub=2, margin=0.002):
    """Every waypoint of a joint chain (and `sub`-1 midpoints per segment) passes f.check with self/world/arm clearance >= margin.
    jac_follow chains are unchecked: a replayed grab descent hit arm2 link1 vs link5."""
    P = [np.asarray(p, float) for p in path]
    if len(P) == 1: P = P * 2
    r0 = f.check(P[0].tolist())["results"][0]
    if not r0.get("free") or min(r0.get("min_m", {}).values() or [1]) < margin: return False
    for a, b in zip(P[:-1], P[1:]):
        for t in np.linspace(0, 1, sub + 1)[1:]:
            r = f.check(((1 - t) * a + t * b).tolist())["results"][0]
            if not r.get("free") or min(r.get("min_m", {}).values() or [1]) < margin: return False
    return True


def ridge_pinch(arm, c, yaw, top, force=20, open_w=0.035, hz=0.08):
    """Top-down pinch of the UPRIGHT jar's lid ridge (ridge_yaw gives yaw, top, c): tries yaw / yaw+π and several IK
    branches of the hover (top+hz), keeping one whose straight descent to TCP top−0.001 is jac_follow-feasible
    (a plain jump_to hover + jline hit 'joint limit at pose 6/8' with arm2). Grips `force`; ok if 0.005<w<0.012
    (0.0077 on the ridge, ≈0.004 = missed). On a miss it opens and rises 0.1. Returns {ok, w, yaw}."""
    q = np.array(f.state()["q14"]); grip(arm, open_w)
    for yw in (yaw, yaw + np.pi):
        H, G = down(c[0], c[1], top + hz, yw), down(c[0], c[1], top - 0.001, yw)
        sols = [np.array(v["q14"]) for v in f.ik({str(arm): H.tolist()}, q.tolist()).get(str(arm), []) if v.get("free")]
        for g in sols[:6]:
            if not jac_follow(arm, interp_poses(H, G, 8), g.tolist(), 0.05)["ok"]: continue
            obst_box("_jar_tmp", c, (1, 0), (0.055, 0.055), top + 0.01)  # the standing jar is not in OBST: a jump_to swing knocked it over
            try: r = jump_to(arm, H, near=g)
            finally: OBST.pop("_jar_tmp", None)
            if not (r or {}).get("ok"): continue
            r = jline(arm, G, 8, 0.01, None, margin=0.05)
            if not r.get("ok"): continue
            grip(arm, 0.0, force); time.sleep(0.6)
            if f.state()["fault"]: f.recover()
            w = f.state()["hands"][str(arm)]["width_m"]
            if 0.005 < w < 0.012: return {"ok": True, "w": w, "yaw": yw}
            grip(arm, open_w); T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.1; jline(arm, T, 4, 0.02, None, margin=0.02)
            return {"ok": False, "why": f"missed w {w:.4f}", "yaw": yw}
    return {"ok": False, "why": "no feasible descent"}


def ridge_yaw(arm, xy, hz=0.33):
    """Hover top-down over the upright jar at hz, fit the lid ridge (PCA of yellow wrist points within 3 mm of the top).
    Returns (hand yaw with the closing axis ⟂ ridge, lid top z, lid centre xy) for jar_ridge_carry, or None."""
    if not jump_to(arm, down(xy[0], xy[1], hz, 0.0)).get("ok"): return None
    P, C = cloud(f"wrist{arm}"); C = C.astype(float)
    y = (C[:, 0] > 150) & (C[:, 1] > 120) & (C[:, 2] < 90) & (np.linalg.norm(P[:, :2] - np.asarray(xy), axis=1) < 0.08)
    Q = P[y]
    if len(Q) < 30: return None
    top = np.percentile(Q[:, 2], 99); R = Q[Q[:, 2] > top - 0.003][:, :2]
    c = R.mean(0); w, V = np.linalg.eigh(np.cov((R - c).T)); d = V[:, 1]
    return float(np.arctan2(d[1], d[0]) + np.pi / 2), float(top), Q[:, :2].mean(0).round(3)


def top_rect(xy, zlo, zhi=None, r=0.06, pts=None):
    """Min-area rectangle of the ext-cloud points in a z band (a top face) near xy: sweeps yaw 0–90° in 1° steps on 1–99 %
    extents. Returns {c, yaw, dims, z}. PCA is degenerate for squares (a cube read as 0.06x0.097); this read a placed cube as
    5.0x5.0 cm at the commanded yaw within 2 mm."""
    P = ext_scene()[0] if pts is None else pts; zhi = zlo + 0.05 if zhi is None else zhi
    m = (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r) & (P[:, 2] > zlo) & (P[:, 2] < zhi); Q = P[m][:, :2]
    if len(Q) < 20: return None
    best = None
    for yaw in np.radians(np.arange(0, 90, 1.0)):
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); e = Q @ R
        lo, hi = np.percentile(e, 1, 0), np.percentile(e, 99, 0); ar = float(np.prod(hi - lo))
        if best is None or ar < best[0]: best = (ar, yaw, hi - lo, R @ ((lo + hi) / 2))
    return {"c": best[3].round(4).tolist(), "yaw": round(float(best[1]), 3), "dims": best[2].round(4).tolist(),
            "z": round(float(np.percentile(P[m][:, 2], 95)), 4), "n": int(m.sum())}


def stand_diag(c, u, pts, L=0.201, T=0.047, turn=78.0, zl=0.055, yaws=(0, 30, -30), flips=(False, True), sgs=(-1, 1), d=(0, 0)):
    """Why stand_search fails at (c,u): plan_stand's rejection per (yaw, flip, sg) with dx,dy = d. Returns a list of
    (yaw, flip, sg, why, key/at). Reasons seen: 'no reachable grab branch', 'plan' (IK fails mid-turn; arm1 past ~60°),
    'clearance' (f.check < 8 mm), 'link'/'object' (arm/hand vs ext cloud)."""
    zt = L / 2 * np.sin(np.radians(turn)) + T / 2 * np.cos(np.radians(turn)) + 0.004; out = []
    for yaw in yaws:
        for flip in flips:
            for sg in sgs:
                keys = [(d[0], d[1], zl, 0, 0), (d[0], d[1], max(zl, 0.07), yaw, 0), (d[0], d[1], 0.085, yaw, 30), (d[0], d[1], 0.11, yaw, 60),
                        (d[0], d[1], 0.118, yaw, turn), (d[0], d[1], zt, yaw, turn)]
                rr = plan_stand(c, u, 0.09, keys, half_sep=0.0545, flip=flip, ax=float(sg), pts=pts)
                out.append((yaw, flip, sg, rr.get("why"), rr.get("key"), rr.get("arm"), rr.get("at")))
    return out


def tilt_relocate(arm, src, ys, dst, zg=0.054, tilt=0.3, hz=0.25, ye=None, zd=None, w0=0.08, force=20):
    """Move an object out of a top-down dead zone (e.g. <0.37 m from arm1's base) with a TILTED grasp, keeping the
    hand orientation fixed so the object stays level: jump_to the tilted pose above src, chain down to TCP zg,
    close 20 N, chain up, straight tilted carry at hz, chain down at dst with stop_force 5, open, lift, park.
    ys = hand yaw (brick: axis angle - pi/2); ye = hand yaw at dst (turns the object about vertical during the carry,
    which keeps it level); w0/force = open width/grip force (0.065/40 for an off-centre grasp near a wall); zd = place TCP height (default zg, i.e. same support height). Verified: brick_grey_1 on edge (0.131,0.237) -> (0.300,0.360), arm1 tilt 0.3."""
    x, y = src; grip(arm, w0)
    down_poses = [tilt_pose(x, y, z, ys, tilt) for z in np.linspace(hz, zg, 8)]
    ch = plan_chain(arm, down_poses)  # any branch; transit to its top (jump_to's branch often has no chain)
    r = transit(arm, ch[0]) if ch is not None else {"ok": False}
    if not r.get("ok"):
        r = jump_to(arm, down_poses[0], zmin=0.15)
        if not r.get("ok"): return {"ok": False, "stage": "jump", "r": str(r)[:200]}
    q0 = np.array(f.state()["q14"])
    ch = plan_chain(arm, down_poses, q=q0, starts=[q0])
    if ch is None: park(arm); return {"ok": False, "stage": "chain"}
    f.move(path=[q0.tolist()] + _splice(arm, ch)[1:], speed=0.06, stop_force=16)  # a finger on a neighbour stops here (10 false-stopped: static joint tau_ext ≈5 N·m in tilted poses)
    if f.state()["fault"]: f.recover()
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    out = {"ok": False, "stage": "grasp", "width": w}
    if 0.02 < w < 0.075:
        f.move(path=[f.state()["q14"]] + _splice(arm, ch[::-1])[1:], speed=0.1)
        q0 = np.array(f.state()["q14"])
        ye = ys if ye is None else ye; zd = zg if zd is None else zd
        c2 = plan_chain(arm, [tilt_pose(x + (dst[0] - x) * s, y + (dst[1] - y) * s, hz, ys + (ye - ys) * s, tilt) for s in np.linspace(0, 1, 10)], q=q0, starts=[q0])
        if c2 is None: out = {"ok": False, "stage": "carry plan", "width": w}  # still holding: put it back below
        else:
            f.move(path=[f.state()["q14"]] + _splice(arm, c2)[1:], speed=0.08); x, y = dst; ys = ye
        q0 = np.array(f.state()["q14"])
        c3 = plan_chain(arm, [tilt_pose(x, y, z, ys, tilt) for z in np.linspace(hz, (zd if c2 is not None else zg) - 0.02, 8)], q=q0, starts=[q0])
        if c3 is None: return {"ok": False, "stage": "lower plan (still holding)", "width": w}
        r = f.move(path=[f.state()["q14"]] + _splice(arm, c3)[1:], speed=0.04, stop_force=5)
        if f.state()["fault"]: f.recover()
        if c2 is not None: out = {"ok": True, "width": w, "z": float(np.array(f.state()["tips"][str(arm)])[2, 3])}
    grip(arm, 0.08)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = hz; line(arm, T, n=6, speed=0.12)
    park(arm); return out


def top_pca(xy, zlo, zhi=0.6, r=0.12, pts=None, pct=2):
    """Top face of an elongated object near xy from the ext cloud: points with zlo<z<zhi within r, PCA,
    extents from the pct..100-pct percentiles (robust to edge artefacts that inflate top_rect).
    Returns {c (extent midpoint), u (long axis, angle in [-pi/2,pi/2]), ang, dims (long, short), z (95th pct), n}.
    Verified on standing bricks (0.055×0.088) and on-edge bricks / lintels (0.055×0.199)."""
    P = ext_scene()[0] if pts is None else pts
    m = (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r) & (P[:, 2] > zlo) & (P[:, 2] < zhi)
    if m.sum() < 30: return None
    Q = P[m, :2]; c = Q.mean(0); w, V = np.linalg.eigh(np.cov((Q - c).T)); e = (Q - c) @ V
    lo, hi = np.percentile(e, pct, 0), np.percentile(e, 100 - pct, 0); u = V[:, 1] if V[0, 1] >= 0 else -V[:, 1]
    return {"c": (c + V @ ((lo + hi) / 2)).round(4).tolist(), "u": u.round(4).tolist(), "ang": float(np.arctan2(u[1], u[0])),
            "dims": [round(float(hi[1] - lo[1]), 3), round(float(hi[0] - lo[0]), 3)], "z": round(float(np.percentile(P[m, 2], 95)), 4), "n": int(m.sum())}


def place_lintel(arm, src, sang, ztop, a, b, dz=0.185):
    """Lay an on-edge brick (centre src, long-axis angle sang, top ztop) across two supports with tops at xy a and b:
    dest = midpoint, dang = the a→b angle, via move_brick. Verified: grey brick across standing orange + a 4-cube tower
    (0.14 apart) and across two standing orange bricks (0.13 apart); level at 0.282. Re-measure with top_pca afterwards."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a
    return move_brick(arm, tuple(src), sang, ztop, tuple((a + b) / 2), dang=float(np.arctan2(d[1], d[0])), dz=dz)


def brick_find(c, col="orange", r=0.13, zlo=0.075, zhi=0.4, pct=2):
    """On-edge/standing brick from the ext cloud: points of colour col ('orange'|'grey') within r of c and z in
    [zlo,zhi] (zlo ≈ top-0.01 keeps only the top face; lower bands add side faces and skew the axis), SVD axis,
    centre = the MID-EXTENT (pct..100-pct percentiles) along both axes. Returns dict c, ang (mod π), dims, top (95th pct z), n.
    Keep r below the distance to other same-coloured objects (cube_red and the ball pass the orange mask). ext_top sees only x > -0.405, so near x -0.4 the length
    reads short: take the centre from the visible end ± 0.1."""
    P, C = ext_scene(); C = C.astype(int)
    m = ((C[:, 0] > 150) & (C[:, 2] < 100)) if col == "orange" else ((np.abs(C[:, 0] - C[:, 2]) < 25) & (C[:, 0] > 90))
    m &= (P[:, 2] > zlo) & (P[:, 2] < zhi) & (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < r)
    Q = P[m]
    if len(Q) < 30: return {"ok": False, "n": len(Q)}
    q = Q[:, :2]; c0 = q.mean(0); _, _, Vt = np.linalg.svd(q - c0); u, v = Vt[0], Vt[1]
    a, b = np.percentile((q - c0) @ u, [pct, 100 - pct]); e, g = np.percentile((q - c0) @ v, [pct, 100 - pct])
    return {"ok": True, "c": c0 + u * (a + b) / 2 + v * (e + g) / 2, "ang": float(np.arctan2(u[1], u[0]) % np.pi),
            "dims": (float(b - a), float(g - e)), "top": float(np.percentile(Q[:, 2], 95)), "n": len(Q)}


def rod_incline(xr=(0.75, 1.36), yr=(0.3, 0.6), zmin=0.03):
    """Ext-cloud fit of a leaning rod_long (arms parked): white points in the box xr×yr above zmin → z = k·x + b along
    x (the direction it leans). Returns slope deg, x/y/z extents, n. Used to check a lean on the x=1.35 fence over time."""
    p, col = ext_scene(); col = col.astype(int)
    m = ((p[:, 0] > xr[0]) & (p[:, 0] < xr[1]) & (p[:, 1] > yr[0]) & (p[:, 1] < yr[1]) & (p[:, 2] > zmin)
         & (col.min(1) > 140) & (col.max(1) - col.min(1) < 30))
    q = p[m]
    if len(q) < 50: return {"ok": False, "n": int(len(q))}
    k = np.polyfit(q[:, 0], q[:, 2], 1)
    return {"ok": True, "deg": round(float(np.degrees(np.arctan(k[0]))), 1), "x": np.round([q[:, 0].min(), q[:, 0].max()], 3).tolist(),
            "y": round(float(np.median(q[:, 1])), 3), "zmax": round(float(q[:, 2].max()), 3), "n": int(len(q))}


def rod_line3d(arm, box=((0.8, 1.36), (0.35, 0.6)), zmin=0.03):
    """Wrist-cloud 3-D line fit of a LEANING rod (grey-shaded parts included: low-sat, min channel >90) inside the xy box.
    Returns the axis centre (the lower end's axis sits at z≈0.010, centre 0.295 up the axis), unit axis u (+x-ish), and deg.
    Verified on the fence lean (32°, centre ≈(1.107,0.47,0.166)); the ext cloud read y about 4 cm high there."""
    p, col = cloud(f"wrist{arm}"); col = col.astype(int)
    m = ((p[:, 2] > zmin) & (col.min(1) > 90) & (col.max(1) - col.min(1) < 20) & (p[:, 0] > box[0][0]) & (p[:, 0] < box[0][1])
         & (p[:, 1] > box[1][0]) & (p[:, 1] < box[1][1]))
    q = p[m][::5]
    if len(q) < 50: return None
    for _ in range(4):
        c0 = q.mean(0); u = np.linalg.svd(q - c0, full_matrices=False)[2][0]; u *= np.sign(u[0])
        q = q[np.linalg.norm(np.cross(q - c0, u), axis=1) < 0.02]
    c0 = q.mean(0); nrm = np.cross(u, np.cross([0, 0, 1], u)); nrm /= np.linalg.norm(nrm); a = c0 - 0.012 * nrm  # surface → axis
    lo = a + (0.0102 - a[2]) / u[2] * u; ctr = lo + 0.295 * u
    return {"ctr": np.round(ctr, 4).tolist(), "u": np.round(u, 3).tolist(), "deg": round(float(np.degrees(np.arcsin(u[2]))), 1)}

def rod_unlean(arm, ctr, deg, dst, yw=-np.pi / 2, zc=0.30):
    """Take a leaning rod back to flat (VERIFIED arm2: fence lean 31.9° → flat at (1.0,0.45), ~1 min; use rod_line3d for ctr/deg from a hover at (1.08,y,0.50)): tilted approach along tool z to the axis centre ctr
    (tilt = -rad(deg) at yaw -pi/2 for a rod rising toward +x), grip 40 N (the wall/table-constrained grip trips a joint-4/6
    reflex: recover, it still holds), then 5 mm line nudges up to zc (f.move chains re-tripped joint 6), graph_go un-tilt to dst
    at zc, lower with stop_force 5, open. Returns the width held."""
    ctr = np.asarray(ctr, float); tl = -np.radians(deg); zt = tilt_pose(*ctr, yw, tl)[:3, 2]
    A = [tilt_pose(*(ctr - s * zt), yw, tl) for s in np.linspace(0.20, 0, 12)]
    ch = plan_graph(arm, A)
    if ch is None: return {"ok": False, "why": "no approach chain"}
    grip(arm, 0.07); q = np.array(f.state()["q14"]); qs = [np.asarray(g) for _, g in ch]
    r = f.move(path=[q.tolist(), qs[0].tolist()], speed=0.1)
    if not r.get("ok"): return {"ok": False, "why": "pre", "r": str(r)[:150]}
    r = f.move(path=[x.tolist() for x in qs], speed=0.03)
    if not r.get("ok"): f.recover(); return {"ok": False, "why": "approach (pad hit? refit y)", "r": str(r)[:150]}
    w = grip(arm, 0.0, 40)[str(arm)]["width_m"]; time.sleep(0.5); f.recover()
    if not 0.015 < w < 0.04: return {"ok": False, "why": "grip", "width": w}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.005; line(arm, T, n=2, speed=0.01); f.recover()
    T[2, 3] = zc; r = line(arm, T, n=6, speed=0.02)
    if not r.get("ok"): return {"ok": False, "why": "lift", "r": str(r)[:150]}
    c = T[:2, 3]; B = [tilt_pose(*((1 - s) * c + s * np.asarray(dst)), zc, yw, (1 - s) * tl) for s in np.linspace(1 / 16, 1, 16)]
    r = graph_go(arm, B, speed=0.04)
    if not r.get("ok"): return {"ok": False, "why": "untilt", "r": str(r)[:150]}
    line(arm, down(dst[0], dst[1], 0.08, yw), n=5, speed=0.04); line(arm, down(dst[0], dst[1], 0.013, yw), n=5, speed=0.015, stop_force=5)
    grip(arm, 0.06); line(arm, down(dst[0], dst[1], 0.2, yw), n=4, speed=0.04)
    return {"ok": True, "width": w}


def rod_fence_lean(arm, c, ang, y, th=np.radians(35), wall_x=1.35, gap=0.02, zc=0.30, n=24):
    """Lean the lying rod (centre c, axis ang) on the x=1.35 fence at world y (VERIFIED arm2 twice: c (0.985,0.45) ang 0, y 0.45 → settled ≈32°, stayed; ~3 min, mostly the 1 mm contact steps). Pre-branch trick: plan_graph (no q) from down(c,zc) through the tilted carry, joint-move the EMPTY hand to
    its first config, THEN rod_pinch (keeps the branch), line up, graph_go the carry (n=24; 12 was too coarse), lower in
    1 mm steps until |ΔF|>2 N, open 0.05, back out 6 cm along -tool z."""
    c = np.asarray(c, float); y0 = ang - np.pi / 2; d = np.angle(np.exp(1j * (-np.pi / 2 - y0)))
    ctr = np.array([wall_x - gap - 0.295 * np.cos(th), y]); zt = 0.012 + 0.295 * np.sin(th)
    P = [tilt_pose(*((1 - s) * c + s * ctr), zc, y0 + s * d, -s * th) for s in np.linspace(1 / n, 1, n)]
    ch = plan_graph(arm, [down(c[0], c[1], zc, y0)] + P)
    if ch is None: return {"ok": False, "why": "no carry chain"}
    jump_to(arm, down(c[0], c[1], zc, y0)); q = np.array(f.state()["q14"])
    r = f.move(path=[q.tolist(), np.asarray(ch[0][1]).tolist()], speed=0.1)
    if not r.get("ok"): return {"ok": False, "why": "branch", "r": str(r)[:150]}
    rp = rod_pinch(arm, c, ang)
    if not rp.get("ok"): return {"ok": False, "why": "pinch", "r": rp}
    c = np.asarray(rp["c"]); line(arm, down(c[0], c[1], zc, y0), n=6, speed=0.05)
    P = [tilt_pose(*((1 - s) * c + s * ctr), zc, y0 + s * d, -s * th) for s in np.linspace(1 / n, 1, n)]
    g = graph_go(arm, P, run=False)
    if not g.get("ok"): return {"ok": False, "why": "carry plan from the pinch branch", "put_back": False}
    path = [np.array(f.state()["q14"])] + g["path"]; cl = rod1_clear(arm, path, c_t=(0, 0, -0.023))
    if cl["link"] < 0.01 or cl.get("obst"): return {"ok": False, "why": f"clearance {cl}"}
    r = f.move(path=[np.asarray(x).tolist() for x in path], speed=0.05)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not (r.get("ok") and 0.015 < w < 0.04): return {"ok": False, "why": "carry", "width": w, "r": str(r)[:150]}
    graph_go(arm, [tilt_pose(ctr[0], ctr[1], z, y0 + d, -th) for z in np.linspace(zc - 0.02, zt + 0.03, 8)], speed=0.03)
    W0 = np.array(f.state()["wrench"][str(arm)])
    for _ in range(45):
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] -= 0.001; line(arm, T, n=2, speed=0.004); time.sleep(0.2)
        W = np.array(f.state()["wrench"][str(arm)])
        if np.linalg.norm((W - W0)[3:]) > 2 or f.state()["fault"]: break
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3]); grip(arm, 0.05); time.sleep(0.5)
    T = np.array(f.state()["tips"][str(arm)]); T[:3, 3] -= 0.06 * T[:3, 2]; line(arm, T, n=4, speed=0.02)
    return {"ok": True, "z_contact": z, "planned": zt, "dW": np.round(W - W0, 2).tolist()}




SCENE_FILE = "scene_state.json"


def scene_snapshot(note=""):
    """Save the ext-camera inventory (no motion) as the expected scene in scene_state.json. Run after finishing work."""
    inv = inventory(ymin=-0.55)
    json.dump({"note": note, "time": time.time(), "objects": [{k: (list(map(float, v)) if isinstance(v, tuple) else v)
              for k, v in d.items()} for d in inv]}, open(SCENE_FILE, "w"), indent=0)
    return len(inv)


def scene_audit(tol=0.02):
    """Compare the current inventory with scene_state.json. Returns lines: 'moved', 'missing', 'new' per label
    (nearest match, xy and ztop tolerance). Run it at cold start to see whether the saved state is still true."""
    ref = json.load(open(SCENE_FILE)); cur = inventory(ymin=-0.55); out = []
    used = set()
    for r in ref["objects"]:
        cands = [(np.hypot(*(np.array(c["xy"]) - r["xy"])), i) for i, c in enumerate(cur) if c["label"] == r["label"] and i not in used]
        if not cands: out.append(f"missing {r['label']} at {np.round(r['xy'],3)}"); continue
        d, i = min(cands); used.add(i); c = cur[i]
        if d > tol or abs(c["ztop"] - r["ztop"]) > tol:
            out.append(f"moved {r['label']} {np.round(r['xy'],3)}/{r['ztop']:.3f} -> {np.round(c['xy'],3)}/{c['ztop']:.3f}")
    for i, c in enumerate(cur):
        if i not in used: out.append(f"new {c['label']} at {np.round(c['xy'],3)} top {c['ztop']:.3f}")
    return out or ["scene matches " + ref.get("note", "")]


def startup():
    """Cold-start check (≈20 s): clear a latched fault, report hand widths (≈0 or ≥0.07 = empty, else HOLDING
    something: don't park blindly), park empty arms, then scene_audit(). Returns a list of report lines."""
    out = []; s = f.state()
    if s["fault"]: out.append(f"fault {str(s['fault'])[:150]} -> recover {f.recover().get('ok')}")
    for a in ("1", "2"):
        w = f.state()["hands"][a]["width_m"]; tip = np.round(np.array(f.state()["tips"][a])[:3, 3], 3)
        held = 0.003 < w < 0.07
        out.append(f"arm{a} width {w:.3f} tip {tip}" + (" HOLDING?" if held else ""))
        if not held: out.append(f"  park{a} {park(int(a)).get('ok')}")
    try: out += scene_audit()
    except FileNotFoundError: out.append("no scene_state.json: run census() and scene_snapshot()")
    try:
        st = assembly_status(); bad = [k for k, v in st.items() if not v[0]]
        out.append(f"assembly goals ok {len(st) - len(bad)}/{len(st)}" + (f", failing {bad}" if bad else ""))
        d = scene_diff(save=False); out.append(f"scene_diff vs baseline: {len(d)} changed blobs" + (f" {[b['xy'] for b in d[:5]]}" if d else ""))
    except Exception as e: out.append(f"assembly/scene_diff check failed: {str(e)[:100]}")
    return out


def tilt_regrasp(arm, R, sang, u, phi, depth=0.03, thick=0.047, force=60, lift=0.1, run=True):
    """Pick up a brick LEANING on its long edge (wide face tilted `phi` rad from horizontal, e.g. propped on a cube)
    and hang it ON EDGE in a top-down grip. R = xyz of the ridge (highest long edge), sang = long-axis angle,
    u = horizontal unit vector (⟂ axis) toward which the upper wide face descends. The hand approaches down the upper
    face (tool z = d), fingers closing along the face normal n (across the 0.047 thickness), `depth` past the narrow
    top face; grip `force`, lift, then rotate about the long axis until n is horizontal (standard down pose, yaw ≈ sang-π/2).
    Returns dict ok, width, T (final tip pose)."""
    R = np.asarray(R, float); u = np.array([u[0], u[1], 0.0]); u /= np.linalg.norm(u); z = np.array([0, 0, 1.0])
    fr = lambda ph: (np.sin(ph) * u + np.cos(ph) * z, np.cos(ph) * u - np.sin(ph) * z)  # (n, d)
    n, d = fr(phi); p = R - thick / 2 * n + depth * d
    if not run: return {"p": p, "n": n, "d": d}
    grip(arm, 0.08)
    for sg in (1, -1):
        r = jump_to(arm, side_pose(p - 0.2 * d, d, sg * n), zmin=0.1)
        if (r or {}).get("ok"): break
    else: return {"ok": False, "stage": "pre"}
    if not line(arm, side_pose(p, d, sg * n), n=6, speed=0.03).get("ok"): return {"ok": False, "stage": "approach"}
    grip(arm, 0.0, force=force); time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.035 < w < 0.06: grip(arm, 0.08); return {"ok": False, "stage": "grip", "width": w}
    p = p + lift * z
    if not line(arm, side_pose(p, d, sg * n), n=4, speed=0.04).get("ok"): return {"ok": False, "stage": "lift", "width": w}
    for ph in np.linspace(phi, np.pi / 2, 7)[1:]:
        n, d = fr(ph)
        r = line(arm, side_pose(p, d, sg * n), n=2, speed=0.04)
        if not r.get("ok"): return {"ok": False, "stage": "rotate", "phi": float(ph), "width": f.state()["hands"][str(arm)]["width_m"]}
    return {"ok": True, "width": f.state()["hands"][str(arm)]["width_m"], "T": np.array(f.state()["tips"][str(arm)])}


def slope_grasp(arm, top, uphill, slope, depth=0.025, force=60, lift=0.1):
    """Pick a brick lying ON EDGE whose LONG AXIS is inclined (one end propped up), e.g. after a collapse.
    top = xyz of the top-face centre at the grasp point, uphill = horizontal unit vector along the axis toward the
    high end, slope = incline (rad). The hand tilts about its finger axis (⟂ brick axis) so tool z ⟂ the top face
    and leans uphill, descends `depth` below the top face, grips across the 0.05 thickness, lifts `lift`, then
    levels (tilt→0) so the brick hangs on edge as after move_brick (top ≈ depth above the TCP; table z_expect ≈ 0.057).
    Verified: (-0.205,0.487,0.131), uphill (0.69,-0.72), slope 0.44 → held 0.055. Clear neighbours first:
    the open fingers (0.08) reach ~4 cm beyond the brick sides."""
    uphill = np.array([uphill[0], uphill[1], 0.0]); uphill /= np.linalg.norm(uphill); top = np.asarray(top, float)
    yb = np.arctan2(uphill[1], uphill[0]) + np.pi / 2  # closing axis ⟂ brick axis
    for yaw in (yb, yb - np.pi):
        for tl in (slope, -slope):
            z = np.array(tilt_pose(0, 0, 0, yaw, tl))[:3, 2]
            if z[:2] @ uphill[:2] < 0: continue  # approach must lean uphill
            p = top + depth * z; P = lambda p, t=tl: tilt_pose(p[0], p[1], p[2], yaw, t)
            grip(arm, 0.08)
            if (jump_to(arm, P(p - 0.2 * z)) or {}).get("ok"): break
        else: continue
        break
    else: return {"ok": False, "stage": "hover"}
    r = line(arm, P(p), n=8, speed=0.02, stop_force=30)
    if not r.get("ok"): return {"ok": False, "stage": "descend", "r": r}
    grip(arm, 0.0, force=force); time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.035 < w < 0.065: grip(arm, 0.08); return {"ok": False, "stage": "grip", "width": w}
    p = np.array(f.state()["tips"][str(arm)])[:3, 3] + [0, 0, lift]
    for t in np.linspace(tl, 0, 5):
        if not line(arm, tilt_pose(p[0], p[1], p[2], yaw, t), n=3, speed=0.03).get("ok"): return {"ok": False, "stage": "level"}
    return {"ok": True, "width": f.state()["hands"][str(arm)]["width_m"], "yaw": yaw}


def _cyl_axis(G, c):
    """Axis of a LYING cylinder from its cloud G (N×3) around c: the top-surface height depends only on the across
    coordinate, so pick the angle minimising the z spread within 4 mm across-bins (5° scan, 1° refine). Works for the
    short lidless jar (L≈D) where ridge SVD/extents are ±90° wrong. Returns (u, residual_mm)."""
    G = G[(G[:, 2] > 0.02) & (np.linalg.norm(G[:, :2] - c, axis=1) < 0.09)]
    def cost(t):
        s = (G[:, :2] - c) @ np.r_[-np.sin(t), np.cos(t)]; b = np.round(s / 0.004); v = n = 0
        for k in np.unique(b):
            z = G[b == k, 2]
            if len(z) > 3: v += z.var() * len(z); n += len(z)
        return np.sqrt(v / max(n, 1)) * 1000
    ts = np.radians(np.arange(0, 180, 5)); t0 = min(ts, key=cost)
    t1 = min(t0 + np.radians(np.arange(-4, 5)), key=cost)
    return np.r_[np.cos(t1), np.sin(t1)], round(float(cost(t1)), 2)

def jar_locate(cams=("ext_top", "ext_side"), zmax=0.1, hint=None):
    """(zmax 0.1 excludes the tower's cube_green (z 0.10–0.15), which hijacked the cluster when the jar lay next to the tower; pass zmax=0.13 for an UPRIGHT jar's lid.) LYING/upright jar from the ext cameras (park arms first; they occlude). Green body (hue 0.25–0.42, excludes
    teal bin 0.42–0.5) + yellow lid points, z<zmax. Returns {c: body centroid xy, a: unit axis toward the lid (xy;
    = ±u, the _cyl_axis fit, when u_res<16 mm, else a_lid from the lid centroid, 10-20° off), lid: lid centroid, zt, n}.
    c can sit 1-2.5 cm toward the lid/cameras: before a pivot, refine with a wrist hover + jar_axis (base, c, a). Lying: g for jar_move = c + 0.012·a, yaw = atan2(a) + π/2."""
    Ps, Cs = [], []
    for cam in cams:
        P, C = ext_cloud(cam); Ps.append(P); Cs.append(C)
    P = np.concatenate(Ps); C = np.concatenate(Cs).astype(float) / 255
    mx = C.max(1); mn = C.min(1); d = mx - mn + 1e-9
    h = np.where(mx == C[:, 1], (2 + (C[:, 2] - C[:, 0]) / d) / 6, np.where(mx == C[:, 0], ((C[:, 1] - C[:, 2]) / d % 6) / 6, (4 + (C[:, 0] - C[:, 1]) / d) / 6))
    sat = d / (mx + 1e-9); ok = (P[:, 2] > 0.005) & (P[:, 2] < zmax) & (sat > 0.35) & (mx > 0.2)
    g = ok & (h > 0.25) & (h < 0.42); y = ok & (h > 0.11) & (h < 0.19)
    if g.sum() < 30: return {"ok": False, "n": int(g.sum())}
    # keep ONE cluster (green cubes elsewhere polluted c by 10+ cm): points within 0.1 of `hint` or of the densest 6 cm cell
    G0 = P[g]; ctr = np.asarray(hint, float) if hint is not None else None
    if ctr is None:
        ij = np.floor(G0[:, :2] / 0.04).astype(int); u_, cnt = np.unique(ij, axis=0, return_counts=True)
        nb = [cnt[np.abs(u_ - u).max(1) <= 1].sum() for u in u_]  # 12 cm window: a lying jar spans several cells, a cube one
        ctr = (u_[int(np.argmax(nb))] + 0.5) * 0.04
    for _ in range(2): ctr = np.median(G0[np.linalg.norm(G0[:, :2] - ctr, axis=1) < 0.1, :2], 0)
    keep = np.linalg.norm(P[:, :2] - ctr, axis=1) < 0.12; g &= keep
    if g.sum() < 30: return {"ok": False, "n": int(g.sum())}
    G = P[g]; zt = np.percentile(G[:, 2], 98); top = G[G[:, 2] > zt - 0.012]
    c = np.median((top if len(top) > 20 else G)[:, :2], 0)  # the top ridge lies over the axis; the all-points median is biased toward the cameras (≈1 cm)
    near = y & (np.linalg.norm(P[:, :2] - c, axis=1) < 0.12); L = P[near]
    out = {"ok": True, "c": np.round(c, 4), "zt": round(float(np.percentile(G[:, 2], 98)), 4), "n": int(g.sum()),
           "ext_x": np.round(np.percentile(G[:, 0], [2, 98]), 3), "ext_y": np.round(np.percentile(G[:, 1], [2, 98]), 3)}
    u, res = _cyl_axis(G, c); out["u"] = np.round(u, 3); out["u_res"] = res  # lying axis (sign-free); res mm ≲3 = good fit
    if len(L) > 10:
        lc = np.median(L[:, :2], 0); a = lc - c; out["lid"] = np.round(lc, 4); out["a_lid"] = np.round(a / np.linalg.norm(a), 3)
        # the lid-centroid axis is 10-20° off (lid seen partly); the _cyl_axis u matched a wrist jar_axis to 0.1° -> a = ±u
        out["a"] = out["u"] * (1 if np.dot(out["u"], a) >= 0 else -1) if res < 16 else out["a_lid"]
    else: out["a"] = out["u"]; out["a_sign"] = False  # lid unseen (occluded/off): axis only, sign unknown
    return out


def jar_pivot_held(a, arm=1, s_g=0.062, deg_end=65, speed=0.02, go=True):
    """Stand up a lying jar that `arm` is ALREADY chord-holding on the table (e.g. jar_move(..., hold=True)): no
    regrasp, so a rolling jar can't escape. Pivot edge B = tip_xy - s_g·a (jar_move grasps at c + 0.012a = base +
    0.062a), n = (a_y, -a_x, 0); pivot_path from the live q → run → open → back out 8 cm horizontally → up to 0.2.
    go=False returns only the plan check. Pre-check a target with pivot_scan(c, deg, variants=({'s_g':0.062,'zp':z},))."""
    a = np.r_[a[0], a[1]] / np.hypot(*a); n = (a[1], -a[0], 0.0)
    Tg = np.array(f.state()["tips"][str(arm)]); piv = np.r_[Tg[:2, 3] - s_g * a, 0.0]
    degs = np.arange(1, deg_end + 1, 1.0); r = pivot_path(arm, Tg, piv, n, degs, np.array(f.state()["q14"]))
    if not r["ok"] or not go: return {"ok": bool(r["ok"]), "why": r.get("why"), "B": np.round(piv[:2], 4)}
    rr = run_path(arm, r["path"], range(1, len(r["path"])), speed=speed); time.sleep(0.5)
    if f.state()["fault"]: f.recover()
    grip(arm, 0.08); time.sleep(0.8)
    def leg(T1, n_=8, sp=0.03, sf=None):
        T_ = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T_, T1, n_), f.state()["q14"], 0.2)
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf) if j["ok"] else {"ok": False}
    with obst_except(piv[:2], 0.15):
        E = np.array(f.state()["tips"][str(arm)]); h = E[:2, 2] / max(np.linalg.norm(E[:2, 2]), 1e-6)
        back = E.copy(); back[:2, 3] -= 0.08 * h; leg(back, 8, 0.01, 10)
        up = np.array(f.state()["tips"][str(arm)]); up[2, 3] = 0.2; leg(up, 6, 0.03)
    return {"ok": bool(rr.get("ok")), "B": np.round(piv[:2], 4), "why": str((rr.get("refused") or {}).get("why"))[:100]}


def jar_wrist_find(arm=1, xy=(-0.4, -0.36), z=0.45, yaw=0.0, park_after=True):
    """Find a LYING jar where ext_top is blind (x < −0.2, the arm1 valley corner): top-down wrist hover at (xy, z, yaw)
    (yaw 0 plans at x≈−0.4, where most yaws have no IK) → green/yellow medians → jar_axis. Returns {ok, c, a (toward
    the lid), ad, base, n_green, lid}. bg (≈20 s)."""
    r = jump_to(arm, down(xy[0], xy[1], z, yaw))
    if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
    P, C = cloud(f"wrist{arm}"); Cf = C.astype(float); m = (P[:, 2] > 0.01) & (P[:, 2] < 0.12)
    g = m & (Cf[:, 1] > Cf[:, 0] + 25) & (Cf[:, 1] > Cf[:, 2] + 25); y = m & (Cf[:, 0] > 150) & (Cf[:, 1] > 120) & (Cf[:, 2] < 90)
    if park_after: park(arm)
    if g.sum() < 200: return {"ok": False, "why": f"{int(g.sum())} green pts"}
    c = np.median(P[g], 0)[:2]; lid = np.median(P[y], 0)[:2] if y.sum() > 50 else None
    a = (lid - c) if lid is not None else np.r_[1.0, 0.0]
    ax = jar_axis(P, C, c, a / np.linalg.norm(a))
    return {"ok": True, "c": ax["c"], "a": ax["a"], "ad": float(np.degrees(np.arctan2(ax["a"][1], ax["a"][0]))), "base": ax["base"],
            "n_green": int(g.sum()), "lid": lid}


def jar_hold(arm, c, a, hz=0.33, s_off=-0.02, zg=0.057, force=20, fit=True):
    """VISE for a slowly rolling LYING jar: top-down wrist hover over c (ext guess) → jar_axis fit → jar_centre_descend
    (probing chord descent) at c + s_off·a (s_off<0 = toward the base, clear of a lid hand) with closing ⟂ axis (stop 20, pads
    self-centre) → grip `force`. Returns {ok, c, a, B (base face xy), ad, z, w, yaw}. Release with chord_free(arm). bg."""
    c = np.asarray(c, float); a = np.asarray(a, float) / np.linalg.norm(a); yaw = float(np.arctan2(a[1], a[0]) + np.pi / 2)
    r = None
    for yw in (yaw, yaw + np.pi):
        r = jump_to(arm, down(c[0], c[1], hz, yw))
        if (r or {}).get("ok"): break
    for yw in (yaw, yaw + np.pi):  # arm2 from HOME often has 'no clear joint path' (teal bin / shelf): use the graph
        if (r or {}).get("ok"): break
        r = graph_go(arm, [down(c[0], c[1], hz, yw)], speed=0.1)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {r}"}
    # fit=False trusts the given c (body mid) / a: the wrist fit merges a touching tower cube (axis 25° off → never centred)
    ax = jar_axis(*cloud(f"wrist{arm}"), c, a) if fit else {"c": c, "a": a, "base": c - 0.072 * a}
    c, a = np.asarray(ax["c"]), np.asarray(ax["a"])
    g = c + s_off * a; yaw = float(np.arctan2(a[1], a[0]) + np.pi / 2); q = f.state()["q14"]; best = None
    k7 = slice(0, 7) if arm == 1 else slice(7, 14)
    for yw in (yaw, yaw + np.pi):  # keep the branch with the most joint margin along the descent (probe legs shift ±1–2 cm)
        H, G = down(g[0], g[1], 0.16, yw), down(g[0], g[1], zg - 0.01, yw)
        for x in [x for x in f.ik({arm: H}, q)[str(arm)] if x["free"]][:8]:
            jj = jac_follow(arm, interp_poses(H, G, 8), x["q14"], 0.2)
            if not jj["ok"]: continue
            Q = np.array(jj["path"])[:, k7]; m = float(np.min(np.minimum(Q - LIM_LO, LIM_HI - Q)))
            if best is None or m > best[4]: best = (yw, x["q14"], H, down(g[0], g[1], zg, yw), m)
    if best is None: return {"ok": False, "why": "no descent branch", "c": c, "a": a}
    yw, qh, H, G, _ = best; grip(arm, 0.08)
    r = jump_to(arm, H, near=np.array(qh))
    if not (r or {}).get("ok"): r = jline(arm, H, 8, 0.05, margin=0.05)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"pre {r}", "c": c, "a": a}
    rc = jar_centre_descend(arm, g, yw, zg, stop=20)  # probe (stop 5) + re-centre: a brute descent landed on the shoulder (z 0.091)
    if f.state()["fault"]: f.recover()
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if not rc.get("ok") or z > zg + 0.008:
        jline(arm, H, 4, 0.03, margin=0.02); return {"ok": False, "why": f"descend {rc.get('why')} z {z:.4f}", "c": c, "a": a}
    grip(arm, 0.0, force); time.sleep(0.6)
    return {"ok": True, "c": c, "a": a, "B": np.asarray(ax["base"]), "ad": float(np.degrees(np.arctan2(a[1], a[0]))), "z": z,
            "w": f.state()["hands"][str(arm)]["width_m"], "yaw": yw}


def jar_refine(arm=1, j=None, hz=0.33, hint=None):
    """LYING jar pose for jar_pivot from a wrist hover (verified: ext c was 2.4 cm and its lid axis 12° off; the
    wrist fit matched _cyl_axis): jar_locate (or j) → jump_to a top-down hover 4 cm toward `arm`'s base → jar_axis.
    Returns {ok, B (base face xy = pivot edge), a (toward lid), c, ad (deg)}. Next: pivot_scan(c, ad, arm) → jar_pivot(..., track=False)."""
    j = j or jar_locate(hint=hint)  # hint = rough jar xy: an arm occluding the jar made the ext fit pick a green cube
    if not j.get("ok"): return {"ok": False, "why": "jar_locate"}
    c, a = np.asarray(j["c"], float), np.asarray(j["a"], float); yaw = float(np.arctan2(a[1], a[0]) + np.pi / 2)
    d = -np.sign(c[0] - (0.0 if arm == 1 else 0.7)) * 0.04
    ok = False
    for k, yw in enumerate((yaw, yaw + np.pi, yaw + np.pi / 2)):  # some yaws have NO IK (yaw≈0 at x≈-0.35..-0.55)
        Hh = down(c[0] + d, c[1], hz, yw)
        if (jump_to(arm, Hh) or {}).get("ok") or jline(arm, Hh, 10, 0.05).get("ok"): ok = True; break
        if k == 0: park_safe(arm)  # from a low pose near the jar neither works; from the park pose jump_to does
        if (jump_to(arm, Hh) or {}).get("ok"): ok = True; break
    if not ok: return {"ok": False, "why": "hover", "j": j}
    r = jar_axis(*cloud(f"wrist{arm}"), c, a); j2 = jar_locate(hint=c)  # ext c at the same moment → jar_pivot(catch=, c_ext=)
    if j2.get("ok"): j = j2
    return {"ok": True, "B": np.round(r["base"], 4), "a": np.round(r["a"], 4), "c": np.round(r["c"], 4), "c_ext": np.asarray(j["c"], float),
            "ad": float(np.degrees(np.arctan2(r["a"][1], r["a"][0])))}


def pivot_scan(c, a_deg, arm=1, dB=(0.0,), da=(0, -10, 10), variants=({}, {"s_g": 0.075, "deg_end": 60}), first=True, **extra):
    """Feasibility scan for jar_pivot around a measured LYING jar: body centre c (xy), lid-axis angle a_deg. Tries
    B = c − 0.05a + dB·a (dB shifts along the axis), angle offsets da, and kwarg variants; ≈4–7 s per check (bg).
    Returns [(B, a, kw)] feasible (the first only if first=True). Feasibility flips with 1–2 cm / 10°, so scan.
    extra → jar_pivot (e.g. zp=0.069 to plan from the shoulder-grasp height the live grasp really has)."""
    out = []
    for d in da:
        t = np.radians(a_deg + d); a = np.r_[np.cos(t), np.sin(t)]
        for db in dB:
            B = np.asarray(c, float) - 0.05 * a + db * a
            for kw in variants:
                if jar_pivot(tuple(B), tuple(a), go=False, arm=arm, **kw, **extra).get("ok"):
                    out.append((np.round(B, 4), np.round(a, 4), kw))
                    if first: return out
                    break
    return out

def jar_catch(arm, g, yaw, zg=0.057, tol=0.02, vmax=0.002, timeout=240, force=30):
    """Grab a ROCKING lying jar (it swings back and forth for minutes along an arc, pausing at the ends): hover over
    the expected turning point g first (jump_to at 0.16; ext cams still see the jar under the hand), watch jar_locate,
    and when its grasp point c+0.012a is within tol of g and slower than vmax, glide from the hover straight to it
    (stop_force 20, the pads self-centre it) and grip. Returns {ok, g, z, w, a}."""
    def leg(T1, n=6, sp=0.03, sf=None):
        T0 = np.array(f.state()["tips"][str(arm)]); j = jac_follow(arm, interp_poses(T0, T1, n), f.state()["q14"], 0.2)
        if not j["ok"]: return {"ok": False, "why": j.get("why")}
        return run_path(arm, j["path"], range(1, len(j["path"])), speed=sp, stop_force=sf)
    with obst_except(g, 0.15):
        r = jump_to(arm, down(g[0], g[1], 0.16, yaw))
        if not (r or {}).get("ok"): return {"ok": False, "why": f"hover {str(r)[:80]}"}
        prev = None; t0 = time.time()
        while time.time() - t0 < timeout:
            j = jar_locate(); t = time.time()
            if not j.get("ok"): continue
            a = j.get("a")
            if a is None: a = j["u"] * np.sign(j["u"] @ np.r_[np.cos(yaw - np.pi / 2), np.sin(yaw - np.pi / 2)])  # lid hidden by the hand: ridge axis, lid side from yaw
            j["a"] = a; gm = j["c"] + 0.012 * a
            v = np.linalg.norm(gm - prev[0]) / (t - prev[1]) if prev else 1.0; prev = (gm, t)
            if np.linalg.norm(gm - np.asarray(g)) < tol and v < vmax:
                grip(arm, 0.08); rr = leg(down(gm[0], gm[1], zg, yaw), 8, 0.03, 20); time.sleep(0.3)
                if f.state()["fault"]: f.recover()  # a pad on the curved top trips joint-4 reflexes
                z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
                if z > zg + 0.008:
                    s = f.state(); cp = contact_point(arm, s["wrench"][str(arm)]); cp = None if cp is None else np.round(cp[0], 3)
                    leg(down(gm[0], gm[1], 0.16, yaw), 4); return {"ok": False, "why": f"stop z {z:.4f} cp {cp} {rr.get('why')}", "g": gm, "v": v}
                grip(arm, 0.0, force); time.sleep(0.6)
                return {"ok": True, "g": gm, "z": z, "w": f.state()["hands"][str(arm)]["width_m"], "a": j["a"]}
    return {"ok": False, "why": "timeout"}


def pivot_spots(xy=None, arm=None, a_deg=None, k=8):
    """Feasible jar_pivot (go=False, s_g 0.065, deg_end 65, other arm parked) grid from snaps/pivot_map*.json:
    rows [arm, Bx, By, a_deg, ok] on a 0.1 grid × a every 45° (so far: arm1 x 0.1–0.3, y -0.2–0.4; arm2 x 0.1 only; extend with the jar_pivot(go=False) loop, ≈8 checks/min). Returns the k feasible rows
    nearest to xy (optionally one arm / one axis angle). Near-miss spots may still work with s_g 0.075/deg_end 60."""
    import json, glob
    rows = [r for fn in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "snaps", "pivot_map*.json")) for r in json.load(open(fn))]
    rows = {tuple(r[:4]): r[4] for r in rows}
    ok = [r for r, v in rows.items() if v and (arm is None or r[0] == arm) and (a_deg is None or r[3] % 360 == a_deg % 360)]
    if xy is not None: ok.sort(key=lambda r: np.hypot(r[1] - xy[0], r[2] - xy[1]))
    return ok[:k]


def jar_wait_slow(hint=None, vmax=0.0006, wait=300, region=None):
    """Poll jar_locate until the (rolling) lying jar moves < vmax m/s (and, if region=(x0,x1,y0,y1), its ext c is inside).
    Returns the last jar_locate dict or None."""
    prev, t0 = None, time.time()
    while time.time() - t0 < wait:
        j = jar_locate(hint=hint); t = time.time()
        if not j.get("ok") or j.get("lid") is None: time.sleep(2); continue
        hint = tuple(j["c"]); v = np.linalg.norm(j["c"] - prev[0]) / (t - prev[1]) if prev else 1.0; prev = (j["c"], t)
        inside = region is None or (region[0] < j["c"][0] < region[1] and region[2] < j["c"][1] < region[3])
        if v < vmax and inside: return j
        time.sleep(2)
    return None


def jar_relocate(arm, c1, ad1, hint=None, vmax=0.0006, region=None, wait=300, s_off=0.012, ca=None, **kw):
    """Carry a (slowly rolling) LYING jar so its centre lands at c1 with the lid axis at ad1 degrees:
    jar_wait_slow → jar_hold (probing COM descent, s_off +0.012) → jar_carry_held (preplanned; kw e.g. via=, z_carry=).
    Axis turns by the short way (ad1 − ad wrapped to ±180). bg."""
    if ca is None:
        j = jar_wait_slow(hint, vmax, wait, region)
        if j is None: return {"ok": False, "why": "never slowed"}
        h = jar_hold(arm, j["c"], np.asarray(j["lid"]) - j["c"], s_off=s_off)
    else: h = jar_hold(arm, *map(np.asarray, ca), s_off=s_off, fit=False)  # ca=(c body mid, a unit toward the lid), jar at rest  # s_off<0 grips nearer the base (a neighbour near the lid)
    if not h["ok"]: park(arm); return {"ok": False, "why": f"hold {h.get('why')}"}
    a = np.asarray(h["a"]); g0 = np.asarray(h["c"]) + s_off * a
    d = (ad1 - h["ad"] + 180) % 360 - 180; a1 = np.r_[np.cos(np.radians(ad1)), np.sin(np.radians(ad1))]
    g1 = np.asarray(c1, float) + s_off * a1
    r = jar_carry_held(arm, tuple(g0), h["yaw"], h["z"], tuple(g1), h["yaw"] + np.radians(d), **kw)
    return {"ok": bool(r.get("ok")), "hold": {k: h[k] for k in ("c", "ad", "w")}, "carry": r}


def jar_twist(arm, h, phi, lift=0.006, speed=0.01):
    """Roll a LYING jar that `arm` holds (jar_hold result h) about its own axis by phi rad (right-hand about h['a']):
    lift `lift`, rotate the hand about the jar axis line (centre z 0.046+lift), lower until contact (stop 8), keep holding.
    Used to bring the lid ridge into lid_pivot's |th| ≲ 0.6 window (an eccentric lid gives the jar a preferred roll)."""
    T = np.array(f.state()["tips"][str(arm)]); T1 = T.copy(); T1[2, 3] += lift
    j = jac_follow(arm, interp_poses(T, T1, 3), f.state()["q14"], 0.2)
    if not j["ok"]: return {"ok": False, "why": f"lift {j.get('why')}"}
    run_path(arm, j["path"], range(1, len(j["path"])), speed=speed)
    T1 = np.array(f.state()["tips"][str(arm)]); a3 = np.r_[np.asarray(h["a"], float), 0.0]
    piv = np.r_[np.asarray(h["c"], float)[:2], 0.046 + lift]; n = int(max(3, abs(np.degrees(phi)) // 2))
    j = jac_follow(arm, [rot_about(T1, piv, a3, phi * k / n) for k in range(n + 1)], f.state()["q14"], 0.2)
    if not j["ok"]: return {"ok": False, "why": f"twist {j.get('why')}"}
    run_path(arm, j["path"], range(1, len(j["path"])), speed=speed)
    T2 = np.array(f.state()["tips"][str(arm)]); T3 = T2.copy(); T3[2, 3] -= lift + 0.004
    j = jac_follow(arm, interp_poses(T2, T3, 3), f.state()["q14"], 0.2)
    if j["ok"]: run_path(arm, j["path"], range(1, len(j["path"])), speed=0.005, stop_force=8)
    if f.state()["fault"]: f.recover()
    return {"ok": True, "w": f.state()["hands"][str(arm)]["width_m"], "z": float(np.array(f.state()["tips"][str(arm)])[2, 3])}


def jar_roll_by(arm, h, phi, step=0.55):
    """Roll a LYING jar that `arm` holds (jar_hold result h: c, a) about its own axis by phi rad (th_lid → th − phi for
    lid_pose/lid_pivot) in twists of ≤step: jar_twist → (if more remains) chord_free → jar_hold again at h's c. Ends holding.
    Returns {ok, h (latest hold), done (rad rolled)}."""
    done, n = 0.0, int(np.ceil(abs(phi) / step - 1e-9))
    for k in range(n):
        d = phi / n; r = jar_twist(arm, h, d)
        if not r["ok"]: return {"ok": False, "why": r.get("why"), "h": h, "done": done}
        done += d
        if k == n - 1: break
        chord_free(arm); h2 = jar_hold(arm, h["c"], h["a"], s_off=0.012)
        if not h2["ok"]: return {"ok": False, "why": f"regrip {h2.get('why')}", "h": h, "done": done}
        h = h2
    return {"ok": True, "h": h, "done": done}


def lid_recap_stand(arm, L, vise=None, push=0.004, force=20, open_w=0.035, psis=(0.3, 0.2, 0.5, 0.4), deg_end=90,
                    go=True, max_sols=6, speed=0.02):
    """LOOSE lid standing beside a LYING lidless body (vise arm optionally holding the body): pinch the lid ridge end-on
    (L = lid_fit), slide it onto the body (lid_recap's move), KEEP the pinch, let the vise go (chord_free + rise), then
    rotate the whole jar 90° about the base edge B0 (lid_pivot's final move) → upright ridge pinch → open, back off.
    Plans a branch where the pinch, the slide AND the pivot are all continuous. go=False = plan only. bg."""
    a2 = np.asarray(L["a"], float); lr = L["lr"]; q = np.array(f.state()["q14"]); k7 = slice(0, 7) if arm == 1 else slice(7, 14)
    s0 = 0.113 + lr["face_s"] - 0.001; h = 0.048 + lr["dz"]; n = (a2[1], -a2[0], 0.0); piv = np.r_[L["B0"][0], L["B0"][1], 0.0]
    degs = np.arange(2, deg_end + 1, 2.0); best = None
    for psi in psis:
        for tv in (lr["th"], lr["th"] + np.pi):
            T0 = lid_pose(L["B"], a2, tv, psi, s0, h); T1 = lid_pose(L["B0"], a2, tv, psi, 0.113 - push, h)
            sols = sorted([x for x in f.ik({arm: T0}, q)[str(arm)] if x["free"]], key=lambda x: np.abs(np.array(x["q14"])[k7] - q[k7]).sum())
            for x in sols[:max_sols]:
                j = jac_follow(arm, interp_poses(T0, T1, 6), x["q14"], 0.05)
                if not j["ok"]: continue
                r = pivot_path(arm, T1, piv, n, degs, np.array(j["path"][-1]))
                if r["ok"]: best = (psi, tv, np.array(x["q14"]), T0, T1); break
            if best: break
        if best: break
    if best is None: return {"ok": False, "why": "no recap+pivot branch"}
    if not go: return {"ok": True, "psi": best[0], "th": best[1]}
    psi, tv, q0, T0, T1 = best; Tp = T0.copy(); Tp[:3, 3] -= 0.07 * T0[:3, 2]
    r = _low_approach(arm, Tp, q0)
    if not (r or {}).get("ok"): return {"ok": False, "why": f"pre-pose {r}"}
    grip(arm, open_w); time.sleep(0.4)
    with obst_except(T0[:2, 3], 0.2):
        jline(arm, T0, 8, 0.01, None, margin=0.05)
        grip(arm, 0.0, force); time.sleep(0.6); w = f.state()["hands"][str(arm)]["width_m"]
        if f.state()["fault"]: f.recover()
        if not 0.004 < w < 0.02:
            grip(arm, open_w); jline(arm, Tp, 6, 0.02, margin=0.02); return {"ok": False, "why": f"grip width {w:.4f}"}
        rs = jline(arm, T1, 10, 0.005, 15, margin=0.05); time.sleep(0.4)
        if f.state()["fault"]: f.recover()
        if vise is not None:
            chord_free(vise, away=np.array(f.state()["tips"][str(arm)])[:2, 3])
            T = np.array(f.state()["tips"][str(vise)]); T[2, 3] = 0.3; jline(vise, T, 8, 0.05, margin=0.02)
        Tg = np.array(f.state()["tips"][str(arm)]); piv_l = piv + np.r_[(Tg[:2, 3] - T1[:2, 3]) @ a2 * a2, 0.0]
        r = pivot_path(arm, Tg, piv_l, n, degs, np.array(f.state()["q14"]))
        if not r["ok"]:
            grip(arm, open_w); return {"ok": False, "why": f"live pivot {r.get('why')}", "w": w, "slide": bool((rs or {}).get("ok"))}
        rr = run_path(arm, r["path"], range(1, len(r["path"])), speed=speed); time.sleep(0.5)
        if f.state()["fault"]: f.recover()
        grip(arm, open_w); time.sleep(0.8)
        E = np.array(f.state()["tips"][str(arm)]); E[:3, 3] -= 0.08 * E[:3, 2]; jline(arm, E, 6, 0.02, margin=0.02)
    if vise is not None: park(vise)
    return {"ok": bool(rr.get("ok")), "w": w, "psi": psi, "th": tv, "slide": bool((rs or {}).get("ok")),
            "why": str((rr.get("refused") or {}).get("why"))[:100]}




def topview(path="tmp.png", x=(-0.6, 1.3), y=(-0.2, 0.95), res=0.004, scale=1, zmin=0.008):
    """Orthographic colour map of the table from the merged ext cloud (arms parked): each cell = colour of its highest
    point; cells with top < zmin are dimmed; grid lines every 0.1 m (brighter every 0.5 m), +x right, +y UP.
    Saves `path` and returns (img, H heights). The quickest way to read object layout/colours in world xy."""
    from PIL import Image, ImageDraw
    P, C = ext_scene(); nx, ny = int((x[1] - x[0]) / res), int((y[1] - y[0]) / res)
    i = ((P[:, 0] - x[0]) / res).astype(int); j = ((y[1] - P[:, 1]) / res).astype(int)
    k = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (P[:, 2] < 0.6); i, j, P, C = i[k], j[k], P[k], C[k]
    o = np.argsort(P[:, 2]); H = np.full((ny, nx), np.nan); img = np.zeros((ny, nx, 3), np.uint8)
    H[j[o], i[o]] = P[o, 2]; img[j[o], i[o]] = C[o]
    img[np.nan_to_num(H, nan=0) < zmin] //= 3
    im = Image.fromarray(img).resize((nx * scale, ny * scale), Image.NEAREST); d = ImageDraw.Draw(im)
    for gx in np.arange(np.ceil(x[0] * 10) / 10, x[1], 0.1):
        px = (gx - x[0]) / res * scale; d.line([(px, 0), (px, ny * scale)], fill=(255, 255, 255) if abs(gx * 2 - round(gx * 2)) < 1e-6 else (90, 90, 90))
    for gy in np.arange(np.ceil(y[0] * 10) / 10, y[1], 0.1):
        py = (y[1] - gy) / res * scale; d.line([(0, py), (nx * scale, py)], fill=(255, 255, 255) if abs(gy * 2 - round(gy * 2)) < 1e-6 else (90, 90, 90))
    im.save(path); return im, H


def ring_fit(arm, hint, r=0.06, z=(0.0, 0.035), col=None):
    """Flat ring near hint from the current wrist view (hover ≈0.25 above it): points with z in `z` within r of hint
    (other objects must be ≥r away, or pass col='red'/... to use COLMASK) → centre (mean, 2 passes),
    inner/outer radius (2nd/98th pct), top z."""
    P, C = cloud(f"wrist{arm}"); c = np.asarray(hint, float)
    keep = COLMASK[col](C / (C.max() if C.max() > 1 else 1)) if col else np.ones(len(P), bool)
    for rr in (r, r * 0.8):
        Q = P[keep & (np.linalg.norm(P[:, :2] - c, axis=1) < rr) & (P[:, 2] > z[0]) & (P[:, 2] < z[1])]
        if len(Q) < 50: return {"ok": False, "why": f"{len(Q)} pts"}
        c = Q[:, :2].mean(0)
    d = np.linalg.norm(Q[:, :2] - c, axis=1)
    return {"ok": True, "c": c, "r_in": float(np.percentile(d, 2)), "r_out": float(np.percentile(d, 98)), "top": float(np.percentile(Q[:, 2], 95)), "n": len(Q)}


def floor_probe(arm, x, y, yw=np.pi / 2, zend=-0.008, width=None, stop=4):
    """Vertical fingertip probe: hover 0.03 → descend at 8 mm/s with stop_force `stop` to TCP zend. width=None keeps the
    current grip. Returns (TCP z at stop, fz, refusal text). Recovers a reflex."""
    if width is not None: grip(arm, width); time.sleep(0.8)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = max(0.04, T[2, 3]); line(arm, T, n=2, speed=0.03)
    line(arm, down(x, y, 0.03, yw), n=4, speed=0.05); H = np.array(f.state()["tips"][str(arm)])
    j = jac_follow(arm, interp_poses(H, down(x, y, zend, yw), 6), f.state()["q14"], 0.2)
    if not j["ok"]: return None, None, "ik"
    r = run_path(arm, j["path"], range(1, len(j["path"])), speed=0.008, stop_force=stop); s = f.state()
    if s["fault"]: f.recover()
    return round(float(np.array(s["tips"][str(arm)])[2, 3]), 4), round(s["wrench"][str(arm)][5], 1), str(r.get("refused", {}).get("why", ""))[:90]


def reach_zmax(arm, x, y, yaw=np.pi/2, zs=np.arange(0.02, 0.46, 0.02)):
    """Highest top-down TCP z (on the zs grid) with a collision-free IK solution for arm at (x,y,yaw); None if none.
    Far reach (e.g. arm1 at y 0.74) caps hovers low (0.12), so jump_to at zmin 0.15 fails there."""
    q = f.state()["q14"]; best = None
    for z in zs:
        if any(t["free"] for t in f.ik({arm: down(x, y, float(z), yaw)}, q)[str(arm)]): best = float(z)
    return best


def ring_chord_grasp(arm, c, top, e=0.028, yaw=0.0, hz=0.12, depth=0.005, force=20):
    """Chord pinch of a flat ring too wide for the 0.08 opening (ring_medium Ø≈0.078): TCP at c + e·(⊥ closing axis),
    TCP z = top − depth, straight line moves only (from a hover hz over the grasp point). Then lift with line() at the
    SAME orientation; joint jumps / tilt changes while held dropped the ring (2/2). Returns held width (0 = miss)."""
    n = np.array([-np.sin(yaw), np.cos(yaw)]); p = np.asarray(c, float) + e * n
    grip(arm, 0.08)
    for z in (hz, top - depth):
        r = line(arm, down(p[0], p[1], z, yaw), n=8, speed=0.06)
        if not r.get("ok"): return {"ok": False, "stage": z, "why": r.get("why"), "p": p}
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    return {"ok": w > 0.01, "width": w, "p": p}


def peg_search(arm, x0, y0, z_hi, z_in, yaw=0.0, rmax=0.004, step=0.001, stop=5, t_max=None, z_rim=None):
    """Insertion search: from z_hi descend to z_in (stop_force `stop`) at spiral offsets around (x0,y0) until the tip
    gets ≥3 mm below the first-contact height (or below z_rim-0.003 when the rim-contact TCP z_rim is known: without it, a
    first try that already goes in sets the reference and the search never succeeds). Returns {ok, dx, dy, z} (ok=False with the contact z list otherwise)."""
    import time; t0 = time.time(); zs = []
    offs = [(0.0, 0.0)] + [(r * np.cos(a), r * np.sin(a)) for r in np.arange(step, rmax + 1e-9, step)
                           for a in np.linspace(0, 2 * np.pi, max(6, int(2 * np.pi * r / step)), endpoint=False)]
    zc = None
    for dx, dy in offs:
        if t_max and time.time() - t0 > t_max: break
        line(arm, down(x0 + dx, y0 + dy, z_hi, yaw), n=2, speed=0.03)
        line(arm, down(x0 + dx, y0 + dy, z_in, yaw), n=3, speed=0.01, stop_force=stop)
        z = float(np.array(f.state()["tips"][str(arm)])[2, 3]); zs.append(z)
        if zc is None: zc = z if z_rim is None else z_rim
        if z < zc - 0.003: return {"ok": True, "dx": dx, "dy": dy, "z": z}
    return {"ok": False, "zs": zs}


def yaw_j7(arm, dyaw, speed=0.1):
    """Turn a top-down hand by dyaw (rad, world yaw +CCW) with joint 7 only (TCP fixed; works while holding where line() says 'ik jump')."""
    q = np.array(f.state()["q14"]); qq = q.copy(); k = 6 if arm == 1 else 13; qq[k] -= dyaw
    if abs(qq[k]) > 2.85: return {"ok": False, "why": f"q7 limit {qq[k]:.2f}"}
    return f.move(path=[q.tolist(), qq.tolist()], speed=speed)


COLMASK = {"red": lambda C: (C[:, 0] > 0.6) & (C[:, 1] < 0.3) & (C[:, 2] < 0.3),
           "green": lambda C: (C[:, 1] > 0.5) & (C[:, 0] < 0.4) & (C[:, 2] < 0.4),
           "blue": lambda C: (C[:, 2] > 0.6) & (C[:, 0] < 0.3) & (C[:, 1] < 0.6),
           "yellow": lambda C: (C[:, 0] > 0.8) & (C[:, 1] > 0.7) & (C[:, 2] < 0.35)}

def rect_fit(arm, hint, col=None, r=0.05, zmin=0.02, zmax=1.0):
    """Box top from the wrist cloud (hover straight above, ≈0.25): min-area rect of points (COLMASK[col], or any colour
    if col=None) with zmin<z<zmax within r of hint → (centre xy, angle rad in [0,π/2), extents (2,), z top 99th pct)."""
    P, C = cloud(f"wrist{arm}"); C = np.asarray(C, float); C = C / 255 if C.max() > 1 else C
    keep = COLMASK[col](C) if col else np.isfinite(P).all(1)
    Q = P[keep & (np.linalg.norm(P[:, :2] - np.asarray(hint), axis=1) < r) & (P[:, 2] > zmin) & (P[:, 2] < zmax)]
    if len(Q) < 30: return None
    T = Q[:, :2]; c = T.mean(0); best = None
    for a in np.linspace(0, np.pi / 2, 91)[:-1]:
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); v = (T - c) @ R.T
        lo, hi = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
        if best is None or np.prod(hi - lo) < best[0]: best = (np.prod(hi - lo), a, hi - lo, ((hi + lo) / 2) @ R)
    return c + best[3], best[1], best[2], float(np.percentile(Q[:, 2], 99))


def horiz(x, y, z, az=np.pi / 2, up=1):
    """Horizontal tool pose: tool z (approach) along azimuth az, tool x = up*world z (joint 7 by pi flips up)."""
    zt = np.array([np.cos(az), np.sin(az), 0.]); xt = np.array([0, 0, up * 1.]); yt = np.cross(zt, xt)
    T = np.eye(4); T[:3, 0] = xt; T[:3, 1] = yt; T[:3, 2] = zt; T[:3, 3] = [x, y, z]; return T

def post_search(arm, T, s, off, u_off=0.0, v_off=0.0, finish=True):
    """Insert a held inverted table_post into a socket frame by stall-height search (run it in bg: ~1-2 min).
    T = held tool pose (orientation kept), s = socket centre xy, off = calibrated tip offset (tip = TCP z - off; get
    it by lowering onto the bare table, which reads -0.007). Frame top 0.034, floor 0.004, tenon 0.012 long. The
    tenon-entry search is then the column grid (±3 mm). Returns (log, final xy or None)."""
    u = np.asarray(T)[:2, 2] / np.linalg.norm(np.asarray(T)[:2, 2]); v = np.array([-u[1], u[0]])
    def at(p, z): T2 = np.array(T, float).copy(); T2[:3, 3] = [p[0], p[1], z]; return T2
    def tz(): return float(np.array(f.state()["tips"][str(arm)])[2, 3])
    zt, zc, zf = 0.034 + off, 0.022 + off, 0.004 + off
    base = np.asarray(s, float) + u_off * u + v_off * v; log = []; ent = ok = None
    with obst_except(tuple(s), 0.1):
        line(arm, at(base, zt + 0.02), speed=0.03)
        for du, dv in [(0, 0), (0.004, 0), (-0.004, 0), (0, 0.004), (0, -0.004), (0.006, 0.004), (0.006, -0.004), (-0.006, 0.004), (-0.006, -0.004)]:
            p = base + du * u + dv * v
            line(arm, at(p, zt + 0.006), n=2, speed=0.02); line(arm, at(p, zt - 0.005), n=2, speed=0.008); z = tz(); log.append(("t", du, dv, round(z, 4)))
            if f.state()["fault"]: f.recover()
            if z < zt - 0.003: ent = p; break
            line(arm, at(p, zt + 0.006), n=2, speed=0.01)
        if ent is None: return log, None
        offs = [(0, 0)] + [(a, b) for a in (-0.003, -0.0015, 0, 0.0015, 0.003) for b in (-0.003, -0.0015, 0, 0.0015, 0.003) if (a, b) != (0, 0)]
        for du, dv in offs:
            p = ent + du * u + dv * v
            line(arm, at(p, zc + 0.005), n=2, speed=0.008); line(arm, at(p, zc - 0.004), n=2, speed=0.006); z = tz(); log.append(("c", du, dv, round(z, 4)))
            if f.state()["fault"]: f.recover()
            if z < zc - 0.002: ok = p; break
            line(arm, at(p, zc + 0.005), n=2, speed=0.006)
        if ok is not None and finish:
            line(arm, at(ok, zf + 0.001), n=3, speed=0.005); log.append(("fin", np.round(ok, 4).tolist(), round(tz(), 4)))
    return log, ok


def hpitch(x, y, z, az, a):
    """Horizontal hand (like horiz(...,up=-1)) pitched DOWN by a rad about tool y: tool z = sin(a)*down + cos(a)*u(az).
    Holds a post that was top-down pinched across its lying column (tool x toward the tenon, column tilted a) as a
    VERTICAL inverted post. a=0 equals horiz(x,y,z,az,-1). Pitch-down poses are feasible low where pitch-up is not."""
    u = np.array([np.cos(az), np.sin(az), 0.0]); Z = np.array([0, 0, 1.0])
    X = np.cos(a) * (-Z) - np.sin(a) * u; Zt = np.sin(a) * (-Z) + np.cos(a) * u; Y = np.cross(Zt, X)
    T = np.eye(4); T[:3, :3] = np.c_[X, Y, Zt]; T[:3, 3] = [x, y, z]; return T


def stall_down(arm, Tf, z0, zmin, step=0.002, speed=0.01, t_max=26):
    """Lower a held part in `step` z-steps (Tf(z) -> pose, line n=2) until the TCP stalls (tz > commanded + 1 mm) or a
    line fails. Returns (stall TCP z or None, log). Tip calibration: on the bare table, tip offset = stall + 0.007.
    Works with horizontal hands (whose force readings are bogus). Wrap in obst_except if the guard is too strict."""
    z = z0; log = []; t0 = time.time()
    if not line(arm, Tf(z0), n=2, speed=0.03).get("ok"): jline(arm, Tf(z0), n=3, speed=0.03)
    while z > zmin and time.time() - t0 < t_max:
        z -= step; r = line(arm, Tf(z), n=2, speed=speed)
        if not r.get("ok") and "ik jump" in str(r.get("why")): r = jline(arm, Tf(z), n=2, speed=speed)
        tz = float(np.array(f.state()["tips"][str(arm)])[2, 3]); log.append((round(z, 4), bool(r.get("ok")), round(tz, 4)))
        if tz > z + 0.001: return tz, log
        if not r.get("ok"): return None, log + [r.get("why")]
    return None, log


def post_release(arm, back=0.07, lift=0.2):
    """After post_search seated a post held by hpitch: open 0.045, back out along -tool z in 1 cm steps until the
    fingers clear the 0.07 plate (>=0.055), then lift straight up in 2 cm steps. Each step tries jline, then line
    (jline hits 'joint limit' at some poses where line works, and line says 'ik jump' where jline works).
    If backing stalls short, open 0.08 before lifting (lifting at 0.045 forks the plate and pulls the post out)."""
    def step(T2, sp):
        return jline(arm, T2, n=2, speed=sp).get("ok") or line(arm, T2, n=2, speed=sp).get("ok")
    grip(arm, 0.045); time.sleep(1.2); done = 0.0
    while done < back - 1e-6:
        T = np.array(f.state()["tips"][str(arm)]); T2 = T.copy(); T2[:3, 3] -= 0.01 * T[:3, 2]
        if not step(T2, 0.01): break
        done += 0.01
    if done < 0.055: grip(arm, 0.08); time.sleep(1.2)
    up = 0.0
    while up < lift - 1e-6:
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.02
        if not step(T, 0.02): break
        up += 0.02
    return {"back": done, "up": up}




def hmap(P, x0, x1, y0, y1, res=0.01, zlo=-0.02, zhi=0.3, show_=True):
    """Max-height grid (mm) of cloud P (N×3, e.g. cloud('wrist1') from a DOWN hover ≈0.4, the only metric view; the
    ext cloud drifted 5 cm in x once) over [x0,x1)×[y0,y1). Prints rows from high y (label = cell low edge).
    Returns the grid (rows = y)."""
    P = np.asarray(P[0] if isinstance(P, tuple) else P)
    m = (P[:, 0] >= x0) & (P[:, 0] < x1) & (P[:, 1] >= y0) & (P[:, 1] < y1) & (P[:, 2] > zlo) & (P[:, 2] < zhi); Q = P[m]
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res)); g = np.full((ny, nx), np.nan)
    ix = np.clip(((Q[:, 0] - x0) / res).astype(int), 0, nx - 1); iy = np.clip(((Q[:, 1] - y0) / res).astype(int), 0, ny - 1)
    np.fmax.at(g, (iy, ix), Q[:, 2])
    if show_:
        print("      " + " ".join(f"{(x0 + i * res) * 100:3.0f}" for i in range(nx)))
        for j in range(ny - 1, -1, -1): print(f"{y0 + j * res:.3f} " + " ".join("  ." if np.isnan(v) else f"{v * 1000:3.0f}" for v in g[j]))
    return g


def ring_circle(arm, hint, col="red", r=0.07, zmin=0.002, zmax=0.03):
    """Flat toothed ring from the current wrist view (down hover ≈0.27 straight above): circle fit to the outermost
    COLMASK[col] point per 5° bin (3 passes) → (centre xy, R, top z, n). Verified on ring_large: R 0.044 (tips 0.045),
    agrees with the point-cloud bounding box to 1 mm; ring_fit's mean-centre was 4 mm off from a pushed ring."""
    P, C = cloud(f"wrist{arm}"); C = C / (C.max() if C.max() > 1 else 1); k = COLMASK[col](C)
    Q = P[k & (np.linalg.norm(P[:, :2] - np.asarray(hint), axis=1) < r) & (P[:, 2] > zmin) & (P[:, 2] < zmax)]
    c = (Q.min(0) + Q.max(0))[:2] / 2
    for _ in range(3):
        d = Q[:, :2] - c; th = np.arctan2(d[:, 1], d[:, 0]); rr = np.linalg.norm(d, axis=1); pts = []
        for a in np.linspace(-np.pi, np.pi, 73)[:-1]:
            mm = (th >= a) & (th < a + np.radians(5))
            if mm.sum() > 3: pts.append(Q[mm][np.argmax(rr[mm]), :2])
        pts = np.array(pts); sol = np.linalg.lstsq(np.c_[2 * pts, np.ones(len(pts))], (pts ** 2).sum(1), rcond=None)[0]; c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c)), float(np.percentile(Q[:, 2], 95)), len(Q)


def both_shift(dxyz_list, speed=0.01, go=True):
    """Move BOTH tips rigidly (orientations kept) through cumulative world offsets dxyz_list (list of (dx,dy,dz)) from
    their current poses — a two-hand-held object (e.g. ring_large chord-pinched by both arms) moves as a unit.
    Nearest-q IK per waypoint for each arm; returns (move result or None, max joint step, path)."""
    s = f.state(); cur = np.array(s["q14"]); T0 = {a: np.array(s["tips"][str(a)]) for a in (1, 2)}; path = [cur]; mx = 0.0
    for d in dxyz_list:
        g = cur.copy()
        for a, sl in ((1, slice(0, 7)), (2, slice(7, 14))):
            T = T0[a].copy(); T[:3, 3] += np.asarray(d, float)
            v = f.ik({str(a): T.tolist()}, cur.tolist()).get(str(a), [])
            if not v: return None, 9.0, path
            h = min((np.array(w["q14"]) for w in v), key=lambda h: np.abs(h - cur)[sl].max()); g[sl] = h[sl]
        mx = max(mx, np.abs(g - cur).max()); cur = g; path.append(g)
    if not go or mx > 0.3: return None, mx, path
    return f.move(path=[p.tolist() for p in path], speed=speed), mx, path


def pair_poses(c, z, ph, e=0.040, t=0.3, t1=None, fl=(0, 0)):
    """Two-arm chord hold of a flat ring (ring_large): arm1 at c − e·u, arm2 at c + e·u (u = (cos ph, sin ph)), closing
    axes ⟂ u, both hands tilted t so their bodies lean apart (arm1 tool z toward +u); t1 overrides arm1's tilt.
    fl[i]=1 turns arm i's hand by π about its tool z (same grasp, other wrist side: link6 moves away). Returns (T1, T2)."""
    u = np.array([np.cos(ph), np.sin(ph)]); a1 = t if t1 is None else t1
    return (tilt_pose(*(c - e * u), z, -np.pi / 2 + ph + np.pi * fl[0], -a1 * (1 - 2 * fl[0])),
            tilt_pose(*(c + e * u), z, np.pi / 2 + ph + np.pi * fl[1], -t * (1 - 2 * fl[1])))

def pair_plan(wps, q0=None, nbr=12, t1=0.0, nulls=(0.5,), fl=(0, 0), npairs=6, clear0=0.02, hold7=1.0):
    """Joint path for a two-arm held object through waypoints wps = [(c, z, ph), ...] (pair_poses(..., t1=t1, fl=fl)).
    Start pairs: nbr best-margin IK solutions per arm, all pairs gate-checked at wps[0], keep those with arm_arm >clear0
    (link6s collide ~3 cm for the wrong q7 redundancy — margin alone picks them). Each kept start is tracked by
    jac_follow (continuous, no branch hops); the whole path is gate-checked and the free pair with the best min joint
    margin wins (else the least penetrating). Arm1 needs t1≈0 (tilt −0.3 hits j6 at the pole).
    Returns (path (n,14) or None, info with margins, gate arm_arm/self minima, free, maxstep)."""
    q0 = np.array(f.state()["q14"]) if q0 is None else np.asarray(q0, float)
    Ts = {a: [pair_poses(*w, t1=t1, fl=fl)[a - 1] for w in wps] for a in (1, 2)}
    S = {}
    for a, sl in ((1, slice(0, 7)), (2, slice(7, 14))):
        v = [np.array(x["q14"])[sl] for x in f.ik({str(a): Ts[a][0].tolist()}, q0.tolist()).get(str(a), [])]
        S[a] = sorted(v, key=lambda q: -_margin(q))[:nbr]
        if not S[a]: return None, {"fail_arm": a, "why": "no start IK"}
    pairs = [(i, j) for i in range(len(S[1])) for j in range(len(S[2]))]
    res = f.check(q14s=[np.r_[S[1][i], S[2][j]].tolist() for i, j in pairs])["results"]
    ok = sorted([(min(_margin(S[1][i]), _margin(S[2][j])), i, j) for (i, j), r in zip(pairs, res)
                 if r["free"] and r["min_m"]["arm_arm"] > clear0], reverse=True)[:npairs]
    if not ok: return None, {"why": "no collision-free start pair"}
    tr = {}
    def track(a, i):
        if (a, i) not in tr:
            sl = slice(0, 7) if a == 1 else slice(7, 14); q = q0.copy(); q[sl] = S[a][i]; best = None
            for nl in nulls:
                r = jac_follow(a, Ts[a][1:], q.tolist(), null=nl, hold7=hold7)
                if r["ok"]:
                    P = np.array(r["path"])[:, sl]; m = min(_margin(p) for p in P)
                    if best is None or m > best[0]: best = (m, P)
            tr[(a, i)] = best
        return tr[(a, i)]
    best = None
    for _, i, j in ok:
        c1, c2 = track(1, i), track(2, j)
        if c1 is None or c2 is None: continue
        path = np.c_[c1[1], c2[1]]; res = f.check(q14s=path.tolist())["results"]
        info = {"margin": (round(c1[0], 3), round(c2[0], 3)), "arm_arm": round(min(r["min_m"]["arm_arm"] for r in res), 3),
                "self": round(min(r["min_m"]["self"] for r in res), 3), "free": all(r["free"] for r in res),
                "maxstep": round(float(np.abs(np.diff(path, axis=0)).max()), 3)}
        key = (info["free"], min(c1[0], c2[0]) if info["free"] else info["arm_arm"])
        if best is None or key > best[0]: best = (key, path, info)
    return (best[1], best[2]) if best else (None, {"why": "no start pair tracks through"})


def pair_follow(wps, k0=0, q=None, null=0.5, hold7=1.0):
    """Re-track a pair_plan path from the ACTUAL (post-grip, deflected) state: the ring frame F(c,z,ph)=Trans(c,z)·Rz(ph)
    moves rigidly through wps[k0:], and each arm's measured tip pose T_a is carried along (Δk·T_a, Δk = F_k·F_k0⁻¹),
    tracked by jac_follow from q (default current). WARNING: each call relaxes the arm springs to the deflected
    state, so the ring's squeeze-out pushes the hands further apart and chord grips creep until they drop (ring_large,
    2/2). Use only for short moves; prefer replaying the nominal pair_plan path. Returns (path (n,14) or None, info)."""
    q = np.array(f.state()["q14"] if q is None else q, float)
    def F(w):
        c, z, ph = w; M = np.eye(4); M[:3, :3] = _axis_rot((0, 0, 1), ph); M[:2, 3] = c; M[2, 3] = z; return M
    tips = f.fk(q14s=[q.tolist()])["tips"]; F0i = np.linalg.inv(F(wps[k0])); out = q[None].repeat(len(wps) - k0, 0)
    for a, sl in ((1, slice(0, 7)), (2, slice(7, 14))):
        Ta = np.array(tips[str(a)][0]); Ts = [F(w) @ F0i @ Ta for w in wps[k0 + 1:]]
        r = jac_follow(a, Ts, q.tolist(), null=null, hold7=hold7)
        if not r["ok"]: return None, {"fail_arm": a, "why": r["why"]}
        out[:, sl] = np.array(r["path"])[:, sl]
    res = f.check(q14s=out.tolist())["results"]
    return out, {"arm_arm": round(min(r["min_m"]["arm_arm"] for r in res), 3), "free": all(r["free"] for r in res),
                 "maxstep": round(float(np.abs(np.diff(out, axis=0)).max()), 3)}


def pair_approach(p0, go=True, speed=0.1, d1s=((-0.08, -0.08, 0.15), (0, -0.05, 0.2), (-0.05, 0, 0.2), (0, 0, 0.2))):
    """Bring both arms from anywhere (arm2 parked is best) to the pair_plan start p0 (pre-grasp, open hands):
    arm1 → HOME; arm2 → its p0 pose raised 0.2 (jac_follow, hold7) → down; arm1 HOME → its p0 pose raised 0.15 and
    shifted (−0.08,−0.08) → in. Every segment is gate-checked densely first. Verified for the ring_large pair at (0.40,0.23)."""
    p0 = np.asarray(p0, float); q = np.array(f.state()["q14"]); H = np.array(HOME)
    def raised(a, d):
        sl = slice(0, 7) if a == 1 else slice(7, 14); T0 = np.array(f.fk(q14s=[p0.tolist()])["tips"][str(a)][0]); P = []
        for k in range(1, 11):
            T = T0.copy(); T[:3, 3] += np.array(d) * k / 10; P.append(T)
        r = jac_follow(a, P, p0.tolist(), null=0.5, hold7=1.0)
        return np.array(r["path"])[:, sl][::-1] if r["ok"] else None
    for d1 in d1s:
        r = _pair_approach_segs(p0, q, H, raised(2, (0, 0, 0.2)), raised(1, d1))
        if r["ok"]: break
    if not r["ok"] or not go: return r
    for S in r["segs"]:
        m = f.move(path=[f.state()["q14"]] + [np.asarray(v).tolist() for v in S[1:]], speed=speed)
        if not m.get("ok"): return m
    return {"ok": True}


def _pair_approach_segs(p0, q, H, U2, U1):
    if U2 is None or U1 is None: return {"ok": False, "why": "no raised chain"}
    segs = []; x = q.copy(); x[:7] = H[:7]; segs.append([q, x.copy()])
    s2 = [x.copy()]
    for r in U2: y = s2[-1].copy(); y[7:] = r; s2.append(y)
    segs.append(s2); s1 = [s2[-1].copy()]
    for r in U1: y = s1[-1].copy(); y[:7] = r; s1.append(y)
    segs.append(s1)
    for S in segs:
        dense = []
        for u, v in zip(S[:-1], S[1:]):
            n = max(2, int(np.abs(v - u).max() / 0.05)); dense += [u + (v - u) * k / n for k in range(n)]
        dense.append(S[-1]); res = f.check(q14s=[d.tolist() for d in dense])["results"]
        tz = min(min(np.array(T)[2, 3] for T in v) for v in f.fk(q14s=[d.tolist() for d in dense])["tips"].values())
        if not all(r["free"] for r in res) or tz < 0.03: return {"ok": False, "why": f"segment blocked (tip z {tz:.3f})", "segs": segs}
    return {"ok": True, "segs": segs}


def pair_thread(c, ph, z_top, offs, z_in=0.012, step=0.003, stop=5, speed=0.008):
    """Two-arm held ring over a pole: for each xy offset in offs (relative to the nominal ring frame xy c at TCP z_top),
    re-follow rigidly (pair_follow) up to z_top, over to c+off, then down z_in with stop_force `stop`. Success = the
    tips sink ≥ z_in·0.8 without a stop. Returns (offset or None, log)."""
    log = []; cur = (np.asarray(c, float), z_top)
    for off in offs:
        cx = np.asarray(c, float) + np.asarray(off, float)
        w = [(cur[0], cur[1], ph), (cur[0], z_top, ph), (cx, z_top, ph)]
        P, info = pair_follow(w, k0=0)
        if P is None or not info["free"]: log.append((off, "no follow", info)); continue
        r = f.move(path=P.tolist(), speed=speed)
        if not r.get("ok"): log.append((off, "move", r.get("refused"))); return None, log
        z0 = np.mean([np.array(T)[2, 3] for T in f.state()["tips"].values()])
        w = [(cx, z_top, ph)] + [(cx, z, ph) for z in np.arange(z_top - step, z_top - z_in - 1e-4, -step)]
        P, info = pair_follow(w, k0=0)
        r = f.move(path=P.tolist(), speed=speed, stop_force=stop)
        z1 = np.mean([np.array(T)[2, 3] for T in f.state()["tips"].values()])
        log.append((tuple(np.round(off, 4)), round(z0 - z1, 4), bool(r.get("contact", {}).get("stopped"))))
        cur = (cx, z_top - (z0 - z1))
        if z0 - z1 >= 0.8 * z_in and not r.get("contact", {}).get("stopped"): return off, log
    return None, log


def jac_to(arm, T, n=15, speed=0.03, stop=None, null=0.5, hold7=0.0, go=True):
    """Straight Cartesian move (position lerp + rotation geodesic) of `arm` to pose T, tracked by jac_follow from the
    current joints (no IK branch hops; works where line()/jline() report 'ik jump' or joint limits), gate-checked,
    one f.move. Returns the move result (or {'ok': False, 'why'})."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    q = np.array(f.state()["q14"]); T0 = np.array(f.fk(q14s=[q.tolist()])["tips"][str(arm)][0]); T = np.asarray(T, float)
    sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T[:3, :3]])); P = []
    for k in range(1, n + 1):
        M = np.eye(4); M[:3, :3] = sl(k / n).as_matrix(); M[:3, 3] = T0[:3, 3] + (T[:3, 3] - T0[:3, 3]) * k / n; P.append(M)
    r = jac_follow(arm, P, q.tolist(), null=null, hold7=hold7)
    if not r["ok"]: return {"ok": False, "why": r["why"]}
    Q = np.array(r["path"]); res = f.check(q14s=Q.tolist())["results"]
    if not all(x["free"] for x in res): return {"ok": False, "why": "gate", "binding": [x["binding"] for x in res if not x["free"]][0]}
    if not go: return {"ok": True, "path": Q}
    return f.move(path=Q.tolist(), speed=speed, stop_force=stop) or {"ok": True, "noop": True}


def jpush(arm, p0, p1, z=0.015, yaw=0.0, hz=0.12, speed=0.03, stop=30, n=15):
    """Closed-hand push by jac_to legs (robust near arm2's base, where push()/line() fail to plan): hover over p0 at hz,
    descend to z, straight to p1 (stop_force `stop`), lift to hz. yaw: closing axis −(cos, sin) — put it across the
    push direction. Returns the push-leg result."""
    grip(arm, 0.0, 20)
    for T in (down(p0[0], p0[1], hz, yaw), down(p0[0], p0[1], z, yaw)):
        r = jac_to(arm, T, n=n, speed=0.06, null=1.0)
        if not r.get("ok"): return {"ok": False, "stage": "approach", "why": r.get("why"), "binding": r.get("binding")}
    r = jac_to(arm, down(p1[0], p1[1], z, yaw), n=n, speed=speed, stop=stop, null=1.0)
    if f.state()["fault"]: f.recover()
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = hz; jac_to(arm, T, n=5, speed=0.05)
    return r


def ext_col(col, zmax=1.0, zmin=-0.01, cam="ext_top"):
    """Points of COLMASK colour `col` from an external camera (C scaled to 0..1), zmin<z<zmax.
    Object xy ≈ midpoint of the 2/98% extents."""
    P, C = ext_cloud(cam); C = np.asarray(C, float) / 255.0
    Q = P[COLMASK[col](C)]
    return Q[(Q[:, 2] > zmin) & (Q[:, 2] < zmax)]


def ring_pair_wps(c0, ph0, cp, ph1, z_carry=0.20, z_in=0.13, dz=0.01, dc=0.012):
    """Waypoints [(c, z, ph)] for the two-arm ring_large move: descend at c0 (0.064→0.004), lift to 0.094, carry
    (c, φ, z lerped; step ≈dc) to the pole cp at z_carry, then straight down the pole to z_in. Plan it BACKWARD:
    p, info = pair_plan(w[::-1], t1=0.3); p = p[::-1]. Index of the arrival over the pole: returned as 2nd value."""
    c0 = np.asarray(c0, float); cp = np.asarray(cp, float); W = []
    for z in np.arange(0.064, 0.0039, -dz): W.append((c0, z, ph0))
    W.append((c0, 0.004, ph0))
    for z in np.arange(0.014, 0.0941, dz): W.append((c0, z, ph0))
    n = max(2, int(np.ceil(max(np.linalg.norm(cp - c0) / dc, (z_carry - 0.094) / dz))))
    for k in range(1, n + 1):
        s = k / n; W.append((c0 + (cp - c0) * s, 0.094 + (z_carry - 0.094) * s, ph0 + (ph1 - ph0) * s))
    k_over = len(W) - 1
    for z in np.arange(z_carry - dz, z_in - 1e-4, -dz): W.append((cp, z, ph1))
    return W, k_over


def pair_track(wps, q0, t1=0.3, fl=(0, 0), null=0.5, hold7=1.0):
    """Forward continuation of a pair_plan path: both arms jac_follow from the COMMANDED joints q0 (e.g. p[k], not the
    spring-deflected actual state) through pair_poses(*w, t1=t1, fl=fl) for w in wps. Gate-checked.
    Returns (path (n,14) incl. q0, info {free, arm_arm, self, maxstep}) or (None, {why})."""
    q0 = np.asarray(q0, float); cols = []
    for a, sl in ((1, slice(0, 7)), (2, slice(7, 14))):
        r = jac_follow(a, [pair_poses(*w, t1=t1, fl=fl)[a - 1] for w in wps], q0.tolist(), null=null, hold7=hold7)
        if not r["ok"]: return None, {"why": f"arm{a}: {r['why']}"}
        cols.append(np.array(r["path"])[:, sl])
    path = np.r_[q0[None], np.c_[cols[0], cols[1]]]
    res = f.check(q14s=path.tolist())["results"]
    return path, {"free": all(x["free"] for x in res), "arm_arm": round(min(x["min_m"]["arm_arm"] for x in res), 3),
                  "self": round(min(x["min_m"]["self"] for x in res), 3),
                  "maxstep": round(float(np.abs(np.diff(path, axis=0)).max()), 3)}


def held_ring_vs_pole(pole_xy, zring=0.15, r_pole=0.03, cams=("wrist1", "wrist2"), col="red"):
    """While ring_large is held flat above a pole: pole centre = mean over wrist cams of the midpoint of the dark (grey)
    pole points' xy extent (z 0.03–0.14, within r_pole of pole_xy); ring-hole centre = the largest empty circle among
    the MERGED red top-face points (z > zring) of all cams (one cam alone leaves open gaps). Verified: empty radius
    0.0165–0.0177 in all 8 bins (octagon inscribed r 0.0166). Returns (pole xy, hole xy, empty r, per-bin inner radii);
    the ring-frame shift to thread = pole − hole."""
    from scipy.spatial import cKDTree
    pc = np.asarray(pole_xy, float); poles, reds = [], []
    for cam in cams:
        P, C = cloud(cam); C = np.asarray(C, float) / 255
        near = np.linalg.norm(P[:, :2] - pc, axis=1)
        dark = (C.max(1) < 0.45) & (C.max(1) - C.min(1) < 0.1) & (P[:, 2] > 0.03) & (P[:, 2] < 0.14) & (near < r_pole)
        Q = P[dark]
        if len(Q) > 20: poles.append((Q[:, :2].min(0) + Q[:, :2].max(0)) / 2)
        reds.append(P[COLMASK[col](C) & (P[:, 2] > zring) & (near < 0.06)])
    R = np.vstack(reds); R = R[R[:, 2] > np.percentile(R[:, 2], 30)]; T = cKDTree(R[:, :2]); g = np.arange(-0.03, 0.0301, 0.001)
    G = np.array([[pc[0] + a, pc[1] + b] for a in g for b in g]); d, _ = T.query(G); i = int(np.argmax(d)); h = G[i]
    dd = R[:, :2] - h; rr = np.linalg.norm(dd, axis=1); an = np.degrees(np.arctan2(dd[:, 1], dd[:, 0]))
    bins = [round(float(rr[(an >= a) & (an < a + 45)].min()), 4) if ((an >= a) & (an < a + 45)).any() else None for a in range(-180, 180, 45)]
    return (np.mean(poles, 0) if poles else None), h, float(d[i]), bins


def look_at_pose(pos, target, up_hint=(0, 0, 1)):
    """Tool pose at `pos` whose tool z (camera view axis ≈ tool z) points at `target`; tool y (closing axis) kept
    horizontal. For using an idle arm's wrist camera as an observer (e.g. held_ring_vs_pole)."""
    p = np.asarray(pos, float); z = np.asarray(target, float) - p; z /= np.linalg.norm(z)
    y = np.cross(z, up_hint); y /= np.linalg.norm(y); x = np.cross(y, z)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, p
    return T


def ext_yellowish(c, r=0.07, zmin=0.06, cam="ext_side"):
    """Shaded-tolerant yellow points (COLMASK yellow misses shaded faces) near xy c from an ext camera."""
    P, C = ext_cloud(cam); C = np.asarray(C, float) / 255
    m = (C[:, 0] > 0.45) & (C[:, 1] > 0.35) & (C[:, 2] < 0.3) & (C[:, 0] - C[:, 2] > 0.3) & (np.abs(C[:, 0] - C[:, 1]) < 0.25)
    Q = P[m]; return Q[(np.linalg.norm(Q[:, :2] - np.asarray(c), axis=1) < r) & (Q[:, 2] > zmin)]


def axis_in(arm, T, back=0.15, n=11, speed=0.04, stop_force=6, zmin=0.12):
    """Approach pose T along its own tool axis from `back` m behind (any tilt): plan_chain over all IK branches,
    jump_to the chain start (near= its branch), then one f.move in with stop_force. The way to reach low spots where
    top-down IK has a gap (arm1 at r≈0.2 from its base: no down() IK at z 0.08–0.15; tilt_pose(c,z,yaw,0.5) with the
    wrist leaning outward works). Returns (result dict, chain); retreat with axis_out(arm, chain)."""
    zax = np.asarray(T)[:3, 2]; P = []
    for b in np.linspace(back, 0, n):
        Tb = np.array(T, float); Tb[:3, 3] -= b * zax; P.append(Tb)
    ch = plan_chain(arm, P)
    if ch is None: return {"ok": False, "why": "no chain"}, None
    ch = [list(map(float, x)) for x in ch]
    r = jump_to(arm, P[0], zmin=min(zmin, float(P[0][2, 3]) - 0.01), near=np.array(ch[0]))
    q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    if r.get("ok") and np.abs(q - np.array(ch[0]))[sl].max() > 0.3:  # jump_to landed on another branch: re-chain from here
        c2 = plan_chain(arm, P, starts=[q])
        if c2 is not None: ch = [list(map(float, x)) for x in c2]
    if not r.get("ok") or np.abs(q - np.array(ch[0]))[sl].max() > 0.3: return {"ok": False, "why": "jump", "r": r}, ch
    r = f.move(path=[q.tolist()] + ch[1:], speed=speed, stop_force=stop_force)
    return r, ch

def axis_out(arm, ch, speed=0.05):
    """Reverse an axis_in chain from the current joints (jac_to back along the tool axis often hits joint limits)."""
    return f.move(path=[f.state()["q14"]] + ch[::-1][1:], speed=speed)

# shade-tolerant yellow (ring_medium's lit and shaded faces; COLMASK['yellow'] misses the shaded ones)
COLMASK["yellowish"] = lambda C: (C[:, 0] > 0.45) & (C[:, 1] > 0.35) & (C[:, 2] < 0.3) & (C[:, 0] - C[:, 2] > 0.3) & (np.abs(C[:, 0] - C[:, 1]) < 0.25)

def tilt_set_down(arm, tgt, yaw, tilt, z_top=0.20, z_end=0.005, speed=0.02, stop_force=6):
    """Lower a held object with a TILTED hand (tilt_pose about the finger axis) at tgt until it touches, open, and back
    out along the same line. A held stud rotates with the hand: release at 57° (tilt 1.0) from its current pose makes it
    fall onto the nearer face (side-lying stud + tilt 1.0 toward its knob side → knobs up). Plans with plan_chain and
    refuses if path_clear fails (a tilted arm1 elbow reaches the bench/chest OBSTs)."""
    P = [tilt_pose(tgt[0], tgt[1], z, yaw, tilt) for z in np.linspace(z_top, z_end, 20)]
    ch = plan_chain(arm, P)
    if ch is None: return tilt_set_down_jac(arm, tgt, yaw, tilt, z_top, z_end, speed, stop_force)
    fr = path_clear(*ch)
    if not fr[0]:  # this IK branch sweeps an OBST: the Cartesian version (OBST-checked per leg) may pass
        j = tilt_set_down_jac(arm, tgt, yaw, tilt, z_top, z_end, speed, stop_force)
        return j if j.get("ok") else {"ok": False, "why": f"blocked {fr[1]}", "jac": j}
    r = jump_to(arm, P[0], near=np.array(ch[0]))
    if not r.get("ok"): return {"ok": False, "why": "jump", "r": str(r)[:200]}
    q0 = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    if np.abs(q0 - np.array(ch[0]))[sl].max() > 0.05:  # jump_to landed on another branch: chain from where we are
        ch = plan_chain(arm, P, q=q0, starts=[q0])
        if ch is None: return {"ok": False, "why": "no chain from the jump_to branch"}
    rm = f.move(path=[f.state()["q14"]] + [list(map(float, x)) for x in ch[1:]], speed=speed, stop_force=stop_force)
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if not (rm.get("contact") or {}).get("stopped") and z > P[-1][2][3] + 0.01:  # the descent never ran: keep holding
        return {"ok": False, "why": "descent", "r": str(rm)[:300], "z": z}  # (it once opened at the 0.20 hover and dropped the object)
    grip(arm, 0.08)
    Pu = [tilt_pose(tgt[0], tgt[1], zz, yaw, tilt) for zz in np.linspace(z, z_top, 8)]
    q1 = np.array(f.state()["q14"]); cu = plan_chain(arm, Pu, q=q1, starts=[q1])  # from the CURRENT branch: an unanchored
    if cu is not None and np.abs(np.array(cu[0]) - q1)[sl].max() < 0.05:  # chain once swung the open hand across the table into the stud tower
        f.move(path=[f.state()["q14"]] + [list(map(float, x)) for x in cu[1:]], speed=0.04)
    else:
        T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = z_top; line(arm, T, n=6, speed=0.03)
    # level the hand in Cartesian space before anyone parks: park/jump_to from the tilted pose swung arm2 into the
    # stud tower TWICE (the joint sweep from tilt 1.45 at (0.5,0.4) passes x≈0.26)
    lv = jac_to(arm, down(tgt[0], tgt[1], max(z_top, 0.30), yaw), speed=0.04)
    return {"ok": True, "z_contact": z, "stopped": bool((rm.get("contact") or {}).get("stopped")), "levelled": bool(lv.get("ok"))}


# ---------------- table_post handling (plate fits, stand-up, frame insertion) ----------------

def plate_planes(pts, box=(-0.36, 0.0, 0.45, 0.78), zr=(0.085, 0.16), k=4, tol=0.003, minn=400, seed=0):
    """RANSAC plane fits of table_post PLATES (0.07 squares) in a cloud: returns [{c, n (up), tilt_deg, az_deg, npts}].
    Plate centre = centroid of the inlier points (the visible top face)."""
    rng = np.random.default_rng(seed)
    p = pts[(pts[:, 0] > box[0]) & (pts[:, 0] < box[1]) & (pts[:, 1] > box[2]) & (pts[:, 1] < box[3]) & (pts[:, 2] > zr[0]) & (pts[:, 2] < zr[1])]
    out = []
    for _ in range(k):
        if len(p) < minn: break
        best = None
        for _ in range(300):
            s = p[rng.choice(len(p), 3, replace=False)]
            if np.linalg.norm(s[1] - s[0]) > 0.05 or np.linalg.norm(s[2] - s[0]) > 0.05: continue
            n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-6: continue
            n /= nn
            if abs(n[2]) < 0.5: continue
            d = np.abs((p - s[0]) @ n); inl = d < tol
            # keep one connected plate: within 0.06 of the seed
            inl &= np.linalg.norm(p - s[0], axis=1) < 0.07
            if best is None or inl.sum() > best[1].sum(): best = (n, inl)
        if best is None or best[1].sum() < minn: break
        n, inl = best; q = p[inl]
        c = q.mean(0); u, sv, vt = np.linalg.svd(q - c); n = vt[2] * np.sign(vt[2][2])
        out.append({"c": c.round(4).tolist(), "n": n.round(3).tolist(), "tilt_deg": round(float(np.degrees(np.arccos(n[2]))), 1),
                    "az_deg": round(float(np.degrees(np.arctan2(n[1], n[0]))), 1), "npts": int(inl.sum())})
        p = p[~inl]
    return out

def plate_rect(pts, c, n, tol=0.004, r=0.06):
    """Refine a plate fit: points within tol of the plane (c,n) and r of c, projected to 2-D in-plane coords →
    min-area rectangle. Returns centre (3-D), edge unit vectors e1,e2 (3-D, in plane), dims."""
    import cv2
    c = np.asarray(c, float); n = np.asarray(n, float); n /= np.linalg.norm(n)
    q = pts[(np.abs((pts - c) @ n) < tol) & (np.linalg.norm(pts - c, axis=1) < r)]
    a = np.cross(n, [0, 0, 1.0]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0, 0]); b = np.cross(n, a)
    uv = np.c_[(q - c) @ a, (q - c) @ b].astype(np.float32)
    (cu, cv), (w, h), ang = cv2.minAreaRect(uv)
    th = np.radians(ang); e1 = np.cos(th) * a + np.sin(th) * b; e2 = np.cross(n, e1)
    return {"c": (c + cu * a + cv * b).round(4).tolist(), "e1": e1.round(3).tolist(), "e2": e2.round(3).tolist(), "dims": [round(w, 3), round(h, 3)], "n": n.round(3).tolist(), "npts": len(q)}

def plate_grasp_Ts(rect, depth=0.010, stands=(0.07, 0.0), k=8):
    """Approach chain poses for a plate pinch from plate_rect(): tool z = -n, closing axis = the more horizontal plate
    edge (both signs tried by the caller via flip), TCP = c - depth*n + s*n for s in linspace(stands)."""
    n = np.array(rect["n"], float); n /= np.linalg.norm(n); c = np.array(rect["c"]); e = min((np.array(rect["e1"]), np.array(rect["e2"])), key=lambda v: abs(v[2]))
    out = []
    for sgn in (1, -1):
        y = sgn * e; z = -n; x = np.cross(y, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        Ts = []
        for s_ in np.linspace(stands[0], stands[1], k):
            T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = c + (s_ - depth) * n; Ts.append(T)
        out.append(Ts)
    return out

def extract_post2(rect, drop_xy, depth=0.010, lift_z=0.30, grip_n=30, pull=0.04):
    """Pull an inverted table_post out of its socket: plate pinch from plate_rect() (plate_grasp_Ts), pull `pull` m along
    +n (post axis), lift, carry at lift_z to drop_xy, lower until the tenon touches (stop 4 N), open, leave upward."""
    log = {}
    best = None
    for Ts in plate_grasp_Ts(rect, depth):
        ch = plan_chain(1, Ts)
        if ch is not None and all(path_clear(ch[i - 1], ch[i])[0] for i in range(1, len(ch))): best = (Ts, ch); break
    if best is None: return {"ok": False, "why": "no clear pinch chain"}
    Ts, ch = best
    grip(1, 0.08)
    r = jump_to(1, Ts[0], near=np.array(ch[0]))
    if not r.get("ok"): return {"ok": False, "why": "jump", "r": str(r)[:200]}
    time.sleep(1.0)
    r = f.move(path=[f.state()["q14"]] + [list(map(float, x)) for x in ch[1:]], speed=0.02, stop_force=8)
    log["approach"] = str(r.get("ok")) + " " + str((r.get("contact") or {}).get("stopped"))
    Tn = np.array(f.state()["tips"]["1"]); log["tcp_err"] = round(float(np.linalg.norm(Tn[:3, 3] - Ts[-1][:3, 3])), 4)
    if log["tcp_err"] > 0.004: return {"ok": False, "why": "approach short", **log}
    if f.state().get("fault"): log["fault"] = f.state()["fault"]["detail"][:150]; f.recover(); return {"ok": False, "why": "fault on approach", **log}
    grip(1, 0.0, grip_n); time.sleep(0.4)
    w = f.state()["hands"]["1"]["width_m"]; log["w"] = round(w, 4)
    if not (0.06 < w < 0.075): grip(1, 0.08); return {"ok": False, "why": f"pinch width {w:.3f}", **log}
    n = np.array(rect["n"]); T0 = Ts[-1]
    Pu = []
    for s_ in np.linspace(0, pull, 4):
        T = T0.copy(); T[:3, 3] = T0[:3, 3] + s_ * n; Pu.append(T)
    for dz in np.linspace(0.02, 0.10, 4):
        T = Pu[3].copy(); T[2, 3] += dz; Pu.append(T)
    cu = plan_chain(1, Pu, starts=[np.array(f.state()["q14"])])
    if cu is None: return {"ok": False, "why": "no pull chain", **log}
    f.move(path=[list(map(float, x)) for x in cu], speed=0.015, stop_force=25)
    if f.state().get("fault"): log["fault"] = f.state()["fault"]["detail"][:150]; f.recover(); return {"ok": False, "why": "fault on pull", **log}
    T = np.array(f.state()["tips"]["1"]); yaw = float(np.arctan2(-T[1, 1], -T[0, 1]))
    for tgt in ((T[0, 3], T[1, 3], lift_z), (drop_xy[0], drop_xy[1], lift_z)):
        r = line(1, down(*tgt, yaw), speed=0.03)
        if not r.get("ok"):
            r = jump_to(1, down(*tgt, yaw), zmin=0.2)
            if not r.get("ok"): return {"ok": False, "why": f"carry to {tgt}", **log}
    r = line(1, down(drop_xy[0], drop_xy[1], 0.12, yaw), speed=0.02, stop_force=4)
    if not r.get("ok") and np.array(f.state()["tips"]["1"])[2, 3] > 0.16:   # line refused: joint-space descent instead
        zs = np.linspace(0.12, lift_z, 6); c = chain_to(1, [down(drop_xy[0], drop_xy[1], z_, yaw) for z_ in zs])
        log["line"] = str(r)[:120]
        if c is not None: _mv(1, [down(drop_xy[0], drop_xy[1], z_, yaw) for z_ in zs[::-1]], 0.02, 4)
    log["z_touch"] = round(float(np.array(f.state()["tips"]["1"])[2, 3]), 4)
    if f.state().get("fault"): f.recover()
    if log["z_touch"] > 0.16: return {"ok": False, "why": "no descent (holding)", **log}
    grip(1, 0.08); time.sleep(0.8)
    T = np.array(f.state()["tips"]["1"])
    line(1, down(T[0, 3], T[1, 3], 0.30, yaw), speed=0.04)
    return {"ok": True, **log}

def vsearch(arm, x, y, Y, z_top, z_goal, steps=(0.0, 0.0015, -0.0015, 0.003, -0.003), stop=4, t_max=24, tilt=0.0):
    P_ = (lambda x_, y_, z_, Y_: tilt_pose(x_, y_, z_, Y_, tilt)) if tilt else down
    """Vertical-hand peg search: from z_top try (du,dv) offsets (hand x/y axes) and lower to z_goal (stop_force stop).
    Returns (best_z, (dx,dy)) — the first offset reaching z_goal+0.0025 ends the search. ~6-8 s per try: run in bg.
    tilt: use tilt_pose(…, tilt) poses (offsets still along the untilted hand axes)."""
    t0 = time.time(); T0 = np.array(down(x, y, 0.3, Y)); ex, ey = T0[:3, 0][:2], T0[:3, 1][:2]  # horizontal hand axes (untilted)
    best = (9, None)
    for du in steps:
        for dv in steps:
            if time.time() - t0 > t_max: return best
            px, py = np.array([x, y]) + du * ex + dv * ey
            q0 = np.array(f.state()["q14"])
            c = plan_chain(arm, [P_(px, py, z, Y) for z in np.linspace(z_top, z_top, 2)], starts=[q0])
            if c is None: continue
            f.move(path=[list(map(float, q)) for q in c], speed=0.005)
            q0 = np.array(f.state()["q14"])
            c = plan_chain(arm, [P_(px, py, z, Y) for z in np.linspace(z_top, z_goal, 4)], starts=[q0])
            if c is None: continue
            f.move(path=[list(map(float, q)) for q in c], speed=0.006, stop_force=stop)
            if f.state().get("fault"): f.recover()
            z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
            print("try", du, dv, round(z, 4), round(time.time() - t0, 1), flush=True)
            if z < best[0]: best = (round(z, 4), (round(du, 4), round(dv, 4)))
            if z < z_goal + 0.0025: return best
    return best

def _mv(arm, poses, speed, stop=None):
    """Execute a pose list from the live q: jac_follow (fast, continuous) first, plan_chain fallback. False on refuse/fault."""
    q0 = np.array(f.state()["q14"]); jr = jac_follow(arm, [np.asarray(p) for p in poses], q0.tolist())
    c = [q0] + [np.array(q) for q in jr["path"]] if jr["ok"] else plan_chain(arm, poses, starts=[q0])
    if c is None: print("no chain", flush=True); return False
    r = f.move(path=[list(map(float, q)) for q in c], speed=speed, **({"stop_force": stop} if stop else {}))
    if r.get("refused"): print("refused", str(r["refused"].get("why"))[:160], flush=True); return False
    st = f.state()
    if st.get("fault"): print("fault", str(st["fault"])[:150], flush=True); f.recover(); return False
    if not r.get("contact"):  # a plan_chain fallback seeded with starts=[q0] can 'pass' without reaching the poses
        e = np.linalg.norm(np.array(st["tips"][str(arm)])[:3, 3] - np.asarray(poses[-1])[:3, 3])
        if e > 0.005: print("not arrived", round(float(e), 4), flush=True); return False
    return True

def _Rk(k, th):
    k = np.array(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def post_to_frame(src, edge_deg, frame, frame_deg, z_carry=0.35, tilt=0.0, log=print, ks=(0, 1, 2, 3), dry=False):
    """Move a STANDING inverted table_post (plate level, top ~0.116, centre src, a plate edge at edge_deg) into a socket
    frame (centre `frame`, frame edge angle frame_deg) with a VERTICAL top-down plate pinch (closing axis along a plate
    edge, TCP 0.108; friction keeps the post plumb). Carry at z_carry with a yaw ramp, then vsearch (±1.5/3/4.5 mm grid)
    down to seated TCP 0.120 (plate top 0.128). Seated first try 4/4 (Fa,Fc,Fd top-down; Fb with tilt=0.3, ks=(3,)).
    tilt: tilt_pose tilt about the closing axis for every pose (for far frames; sign pairs with yaw). ks: which
    frame_deg+90k yaws to allow — pick the closing axis that keeps fingers out of narrow gaps. Returns dict."""
    arm = 1
    D_ = (lambda x_, y_, z_, Y_: tilt_pose(x_, y_, z_, Y_, tilt)) if tilt else down
    def mv(poses, speed, stop=None, starts=True):
        c = _fast_chain(arm, poses, starts=[np.array(f.state()["q14"])] if starts else None)
        if c is None: return False
        r = f.move(path=[list(map(float, q)) for q in c], speed=speed, **({"stop_force": stop} if stop else {}))
        if f.state().get("fault"): log("fault", f.state()["fault"]["detail"][:120]); f.recover()
        return True
    best = None
    for yp in (np.radians(edge_deg) + np.pi, np.radians(edge_deg)):
        for yf in [np.radians(frame_deg + 90 * k) for k in ks]:
            dy = (yf - yp + np.pi) % (2 * np.pi) - np.pi
            P = [D_(src[0], src[1], z, yp) for z in np.linspace(0.25, 0.108, 6)]
            ch = _fast_chain(arm, P)
            if ch is None: continue
            U = [D_(src[0], src[1], z, yp) for z in np.linspace(0.108, z_carry, 5)]
            cu = _fast_chain(arm, U, starts=[np.array(ch[-1])])
            if cu is None: continue
            W = [D_(x, y, z_carry, yp + dy * t) for (x, y), t in zip(np.linspace(src, frame, 24), np.linspace(0, 1, 24))]
            cw = _fast_chain(arm, W, starts=[np.array(cu[-1])])
            if cw is None: continue
            D = [D_(frame[0], frame[1], z, yp + dy) for z in np.linspace(z_carry, 0.145, 6)]
            cd = _fast_chain(arm, D, starts=[np.array(cw[-1])])
            if cd is None: continue
            best = (yp, yp + dy, ch); break
        if best: break
    if best is None: return {"ok": False, "why": "no plan"}
    yp, yf, ch = best; log("yaws", round(np.degrees(yp), 1), round(np.degrees(yf), 1))
    if dry: return {"ok": False, "why": "dry"}
    grip(arm, 0.08)
    r = jump_to(arm, D_(src[0], src[1], 0.25, yp), near=np.array(ch[0]))
    if not r.get("ok"): return {"ok": False, "why": "jump"}
    time.sleep(0.8)
    mv([D_(src[0], src[1], z, yp) for z in np.linspace(0.25, 0.108, 6)], 0.02, 6)
    grip(arm, 0.0, 30); time.sleep(0.5)
    w = f.state()["hands"]["1"]["width_m"]; log("w", round(w, 4))
    if not 0.06 < w < 0.075: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    mv([D_(src[0], src[1], z, yp) for z in np.linspace(0.108, z_carry, 5)], 0.02, 15)
    mv([D_(x, y, z_carry, yp + (yf - yp) * t) for (x, y), t in zip(np.linspace(src, frame, 24), np.linspace(0, 1, 24))], 0.03, 15)
    m = np.array(f.state()["wrench"]["1"])[:2]; log("air moments", np.round(m, 3))
    mv([D_(frame[0], frame[1], z, yf) for z in np.linspace(z_carry, 0.17, 6)], 0.03, 6)
    best = vsearch(arm, frame[0], frame[1], yf, 0.145, 0.1195, steps=(0.0, -0.0015, 0.0015, -0.003, 0.003, -0.0045, 0.0045), t_max=600, tilt=tilt)
    log("search", best)
    z = float(np.array(f.state()["tips"]["1"])[2, 3])
    if z > 0.1225: return {"ok": False, "why": f"not seated z {z:.4f}", "search": best}
    grip(arm, 0.08); time.sleep(0.8)
    T = np.array(f.state()["tips"]["1"])
    mv([D_(T[0, 3], T[1, 3], zz, yf) for zz in np.linspace(T[2, 3], 0.30, 6)], 0.02)
    return {"ok": True, "z": round(z, 4), "search": best}

def _arm_clear(arm, q14, margin=0.05, zpad=0.05, why=False):
    """True if arm's link points (final config q14) keep `margin` xy clearance from every OBST box whose top is within
    zpad below them (the planner's collision model misses wrists hanging over seated posts)."""
    q7 = np.array(q14)[:7] if arm == 1 else np.array(q14)[7:14]
    P = np.array(link_pts(arm, q7, 0.02))
    for name, (c, R, h) in OBST.items():
        L = (P - c) @ R
        if np.any((np.abs(L[:, 0]) < h[0] + margin) & (np.abs(L[:, 1]) < h[1] + margin) & (L[:, 2] < h[2] + zpad)):
            return name if why else False
    return None if why else True

def spot_blocked(xy, r=0.06, zmin=0.02):
    """Name of the first OBST box (top > zmin) within r of xy in the plane (a set-down spot check: the gate ignores the
    held object), else None. r ≈ held footprint half-size + margin (post plate 0.035 → 0.06)."""
    for k_, (c, R, h) in OBST.items():
        if 2 * h[2] <= zmin: continue
        d = R[:2, :2].T @ (np.asarray(xy, float) - np.asarray(c)[:2])
        if np.linalg.norm(np.maximum(np.abs(d) - np.asarray(h)[:2], 0)) < r: return k_
    return None

def _fast_chain(arm, poses, starts=None, **kw):
    """plan_chain stand-in (seconds, not minutes): with starts → jac_follow from starts[0] (which must sit at poses[0]);
    without → chain_to over the reversed list (IK at the last pose), returned in pose order. List of q14 or None."""
    if starts is not None:
        jr = jac_follow(arm, [np.asarray(p) for p in poses[1:]], np.asarray(starts[0], float).tolist())
        return [np.asarray(starts[0], float)] + [np.array(q) for q in jr["path"]] if jr["ok"] else None
    c = chain_to(arm, list(poses)[::-1])
    return None if c is None else list(c[::-1])

def _run_q(c, speed, stop=None):
    """f.move along a planned q14 list; False (after recover) on refusal or fault."""
    r = f.move(path=[list(map(float, q)) for q in c], speed=speed, **({"stop_force": stop} if stop else {}))
    st = f.state()
    if r.get("refused") or st.get("fault"):
        print("run_q", str(r.get("refused") or st["fault"])[:150], flush=True); f.recover(); return False
    return True

def _grip_w(arm, t=2.5):
    """Finger width after a grip command, read once the fingers stop moving (a fixed 0.6 s read 0.051 mid-close on a
    tilted column grasp that ended at 0.0295)."""
    time.sleep(0.4); t0 = time.time()
    while time.time() - t0 < t:
        h = f.state()["hands"][str(arm)]
        if not h.get("moving"): break
        time.sleep(0.1)
    time.sleep(0.2); return f.state()["hands"][str(arm)]["width_m"]

def _cu_exec(arm, ca, cu, cs, D, grip_n, log, pose_th, spot, PS=None, held=False, vs=None, seat_z=0.095):
    """column_upright execution along the PLANNED chains. If the descent ended in another IK branch (joint gap > 0.3 to
    the planned lift start), replans lift+carry+pitch+lower from the live q with the stored pose lists PS=(Lp, segs)."""
    if held: w = f.state()["hands"][str(arm)]["width_m"]; log("held w", round(w, 4))
    else:
        grip(arm, 0.08)
        r = qline(arm, np.array(ca[0]), zmin=0.15)
        if not r.get("ok"):                                      # stay on the planned branch: tower up from ca[0], go high
            log("qline", r.get("why")); T0 = np.array(D[0], float); tw = []
            for z in np.linspace(T0[2, 3], 0.40, 5)[1:]:
                T_ = T0.copy(); T_[2, 3] = z; tw.append(T_)
            jr = jac_follow(arm, tw, np.asarray(ca[0], float).tolist())
            if jr["ok"]:
                ct = [np.asarray(ca[0], float)] + [np.array(p) for p in jr["path"]]
                r = qline(arm, ct[-1], zmin=0.15)
                if r.get("ok"): r = {"ok": _run_q(ct[::-1], 0.04)}
                log("tower", r.get("ok"), r.get("why"))
        if not r.get("ok"):
            r = jline(arm, D[0], 10, 0.04)
            if r.get("ok") and not path_clear(np.array(f.state()["q14"]))[0]: r = {"ok": False}
        if not r.get("ok"): r = jump_to(arm, D[0], near=np.array(ca[0]))
        if not r.get("ok"): return {"ok": False, "why": "jump"}
        time.sleep(0.8)
        if not _mv(arm, D, 0.02, 5): return {"ok": False, "why": "descend"}
        grip(arm, 0.0, grip_n); w = _grip_w(arm); log("w", round(w, 4))
    if not 0.025 < w < 0.034: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    sl = slice(0, 7) if arm == 1 else slice(7, 14); q = np.array(f.state()["q14"])
    if np.abs(q[sl] - np.asarray(cu[0])[sl]).max() > 0.3 and PS is not None:
        log("replan from live q"); cu = _fast_chain(arm, PS[0], starts=[q]); cs = []; c = cu
        for S in PS[1]:
            if c is None: break
            c = _fast_chain(arm, S, starts=[np.array(c[-1])]); cs.append(c)
        if c is None: return {"ok": False, "why": "replan failed (holding)"}
    zs = [float(fk_local(arm, np.asarray(q)[:7] if arm == 1 else np.asarray(q)[7:])[2, 3]) for q in cs[2]]
    k = max(i for i, z in enumerate(zs) if z >= 0.13)
    for c, sp, st in ((cu, 0.02, 25), (cs[0], 0.03, 25), (cs[1], 0.02, 25), (cs[2][:k + 1], 0.03, 25)):
        if not _run_q(c, sp, st): return {"ok": False, "why": "fault (holding)"}
    log("rotated w", round(f.state()["hands"][str(arm)]["width_m"], 4))
    if vs is not None:                                         # socket insertion
        zl = float(fk_local(arm, np.asarray(cs[2][-1])[sl])[2, 3])
        r = _vsearch(arm, pose_th, spot, zl, vs, seat_z, log)
        r["spot"] = spot; return r
    if not _run_q(cs[2][k:], 0.005, 3): return {"ok": False, "why": "fault low (holding)"}
    T = np.array(f.state()["tips"][str(arm)]); fz = f.state()["wrench"][str(arm)][5]
    log("contact tcp", T[:3, 3].round(4), "fz", round(fz, 2))
    zl = float(fk_local(arm, np.asarray(cs[2][-1])[sl])[2, 3])
    if T[2, 3] > zl + 0.02:                                      # touched something else (stacker rings, clutter): keep it
        _run_q(cs[2][k::-1], 0.02, 25); return {"ok": False, "why": f"early contact z {T[2, 3]:.3f} (holding)"}
    grip(arm, 0.08); time.sleep(0.8)
    back = T[:3, 3] - 0.08 * T[:3, 2]
    _mv(arm, [pose_th(p) for p in np.linspace(T[:3, 3], back, 4)], 0.02)
    return {"ok": True, "tcp": T[:3, 3].round(4).tolist(), "spot": spot}

def column_upright(top_c, n, a, spots=((-0.33, 0.40), (-0.30, 0.35), (-0.35, 0.45), (-0.2, 0.35)), arm=1, g=0.03, zc=0.30,
                   grip_n=40, log=print, dry=False, z_low=0.075, plate_down=False, grasp_tilts=(0.0,), fast=True, held=False,
                   face_deg=None, vs=None, seat_z=0.095, via=None):
    """Stand a LYING table_post tenon-down: top-down pinch across the COLUMN (large faces, firm) at g from the plate
    mid-plane, lift to zc, carry to a spot while yawing by psi, pitch the hand about the closing axis until the column
    points straight down (hand ~horizontal), lower until the tenon touches (stop 3), open, back off along -approach.
    Searches spots × psi (radial-outward first) × grasp yaw for a fully chainable plan.
    top_c: plate top edge face centre; n: plate in-plane up; a: column axis tenon->plate. Aborts (holding) on a fault.
    grasp_tilts: tilt_pose tilts to try for the grasp (plate_down needs ≈±0.2–0.4 so the final hand is not pointing up).
    plate_down=True stands it PLATE-DOWN instead (use g≈0.08, grip near the tenon end so the hand stays high)."""
    _pc = _fast_chain if fast else plan_chain
    a = np.array(a, float); a /= np.linalg.norm(a); n = np.array(n, float)
    pc = np.array(top_c) - 0.035 * n
    G = pc - (0.0055 + g) * a
    e = np.cross(a, [0, 0, 1.0]); e /= np.linalg.norm(e)
    res = None
    for Y, gt in [(Y_, t_) for t_ in grasp_tilts for Y_ in (np.arctan2(-e[1], -e[0]), np.arctan2(e[1], e[0]))]:
        D = [tilt_pose(*G[:2], z, Y, gt) for z in np.linspace(0.20, G[2], 5)]
        ca = _pc(arm, D)
        if ca is None: continue
        R0 = np.array(D[-1])[:3, :3]
        Lp = []
        for z in np.linspace(G[2], zc, 5):
            T_ = np.array(D[-1], float).copy(); T_[2, 3] = z; Lp.append(T_)
        cu = _pc(arm, Lp, starts=[np.array(ca[-1])])
        if cu is None: continue
        for spot in spots:
            if spot_blocked(spot): log("spot", spot, "blocked by", spot_blocked(spot)); continue
            u = np.array(spot) - BASES[arm]; u /= np.linalg.norm(u)
            p0 = (np.arctan2(u[1], u[0]) - np.arctan2(a[1], a[0]) + np.pi) % (2 * np.pi) - np.pi
            if face_deg is None: psis = [p0 + np.radians(dp) for dp in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)]
            else:                                              # closing axis (column face normal) yaw = atan2(e) + psi ≡ face_deg mod 90
                b0 = np.radians(face_deg) - np.arctan2(e[1], e[0])
                psis = sorted([b0 + k_ * np.pi / 2 for k_ in range(4)], key=lambda p_: abs((p_ - p0 + np.pi) % (2 * np.pi) - np.pi))
            for psi in psis:
                psi = (psi + np.pi) % (2 * np.pi) - np.pi
                a2 = _Rk([0, 0, 1], psi) @ a
                v = a2 if plate_down else -a2          # the end that must point down
                k = np.cross(v, [0, 0, -1.0]); th = np.arccos(np.clip(np.dot(v, [0, 0, -1.0]), -1, 1))
                def pose(p, s_, t, k=k, psi=psi, R0=R0):
                    T = np.eye(4); T[:3, :3] = _Rk(k, t) @ _Rk([0, 0, 1], psi * s_) @ R0; T[:3, 3] = p; return T
                segs = [[pose(np.r_[p, zc], s_, 0) for p, s_ in zip(np.linspace(G[:2], spot, 10), np.linspace(0, 1, 10))],
                        [pose(np.r_[spot, zc], 1, t) for t in np.linspace(0, th, 10)],
                        [pose(np.r_[spot, z], 1, th) for z in np.linspace(zc, z_low, 8)]]
                c, ok, j6, cs = cu, True, [], []
                for S in segs:
                    c = _pc(arm, S, starts=[np.array(c[-1])])
                    if c is None: ok = False; break
                    cs.append(c); j6 += [q[5 if arm == 1 else 12] for q in c]
                if not ok and fast:                            # bridge: IK at the final low pose, gated joint line from the lift top
                    cw = [np.array(cu[-1])]                    # (optionally first translate the held post to `via` at zc)
                    if via is not None:
                        Wp = []
                        for p_ in np.linspace(G[:2], via, 8)[1:]:
                            T_ = np.array(Lp[-1]).copy(); T_[:2, 3] = p_; Wp.append(T_)
                        jr = jac_follow(arm, Wp, cw[0].tolist())
                        cw = cw + [np.array(q) for q in jr["path"]] if jr["ok"] and path_clear(*[q.tolist() for q in cw + [np.array(q) for q in jr["path"]]])[0] else None
                    cL = None if cw is None else chain_to(arm, segs[2][::-1], q14=cw[-1], ntry=8)
                    if cL is not None:
                        qa, qb = cw[-1], np.array(cL[-1]); sl_ = slice(0, 7) if arm == 1 else slice(7, 14)
                        br = [qa + (qb - qa) * t for t in np.linspace(0, 1, 16)]
                        if min(fk_local(arm, b[sl_])[2, 3] for b in br) > zc - 0.1 and path_clear(*[b.tolist() for b in br])[0]:
                            cs = [cw if len(cw) > 1 else br[:9], br if len(cw) > 1 else br[8:], [np.array(q) for q in cL[::-1]]]; c = cs[2]; ok = True
                            j6 = [q[5 if arm == 1 else 12] for q in cs[2]]; log("bridge psi", round(np.degrees(psi)))
                if ok:                                          # joint-6 limit / wrist over obstacles
                    ac = _arm_clear(arm, c[-1], zpad=0.05 if face_deg is None else 0.02, why=True)
                    if min(j6) < LIM_LO[5] + 0.03 or ac is not None:
                        log("reject psi", round(np.degrees(psi)), "j6" if ac is None else ac); ok = False
                if ok: res = (Y, pose, spot, psi, th, D, ca, cu, cs, (Lp, segs)); break
            if res: break
        if res: break
    log("G", G.round(4), "plan", None if res is None else (round(np.degrees(res[0]), 1), res[2], round(np.degrees(res[3]), 1), round(np.degrees(res[4]), 1)))
    if res is None or dry: return {"ok": False, "why": "no plan" if res is None else "dry", "res": res}
    Y, pose, spot, psi, th, D, ca, cu, cs, PS = res
    if fast: return _cu_exec(arm, ca, cu, cs, D, grip_n, log, lambda p: pose(p, 1, th), spot, PS, held, vs, seat_z)
    grip(arm, 0.08)
    jump_to(arm, D[0], near=np.array(_pc(arm, D)[0])); time.sleep(0.8)
    _mv(arm, D, 0.02, 5)
    grip(arm, 0.0, grip_n); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.025 < w < 0.034: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    for S, sp in (([pose([G[0], G[1], z], 0, 0) for z in np.linspace(G[2], zc, 5)], 0.02),
                  ([pose(np.r_[p, zc], s_, 0) for p, s_ in zip(np.linspace(G[:2], spot, 10), np.linspace(0, 1, 10))], 0.03),
                  ([pose(np.r_[spot, zc], 1, t) for t in np.linspace(0, th, 10)], 0.02),
                  ([pose(np.r_[spot, z], 1, th) for z in np.linspace(zc, 0.13, 5)], 0.03)):
        if not _mv(arm, S, sp, 25): return {"ok": False, "why": "fault (holding)"}
    log("rotated w", round(f.state()["hands"][str(arm)]["width_m"], 4))
    if not _mv(arm, [pose(np.r_[spot, z], 1, th) for z in np.linspace(0.13, z_low, 4)], 0.005, 3): return {"ok": False, "why": "fault low (holding)"}
    T = np.array(f.state()["tips"][str(arm)]); log("contact tcp", T[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    back = T[:3, 3] - 0.08 * T[:3, 2]
    _mv(arm, [pose(p, 1, th) for p in np.linspace(T[:3, 3], back, 4)], 0.02)
    return {"ok": True, "tcp": T[:3, 3].round(4).tolist(), "spot": spot}


def frame_to_spot(frame, frame_deg, spot, arm=1, ks=(0, 1, 2, 3), z_carry=0.35, tilt=0.0, spot_yaw=None, log=print, dry=False, z_grip=0.120):
    """Pull a seated table_post out of a socket frame (top-down plate pinch at TCP 0.120, closing axis ∥ a frame edge,
    30 N) and stand it tenon-down at `spot` (lower slowly, stop 3, open at contact; it stands on its tenon, plate top
    0.116). Reverse of post_to_frame. Aborts (holding) on a fault.
    z_grip=0.108 moves a STANDING tenon-down post (plate top 0.116) instead; works for either arm."""
    D_ = (lambda x_, y_, z_, Y_: tilt_pose(x_, y_, z_, Y_, tilt)) if tilt else down
    best = None
    for k in ks:
        Y = np.radians(frame_deg + 90 * k)
        Ys = Y if spot_yaw is None else spot_yaw
        dy = (Ys - Y + np.pi) % (2 * np.pi) - np.pi
        segs = [[D_(*frame, z, Y) for z in np.linspace(0.25, z_grip, 5)],
                [D_(*frame, z, Y) for z in np.linspace(z_grip, z_carry, 5)],
                [D_(x, y, z_carry, Y + dy * t) for (x, y), t in zip(np.linspace(frame, spot, 24), np.linspace(0, 1, 24))],
                [D_(*spot, z, Y + dy) for z in np.linspace(z_carry, 0.095, 6)]]
        c = plan_chain(arm, segs[0])
        if c is None: continue
        c0, ok = c, True
        for S in segs[1:]:
            c = plan_chain(arm, S, starts=[np.array(c[-1])])
            if c is None: ok = False; break
        if ok: best = (Y, dy, c0); break
    log("plan", None if best is None else (round(np.degrees(best[0]), 1), round(np.degrees(best[1]), 1)))
    if best is None or dry: return {"ok": False, "why": "no plan" if best is None else "dry"}
    Y, dy, c0 = best
    grip(arm, 0.08)
    if not jump_to(arm, D_(*frame, 0.25, Y), near=np.array(c0[0])).get("ok"): return {"ok": False, "why": "jump"}
    time.sleep(0.8)
    if not _mv(arm, [D_(*frame, z, Y) for z in np.linspace(0.25, z_grip, 5)], 0.02, 6): return {"ok": False, "why": "fault"}
    grip(arm, 0.0, 30); time.sleep(0.5)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.06 < w < 0.075: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    for S, sp, st in (([D_(*frame, z, Y) for z in np.linspace(z_grip, z_carry, 5)], 0.015, 25),
                      ([D_(x, y, z_carry, Y + dy * t) for (x, y), t in zip(np.linspace(frame, spot, 24), np.linspace(0, 1, 24))], 0.03, 25),
                      ([D_(*spot, z, Y + dy) for z in np.linspace(z_carry, 0.14, 4)], 0.03, 25),
                      ([D_(*spot, z, Y + dy) for z in np.linspace(0.14, 0.095, 4)], 0.005, 3)):
        if not _mv(arm, S, sp, st): return {"ok": False, "why": "fault (holding)"}
    T = np.array(f.state()["tips"][str(arm)]); log("contact tcp", T[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    _mv(arm, [D_(T[0, 3], T[1, 3], z, Y + dy) for z in np.linspace(T[2, 3], 0.30, 5)], 0.02)
    return {"ok": True, "tcp": T[:3, 3].round(4).tolist()}


def _lift(arm, z=0.25, speed=0.03):
    """Raise the arm's TCP straight up (same orientation) to z if it is lower — call before jump_to from a low pose."""
    T = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)])
    if T[2, 3] >= z - 0.01: return True
    S = []
    for h in np.linspace(T[2, 3], z, 4): M = T.copy(); M[2, 3] = h; S.append(M)
    return _mv(arm, S, speed) or bool(escape(arm, z).get("ok"))

def _roll_segs(P, face_deg, spot, k, xs, rs, z_grip=0.058, z_low=0.055, z_lift=0.25, ang=np.pi, dyaw=0.0):
    d = np.radians(face_deg + 90 * k); z = np.array([np.cos(d), np.sin(d), 0.0])
    x = np.array([0, 0, xs * 1.0]); R0 = np.c_[x, np.cross(z, x), z]; R1 = _Rk(z, rs * ang) @ R0
    def T(p, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
    nc = max(6, int(np.linalg.norm(spot - P) / 0.02) + 1)  # dense: jac_follow needs small steps
    return [[T(np.r_[P - 0.12 * z[:2], h], R0) for h in (0.25, 0.18, 0.11)] + [T(np.r_[P - s * z[:2], z_grip], R0) for s in (0.12, 0.08, 0.04, 0.0)],
            [T(np.r_[P, h], R0) for h in np.linspace(z_grip, z_lift, 10)],
            [T(np.r_[P, z_lift], _Rk(z, rs * t) @ R0) for t in np.linspace(0, ang, max(3, int(round(36 * ang / np.pi)) + 1))],
            [T(np.r_[P + (spot - P) * t, z_lift], _Rk(np.array([0, 0, 1.0]), dyaw * t) @ R1) for t in np.linspace(0, 1, max(nc, int(abs(dyaw) / 0.035) + 1))],
            [T(np.r_[spot, h], _Rk(np.array([0, 0, 1.0]), dyaw) @ R1) for h in np.linspace(z_lift, z_low, 12)]]

def _q7_starts(sols, sl, n=4):
    """IK starts for a 180° roll: drop those within 0.08 of a joint limit, then alternate the best q7≈+1.5 / q7≈−1.5."""
    ok = [g for g in sols if np.all(g[sl] > LIM_LO + 0.08) and np.all(g[sl] < LIM_HI - 0.08)]
    pos = sorted([g for g in ok if g[sl][6] > 0], key=lambda g: abs(g[sl][6] - 1.5))
    neg = sorted([g for g in ok if g[sl][6] <= 0], key=lambda g: abs(g[sl][6] + 1.5))
    out = [g for pair in zip(pos, neg) for g in pair] + pos[len(neg):] + neg[len(pos):]
    return out[:n]

def roll_plan_fast(arm, P, face_deg, spot, z_grip=0.058, z_low=0.055, ntry=4, log=print, ang=np.pi, ks=range(4), dyaws=(0.0,)):
    """Fast planner for post_roll (plan_chain's branch walk takes >10 min on this server): IK at the GRASP pose only,
    starts with |q7| nearest 1.5 (the 180° roll needs q7 room), jac_follow forward (lift/roll/carry/
    lower) and backward (approach), path_clear on both, _arm_clear at grasp/set-down. Returns (k, xs, rs, segs, cs) or None."""
    P = np.asarray(P, float); spot = np.asarray(spot, float); q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    for k in ks:
        for xs in (-1, 1):
            segs0 = _roll_segs(P, face_deg, spot, k, xs, 1, z_grip, z_low, ang=ang)
            sols = [np.array(s["q14"]) for s in f.ik(targets={str(arm): segs0[0][-1].tolist()}, q14=q.tolist()).get(str(arm), []) if s["free"]]
            if not sols: continue
            for rs, dy in [(r_, d_) for d_ in dyaws for r_ in (1, -1)]:
                segs = _roll_segs(P, face_deg, spot, k, xs, rs, z_grip, z_low, ang=ang, dyaw=dy)
                for g in _q7_starts(sols, sl, ntry):
                    q0 = q.copy(); q0[sl] = g[sl]
                    fw = jac_follow(arm, sum(segs[1:], []), q0.tolist(), null=0.3)
                    if not fw["ok"]: log("roll", k, xs, rs, round(dy, 2), "fw", fw["why"]); continue
                    bw = jac_follow(arm, segs[0][::-1][1:], q0.tolist())
                    if not bw["ok"]: log("roll", k, xs, rs, "bw", bw["why"]); continue
                    A = [np.array(p) for p in bw["path"][::-1]]; Fp = [np.array(p) for p in fw["path"]]
                    if not (_arm_clear(arm, A[-1], 0.03) and _arm_clear(arm, Fp[-1], 0.03)): log("roll", k, xs, rs, "arm_clear"); continue
                    ok1, _ = path_clear(*A); ok2, _ = path_clear(*Fp)
                    if not (ok1 and ok2): log("roll", k, xs, rs, "path_clear", ok1, ok2); continue
                    n = [len(s_) for s_ in segs]; cs = [A]; i0 = 1
                    for m in n[1:]: cs.append(Fp[i0:i0 + m]); i0 += m
                    log("roll plan", k, xs, rs, "dyaw", round(dy, 2)); return (k, xs, rs, segs, cs)
    return None

def post_roll(P, face_deg, arm=1, z_grip=0.058, z_low=0.055, z_lift=0.25, grip_n=40, spot=None, log=print, dry=False, fast=True):
    """Turn a STANDING table_post over (tenon-down <-> plate-down) with one arm: horizontal hand pinching the COLUMN
    (tool z horizontal ⟂ a column face, closing axis horizontal), lift, roll 180° about tool z (joint 7), carry to
    `spot` (default: back to P), lower slowly (stop 3) until the far end touches, open, back off along -tool z.
    Contact TCP = 0.107 - z_grip; the wrist camera/hand hit the table below TCP ≈0.052
    (camera up, xs=+1) / 0.055 (camera down, xs=-1), so it grasps camera-down at 0.058 and releases ≈5 mm high.
    P: post xy; face_deg: column face yaw (the frame/board angle). z_grip: TCP height (column mid).
    The grasp and set-down configs must pass _arm_clear (3 cm) vs OBST: pop the source post's OBST box first."""
    P = np.array(P, float); spot = P if spot is None else np.array(spot, float)
    best = None
    for k in ([] if fast else range(4)):
        d = np.radians(face_deg + 90 * k); z = np.array([np.cos(d), np.sin(d), 0.0])
        for xs in (-1, 1):
            x = np.array([0, 0, xs * 1.0]); y = np.cross(z, x)
            R0 = np.c_[x, y, z]
            def T(p, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
            for rs in (1, -1):
                R1 = _Rk(z, rs * np.pi) @ R0
                segs = [[T(np.r_[P - 0.12 * z[:2], h], R0) for h in (0.25, 0.18, 0.11)] + [T(np.r_[P - s * z[:2], z_grip], R0) for s in (0.12, 0.08, 0.04, 0.0)],
                        [T(np.r_[P, h], R0) for h in np.linspace(z_grip, z_lift, 4)],
                        [T(np.r_[P, z_lift], _Rk(z, rs * t) @ R0) for t in np.linspace(0, np.pi, 13)],
                        [T(np.r_[P + (spot - P) * t, z_lift], R1) for t in np.linspace(0, 1, 6)],
                        [T(np.r_[spot, h], R1) for h in np.linspace(z_lift, z_low, 8)],
                        [T(np.r_[spot, 0.06] - s * z, R1) for s in np.linspace(0, 0.10, 4)]]
                c = plan_chain(arm, sum(segs[:5], [])); ok = c is not None; cs = []
                if ok:
                    n0 = 0
                    for S in segs[:5]: cs.append(c[n0:n0 + len(S)]); n0 += len(S)
                if ok and not (_arm_clear(arm, cs[0][-1], 0.03) and _arm_clear(arm, cs[-1][-1], 0.03)): ok = False  # hand/wrist vs OBST
                if ok: best = (k, xs, rs, segs, cs); break
            if best: break
        if best: break
    if fast: best = roll_plan_fast(arm, P, face_deg, spot, z_grip, z_low, log=log)
    log("post_roll plan", None if best is None else best[:3])
    if best is None or dry: return {"ok": False, "why": "no plan" if best is None else "dry"}
    k, xs, rs, segs, cs = best
    grip(arm, 0.08); _lift(arm)
    if not jump_to(arm, segs[0][0], near=np.array(cs[0][0])).get("ok"): return {"ok": False, "why": "jump"}
    time.sleep(0.5)
    if not _mv(arm, segs[0][:4], 0.03, 10) or not _mv(arm, segs[0][3:], 0.015, 25): return {"ok": False, "why": "approach fault"}
    Ta = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)])[:3, 3]
    if np.linalg.norm(Ta[:2] - P) > 0.01: log("approach stopped at", Ta.round(3)); return {"ok": False, "why": "approach short"}
    grip(arm, 0.0, grip_n); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.025 < w < 0.034: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    for S, sp, st in ((segs[1], 0.02, 25), (segs[2], 0.02, 25), (segs[3], 0.03, 25)):
        if not _mv(arm, S, sp, st): return {"ok": False, "why": "fault (holding)"}
    R1 = np.array(segs[4][0])[:3, :3]
    zs = np.linspace(0.25, 0.03, 8)
    if not _mv(arm, [s_ for s_ in segs[4] if s_[2, 3] >= 0.12], 0.03, 25): return {"ok": False, "why": "fault (holding)"}
    if not _mv(arm, [s_ for s_ in segs[4] if s_[2, 3] <= 0.12 + 1e-9], 0.005, 3): return {"ok": False, "why": "fault low (holding)"}
    Tq = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); log("contact tcp", Tq[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    zt = Tq[:3, 2]
    def T2(p): M = Tq.copy(); M[:3, 3] = p; return M
    _mv(arm, [T2(Tq[:3, 3] - s * zt) for s in np.linspace(0, 0.10, 4)], 0.02)
    _lift(arm, 0.30)
    return {"ok": True, "tcp": Tq[:3, 3].round(4).tolist()}



def _jac_up(arm, z=0.25, step=0.01):
    """Straight vertical Cartesian rise of the live TCP to z (jac_follow, path_clear). _lift/peek can find 'no chain'
    from low horizontal-hand poses; this works there. Returns bool."""
    T0 = np.array(f.state()["tips"][str(arm)]); Ps = []
    for zz in np.arange(T0[2, 3] + step, z + 1e-9, step):
        T_ = T0.copy(); T_[2, 3] = zz; Ps.append(T_)
    if not Ps: return True
    r = jac_follow(arm, Ps, f.state()["q14"])
    if not r["ok"] or not path_clear(*r["path"])[0]: return False
    return _run_q([np.array(f.state()["q14"])] + [np.array(p) for p in r["path"]], 0.03, 25)

def roll_bridge(P, face_deg, spot, arm=1, ang=np.pi, spot_deg=None, z_grip=0.058, z_low=0.062, z_lift=0.30, vs=None,
                seat_z=0.075, grip_n=40, ntry=3, log=print, dry=False, rf_ok=None, gmargin=0.03, slide=None, pitch=0.0):
    """post_roll without long Cartesian carries (those hit joint limits): horizontal column pinch of a STANDING post at
    P (tool z ⟂ face), jac lift to z_lift, then a gated JOINT LINE (the roll by `ang` and any yaw happen inside it, fk z
    > 0.2) to an IK solution above `spot`, jac lower (bridge fk z > z_lift-0.04). ang=π: plate-down -> tenon-down (with vs: _vsearch socket insert,
    faces end at spot_deg mod 90); ang=π/2: lay the post down lying (release ≈3 cm high; plate direction = −xs·Rf[:,0], filter with rf_ok(Rf, xs)). pitch: grasp tilted about the closing axis (tool z down by pitch; approach along tool z); slide: drag the post sideways before the lift. Returns dict(ok, why, ...)."""
    P = np.asarray(P, float); spot = np.asarray(spot, float); q = np.array(f.state()["q14"]); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    ez = np.array([0, 0, 1.0])
    own = {k_: OBST.pop(k_) for k_ in [k_ for k_, v in OBST.items() if np.linalg.norm(np.asarray(v[0])[:2] - P) < 0.05]}  # source post box
    try: return _roll_bridge(P, face_deg, spot, arm, ang, spot_deg, z_grip, z_low, z_lift, vs, seat_z, grip_n, ntry, log, dry, rf_ok, gmargin, slide, q, sl, ez, pitch)
    finally: OBST.update(own)

def _roll_bridge(P, face_deg, spot, arm, ang, spot_deg, z_grip, z_low, z_lift, vs, seat_z, grip_n, ntry, log, dry, rf_ok, gmargin, slide, q, sl, ez, pitch):
    def T(p, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
    if spot_deg is None: dys = [0.0, np.pi / 2, -np.pi / 2, np.pi]
    else: dys = sorted({round(float((np.radians(spot_deg - face_deg) + m * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi), 4) for m in range(4)}, key=abs)
    res = None
    for k in range(4):
        d = np.radians(face_deg + 90 * k); z = np.array([np.cos(d), np.sin(d), 0.0])
        for xs in (-1, 1):
            x = np.array([0, 0, xs * 1.0]); R0 = np.c_[x, np.cross(z, x), z]
            if pitch:   # tilt the hand about the closing axis (tool y) so tool z points down by `pitch` (hand body higher)
                Rp = _Rk(R0[:, 1], pitch); R0 = (Rp if (Rp @ R0)[2, 2] < 0 else _Rk(R0[:, 1], -pitch)) @ R0
            zt = R0[:, 2]; G = np.r_[P, z_grip]
            A = ([T(np.r_[P - 0.12 * z[:2], h], R0) for h in (0.13, 0.10)] + [T(np.r_[P - s * z[:2], z_grip], R0) for s in (0.12, 0.08, 0.04, 0.0)]
                 if not pitch else [T(G - s * zt, R0) for s in (0.16, 0.12, 0.08, 0.04, 0.02, 0.0)])
            L = [T(np.r_[P, h], R0) for h in np.linspace(z_grip, z_lift, 12)]
            if slide is not None:   # drag the held post sideways along the table first (out from under an overhang)
                sv = np.asarray(slide, float); ns = max(2, int(np.linalg.norm(sv) / 0.01) + 1)
                L = [T(np.r_[P + sv * t, z_grip + 0.003 * (t > 0)], R0) for t in np.linspace(0, 1, ns)] + [T(np.r_[P + sv, h], R0) for h in np.linspace(z_grip, z_lift, 12)[1:]]
            sols = [np.array(s["q14"]) for s in f.ik(targets={str(arm): A[-1].tolist()}, q14=q.tolist()).get(str(arm), []) if s["free"]]
            sols = [g for g in sols if _arm_clear(arm, g, gmargin)]   # gmargin: grasp xy clearance to OBST (tight spots)
            sols.sort(key=lambda g: -min(np.min(g[sl] - LIM_LO), np.min(LIM_HI - g[sl])))  # joint-limit margin first
            sols = sols[:ntry]
            for g in sols:
                bw = jac_follow(arm, A[::-1][1:], g.tolist())
                if not bw["ok"]: log("rb", k, xs, "bw", bw["why"]); continue
                fw = jac_follow(arm, L[1:], g.tolist())
                if not fw["ok"]: log("rb", k, xs, "lift", fw["why"]); continue
                ca = [np.array(p) for p in bw["path"][::-1]] + [g]; cl = [g] + [np.array(p) for p in fw["path"]]
                pa, pl = path_clear(*[c_.tolist() for c_ in ca]), path_clear(*[c_.tolist() for c_ in cl])
                if not (pa[0] and pl[0]): log("rb", k, xs, "path", pa, pl); continue
                qa = cl[-1]
                for dy in dys:
                    for rs in ((1,) if abs(ang - np.pi) < 1e-6 else (1, -1)):   # ±π rolls end identical
                        Rf = _Rk(ez, dy) @ _Rk(z, rs * ang) @ R0
                        if rf_ok is not None and not rf_ok(Rf, xs): continue
                        D = [T(np.r_[spot, h], Rf) for h in np.linspace(z_lift, z_low, 14)]
                        top = [np.array(s["q14"]) for s in f.ik(targets={str(arm): D[0].tolist()}, q14=qa.tolist()).get(str(arm), []) if s["free"]]
                        top.sort(key=lambda t_: np.abs(t_[sl] - qa[sl]).max())
                        why = [len(top)]
                        for qb in top[:12]:
                            lo = jac_follow(arm, D[1:], qb.tolist())
                            if not lo["ok"]: why.append("lo"); continue
                            cd = [qb] + [np.array(p) for p in lo["path"]]
                            if not _arm_clear(arm, cd[-1], 0.02): why.append("ac"); continue
                            pcd = path_clear(*[c_.tolist() for c_ in cd])
                            if not pcd[0]: why.append(("pc", str(pcd[1])[:60])); continue
                            def _jl(q1, q2):
                                n = max(12, int(np.abs(q2[sl] - q1[sl]).max() / 0.08))
                                return [q1 + (q2 - q1) * t for t in np.linspace(0, 1, n)]
                            br = None
                            for qv in [None] + [np.where(np.arange(14) // 7 == arm - 1, np.array(HOME, float), qa)]:   # direct, else via HOME
                                b_ = _jl(qa, qb) if qv is None else _jl(qa, qv) + _jl(qv, qb)[1:]
                                if min(fk_local(arm, b[sl])[2, 3] for b in b_) < z_lift - 0.04: why.append("bz"); continue
                                if not path_clear(*[b.tolist() for b in b_])[0]: why.append("bp"); continue
                                br = b_; break
                            if br is None: continue
                            res = (k, xs, rs, dy, A, L, D, ca, cl, br, cd); break
                        if res: break
                        log("rb", k, xs, "dy", round(np.degrees(dy)), "rs", rs, why)
                    if res: break
                if res: break
                log("rb", k, xs, "no bridge")
            if res: break
        if res: break
    log("roll_bridge plan", None if res is None else (res[0], res[1], res[2], round(np.degrees(res[3]))))
    if res is None or dry: return {"ok": False, "why": "no plan" if res is None else "dry", "res": res}
    k, xs, rs, dy, A, L, D, ca, cl, br, cd = res
    grip(arm, 0.08)
    if not qline(arm, ca[0].tolist(), zmin=0.10)["ok"]:
        _lift(arm)
        if not jump_to(arm, A[0], near=ca[0]).get("ok"): return {"ok": False, "why": "jump"}
    time.sleep(0.5)
    if not _run_q([np.array(f.state()["q14"])] + ca[:3], 0.02, 10) or not _run_q(ca[2:], 0.015, 25): return {"ok": False, "why": "approach fault"}
    Ta = np.array(f.state()["tips"][str(arm)])[:3, 3]
    if np.linalg.norm(Ta[:2] - P) > 0.01: log("approach stopped at", Ta.round(3)); return {"ok": False, "why": "approach short"}
    grip(arm, 0.0, grip_n); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.025 < w < 0.034: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    if not _run_q(cl, 0.02, 25): return {"ok": False, "why": "lift fault (holding)"}
    for i0 in range(0, len(br) - 1, 6):    # chunks: one long slow stream outlived its time budget while holding
        if not _run_q([np.array(f.state()["q14"])] + br[i0 + 1:i0 + 7], 0.05, 25): return {"ok": False, "why": "bridge fault (holding)"}
    Rf = D[0][:3, :3]; pose_th = lambda p: T(p, Rf)
    if vs is not None:
        if not _mv(arm, [d_ for d_ in D if d_[2, 3] >= z_low + 0.06], 0.03, 25): return {"ok": False, "why": "lower fault (holding)"}
        r = _vsearch(arm, pose_th, spot, z_low, vs, seat_z, log)
        if r.get("ok"): _jac_up(arm, 0.25)
        return r
    if not _mv(arm, [d_ for d_ in D if d_[2, 3] >= 0.12], 0.03, 25) or not _mv(arm, [d_ for d_ in D if d_[2, 3] <= 0.12 + 1e-9], 0.005, 3):
        return {"ok": False, "why": "lower fault (holding)"}
    Tq = np.array(f.state()["tips"][str(arm)]); log("contact tcp", Tq[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    _mv(arm, [T(Tq[:3, 3] - s * Tq[:3, 2], Tq[:3, :3]) for s in np.linspace(0, 0.10, 5)], 0.02)
    _lift(arm, 0.30)
    return {"ok": True, "tcp": Tq[:3, 3].round(4).tolist()}

def _polar(a, b, t, arm=1):
    """Point at fraction t between xy a and b interpolated in polar coordinates about the arm's base (keeps carries
    from cutting close past the base, where top-down poses do not exist)."""
    B = np.array(BASES[arm], float); da, db = np.array(a) - B, np.array(b) - B
    ra, rb = np.linalg.norm(da), np.linalg.norm(db); aa, ab = np.arctan2(da[1], da[0]), np.arctan2(db[1], db[0])
    dth = (ab - aa + np.pi) % (2 * np.pi) - np.pi; th = aa + dth * t; r = ra + (rb - ra) * t
    return B + r * np.array([np.cos(th), np.sin(th)])

def post_carry(P, face_deg, spot, arm=1, z_grip=0.085, z_low=0.07, spot_deg=None, grip_n=40, z_carry=0.30, wr=(0.025, 0.034), log=print, dry=False, fast=True):
    """Move a PLATE-DOWN standing table_post top-down: pinch across the column (closing axis ⟂ a column face) at TCP
    z_grip (column top 0.104), lift, carry at z_carry (yaw ramp to spot_deg), lower slowly (stop 3), open at contact.
    TENON-DOWN posts: pinch the plate instead: z_grip=0.108, z_low=0.095, wr=(0.06, 0.075) (contact ≈0.108)."""
    P = np.array(P, float); spot = np.array(spot, float)
    own = {k_: OBST.pop(k_) for k_ in [k_ for k_, v in OBST.items() if np.linalg.norm(np.asarray(v[0])[:2] - P) < 0.05]}  # the post's own box
    for k in range(4):
        Y = np.radians(face_deg + 90 * k)
        Ys = Y if spot_deg is None else Y + ((np.radians(spot_deg - face_deg) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        segs = [[down(*P, z, Y) for z in np.linspace(0.25, z_grip, 5)],
                [down(*P, z, Y) for z in np.linspace(z_grip, z_carry, 4)],
                [down(*_polar(P, spot, t, arm), z_carry, Y + (Ys - Y) * t) for t in np.linspace(0, 1, 20)],
                [down(*spot, z, Ys) for z in np.linspace(z_carry, z_low, 6)]]
        if fast:  # chain_to: max-margin IK at the grasp + jac_follow through lift/carry/lower (plan_chain's walk takes >10 min)
            c1 = chain_to(arm, [segs[0][-1]] + segs[1][1:] + segs[2] + segs[3], ntry=10, clear=True)
            ok = c1 is not None and path_clear(*c1.tolist())[0]
            if ok:
                ab = jac_follow(arm, segs[0][::-1][1:], c1[0].tolist()); ok = ab["ok"]
                c0 = [np.array(p) for p in ab["path"][::-1]] if ok else None
        else:
            c0 = plan_chain(arm, sum(segs, []))      # one chain: the grasp branch must suit the whole carry
            ok = c0 is not None
        if ok: break
    log("post_carry plan", k if ok else None, "dropped OBST", list(own))
    if not ok or dry: OBST.update(own)
    if not ok or dry: return {"ok": False, "why": "no plan" if not ok else "dry"}
    grip(arm, 0.08); _lift(arm)
    if not jump_to(arm, segs[0][0], near=np.array(c0[0])).get("ok"): return {"ok": False, "why": "jump"}
    if not _mv(arm, segs[0], 0.03, 6): return {"ok": False, "why": "descend fault"}
    grip(arm, 0.0, grip_n); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not wr[0] < w < wr[1]: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    for S, sp, st in ((segs[1], 0.02, 25), (segs[2], 0.03, 25), ([s_ for s_ in segs[3] if s_[2, 3] >= 0.12], 0.03, 25)):
        if not _mv(arm, S, sp, st): return {"ok": False, "why": "fault (holding)"}
    if not _mv(arm, [down(*spot, z, Ys) for z in np.linspace(0.12, z_low, 5)], 0.005, 3): return {"ok": False, "why": "fault low (holding)"}
    Tq = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); log("contact tcp", Tq[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    _mv(arm, [down(*spot, z, Ys) for z in np.linspace(Tq[2, 3], 0.25, 4)], 0.03)
    return {"ok": True, "tcp": Tq[:3, 3].round(4).tolist()}


def post_fit(xy, arm=1, r=0.05):
    """Hover top-down over a STANDING table_post near xy and fit it: returns {'col': (centre, dims, angle) of the
    0.098–0.108 slice (plate-down column top 0.104), 'top': same for >0.11 (tenon, or a tenon-down post's plate
    0.104–0.116), 'zmax'}."""
    import cv2
    hover(arm, xy)
    P = np.array(cloud("wrist%d" % arm)).reshape(-1, 3)
    m = np.linalg.norm(P[:, :2] - np.array(xy), axis=1) < r
    out = {"zmax": round(float(P[m & (P[:, 2] < 0.2), 2].max()), 4) if m.any() else None}
    for nm, lo, hi in (("col", 0.098, 0.108), ("top", 0.11, 0.125)):
        Q = P[m & (P[:, 2] > lo) & (P[:, 2] < hi)]
        if len(Q) > 30:
            (cx, cy), (w, h), a = cv2.minAreaRect(Q[:, :2].astype(np.float32))
            out[nm] = ((round(cx, 4), round(cy, 4)), (round(w, 3), round(h, 3)), round(a, 1))
    return out


def plane_fit(xy, half=(0.1, 0.13), zb=(0.0, 1.0), cam="ext_top", tol=0.003):
    """Robust plane z = a x + b y + c through ext-cam points in an xy box/z band (board faces in hand or on posts).
    Returns (a, b, c), inlier count; board normal = (-a, -b, 1)/|.|."""
    P, _ = ext_cloud(cam); m = (np.abs(P[:, 0] - xy[0]) < half[0]) & (np.abs(P[:, 1] - xy[1]) < half[1]) & (P[:, 2] > zb[0]) & (P[:, 2] < zb[1])
    Q = P[m]; A = np.c_[Q[:, :2], np.ones(len(Q))]; c, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None); k = np.ones(len(Q), bool)
    for _ in range(4):
        k = np.abs(Q[:, 2] - A @ c) < tol; c, *_ = np.linalg.lstsq(A[k], Q[k, 2], rcond=None)
    return c, int(k.sum())

def frame_of(o, n, u_hint):
    """4x4 object frame: origin o, z = n (normalised), x = u_hint projected ⟂ n, y = z × x."""
    n = np.asarray(n, float) / np.linalg.norm(n); u = np.asarray(u_hint, float); u = u - (u @ n) * n; u /= np.linalg.norm(u)
    B = np.eye(4); B[:3, 0] = u; B[:3, 1] = np.cross(n, u); B[:3, 2] = n; B[:3, 3] = o; return B

def retarget(arm, B_now, B_goal):
    """TCP pose that puts a rigidly held object (measured pose B_now) at B_goal: B_goal @ inv(B_now) @ T_tcp.
    Measure B_now in hand (plane_fit + feature centres) — grasp droop of a few degrees is thereby cancelled."""
    T = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); return np.asarray(B_goal) @ np.linalg.inv(B_now) @ T


def _chest_pt(c, ax, du, dv):
    u = np.array([np.cos(ax), np.sin(ax)]); v = np.array([-u[1], u[0]]); return np.asarray(c, float) + du * u + dv * v

def _chest_line(pts_z, yaw, speed=0.02, stop=30, hz=0.30):
    """arm2 closed hand: jump over the first point at hz, then one planned chain through [(x,y,z)...]."""
    grip(2, 0.0, 20); time.sleep(1)
    D = [np.array(down(x, y, z, yaw)) for x, y, z in pts_z]; H = np.array(down(pts_z[0][0], pts_z[0][1], min(hz, pts_z[0][2] + 0.08), yaw))
    if plan_chain(2, D) is None: print("chest: no push chain"); return False
    if not (jump_to(2, H).get("ok") and _mv(2, [H, D[0]], 0.03)) and not jump_to(2, D[0]).get("ok"):
        ch = plan_chain(2, D)  # near arm2's base jump_to can fail where a planned chain + transit works
        if ch is None or not transit(2, ch[0]).get("ok"): print("chest: no route to the push start"); return False
    if _mv(2, D, speed, stop=stop): return True
    # the branch we arrived on can dead-end mid-line ('no chain'): re-enter on any branch that passes
    ch = plan_chain(2, D)
    if ch is None or not transit(2, ch[0]).get("ok"): print("chest: no re-entry"); return False
    r = f.move(path=[list(map(float, q)) for q in ch], speed=speed, stop_force=stop)
    if f.state().get("fault"): f.recover(); return False
    return not r.get("refused")

def _chest_pinch(c, ax):
    """arm2 opens to 0.03 and straddles the closed lid's handle at TCP 0.107 (yaw ax±90°); returns the move result."""
    h = _chest_pt(c, ax, -0.002, 0.055)
    for yh, hz in ((ax + np.pi / 2, None), (ax - np.pi / 2, None), (ax + np.pi / 2, 0.25), (ax - np.pi / 2, 0.25)):
        # either closing sense, lower tops: the handle ≈0.23 m from arm2's base has chains only from 0.25
        r = grasp_at(2, h[0], h[1], 0.107, yh, width=0.03, lift=False, clear=None, hz=hz)  # the fingers straddle the handle just above the lid surface
        if r.get("ok") or r.get("stage") != "plan": break
    if r.get("stage") == "plan":  # handle ≲0.24 m from arm2's base (hand ~1.5 cm from its own link1): no vertical_path, but
        # plan_chain (any branch) from 0.25 exists; transit/jump to its top and follow it (as tilt_relocate does)
        for yh in (ax + np.pi / 2, ax - np.pi / 2):
            for tl in (0.0, 0.2, 0.4, -0.2, -0.4):
                P = [tilt_pose(h[0], h[1], z, yh, tl) for z in np.linspace(0.25, 0.107, 6)]
                ch = plan_chain(2, P)
                if ch is None: continue
                grip(2, 0.03)
                if not (transit(2, ch[0]).get("ok") or jump_to(2, P[0], zmin=0.15).get("ok")): continue
                q0 = np.array(f.state()["q14"]); ch = plan_chain(2, P, q=q0, starts=[q0])
                if ch is None: continue
                r = f.move(path=[q0.tolist()] + _splice(2, ch)[1:], speed=0.05, stop_force=15)
                if f.state()["fault"]: f.recover(); r = {"ok": False}
                if r.get("ok"): break
            if r.get("ok"): break
    return r

def chest_open(c=(0.450, 0.530), ax=0.0, push_z=0.18, push_v0=0.10, arc_deg=0):
    """Open the hinged chest lid with arm2 (verified at (0.45,0.53), ax 0 and, by the same chest-frame offsets, at the
    seed pose). Chest frame: u = long axis (ax), v = left normal; hinge on the −v long edge. Handle pinch at
    (0,+0.055) TCP 0.107 yaw ax+90° 30 N → lift to 0.20 (lid ≈50°) → open → closed hand pushes at z 0.18 from
    v +0.09 to −0.08 → lid ≈vertical. Then park."""
    r = _chest_pinch(c, ax)
    if not r.get("ok"): return {"ok": False, "stage": "pinch", "r": r}
    grip(2, 0.0, 30); time.sleep(1); T = np.array(f.state()["tips"]["2"]); S = []
    if arc_deg:  # swing the handle on its circle about the hinge (v −0.079, z ≈0.10, R ≈0.134) to arc_deg, so the free
        # edge ends near v 0 and the push can start where arm2 still reaches (a chest ≲0.25 m from arm2's base)
        hv = np.array([-np.sin(ax), np.cos(ax)]); v_h = (T[:2, 3] - np.asarray(c)) @ hv; R = v_h + 0.079
        for th in np.radians(np.linspace(0, arc_deg, 8)):
            M = T.copy(); M[:2, 3] = T[:2, 3] + (R * np.cos(th) - R) * hv; M[2, 3] = T[2, 3] + R * np.sin(th); S.append(M)
        push_v0 = min(push_v0, -0.079 + 0.158 * np.cos(np.radians(arc_deg)) + 0.05)
    else:
        for z in np.linspace(T[2, 3], 0.20, 6): M = T.copy(); M[2, 3] = z; S.append(M)
    _mv(2, S, 0.02); grip(2, 0.03); time.sleep(1); _lift(2, 0.30 if arc_deg else 0.26)
    # the push must START beyond the half-open lid's free edge (v ≈ +0.05..0.07 at ≈50°); starting on top of it presses
    # the lid shut again (seen twice). Variants: the first with a chain wins (near arm2's base only yaw ax+π reached v 0.10).
    for du, v0, z, yo in ((0.035, push_v0, push_z, 0.0), (0.035, push_v0, push_z, np.pi), (-0.06, push_v0, push_z - 0.02, 0.0)):
        L = [(*_chest_pt(c, ax, du, dv), z) for dv in np.linspace(v0, -0.08, 8)]
        if plan_chain(2, [np.array(down(x, y, zz, ax + yo)) for x, y, zz in L]) is not None: break
    ok = _chest_line(L, ax + yo)
    _lift(2, 0.30); park(2); return {"ok": ok}

def chest_close(c=(0.450, 0.530), ax=0.0):
    """Close the (upright) lid with arm2: closed hand pushes it at z 0.16 from v −0.23 to −0.025 (it falls back to
    ≈44°), then presses at (0.015,0.017) from 0.28 down to TCP 0.112 (shut, ~0 N). Then park."""
    ok = _chest_line([(*_chest_pt(c, ax, 0.03, dv), 0.16) for dv in np.linspace(-0.23, -0.025, 8)], ax)
    _lift(2, 0.28); p = _chest_pt(c, ax, 0.015, 0.017)
    P = [np.array(down(p[0], p[1], z, ax)) for z in np.linspace(0.28, 0.112, 8)]
    ok = ok and bool(jump_to(2, P[0]).get("ok")) and _mv(2, P, 0.02, stop=25)
    _lift(2, 0.30); park(2); return {"ok": ok}


def top_of(xy, r=0.05, band=0.012, pts=None, zmax=None, thin=0.0):
    """Shape-agnostic top face near xy (ext cloud; park arms first): ztop = 98th-pct z within r, then top_rect of
    [ztop-band, ztop+0.01]. Returns top_rect dict + 'ztop', 'narrow' (short side), 'close_yaw' (down() yaw whose
    closing axis runs across the short side). thin (m, 0.015 = 3-cell kernel): erase features thinner than that (wall faces
    seen by a wrist cam) before the rectangle fit; 0.02 also erased stud knobs (ztop 8 mm low)."""
    P = ext_scene()[0] if pts is None else pts
    if zmax is not None: P = P[P[:, 2] < zmax]  # e.g. an object inside a box: ignore the walls
    m = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r
    if m.sum() < 20: return None
    if thin:  # drop thin tall features (box walls seen by a wrist cam): grey opening of the 5 mm max-height map, keep points under it
        import cv2
        Q = P[m]; ij = np.floor((Q[:, :2] - Q[:, :2].min(0)) / 0.005).astype(int)
        G = np.full(ij.max(0) + 1, -0.05, np.float32); np.maximum.at(G, (ij[:, 0], ij[:, 1]), Q[:, 2].astype(np.float32))
        k = max(3, int(round(thin / 0.005))); O = cv2.morphologyEx(G, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        P = Q[Q[:, 2] <= O[ij[:, 0], ij[:, 1]] + 0.003]; m = np.ones(len(P), bool)
        if len(P) < 20: return None
    zt = float(np.percentile(P[m][:, 2], 98))
    t = top_rect(xy, zt - band, min(zt + 0.01, zmax or 9), r, P)
    if t is None: return None
    d0, d1 = t["dims"]; t["ztop"] = round(zt, 4); t["narrow"] = min(d0, d1)
    t["close_yaw"] = t["yaw"] if d0 <= d1 else t["yaw"] + np.pi / 2  # down(Y) closes along direction Y
    return t



def _yaw_cands(t, zg, w0, gyaw=None, P=None):
    """Grasp yaws for a top_of result: across the short side (both signs; near-square tops, ratio>0.75, also ±π/2), filtered to
    close along gyaw (mod π, nearest gyaw first), then filtered by finger_clear (≤3 cloud points in the finger volumes; a
    closing axis pointing at a neighbour 5.6 cm away hit it → reflex). [] → the callers return stage 'reach'."""
    y0 = t["close_yaw"]; d0, d1 = sorted(t["dims"])
    ys = [y0, y0 - np.pi] + ([y0 - np.pi / 2, y0 + np.pi / 2] if d0 / d1 > 0.75 and d1 + 0.02 < 0.08 else [])  # ext reads a 3 cm square top as 0.024×0.030
    if gyaw is not None:
        ys = sorted([y for y in ys if abs(np.angle(np.exp(2j * (y - gyaw)))) < 0.8], key=lambda y: abs(np.angle(np.exp(1j * (y - gyaw)))))
    if P is not None and len(ys) > 1:
        near = P[np.hypot(P[:, 0] - t["c"][0], P[:, 1] - t["c"][1]) < 0.15]
        cl = {y: finger_clear(near, t["c"][0], t["c"][1], zg, y, w0, inner=d1 / 2 + 0.003) for y in ys}
        ys = [y for y in ys if cl[y] <= 3]  # keeps the gyaw/short-side order; [] = every yaw would hit a neighbour
    return ys

def move_top(arm, sxy, dxy, dtop, depth=0.016, h=None, r=0.05, dyaw=None, wmin=0.01, park_after=True, zmax=None, gyaw=None, pts=None, thin=0.0):
    """Generic pick-and-place of the topmost thing near sxy (no names/colours): top_of → grasp across its short side at
    ztop-depth → lift to 0.30 → place_contact at dxy onto a support whose top is dtop. h = object height below its top
    (default ztop+0.008, i.e. it stands on the table); contact TCP = dtop + h - depth. dyaw = final closing yaw
    (default: the grasp yaw; π-symmetric alternative tried). Keeps holding if no force stop at the place.
    arm=None: the first arm with a vertical grasp chain at the source AND a place chain at the dest (else stage 'reach';
    hop through a spot both reach, e.g. (0.52,0.30) or (0.40,0.35)). Near-square tops (ratio>0.75) also try yaw±π/2; yaws whose fingers would hit neighbours are dropped (_yaw_cands).
    zmax: ignore points above (walls of a box). gyaw: only grasp yaws closing along gyaw (mod π), nearest to gyaw first
    (at down(yaw 0) the wrist camera is on the −y side; at the chest use ax+π so it stays away from the upright lid on −v)."""
    t = top_of(sxy, r, zmax=zmax, pts=pts, thin=thin)  # pts: e.g. a wrist cloud where the ext cams are occluded
    if t is None: return {"ok": False, "stage": "measure"}
    zt = t["ztop"]; h = zt + 0.008 if h is None else h; y0 = t["close_yaw"]; zg = zt - depth; zc = dtop + h - depth
    d0, d1 = sorted(t["dims"]); w0 = min(0.08, d0 + 0.025)
    ys = _yaw_cands(t, zg, w0, gyaw, pts if pts is not None else ext_scene()[0])
    pick = None
    for a in ((arm,) if arm else (1, 2)):
        for hs in (0.30, 0.22):  # far reaches (arm2 at r≈0.75) have a vertical chain only from a 0.22 hover
            yy = [y for y in ys if vertical_path(a, t["c"][0], t["c"][1], zg, hs, y) is not None]
            if yy: break
        if yy and (arm or vertical_path(a, dxy[0], dxy[1], zc + 0.03, 0.30, y0 if dyaw is None else dyaw) is not None):
            pick = (a, yy[0]); break
    if pick is None: return {"ok": False, "stage": "reach", "top": t}
    arm, yg = pick
    g = grasp_at(arm, t["c"][0], t["c"][1], zg, yg, width=w0, lift=False, **({"hz": hs} if hs != 0.30 else {}))
    w = f.state()["hands"][str(arm)]["width_m"]
    if not g.get("ok") or w < wmin: grip(arm, w0); return {"ok": False, "stage": "grasp", "g": str(g)[:200], "width": w, "top": t}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = hs
    if not jline(arm, T, n=6, speed=0.06).get("ok"): return {"ok": False, "stage": "lift", "width": w, "top": t}
    yd = yg if dyaw is None else dyaw
    p = place_contact(arm, dxy[0], dxy[1], zc, yd, over=0.012, hover=0.30, speed=0.03, stop_force=5, alt_yaws=(yd + np.pi, yd - np.pi))
    if p.get("ok") and park_after: park(arm)
    return dict(p, arm=arm, width=w, top=t)


def chest_store(sxy, h=None, arm=None, c=(0.450, 0.530), ax=0.0):
    """Put the topmost object near sxy into the chest (verified with a stud): chest_open → move_top onto the chest floor
    (−0.002) at c+0.01·v, closing along the chest's long axis (ax+π; across the short side a finger hits the wall) → chest_close.
    The object must be reachable by the chosen arm (arm2 cannot go low at (0.48,0.20): hop with move_top(1, …) first)."""
    if not chest_open(c, ax): return {"ok": False, "stage": "open"}
    park(1)
    d = _chest_pt(c, ax, 0.0, 0.01)
    m = move_top(arm or 2, sxy, d[:2], -0.002, h=h, dyaw=ax + np.pi)  # 'reach' if arm2 has no chain at sxy
    park(2)
    return dict(m, closed=bool(chest_close(c, ax)))


def chest_fetch(dxy, dtop=-0.008, h=None, c=(0.450, 0.530), ax=0.0, zmax=0.06):
    """Take the object lying in the chest out (arm2) and place it at dxy on a support of top dtop; the chest is closed after.
    The upright lid hides the chest's −v half from the ext cams, so measure with arm2's wrist cloud from a 0.30 hover;
    zmax (< the 0.10 wall top) drops walls/lid. Grasp closes along the long axis at yaw ax+π (wrist camera away from the lid:
    at yaw ax it hit the lid → reflex)."""
    if not chest_open(c, ax): return {"ok": False, "stage": "open"}
    park(1)
    s = _chest_pt(c, ax, 0.0, 0.0)
    # view from yaw ax, offset +1 cm v: at yaw ax+π the fingers hid the −v half of a stud lying against the hinge wall
    s = _chest_pt(c, ax, 0.0, 0.01)
    if not jump_to(2, down(s[0], s[1], 0.30, ax)).get("ok"): park(2); chest_close(c, ax); return {"ok": False, "stage": "hover"}
    P = cloud("wrist2")[0]
    t = top_of(s[:2], r=0.10, zmax=zmax, pts=P, thin=0.015)
    if t is None: park(2); chest_close(c, ax); return {"ok": False, "stage": "empty?"}
    m = move_top(2, t["c"], dxy, dtop, h=h, r=0.05, zmax=zmax, gyaw=ax + np.pi, pts=P, thin=0.015)
    if m.get("stage") in ("grasp", "lift") and f.state()["fault"]:  # get out of the chest before closing
        f.recover(); T = np.array(f.state()["tips"]["2"]); T[2, 3] = 0.30; line(2, T, n=6, speed=0.05)
    park(2)
    return dict(m, closed=bool(chest_close(c, ax)))


def insert_top(arm, sxy, hole, hole_top, hole_floor, h, depth=0.016, r=0.025, gyaw=None, rmax=0.004, pts=None, force=40, zmax=None, hole_close=None, dyaws=(0.0,), long_grasp=False):
    """Generic peg-in-hole: grasp the topmost thing near sxy (top_of; across its short side at ztop-depth), carry it at
    0.20 over hole=(x,y), spiral peg_search from 5 mm above the rim contact, then seat it (stop 6) at
    TCP = hole_floor + h - depth, open, lift, park. h = object length (its bottom = TCP - (h - depth) while held).
    hole_close: the down() yaw needed at the hole (closing axis across the hole's short side, = hole long_axis + π/2);
    None keeps the grasp yaw (hole assumed aligned with the peg). long_grasp: close across the LONG side (a bar hole whose short
    side points at a neighbour peg: the fingers, 4 cm beyond each pad, landed on that peg's top and the search 'hit the rim' everywhere)."""
    t = top_of(sxy, r, pts=pts, zmax=zmax)  # wrist cloud + zmax: the hovering fingers read z≈0.35
    if t is None: return {"ok": False, "stage": "measure"}
    zt = t["ztop"]; y0 = t["close_yaw"]; d0, d1 = sorted(t["dims"]); w0 = min(0.08, (d1 if long_grasp else d0) + 0.025); L = h - depth
    ys = [y0 + np.pi / 2, y0 - np.pi / 2] if long_grasp else _yaw_cands(t, zt - depth, w0, gyaw, pts if pts is not None else ext_scene()[0])
    PH = ext_scene()[0]; PH = PH[np.hypot(PH[:, 0] - hole[0], PH[:, 1] - hole[1]) < 0.12]
    def yh(y):  # hole yaw for grasp yaw y: nearest equivalent (mod π) of hole_close, the peg turns with the hand
        return y if hole_close is None else y + (hole_close - y + np.pi / 2) % np.pi - np.pi / 2
    cand = []
    for y in ys:
        if vertical_path(arm, t["c"][0], t["c"][1], zt - depth, 0.30, y) is None: continue
        for Y in ([yh(y)] if hole_close is None else [yh(y), yh(y) + np.pi, yh(y) - np.pi]):
            if finger_clear(PH, hole[0], hole[1], hole_top + L, Y, min(0.08, w0)) > 3: continue  # a finger on the NEIGHBOUR peg (row of holes) read as a rim contact
            if vertical_path(arm, hole[0], hole[1], hole_top + L + 0.005, 0.25, Y) is not None: cand.append((y, Y)); break
    if not cand: return {"ok": False, "stage": "reach", "top": t}
    ys = [cand[0][0]]; YH = cand[0][1]
    g = grasp_at(arm, t["c"][0], t["c"][1], zt - depth, ys[0], width=w0, lift=False)
    w = f.state()["hands"][str(arm)]["width_m"]
    if not g.get("ok") or w < 0.01: grip(arm, w0); return {"ok": False, "stage": "grasp", "g": str(g)[:200], "width": w}
    grip(arm, 0.0, force)  # 20 N let peg_bar pivot about the pad axis on the rim and wedge 45° in its hole
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = 0.20
    if not line(arm, T, n=6, speed=0.05).get("ok"): return {"ok": False, "stage": "lift", "width": w}
    if not line(arm, down(hole[0], hole[1], 0.20, YH), n=8, speed=0.05).get("ok"): return {"ok": False, "stage": "carry", "width": w}
    zh = hole_top + L + 0.005
    if not line(arm, down(hole[0], hole[1], zh + 0.02, YH), n=4, speed=0.04).get("ok"): return {"ok": False, "stage": "over", "width": w}
    for dy_ in dyaws:  # yaw dither: a bar peg with ~1 mm clearance needs its yaw within ~1.5°
        s = peg_search(arm, hole[0], hole[1], zh, hole_top + L - 0.02, yaw=YH + dy_, rmax=rmax, z_rim=hole_top + L)
        if s.get("ok"): YH += dy_; break
    if not s.get("ok"): line(arm, down(hole[0], hole[1], 0.20, YH), n=4, speed=0.04); return {"ok": False, "stage": "search", "s": s, "width": w}
    x, y = hole[0] + s["dx"], hole[1] + s["dy"]
    line(arm, down(x, y, hole_floor + L - 0.004, YH), n=4, speed=0.01, stop_force=6)
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    grip(arm, w0); line(arm, down(x, y, 0.20, YH), n=5, speed=0.05); park(arm)
    tt = top_of(hole, 0.025)  # a square peg jammed 2 cm above its seat (stop 6) and dropped in when released
    zt2 = tt["ztop"] if tt else None
    return {"ok": True, "z": z, "top_after": zt2, "seated": zt2 is not None and abs(zt2 - (hole_floor + h)) < 0.004,
            "dxy": (s["dx"], s["dy"]), "width": w, "top": t}


def hole_wrist(arm, xy, rim_z=0.040, r=0.045, hover=0.30, P=None):
    """Hole centre from a wrist cloud (±1 mm; ext and floor fits were 4–7 mm off). Hovers yaw 0 with the camera above xy
    (TCP y + 0.039), keeps rim points |z − rim_z| < 8 mm as a barrier on a 1 mm grid, flood-fills the low cells from the one
    nearest xy, and fits a min-area rect → dict(c, dims, yaw (cv2 rect angle, ambiguous), long_axis (PCA, rad mod π), n). Pass P (wrist cloud points) to skip the hover. Parks after."""
    import cv2
    if P is None:
        if not jump_to(arm, down(xy[0], xy[1] + 0.039, hover, 0.0)).get("ok"): return None
        P = cloud(f"wrist{arm}")[0]; park(arm)
    P = P[np.isfinite(P).all(1)]; P = P[np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r]
    g = 0.001; n = int(2 * r / g) + 1; x0, y0 = xy[0] - r, xy[1] - r
    ix = np.clip(((P[:, 0] - x0) / g).astype(int), 0, n - 1); iy = np.clip(((P[:, 1] - y0) / g).astype(int), 0, n - 1)
    rim = np.zeros((n, n), np.uint8); low = np.zeros((n, n), np.uint8)
    m = np.abs(P[:, 2] - rim_z) < 0.008; rim[iy[m], ix[m]] = 1
    m = P[:, 2] < rim_z - 0.015; low[iy[m], ix[m]] = 1
    rim = cv2.dilate(rim, np.ones((3, 3), np.uint8)); low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) * (1 - rim)
    k, lab = cv2.connectedComponents(low)
    ys, xs = np.nonzero(lab)
    if len(xs) == 0: return None
    d = np.hypot(xs - (xy[0] - x0) / g, ys - (xy[1] - y0) / g); L = lab[ys[np.argmin(d)], xs[np.argmin(d)]]
    yy, xx = np.nonzero(lab == L); pts = np.c_[x0 + (xx + 0.5) * g, y0 + (yy + 0.5) * g].astype(np.float32)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    ev, V = np.linalg.eigh(np.cov((pts - pts.mean(0)).T)); lax = float(np.arctan2(V[1, 1], V[0, 1]) % np.pi)
    return {"c": (round(float(cx), 4), round(float(cy), 4)), "dims": (round(w + g, 4), round(h + g, 4)), "yaw": np.deg2rad(a),
            "long_axis": round(lax, 3), "n": len(pts)}


def insert_wrist(arm, sxy, hole_xy, hole_top=0.040, hole_floor=0.0, h=0.08, depth=0.035, r=0.035):
    """Peg-in-hole with wrist measurements only (4/4 first try, no spiral): hole_wrist(hole_xy) for the hole centre, a
    wrist hover over the standing peg for its top (ext was 2 cm off beside the chest), then insert_top with a DEEP grasp
    (depth 0.035: shallow 0.016 pinches let square/bar pegs pivot about the pad axis on the rim and jam)."""
    hw = hole_wrist(arm, hole_xy, rim_z=hole_top)
    if hw is None: return {"ok": False, "stage": "hole"}
    if not jump_to(arm, down(sxy[0], sxy[1] + 0.039, 0.30, 0.0)).get("ok"): return {"ok": False, "stage": "peg view"}
    P = cloud(f"wrist{arm}")[0]; P = P[np.isfinite(P).all(1)]; park(arm)
    out = insert_top(arm, sxy, hw["c"], hole_top, hole_floor, h, depth=depth, r=r, pts=P, zmax=0.2)
    out["hole"] = hw; return out


ASSEMBLY_GOALS = {  # name: (xy, r, ring-inner r or None, expected 98th-pct z) from the ext cloud, all goals met
    "peg_round": ((0.787, 0.6635), 0.012, None, 0.080), "peg_square": ((0.8451, 0.6629), 0.012, None, 0.080),
    "peg_bar": ((0.7295, 0.6647), 0.012, None, 0.080), "rings_on_pole": ((0.7266, 0.3107), 0.035, 0.02, 0.073),
    "studs_3_on_table": ((0.242, 0.299), 0.015, None, 0.240), "bench_plank": ((0.02, 0.465), 0.05, None, 0.160),
    "chest_closed": ((0.45, 0.53), 0.05, None, 0.101), "table_top": ((0.19, 0.19), 0.03, None, 0.132)}  # clear of the stud stack

def assembly_status(tol=0.006, P=None):
    """Assembly-set goal check from the ext cams (park both arms first): {name: (ok, z_now, z_goal)}.
    A hole goal reading ≈0.040 = empty hole; if the board moved, re-measure with hole_wrist and update ASSEMBLY_GOALS."""
    P = ext_scene()[0] if P is None else P; out = {}
    for k, (xy, r, lo, zg) in ASSEMBLY_GOALS.items():
        d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]); m = (d < r) & (P[:, 2] < 0.4)
        if lo: m &= d > lo
        pc = 90 if k.startswith("studs") else 98  # studs: the body top; a 1 cm xy shift puts a few knob points (+8 mm) in the circle
        z = float(np.percentile(P[m, 2], pc)) if m.sum() > 5 else None
        out[k] = (z is not None and abs(z - zg) < tol, None if z is None else round(z, 4), zg)
    # a plank riding on an end's pegs is tilted ~7° about its long axis yet reads 0.165 (inside tol): check the slope too
    m = (np.abs(P[:, 0] - 0.02) < 0.14) & (np.abs(P[:, 1] - 0.463) < 0.022) & (P[:, 2] > 0.15) & (P[:, 2] < 0.175)
    if m.sum() > 50:
        s = np.linalg.lstsq(np.c_[P[m, :2], np.ones(m.sum())], P[m, 2], rcond=None)[0]
        deg = round(float(np.degrees(np.arctan(np.hypot(*s[:2])))), 1)
        ok, z, zg = out["bench_plank"]; out["bench_plank"] = (ok and deg < 2.5, z, zg, f"slope {deg}°")
    return out


PEGS = {"peg_round": ("blue", 0.030), "peg_square": ("red", 0.030), "peg_bar": ("green", 0.044)}  # colour, top long side

def peg_find(name, zmin=0.012, zmax=0.1):
    """Ext colour search for a peg NOT in its hole: colour points in zmin<z<zmax, away from its hole (3 cm), the pole
    (8 cm: rings share the colours), the chest and the arm bases, ≥15 points, grouped on a 1 cm grid → the biggest blob {xy, ztop, n} or None.
    A standing peg reads ztop ≈0.072, a lying one ≈0.022 (zmin 0.012 keeps it; 0.03 missed it)."""
    import cv2
    col, _ = PEGS[name]; Q = ext_col(col, zmin=zmin, zmax=zmax)
    keep = np.hypot(Q[:, 0] - ASSEMBLY_GOALS[name][0][0], Q[:, 1] - ASSEMBLY_GOALS[name][0][1]) > 0.03
    keep &= np.hypot(Q[:, 0] - ASSEMBLY_GOALS["rings_on_pole"][0][0], Q[:, 1] - ASSEMBLY_GOALS["rings_on_pole"][0][1]) > 0.08
    for b in ((-0.05, 0.0), (0.75, 0.0)): keep &= np.hypot(Q[:, 0] - b[0], Q[:, 1] - b[1]) > 0.15
    keep &= ~((np.abs(Q[:, 0] - 0.45) < 0.125) & (np.abs(Q[:, 1] - 0.53) < 0.09))  # the chest (red lid)
    keep &= ~((Q[:, 0] > -0.13) & (Q[:, 0] < 0.17) & (np.abs(Q[:, 1] - 0.465) < 0.06))  # under the bench (stud_red)
    Q = Q[keep]
    if len(Q) < 10: return None
    ij = np.floor(Q[:, :2] / 0.01).astype(int); o = ij.min(0); ij -= o
    G = np.zeros(ij.max(0) + 1, np.uint8); G[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.dilate(G, np.ones((3, 3), np.uint8)))
    L = lab[ij[:, 0], ij[:, 1]]; best = np.bincount(L).argmax(); B = Q[L == best]
    if len(B) < 15: return None
    return {"xy": tuple(np.round((np.percentile(B[:, :2], 2, 0) + np.percentile(B[:, :2], 98, 0)) / 2, 4)),
            "ztop": round(float(np.percentile(B[:, 2], 98)), 4), "n": len(B)}

def pegs_repair():
    """Put every loose peg back (lying ones stood up first with stand_up_lying) (assembly_status → peg_find → insert_wrist, arm2). Returns per-peg results."""
    st = assembly_status(); out = {}
    for k in PEGS:
        if st[k][0]: out[k] = "ok"; continue
        p = peg_find(k)
        if p is None: out[k] = "not found"; continue
        g = ASSEMBLY_GOALS[k][0]
        if p["ztop"] > 0.075 and np.hypot(p["xy"][0] - g[0], p["xy"][1] - g[1]) < 0.07:  # seated but off the goal: the BOARD moved
            out[k] = {"stage": "board_moved", "p": p}; continue
        park(1); park(2)
        if p["ztop"] < 0.06:  # lying: stand it up at the free spot, then find it again
            su = stand_up_lying(2, p["xy"])
            p = peg_find(k) if su.get("ok") else None
            if p is None or p["ztop"] < 0.06: out[k] = {"stage": "stand_up", "su": str(su)[:300], "p": p}; continue
        r = insert_wrist(2, p["xy"], ASSEMBLY_GOALS[k][0])
        out[k] = {kk: r.get(kk) for kk in ("ok", "stage", "seated", "top_after")}
    return out


def lying_cyl(P, xy, r=0.07, band=0.004, zcap=0.06):
    """Lying cylinder/bar from a WRIST cloud: ridge = points within `band` of the top (98th pct z of points within 2 cm
    of the hint xy, which must lie on the object), the 2 mm connected blob nearest xy (drops wall faces of neighbours), PCA → axis. Returns
    dict(c, ang (axis angle), ends (2 xy), top, len). Grasp on the axis line: pads 1.5 cm from an end, yaw = ang ± π/2."""
    import cv2
    P = P[(np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r) & (P[:, 2] < zcap)]
    near = P[np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < 0.02]  # the top from the hint's neighbourhood only (walls nearby)
    zt = float(np.percentile((near if len(near) > 20 else P)[:, 2], 98)); Q = P[np.abs(P[:, 2] - zt) < band]
    g = 0.002; o = Q[:, :2].min(0); ij = ((Q[:, :2] - o) / g).astype(int)
    G = np.zeros(ij.max(0) + 1, np.uint8); G[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.dilate(G, np.ones((3, 3), np.uint8)))
    L = lab[ij[:, 0], ij[:, 1]]; cand = [k for k in range(1, n) if (L == k).sum() >= 20]
    if not cand: return None
    k = min(cand, key=lambda k: np.linalg.norm(Q[L == k, :2].mean(0) - np.array(xy[:2]))); R = Q[L == k]
    c = R[:, :2].mean(0); a = np.linalg.svd(R[:, :2] - c)[2][0]; pr = (R[:, :2] - c) @ a
    lo, hi = np.percentile(pr, 1), np.percentile(pr, 99); c = c + a * (lo + hi) / 2
    return {"c": tuple(np.round(c, 4)), "ang": float(np.arctan2(a[1], a[0])), "top": round(zt, 4), "len": round(float(hi - lo), 4),
            "ends": (tuple(np.round(c - a * (hi - lo) / 2, 4)), tuple(np.round(c + a * (hi - lo) / 2, 4)))}


def stand_up_lying(arm, xy, spot=(0.50, 0.40), tilt=1.45, off=0.015, width=0.07):
    """Stand a LYING peg (cylinder or bar) upright at `spot` (verified recipe for round + bar, arm2): wrist hover →
    lying_cyl axis fit → grasp `off` from the +u end (ang folded into [0,π) so the grasp yaw ang+π/2 is within π/2 of π),
    TCP max(0.008, top−0.015), 40 N, line up to 0.20, joint-7 turn to yaw π (object then hangs toward −y), then
    tilt_set_down(spot, π, tilt, z_end 0.035) → it lands on its end and stands. Lifts to 0.25 before parking."""
    if not jump_to(arm, down(xy[0], xy[1] + 0.039, 0.30, 0.0)).get("ok"): return {"ok": False, "stage": "view"}
    P = cloud(f"wrist{arm}")[0]; P = P[np.isfinite(P).all(1)]
    L = lying_cyl(P, xy)
    if L is None or L["top"] > 0.06: return {"ok": False, "stage": "fit", "fit": L}
    ang = L["ang"] % np.pi; u = np.array([np.cos(ang), np.sin(ang)]); c = np.array(L["c"])
    g = c + u * (L["len"] / 2 - off); yg = ang + np.pi / 2; zg = max(0.008, L["top"] - 0.015)
    r = grasp_at(arm, g[0], g[1], zg, yg, width=width, lift=False)
    if not r.get("ok"): return {"ok": False, "stage": "grasp", "r": str(r)[:200], "fit": L}
    grip(arm, 0.0, 40)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = 0.20
    if not line(arm, T, n=6, speed=0.05).get("ok"): return {"ok": False, "stage": "lift", "fit": L}
    d = (np.pi - yg + np.pi) % (2 * np.pi) - np.pi
    rj = yaw_j7(arm, d)
    if not rj.get("ok", True) or f.state()["fault"]: return {"ok": False, "stage": "yaw", "r": str(rj)[:200], "fit": L}
    rt = tilt_set_down(arm, spot, np.pi, tilt, z_top=0.20, z_end=0.035)
    if not rt.get("ok"): return {"ok": False, "stage": "tilt", "r": rt, "fit": L}
    if not rt.get("levelled"):  # still tilted: a park from here swept the stud tower twice; leave it for a careful exit
        return {"ok": True, "parked": False, "fit": L, "tilt": rt}
    park(arm)
    return {"ok": True, "fit": L, "grasp": (round(float(g[0]), 4), round(float(g[1]), 4), round(zg, 4), round(float(yg), 3)), "tilt": rt}

def tower_top(arm, xy, zmin=0.2, zmax=0.3, r=0.07, hover=0.42):
    """Wrist hover with the camera straight over xy (yaw 0) → min-area rect of the points in (zmin, zmax) within r:
    {c, dims, ang (rad, a face normal), top (98th pct), n}. Does NOT park."""
    import cv2
    if not jump_to(arm, down(xy[0], xy[1] + 0.039, hover, 0.0)).get("ok"): return None
    P = cloud(f"wrist{arm}")[0]; P = P[np.isfinite(P).all(1)]
    Q = P[(np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r) & (P[:, 2] > zmin) & (P[:, 2] < zmax)]
    if len(Q) < 50: return None
    zt = float(np.percentile(Q[:, 2], 98)); T = Q[Q[:, 2] > zt - 0.012]
    (cx, cy), (w, h), a = cv2.minAreaRect(T[:, :2].astype(np.float32))
    return {"c": (round(cx, 4), round(cy, 4)), "dims": (round(w, 4), round(h, 4)), "ang": float(np.radians(a)), "top": round(zt, 4), "n": len(T)}

def board_edge_grip(arm, p, a, n, s=-1, back=0.10, width=0.035, force=70):
    """Side pinch of a thin board at its edge: tool z = a (in the board plane, pointing inward), fingers along s·n (board
    normal), TCP p = mid-thickness, ~1.5 cm inside the edge. Plans approach from `back` as ONE chain, gates path_clear,
    moves in at 0.03 with stop 8, closes with `force`. Returns {ok, width, why}."""
    Ps = [side_pose(np.asarray(p) - d * np.asarray(a), a, s * np.asarray(n)) for d in np.linspace(back, 0, 6)]
    ch = plan_chain(arm, Ps)
    if ch is None: return {"ok": False, "why": "no chain"}
    fr = path_clear(*ch)
    if not fr[0]: return {"ok": False, "why": f"blocked {fr[1]}"}
    grip(arm, width)
    rj = jump_to(arm, Ps[0], near=np.array(ch[0]), zmin=min(0.15, float(Ps[0][2, 3]) - 0.03))
    if not rj.get("ok"): return {"ok": False, "why": "jump", "r": str(rj)[:300]}
    rm = f.move(path=[f.state()["q14"]] + [list(map(float, x)) for x in ch[1:]], speed=0.03, stop_force=8)
    if f.state()["fault"]: return {"ok": False, "why": "fault", "r": str(rm)[:300]}
    grip(arm, 0.0, force); w = f.state()["hands"][str(arm)]["width_m"]
    return {"ok": 0.004 < w < 0.03, "width": round(w, 4), "stopped": bool((rm.get("contact") or {}).get("stopped")),
            "tcp": np.round(np.array(f.state()["tips"][str(arm)])[:3, 3], 4).tolist()}

def _rodr(ax, ang):
    ax = np.asarray(ax, float) / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def polar_level(arm, dth, z, level_axis=None, n_now=None, k=8, speed=0.03, execute=True):
    """Held-object carry: lift to z, rotate the TCP pose about the arm's BASE z-axis by dth (rad), and optionally level
    a held plate (rotate n_now → +z gradually). One plan_chain from the current q; path_clear-gated. For edge-pinched boards."""
    T0 = np.array(f.state()["tips"][str(arm)]); q = np.array(f.state()["q14"]); b = np.r_[BASES[arm][:2], 0.0]
    Rl, ang = np.eye(3), 0.0
    if n_now is not None:
        n_now = np.asarray(n_now, float) / np.linalg.norm(n_now); ax = np.cross(n_now, [0, 0, 1]); ang = float(np.arccos(np.clip(n_now[2], -1, 1)))
    def mk(t, zz):
        c, s = np.cos(dth * t), np.sin(dth * t); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        T = T0.copy(); T[:3, :3] = Rz @ (_rodr(ax, ang * t) if ang > 1e-4 else np.eye(3)) @ T0[:3, :3]
        T[:3, 3] = b + Rz @ (T0[:3, 3] - b); T[2, 3] = zz; return T
    P = [T0, mk(0, z)] + [mk(t, z) for t in np.linspace(0, 1, k)[1:]]
    ch = plan_chain(arm, P, q=q, starts=[q])
    if ch is None: return {"ok": False, "why": "no chain"}
    fr = path_clear(*ch)
    if not fr[0]: return {"ok": False, "why": f"blocked {fr[1]}"}
    if not execute: return {"ok": True, "plan": ch}
    r = f.move(path=[f.state()["q14"]] + [list(map(float, x)) for x in ch[1:]], speed=speed)
    return {"ok": bool(r.get("ok")), "tcp": np.round(np.array(f.state()["tips"][str(arm)])[:3, 3], 4).tolist()}

def post_nudge(arm, P, face_deg, dst, z_grip=0.085, lift=0.015, grip_n=40, gate=True, ks=(0, 1, 2, 3)):
    """Small move of a PLATE-DOWN table_post (≤ a few cm): top-down pinch across the column at z_grip (closing axis ⟂ a
    face, the yaw of the 4 face options with a vertical chain), lift `lift`, line to dst, lower (stop 3) to contact, open,
    back up. Much lighter than post_carry for fixing post-rectangle errors of 5–15 mm."""
    for k in ks:
        Y = np.radians(face_deg + 90 * k)
        S = [down(*P, z, Y) for z in np.linspace(0.25, z_grip, 5)] + [down(*P, z_grip + lift, Y), down(*dst, z_grip + lift, Y)] + \
            [down(*dst, z, Y) for z in np.linspace(z_grip + lift, z_grip - 0.01, 4)]
        ch = plan_chain(arm, S)
        if ch is not None and (not gate or path_clear(*ch[:5])[0]): break
    else: return {"ok": False, "why": "no plan"}
    grip(arm, 0.07)
    if not jump_to(arm, S[0], near=np.array(ch[0])).get("ok"): return {"ok": False, "why": "jump"}
    if not _mv(arm, S[:5], 0.03, 6): return {"ok": False, "why": "descend"}
    grip(arm, 0.0, grip_n); time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.025 < w < 0.034: grip(arm, 0.07); _lift(arm); return {"ok": False, "why": f"w {w:.3f}"}
    if not _mv(arm, S[5:7], 0.01, 25): return {"ok": False, "why": "carry (holding)"}
    _mv(arm, S[7:], 0.005, 3)
    Tq = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); grip(arm, 0.07); time.sleep(0.5); _lift(arm)
    return {"ok": True, "k": k, "contact": Tq[:3, 3].round(4).tolist()}

def board_place_plan(arm, C, u_deg, z_mid, off_v=0.1065, off_u=-0.0034, z_carry=0.30, z_hover=0.20):
    """Plan (not execute) carrying an edge-pinched board (tool z = board v inward, tool y = −n, tool x = u; TCP =
    centre − off_v·v − off_u·u) to centre C with u at u_deg, board mid-plane z_mid: polar arc at z_carry about the base,
    hover, descent to z_mid − 0.008. Returns (poses, chain) or (poses, None)."""
    th = np.radians(u_deg); u = np.array([np.cos(th), np.sin(th), 0]); v = np.array([-np.sin(th), np.cos(th), 0])
    R = np.c_[u, [0, 0, -1.0], v]; p = np.array([C[0], C[1], z_mid]) - off_v * v - off_u * u
    T0 = np.array(f.state()["tips"][str(arm)]); q = np.array(f.state()["q14"]); b = np.r_[BASES[arm], 0.0]
    r0, a0 = np.linalg.norm((T0[:3, 3] - b)[:2]), np.arctan2(*(T0[:3, 3] - b)[1::-1])
    r1, a1 = np.linalg.norm((p - b)[:2]), np.arctan2(*(p - b)[1::-1])
    y0 = np.arctan2(T0[1, 0], T0[0, 0]); dy = (th - y0 + np.pi) % (2 * np.pi) - np.pi; da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    P = [T0]; T = T0.copy(); T[2, 3] = z_carry; P.append(T)
    for t in np.linspace(0, 1, 12)[1:]:
        c, s = np.cos(dy * t), np.sin(dy * t); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        T = np.eye(4); T[:3, :3] = Rz @ T0[:3, :3]; rr = r0 + (r1 - r0) * t; aa = a0 + da * t
        T[:3, 3] = [b[0] + rr * np.cos(aa), b[1] + rr * np.sin(aa), z_carry]; P.append(T)
    for z in np.linspace(z_carry, z_hover, 3)[1:].tolist() + np.linspace(z_hover, z_mid - 0.008, 6)[1:].tolist():
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [p[0], p[1], z]; P.append(T)
    P[-9:-5] = P[-9:-5]  # (keep)
    return P, plan_chain(arm, P, q=q, starts=[q])

def board_seat_search(arm, Cn, yaw_n, Cg, yaw_g, z_seat, thr=0.008, hover=0.025, yaws=(0, 0.8, -0.8, 1.6, -1.6),
                      offs=((0, 0), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5), (1.5, 1.5), (-1.5, -1.5), (1.5, -1.5), (-1.5, 1.5), (3, 0), (-3, 0), (0, 3), (0, -3)), log=print):
    """Seat an edge-pinched board whose frames must slip over 0.03 post columns (frame inner 0.035 → ±2.5 mm!).
    Cn/yaw_n: the board centre/yaw (deg) measured in hand at the CURRENT TCP; Cg/yaw_g: goal. z_seat: TCP z when seated. hover must clear the UNSEATED rest (frames on the column tops ≈ z_seat+0.017).
    Probes yaw × xy offsets (mm): hover at z_seat+hover, lower (stop 3) to z_seat−0.006; seated when the stop is below
    z_seat+thr. Leaves the hand holding at the seated pose (or back at hover if every probe failed)."""
    T0 = np.array(f.state()["tips"][str(arm)]); Cn = np.asarray(Cn, float); Cg = np.asarray(Cg, float)
    for dyw in yaws:
        d = np.radians(yaw_g + dyw - yaw_n); c, s = np.cos(d), np.sin(d); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for ox, oy in offs:
            T = T0.copy(); T[:3, :3] = Rz @ T0[:3, :3]; T[:2, 3] = Cg + np.array([ox, oy]) / 1000 + Rz[:2, :2] @ (T0[:2, 3] - Cn)
            T[2, 3] = z_seat + hover
            if not line(arm, T, n=3, speed=0.01).get("ok"):
                log("move fail", dyw, ox, oy)
                if f.state()["fault"]: return {"ok": False, "why": "fault on move", "fault": str(f.state()["fault"])[:200]}
                continue
            T2 = T.copy(); T2[2, 3] = z_seat - 0.006; line(arm, T2, n=3, speed=0.005, stop_force=3)
            z = float(np.array(f.state()["tips"][str(arm)])[2, 3]); log("probe", dyw, ox, oy, round(z, 4))
            if f.state()["fault"]: return {"ok": False, "why": "fault", "z": z}
            if z < z_seat + thr: return {"ok": True, "yaw": dyw, "off": (ox, oy), "z": round(z, 4)}
            line(arm, T, n=2, speed=0.01)
    return {"ok": False, "why": "exhausted"}


def post_set(arm, P, face_deg, dst, dst_deg=None, z_grip=0.085, lift=0.015, grip_n=40, gate=True, ks=(0, 1, 2, 3, -1, -2)):
    """post_nudge with a yaw change: pinch the plate-down post column across a face (face_deg = its fitted angle),
    lift, carry to dst while turning so the faces end at dst_deg (mod 90), lower (stop 3), open, lift. Tries the 4
    face yaws; the turn is the smallest equivalent (|Δ| ≤ 45°). A NON-SQUARE part (bench_end wall 0.03×0.10): pass
    ks=(0, 2, -2) and face_deg = the wall NORMAL, else k=1 closes along the wall and lands the fingers on it."""
    if dst_deg is None: dst_deg = face_deg
    d = (dst_deg - face_deg + 45) % 90 - 45
    grip(arm, 0.07)
    if len(ks) < 6:  # non-square part: hover AT the face yaw (hover() picks its own yaw → the chains never start)
        if not jump_to(arm, down(*P, 0.30, np.radians(face_deg + 90 * ks[0]))).get("ok"): return {"ok": False, "why": "hover"}
    elif hover(arm, P, 0.30) is None and not jump_to(arm, down(*P, 0.30, np.radians(face_deg))).get("ok"): return {"ok": False, "why": "hover"}
    q0 = np.array(f.state()["q14"])
    for k in ks:
        Y = np.radians(face_deg + 90 * k); Y2 = Y + np.radians(d)
        S = [down(*P, z, Y) for z in np.linspace(0.25, z_grip, 5)] + [down(*P, z_grip + lift, Y)] + \
            [down(*(np.array(P) + t * (np.array(dst) - np.array(P))), z_grip + lift, Y + t * (Y2 - Y)) for t in (0.5, 1.0)] + \
            [down(*dst, z, Y2) for z in np.linspace(z_grip + lift, z_grip - 0.01, 4)]
        ch = plan_chain(arm, S, starts=[q0]) if len(ks) >= 6 else plan_chain(arm, S, q=q0)
        if ch is not None and (not gate or path_clear(*ch[:5])[0]): break
    else: return {"ok": False, "why": "no plan"}
    if len(ks) < 6 and np.abs(np.array(ch[0]) - q0).max() > 0.05 and not qline(arm, ch[0], zmin=0.2).get("ok"): return {"ok": False, "why": "qline to chain start"}
    if not _mv(arm, S[:5], 0.03, 6): return {"ok": False, "why": "descend"}
    grip(arm, 0.0, grip_n); time.sleep(0.5); w = f.state()["hands"][str(arm)]["width_m"]
    if not 0.025 < w < 0.034: grip(arm, 0.07); _lift(arm); return {"ok": False, "why": f"w {w:.3f}"}
    if not _mv(arm, S[5:8], 0.01, 25): return {"ok": False, "why": "carry (holding)"}
    _mv(arm, S[8:], 0.005, 3)
    Tq = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); grip(arm, 0.07); time.sleep(0.5); _lift(arm)
    return {"ok": True, "k": k, "turn": d, "contact": Tq[:3, 3].round(4).tolist()}


def posts_scan(arm=2, views=((0.25, 0.36), (0.25, 0.18)), hz=0.30, band=(0.098, 0.108), res=0.001, size=(0.024, 0.036)):
    """Plate-down table_post columns from top-down wrist hovers: minAreaRect of each blob in the column-top band
    (0.098–0.108). Returns [(centre xy, (w,h), angle°, cells)] merged over views (duplicates < 1 cm averaged).
    ≈1–3 mm repeatability; more reliable than post_fit near other objects."""
    import cv2
    found = []
    for v in views:
        if hover(arm, v, hz) is None: continue
        P = cloud(f"wrist{arm}")[0].reshape(-1, 3); P = P[np.isfinite(P).all(1)]
        Q = P[(P[:, 2] > band[0]) & (P[:, 2] < band[1])]
        x0, y0, N = v[0] - 0.2, v[1] - 0.2, int(0.4 / res)
        g = np.zeros((N, N), np.uint8); ij = ((Q[:, :2] - [x0, y0]) / res).astype(int); k = (ij >= 0).all(1) & (ij < N).all(1)
        g[ij[k, 1], ij[k, 0]] = 255; g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(g)
        for i in range(1, n):
            if st[i, 4] < 80: continue
            pts = np.argwhere(lab == i)[:, ::-1].astype(np.float32); (cx, cy), (w, h), a = cv2.minAreaRect(pts)
            if not (size[0] < w * res < size[1] and size[0] < h * res < size[1]): continue
            found.append((np.array([x0 + cx * res, y0 + cy * res]), (round(w * res, 3), round(h * res, 3)), (a + 45) % 90 - 45, int(st[i, 4])))
    out = []
    for c, d, a, n in found:
        for o in out:
            if np.linalg.norm(o[0] - c) < 0.01: o[0] = (o[0] + c) / 2; break
        else: out.append([c, d, a, n])
    return [(tuple(np.round(o[0], 4)), o[1], round(o[2], 1), o[3]) for o in out]


def board_pose_w2(Q, zb=None, xmin_hand=None):
    """Board (0.183×0.243, top face) pose from a top-down arm2 wrist cloud Q (N×3) of the top band: plane fit + three
    edge lines (+u edge = per-y max x, ±v edges = per-x min/max y) over points with x > xmin_hand (excludes an arm1
    hand pinching the −u edge). Assumes u ≈ +x (|yaw| < 40°). Returns 4×4 B (u,v,n, origin = mid-plane centre)."""
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]; co = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
    R = Q if xmin_hand is None else Q[Q[:, 0] > xmin_hand]
    x0, x1 = np.percentile(R[:, 0], [2, 98]); y0, y1 = np.percentile(R[:, 1], [2, 98])
    def fit(E):
        E = np.array(E)[:, :2]; c = E.mean(0); d = np.linalg.svd(E - c)[2][0]; return c, d
    E1 = [R[k][np.argmax(R[k, 0])] for y in np.arange(y0 + 0.03, y1 - 0.03, 0.005) for k in [(R[:, 1] > y) & (R[:, 1] < y + 0.005)] if k.sum() > 5]
    E2, E3 = [], []
    for x in np.arange(x0 + 0.01, x1 - 0.04, 0.005):
        k = (R[:, 0] > x) & (R[:, 0] < x + 0.005)
        if k.sum() > 5: E2.append(R[k][np.argmin(R[k, 1])]); E3.append(R[k][np.argmax(R[k, 1])])
    c1, d1 = fit(E1); c2, _ = fit(E2); c3, _ = fit(E3)
    v2 = d1 * np.sign(d1[1]); u2 = np.array([v2[1], -v2[0]])
    C = (c1 @ u2 - 0.090) * u2 + ((c2 @ v2 + c3 @ v2) / 2) * v2
    uz = co[0] * u2[0] + co[1] * u2[1]; u3 = np.r_[u2, uz]; u3 /= np.linalg.norm(u3)
    n = np.array([-co[0], -co[1], 1.0]); n /= np.linalg.norm(n); v3 = np.cross(n, u3)
    B = np.eye(4); B[:3, :3] = np.c_[u3, v3, n]; B[:3, 3] = [C[0], C[1], co @ [C[0], C[1], 1] - 0.006]
    return B


def probe_normal(arm, T, before=0.05, beyond=0.06, stop=3, speed=0.01):
    """Closed-hand touch probe along pose T's tool z: axis_in to T moved `before` back along the tool axis, then
    jac_to up to `beyond` past T with stop_force `stop`. Returns the signed contact depth along tool z relative to T
    (+ = deeper than T) or None if nothing was touched. Verified on a 34°-leaning bench plank: the wrist cloud
    read its top 1.5 cm high, the probe found it (the corrected pinch then held). Wrap in obst_except near objects."""
    z = np.asarray(T, float)[:3, 2]; grip(arm, 0.0)
    A = np.array(T, float); A[:3, 3] -= before * z
    r, _ = axis_in(arm, A, back=0.08)
    if not r.get("ok"): return None
    B = np.array(T, float); B[:3, 3] += beyond * z
    r = jac_to(arm, B, speed=speed, stop=stop); s = f.state()
    if s["fault"]: f.recover()
    if not (r.get("contact") or {}).get("stopped"): return None
    return float((np.array(s["tips"][str(arm)])[:3, 3] - np.asarray(T)[:3, 3]) @ z)


def goto(arm, T, speed=0.05, zmin=0.12):
    """Robust free-space move of one arm's TCP to pose T (a hover/carry leg, holding or not): Cartesian line → jac_to →
    gate-checked joint jump_to (sweep_ok). Returns the last result with 'via' = which one worked. Stops on a fault.
    Gate any later grip-open on r['ok'] (a failed carry line + unconditional open dropped a peg onto the peg board)."""
    r = line(arm, T, n=6, speed=speed)
    if r.get("ok"): r["via"] = "line"; return r
    if f.state()["fault"]: return r
    r = jac_to(arm, T, speed=speed)
    if r.get("ok"): r["via"] = "jac_to"; return r
    if f.state()["fault"]: return r
    r = jump_to(arm, T, zmin=zmin, speed=max(speed, 0.05)); r["via"] = "jump_to"
    return r

def tilt_set_down_jac(arm, tgt, yaw, tilt, z_top=0.22, z_end=0.005, speed=0.015, stop_force=6, go=True):
    """tilt_set_down via Cartesian jac_to legs (used when plan_chain finds no chain; worked for arm1 stud flips at
    (0.44,0.36), yaw≈π+0.2): goto level hover (tgt, 0.30) → tilt_pose(z_top) → descend to z_end with stop_force → open
    only on a force stop below z_top−0.05 → back out to z_top along the same line → level at 0.30.
    go=False: gate-check the tilt legs from ONE IK branch of the hover, without moving → {'ok', 'why'} (branch-specific:
    (0.44,0.36) fails the dry run but ran fine from a jump_to hover). tilt_set_down falls back to this when it has no chain."""
    legs = [(down(tgt[0], tgt[1], 0.30, yaw), 0.04, None), (tilt_pose(tgt[0], tgt[1], z_top, yaw, tilt), 0.03, None),
            (tilt_pose(tgt[0], tgt[1], z_end, yaw, tilt), speed, stop_force)]
    if not go:  # the hover leg is a goto (may jump); check the tilt legs from an IK of the hover
        q = ik_near(arm, legs[0][0], np.array(f.state()["q14"]))
        if q is None: return {"ok": False, "why": "no hover IK"}
        T0 = legs[0][0]; P = []
        from scipy.spatial.transform import Rotation as Rot, Slerp
        for T, _, _ in legs[1:]:
            sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T[:3, :3]]))
            for k in range(1, 13):
                M = np.eye(4); M[:3, :3] = sl(k / 12).as_matrix(); M[:3, 3] = T0[:3, 3] + (T[:3, 3] - T0[:3, 3]) * k / 12; P.append(M)
            T0 = T
        r = jac_follow(arm, P, q.tolist(), null=0.5)
        if not r["ok"]: return {"ok": False, "why": r["why"]}
        bad = [x["binding"] for x in f.check(q14s=r["path"])["results"] if not x["free"]]
        return {"ok": not bad, "why": bad[0] if bad else None}
    for i, (T, sp, st) in enumerate(legs):
        if i == 0: r = goto(arm, T)
        else:  # jac_to only runs the gate: add the OBST check (the tilted fingers sweep low beside structures)
            pl = jac_to(arm, T, n=20 if st else 12, go=False)
            if not pl.get("ok"): return {"ok": False, "why": f"leg {i}: {pl.get('why')}", "binding": pl.get("binding")}
            fr = path_clear(*list(pl["path"]))  # the path starts at the current joints
            if not fr[0]: return {"ok": False, "why": f"leg {i}: blocked {fr[1]}"}
            r = f.move(path=np.asarray(pl["path"]).tolist(), speed=sp, stop_force=st) or {"ok": True}
        if not r.get("ok"): return {"ok": False, "why": f"leg {i}: {r.get('why')}", "binding": r.get("binding")}
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3]); stopped = bool((r.get("contact") or {}).get("stopped"))
    if not stopped or z > z_top - 0.05: return {"ok": False, "why": "no contact / stop too high: look first", "z": z}
    grip(arm, 0.08)
    jac_to(arm, legs[1][0], n=10, speed=0.03)
    lv = jac_to(arm, legs[0][0], speed=0.04)
    return {"ok": True, "z_contact": z, "stopped": True, "levelled": bool(lv.get("ok")), "via": "jac"}

def stud_pose(arm, hint, col, r=0.06, hz=0.28):
    """Classify a loose stud from a wrist hover straight above hint (0.28) → {'state': 'up'|'down'|'side', 'c', 'ang',
    'dims', 'top', 'd' (side: unit knob direction in xy)}. up = knobs visible (interior points ≥4 mm above the body
    top), down = flat face with only a raised rim (hollow bottom up), side = 0.062×~0.04 footprint.
    hz = hover TCP z: keep it ≥ the stud top + 0.2 (default 0.28 is for studs on the floor)."""
    if not goto(arm, down(hint[0], hint[1], hz, 0.0)).get("ok"): return {"state": None, "why": "view"}
    R = rect_fit(arm, hint, col=col, r=r)
    if R is None: return {"state": None, "why": "no points"}
    c, ang, dims, top = R
    P, C = cloud(f"wrist{arm}"); C = np.asarray(C, float); C = C / 255 if C.max() > 1 else C
    Q = P[COLMASK[col](C) & (np.linalg.norm(P[:, :2] - c, axis=1) < 0.05) & (P[:, 2] > 0.0)]
    u = np.array([np.cos(ang), np.sin(ang)]); v = np.array([-np.sin(ang), np.cos(ang)])
    a = (Q[:, :2] - c) @ u; b = (Q[:, :2] - c) @ v
    out = {"c": c, "ang": float(ang), "dims": dims, "top": top}
    if min(dims) < 0.052:  # lying on a side: the short axis is the knob axis; knobs = the sparse end
        s = b if dims[1] < dims[0] else a; ax = v if dims[1] < dims[0] else u
        n_pos, n_neg = (s > 0.01).sum(), (s < -0.01).sum()
        return {**out, "state": "side", "d": ax if n_pos < n_neg else -ax, "long_ang": float(ang if dims[0] >= dims[1] else ang + np.pi / 2)}
    zb = np.percentile(Q[:, 2], 30); hi = Q[:, 2] > zb + 0.004
    border = np.maximum(np.abs(a), np.abs(b)) > 0.025
    fi = (hi & ~border).sum() / max(1, (~border).sum())
    return {**out, "state": "up" if fi > 0.15 else "down", "interior_high": round(float(fi), 3)}

def stud_upright(arm, hint, col, spot=(0.44, 0.36), yaw_pref=np.pi + 0.21, max_steps=4):
    """Turn a loose floor stud knobs-up with tilted set-downs at `spot` (open floor, ≥2 cm finger clearance from
    anything; the arm1 default spot/yaw family is the verified one): down → side: top-down pinch TCP 0.014, grip 40,
    tilt 1.3; side (knobs d) → up: pinch the ends at TCP 0.026 with camera side = d, tilt 1.0. Re-classifies after
    each step with stud_pose. A side stud whose flip yaw is > 0.6 rad from yaw_pref is first turned (pinched across its
    knob axis, width 0.056, re-placed lying at spot). On a failed tilt the stud may still be HELD. Returns {'ok', 'steps', 'pose'}."""
    steps = []; xy = hint
    for _ in range(max_steps + 1):
        p = stud_pose(arm, xy, col)
        if p.get("state") in (None, "up") or len(steps) == max_steps: break
        c = p["c"]
        if p["state"] == "down":
            ys = [p["ang"] + k * np.pi / 2 for k in range(4)]
            Y = min(ys, key=lambda y: abs((y - yaw_pref + np.pi) % (2 * np.pi) - np.pi)); z, tl = 0.014, 1.3
        else:
            d = p["d"]; Y, z, tl = float(np.arctan2(d[0], -d[1])), 0.026, 1.0
            dy = (yaw_pref - Y + np.pi) % (2 * np.pi) - np.pi
            if abs(dy) > 0.6:  # the tilt spot only works for yaw ≈ yaw_pref: turn the lying stud first (pinch across the knob axis)
                Yk = Y + np.pi / 2  # closing axis along d
                n = finger_clear(ext_scene()[0], c[0], c[1], 0.026, Yk, 0.056, margin=0.002, inner=0.024)
                if n > 5: steps.append({"state": "side", "why": f"turn fingers {n}"}); break
                park(arm)  # from the 0.28 view hover grasp_at's transit can 'dip'
                g = grasp_at(arm, c[0], c[1], 0.026, Yk, width=0.056, speed=0.1)
                if not g.get("ok") or not 0.03 < g.get("width", 0) < 0.05: steps.append({"state": "side", "turn_grasp": g}); break
                pc = place_contact(arm, spot[0], spot[1], 0.018, Yk + dy, over=0.02, speed=0.04, stop_force=6)
                steps.append({"state": "side", "turn": round(float(dy), 3), "place": pc.get("ok")})
                if not pc.get("ok"): break
                xy = spot; continue
        n = finger_clear(ext_scene()[0], c[0], c[1], z, Y, 0.078, margin=0.002, inner=0.034)
        if n > 5: steps.append({"state": p["state"], "why": f"fingers {n}"}); break
        park(arm)
        g = grasp_at(arm, c[0], c[1], z, Y, width=0.078, speed=0.1)
        if not g.get("ok") or not 0.05 < g.get("width", 0) < 0.07: steps.append({"state": p["state"], "grasp": g}); break
        grip(arm, 0.0, 40)
        t = tilt_set_down(arm, spot, Y, tl, z_top=0.22, z_end=0.005)
        steps.append({"state": p["state"], "yaw": round(Y, 3), "tilt": tl, "t": {k: t.get(k) for k in ("ok", "why", "z_contact", "levelled")}})
        if not t.get("ok"): break
        xy = spot
    return {"ok": p.get("state") == "up", "steps": steps, "pose": {k: p.get(k) for k in ("state", "c", "ang", "top")}}


def stud_top(arm, hint, col, hz=0.40, r=0.06):
    """Wrist view straight above a stud (hover at hz, arm parked after): body-top plane of the colour points →
    {c, ang, dims, body (body-top z, median of the low 30 %), slope_deg, down (xy unit vector of the low side)}.
    A seated stud reads slope ≤~1°; one resting on the lower stud's knobs reads 5–9° and is ~1 cm off-centre."""
    goto(arm, down(hint[0], hint[1], hz, 0.0))
    P, C = cloud(f"wrist{arm}"); C = np.asarray(C, float); C = C / 255 if C.max() > 1 else C
    Q = P[COLMASK[col](C) & (np.hypot(P[:, 0] - hint[0], P[:, 1] - hint[1]) < r) & (P[:, 2] > 0.0)]
    rf = rect_fit(arm, hint, col, r=r, zmin=0.0)
    if len(Q) < 30 or rf is None: return None
    t = Q[Q[:, 2] < np.percentile(Q[:, 2], 30) + 0.004]
    s = np.linalg.lstsq(np.c_[t[:, :2], np.ones(len(t))], t[:, 2], rcond=None)[0]
    g = np.hypot(*s[:2])
    return {"c": rf[0], "ang": rf[1], "dims": rf[2], "body": float(np.median(t[:, 2])),
            "slope_deg": float(np.degrees(np.arctan(g))), "down": -s[:2] / max(g, 1e-9)}


def jac_place(arm, x, y, z_touch, yaw, hz=0.30, stop_force=6, release=True, tilt=0.0, sym=1):
    """Gentle place of a held object: goto the hover down(x,y,hz,yaw), jac_to straight down to z_touch+0.03, then to
    z_touch−0.02 at 0.02 m/s with stop_force; open (held width + 1.2 cm) ONLY on a stop below z_touch+0.015, and back
    straight up 6 cm at 0.05 m/s (no transit/line legs near the target). Returns {'ok', 'z'}."""
    for k in (0, 1, -1, 2)[:sym if sym > 1 else 1]:  # sym=4 (square studs): yaw + kπ/2 if the first yaw's descent fails
        yw = yaw + k * 2 * np.pi / max(sym, 1)
        if not goto(arm, down(x, y, hz, yw)).get("ok"): continue
        P_ = (lambda z: tilt_pose(x, y, z, yw, tilt)) if tilt else (lambda z: down(x, y, z, yw))  # tilt<0: camera side low
        if jac_to(arm, P_(z_touch + 0.03), speed=0.05).get("ok"): yaw = yw; break
    else: return {"ok": False, "stage": "approach"}
    r = jac_to(arm, P_(z_touch - 0.02), speed=0.02, stop=stop_force)
    s = f.state(); z = float(np.array(s["tips"][str(arm)])[2, 3])
    if s["fault"]: f.recover()
    if not ((r.get("contact") or {}).get("stopped") and z < z_touch + 0.015): return {"ok": False, "stage": "descend", "z": z}
    if release: grip(arm, float(np.clip(s["hands"][str(arm)]["width_m"] + 0.012, 0.065, 0.08))); time.sleep(0.8)
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] += 0.06; jac_to(arm, T, speed=0.05)
    if tilt: jac_to(arm, down(x, y, T[2, 3] + 0.03, yaw), speed=0.05)  # level before any park (PARK AFTER TILT)
    return {"ok": True, "z": z}


def stud_seat(arm, upper, lower, col_up, col_low, tries=3, viewer=2, depth=0.013, ok_deg=3.0):
    """Re-seat stud `upper` (xy hint) onto stud `lower` (xy hint). The viewer arm measures the lower stud with the upper
    one lifted away (occlusion biases its angle); the upper stud is jac_place'd at the lower centre + yaw and re-measured,
    retrying while its slope is ≥ok_deg. A stud pulled off the knobs hangs tilted in the fin-ray pinch (seen in ext_view),
    so the first place after grasping a SEATED stud lands knob-resting ~1 cm off (8/8, whatever the depth, grip or tilt).
    Grasping that loose stud again seats it (8/8). Both arms are parked. Returns the last stud_top."""
    park(viewer); park(arm)
    u = stud_top(arm, upper, col_up); park(arm)
    for k in range(tries):
        g = grasp_at(arm, u["c"][0], u["c"][1], u["body"] - depth, u["ang"], width=0.078, speed=0.1)
        if not g.get("ok"): return {"stage": "grasp", "g": g}
        park(arm)
        lo = stud_top(viewer, lower, col_low); park(viewer)
        knob = lo["body"] + 0.008
        yaw = u["ang"] + ((lo["ang"] - u["ang"] + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        p = jac_place(arm, lo["c"][0], lo["c"][1], knob + 0.033 - depth, yaw, sym=4)
        if not p.get("ok"): return {"stage": "place", "p": p, "holding": True}  # NEVER park + grasp_at while holding
        park(arm)
        u = stud_top(arm, lo["c"], col_up); park(arm)
        if u is None: return {"stage": "measure"}
        dz = u["body"] - lo["body"]  # seated: 0.033 (body on body); knob-resting ≥0.041
        print(f"stud_seat try {k}: stop {p.get('z')}, slope {u['slope_deg']:.1f}°, dz {dz:.4f}, off {np.round(u['c'] - lo['c'], 4)}")
        u["dz"] = dz
        off = float(np.linalg.norm(u["c"] - lo["c"]))
        if off < 0.006 and (dz < 0.0355 or u["slope_deg"] < ok_deg): break  # seated: off ≤2 mm, dz 0.033, 0.5–4.3°; knob-resting: off 1–1.8 cm, 4.6–8.6° (dz can read 0.035 when tilted)
    return u


def ext_view(lo, hi, cams=("ext_side", "ext_top"), pad=40, scale=2, send=True):
    """Crop both ext camera images around the world box lo..hi (xyz corners), upscale, save snaps/view_<cam>.png and
    show() them to myself. A quick visual check of a structure (it revealed a bench plank riding on its pegs)."""
    import cv2, itertools
    K = np.array([[432.97, 0, 320], [0, 432.97, 240], [0, 0, 1]]); out = []
    corners = np.array(list(itertools.product(*zip(lo, hi))), float)
    for cam in cams:
        img = look(cam, save=False)[0]; T = np.asarray(ext_pose(cam)); R, t = T[:, :3], T[:, 3]
        pc = R.T @ (corners - t).T; uv = (K @ pc)[:2] / pc[2]
        u0, v0 = np.clip(uv.min(1).astype(int) - pad, 0, None); u1, v1 = uv.max(1).astype(int) + pad
        crop = cv2.resize(img[v0:v1, u0:u1], None, fx=scale, fy=scale)
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snaps", f"view_{cam}.png")
        cv2.imwrite(p, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)); out.append(p)
    if send: show(out)
    return out


def _red(C): return (C[:, 0] > 1.6 * C[:, 1]) & (C[:, 0] > 1.6 * C[:, 2]) & (C[:, 0] > 60)


def ext_top_centre(xy, mask=_red, r=0.05):
    """Top-face centre of a held/standing coloured object from the ext cloud (top 5 mm of its points): unbiased by
    which side faces the cameras see. Returns (xyz, n) or (None, 0)."""
    P, C = ext_scene(); C = C.astype(float)
    m = mask(C) & (np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1]) < r) & (P[:, 2] > 0.02); Q = P[m]
    if len(Q) < 20: return None, 0
    t = Q[Q[:, 2] > np.percentile(Q[:, 2], 98) - 0.005]; return t.mean(0), len(t)


def tilt_insert(arm, peg, hole, yaw, tilt, zg=0.065, rim=0.04, mask=_red, go=True):
    """Put a STANDING peg into a hole that only a TILTED hand reaches (verified 1/1: square peg into the MIXED board's
    square hole at (0.187,0.782) with arm1, yaw 0.628, tilt −0.3). A tilt about the closing axis keeps the pads on
    vertical faces, so the peg stays vertical if the same (yaw, tilt) grasps (TCP zg = top − 0.015) and inserts.
    Arm1's TCP is off by up to ~2 cm at that far edge, so over the hole (bottom 2.5 cm above the rim) it measures the
    held peg's top face with the ext cams and shifts the hand by hole − top. Then 6–10 mm steps down; joint-2 |tau_ext|
    > 4 N·m = contact (the hand wrench stays ≈0 because the peg pivots in the pinch). Contact above rim level → lift and
    return 'rim'. Opens at the floor contact."""
    a = b = None
    for hz in (0.30, 0.25, 0.20):
        a = a or vertical_path(arm, peg[0], peg[1], zg, hz, yaw, tilt=tilt)
    if a is None: return {"ok": False, "stage": "plan_peg"}
    if not go: return {"ok": True, "stage": "dry"}
    grip(arm, 0.06)
    if not transit(arm, a[0]).get("ok"): return {"ok": False, "stage": "transit"}
    f.move(path=_splice(arm, a), speed=0.04, stop_force=40)
    grip(arm, 0.0, 40); time.sleep(0.8); w = f.state()["hands"][str(arm)]["width_m"]
    if w < 0.02: return {"ok": False, "stage": "grasp", "w": w}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = zg + rim + 0.025
    jac_to(arm, T, n=6, speed=0.03, stop=40)
    T[:2, 3] = hole; jac_to(arm, T, n=8, speed=0.02, stop=40)
    for _ in range(2):
        tp, n = ext_top_centre(hole, mask)
        if tp is None: break
        T[:2, 3] += np.array(hole) - tp[:2]; jac_to(arm, T, n=3, speed=0.01, stop=40)
    j = 1  # joint 2
    for z in np.arange(T[2, 3] - 0.008, zg - 0.012, -0.008):
        T[2, 3] = z; jac_to(arm, T, n=3, speed=0.006, stop=40); s = f.state()
        if abs(s["tau_ext14"][(arm - 1) * 7 + j]) > 4: break
    zc = float(f.state()["tips"][str(arm)][2][3])
    if zc > zg + rim - 0.01:
        T[2, 3] = zc + 0.04; jac_to(arm, T, n=4, speed=0.02, stop=40)
        return {"ok": False, "stage": "rim", "z": round(zc, 4)}
    grip(arm, 0.045); time.sleep(0.8)
    T[2, 3] = 0.16; jac_to(arm, T, n=6, speed=0.03, stop=40)
    return {"ok": True, "z_contact": round(zc, 4), "seated": zc < zg + 0.012}

def spiral_insert(arm, c, zc, radii=(0,0.002,0.004,0.006,0.008), nang=8, depth=0.012, tau=4.0):
    """Held-peg hole search: from contact tip height zc, probe xy offsets on rings around tip-target c; at each, hover
    zc+0.005 then descend to zc-depth slowly; success = tip got >6 mm below zc without joint-2 tau_ext > tau (reflex faults are recovered = blocked).
    Returns {"ok", "xy", "z"}."""
    j = (arm - 1) * 7 + 1
    for r in radii:
        for a in (np.arange(nang) * 2 * np.pi / nang if r else [0]):
            x, y = c[0] + r * np.cos(a), c[1] + r * np.sin(a)
            T = np.array(f.state()["tips"][str(arm)]); T[:3, 3] = (x, y, zc + 0.005)
            if not jac_to(arm, T, n=3, speed=0.01, stop=40).get("ok"): return {"ok": False, "stage": "hover"}
            zs = None
            for z in (zc - 0.004, zc - 0.008, zc - depth):
                T[2, 3] = z; jac_to(arm, T, n=2, speed=0.004, stop=15)
                s = f.state(); zs = s["tips"][str(arm)][2][3]
                if s.get("fault"): f.recover(); zs = zc; break
                if abs(s["tau_ext14"][j]) > tau: break
            print("probe", round(x, 4), round(y, 4), "z", round(zs, 4))
            if zs < zc - 0.006: return {"ok": True, "xy": (x, y), "z": zs}
    return {"ok": False}


def pair_goto(p0, speed=0.1, order=12):
    """pair_approach fallback (its fixed segments were blocked by arm1-at-HOME vs arm2): per arm (arm1 first, then arm2),
    transit to its p0 pose raised (pair_approach's raised chains) and descend. order=21 does arm2 first (if arm2's transit is refused
    by the arm_arm margin). Verified for the ring_large pair at (0.42,0.59). Returns max |q − p0|."""
    p0 = np.asarray(p0, float); r = pair_approach(p0, go=False)
    for a, S in (((1, r["segs"][2]), (2, r["segs"][1])) if order == 12 else ((2, r["segs"][1]), (1, r["segs"][2]))):
        sl = slice(0, 7) if a == 1 else slice(7, 14)
        g = np.array(f.state()["q14"]); g[sl] = np.asarray(S[1])[sl]
        t = transit(a, g, yield_=False)
        if not t.get("ok"): print("pair_goto transit", a, t.get("why"), t.get("refused")); return None
        q = np.array(f.state()["q14"]); P = []
        for v in S[1:]: y = q.copy(); y[sl] = np.asarray(v)[sl]; P.append(y.tolist())
        m = f.move(path=[q.tolist()] + P, speed=speed)
        if not m.get("ok"): print("pair_goto descend", a, m.get("refused")); return None
    return float(np.abs(np.array(f.state()["q14"]) - p0).max())


def arm_in(arm, p0, ds=((-0.1, -0.1, 0.25), (0, -0.1, 0.25), (0, 0, 0.25), (0, 0, 0.18)), speed=0.08, via_transit=True):
    """Bring ONE arm to its part of the 14-D config p0 (e.g. a pair_plan start) with the other arm staying put: jac_follow
    a raised chain from p0 (offset d, hold7) → transit to its top (via_transit), else a straight joint move → down the chain;
    the whole path is path_clear-checked (OBST too: a plain f.check swept arm1's finger into the unregistered stacker
    pole). Returns True when at p0."""
    p0 = np.asarray(p0, float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    T0 = np.array(f.fk(q14s=[p0.tolist()])["tips"][str(arm)][0])
    for d in ds:
        P = []
        for k in range(1, 16): T = T0.copy(); T[:3, 3] += np.array(d) * k / 15; P.append(T)
        r = jac_follow(arm, P, p0.tolist(), null=0.5, hold7=1.0)
        if not r["ok"]: continue
        U = np.array(r["path"])[::-1]; q = np.array(f.state()["q14"]); g = q.copy(); g[sl] = U[0][sl]
        if via_transit and path_clear(*[np.r_[u[:7], q[7:]] if arm == 1 else np.r_[q[:7], u[7:]] for u in U])[0]:
            t = transit(arm, g, yield_=False)
            if t.get("ok"): q = np.array(f.state()["q14"])
            else: print("arm_in transit", d, t.get("why"), t.get("refused"))
        D = [q + (g - q) * k / 40 for k in range(41)]
        for u in U: y = q.copy(); y[sl] = u[sl]; D.append(y)
        ok, why = path_clear(*D)
        tz = min(np.array(T)[2, 3] for T in f.fk(q14s=[x.tolist() for x in D])["tips"][str(arm)])
        if not ok or tz < T0[2, 3] - 0.005: print("arm_in", d, why, round(tz, 3)); continue
        m = f.move(path=[x.tolist() for x in D], speed=speed)
        if not m.get("ok"): print("arm_in move", m.get("refused")); return False
        return bool(np.abs(np.array(f.state()["q14"])[sl] - p0[sl]).max() < 0.02)
    return False

def ring_pair_wps2(c0, ph0, cp, ph1, z_carry=0.21, z_in=0.13, dc=0.012):
    """ring_pair_wps variant: descend at c0 (0.064→0.004), lift VERTICALLY to z_carry, carry level (φ ramped) to the pole,
    down to z_in (clears tall neighbours that the lerped carry grazes). Returns (W, k = arrival index over the pole)."""
    c0 = np.asarray(c0, float); cp = np.asarray(cp, float)
    W = [(c0, z, ph0) for z in np.arange(0.064, 0.0039, -0.01)] + [(c0, 0.004, ph0)]
    W += [(c0, z, ph0) for z in np.arange(0.014, z_carry + 1e-4, 0.01)]
    n = max(1, int(np.linalg.norm(cp - c0) / dc))
    W += [(c0 + (cp - c0) * i / n, z_carry, ph0 + (ph1 - ph0) * i / n) for i in range(1, n + 1)]
    k = len(W) - 1
    W += [(cp, z, ph1) for z in np.arange(z_carry - 0.01, z_in - 0.005, -0.01)]
    return W, k


def ring_thread(arm, c, pole, pole_top=0.160, top=0.012, yaws=None, zc=0.25, thread=0.03, P=None):
    """Single-arm ring onto a pole by a DIAMETER pinch (rings ≤ ~0.075 across incl. teeth; chords of wider rings slip).
    Picks the grasp yaw whose hand is clear (hand_pts_hits on P = ext cloud (arms parked) z>0.02, w 0.08), grasps at
    TCP top-0.005, lifts to zc, line()s over the pole at the same yaw, lowers at 0.01 (stop 5) until the ring bottom is
    `thread` below pole_top (palm ≥5 cm above the TCP stays clear), opens, lifts. Verified on ring_small (1/1)."""
    c = np.asarray(c, float); pole = np.asarray(pole, float)
    if P is None: P = ext_scene()[0]
    P = P[(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 0.3) & (P[:, 2] > 0.02)]
    zg = top - 0.005; ys = []
    for Y in (np.arange(0, np.pi, np.pi / 12) if yaws is None else yaws):
        if sum(hand_pts_hits(down(c[0], c[1], zg, Y), P, w=0.08)) > 3: continue
        for YY in (Y, Y - np.pi):
            if vertical_path(arm, c[0], c[1], zg, 0.25, YY) and vertical_path(arm, pole[0], pole[1], pole_top - thread, zc, YY):
                ys.append(YY); break
        if ys: break
    if not ys: return {"ok": False, "stage": "yaw"}
    Y = ys[0]
    g = grasp_at(arm, c[0], c[1], zg, Y, width=0.08, lift=False, clear=None); w = f.state()["hands"][str(arm)]["width_m"]
    if not g.get("ok") or w < 0.02: grip(arm, 0.08); return {"ok": False, "stage": "grasp", "w": w}
    T = np.array(f.state()["tips"][str(arm)]); T[2, 3] = zc
    if not jac_to(arm, T, n=5, speed=0.04).get("ok"): return {"ok": False, "stage": "lift"}
    r = line(arm, down(pole[0], pole[1], zc, Y), n=10, speed=0.05)
    if not r.get("ok"): r = jac_to(arm, down(pole[0], pole[1], zc, Y), n=12, speed=0.05)
    if not r.get("ok"): return {"ok": False, "stage": "carry", "why": r.get("why")}
    zt = pole_top - thread + 0.006
    line(arm, down(pole[0], pole[1], zt, Y), n=5, speed=0.01, stop_force=5)
    z = float(np.array(f.state()["tips"][str(arm)])[2, 3])
    if z > zt + 0.01: return {"ok": False, "stage": "thread", "z": z}  # ring on the pole top: still held
    grip(arm, 0.08); time.sleep(1.0); line(arm, down(pole[0], pole[1], zc, Y), n=4, speed=0.03)
    return {"ok": True, "yaw": Y, "w": w}


def ik_local(arm, T, q0, margin=0.05, wr=0.3, wq=0.001):
    """Local numeric IK (L-BFGS-B on f.fk) that keeps every joint `margin` inside its limits. Use when jac_to/rot_tool
    stop with 'joint limit' near a limit (e.g. holding a heavy object on an awkward branch). Returns (q14, pos_err, rot_err_rad)."""
    from scipy.optimize import minimize
    q0 = np.asarray(q0, float); sl = slice(0, 7) if arm == 1 else slice(7, 14); T = np.asarray(T, float)
    lo, hi = np.array(LIM_LO) + margin, np.array(LIM_HI) - margin
    x0 = np.clip(q0[sl], lo, hi)
    def err(x):
        q = q0.copy(); q[sl] = x; Tk = np.array(f.fk(q14=q.tolist())["tips"][str(arm)])
        dp = Tk[:3, 3] - T[:3, 3]; R = Tk[:3, :3].T @ T[:3, :3]
        return dp, np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    def cost(x):
        dp, th = err(x); return 100 * dp @ dp + wr * th ** 2 + wq * np.sum((x - q0[sl]) ** 2)
    r = minimize(cost, x0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options=dict(maxiter=200))
    q = q0.copy(); q[sl] = r.x; dp, th = err(r.x)
    return q, float(np.linalg.norm(dp)), float(th)

def local_path(arm, poses, q0=None, margin=0.05, tol=(0.004, 0.03), sub=4):
    """Joint path through `poses` built with ik_local step by step from q0 (default: now), densified by `sub`.
    Returns (path q14 array, n_poses_reached)."""
    q0 = np.array(f.state()["q14"]) if q0 is None else np.asarray(q0, float); cur = q0; path = [q0]
    for i, T in enumerate(poses):
        q, ep, er = ik_local(arm, T, cur, margin)
        if ep > tol[0] or er > tol[1]: return np.array(path), i
        path += [cur + (q - cur) * a for a in np.linspace(0, 1, sub + 1)[1:]]; cur = q
    return np.array(path), len(poses)


def ext_hgrid(zmax=0.2, cell=0.01):
    """Max-height dict {(i,j): z} of ext-cloud points 0.005<z<zmax (cells of `cell` m). Park arms first; it sees the unmodelled objects (poles, maze) that f.check ignores."""
    P, C = ext_scene(); P = P[(P[:, 2] > 0.005) & (P[:, 2] < zmax)]
    H = {}
    for (i, j), z in zip(map(tuple, np.floor(P[:, :2] / cell).astype(int)), P[:, 2]):
        if z > H.get((i, j), 0): H[(i, j)] = z
    return H

def hand_clear_path(arm, path, H, cell=0.01, dil=2, extra=None):
    """Min vertical clearance along `path` (q14 list) of the HAND BOX (TCP ± 0.09 along tool y, 0–0.1 behind along −tool z) plus optional
    tool-frame points `extra` (Nx3, e.g. a held object), against heightmap H (ext_hgrid) dilated by `dil` cells. Returns (min, index)."""
    pts = np.array([[0, a, b] for a in (-0.09, -0.045, 0, 0.045, 0.09) for b in (0, -0.05, -0.1)], float)
    if extra is not None: pts = np.vstack([pts, np.asarray(extra, float)])
    best = (9.0, -1)
    for k, q in enumerate(path):
        T = np.array(f.fk(q14=list(map(float, q)))["tips"][str(arm)]); W = pts @ T[:3, :3].T + T[:3, 3]
        for p in W:
            i, j = int(np.floor(p[0] / cell)), int(np.floor(p[1] / cell))
            hz = max(H.get((i + di, j + dj), 0) for di in range(-dil, dil + 1) for dj in range(-dil, dil + 1))
            if p[2] - hz < best[0]: best = (float(p[2] - hz), k)
    return best


def gear_fit(P, C, hint, r=0.07, zmin=0.004, col_red=True, nt=8, R=0.045):
    """Toothed ring (ring_large, 8 teeth) from a wrist cloud: red points within r of hint, z>zmin → centre = xy extent
    midpoint (robust to tilt), gap phase = arg Σ(R − maxR(θ))·e^{i·nt·θ}/nt (a ROOT/gap direction, mod 2π/nt), plane tilt.
    Returns dict(c, gap, tilt_deg, zspan, n)."""
    C = np.asarray(C, float); C = C / 255 if C.max() > 1.5 else C
    m = (np.linalg.norm(P[:, :2] - np.asarray(hint), axis=1) < r) & (P[:, 2] > zmin)
    if col_red: m &= (C[:, 0] > 0.45) & (C[:, 1] < 0.3) & (C[:, 2] < 0.3)
    Q = P[m]
    if len(Q) < 50: return None
    c = (Q[:, :2].min(0) + Q[:, :2].max(0)) / 2
    d = Q[:, :2] - c; th = np.arctan2(d[:, 1], d[:, 0]); rr = np.hypot(*d.T)
    b = np.floor((th + np.pi) / np.radians(3)).astype(int); s = 0j
    for k in np.unique(b):
        mm = b == k; s += (R - rr[mm].max()) * np.exp(1j * nt * th[mm].mean())
    A = np.c_[Q[:, :2] - c, np.ones(len(Q))]; g = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
    return dict(c=c.round(4), gap=float(np.angle(s) / nt), tilt_deg=float(np.degrees(np.arctan(np.hypot(*g[:2])))),
                downhill=float(np.arctan2(-g[1], -g[0])), zspan=float(np.ptp(Q[:, 2])), n=int(len(Q)))


def ring_hole(P, C, hint, r=0.07, zmax=0.04, search=0.025):
    """Centre of a red ring's HOLE = the largest empty circle among its red points (z<zmax, within r of hint), searched on a
    1 mm grid within `search` of hint. More precise than extent midpoints. Returns (xy, empty radius)."""
    from scipy.spatial import cKDTree
    C = np.asarray(C, float); C = C / 255 if C.max() > 1.5 else C; h = np.asarray(hint, float)
    m = (C[:, 0] > 0.45) & (C[:, 1] < 0.3) & (C[:, 2] < 0.3) & (P[:, 2] < zmax) & (np.linalg.norm(P[:, :2] - h, axis=1) < r)
    tr = cKDTree(P[m][:, :2]); g = np.arange(-search, search + 1e-9, 0.001)
    G = np.array([[h[0] + a, h[1] + b] for a in g for b in g]); d, _ = tr.query(G)
    k = int(np.argmax(d)); return G[k].round(4), float(d[k])


_QLO = np.array([-2.74, -1.78, -2.9, -3.04, -2.8, 0.54, -3.0]); _QHI = np.array([2.74, 1.78, 2.9, -0.15, 2.8, 4.5, 3.0])
def chain_to(arm, poses, q14=None, ntry=4, clear=False):
    """Fast well-conditioned IK chain: IK at poses[0] (the LOW/grasp pose), take the max joint-limit-margin free solutions,
    jac_follow through poses[1:] (upward/back-off). Returns (n,14) path low→high (other arm = current) or None.
    Use with qline(arm, path[-1]) to get there, then f.move(path[::-1]) to descend. Avoids jac_to's joint-limit dead ends."""
    q14 = np.array(f.state()["q14"] if q14 is None else q14, float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    r = f.ik(targets={str(arm): np.asarray(poses[0]).tolist()}, q14=q14.tolist())
    fr = sorted([np.array(x["q14"]) for x in r.get(str(arm), []) if x["free"]], key=lambda q: -np.minimum(q[sl] - _QLO, _QHI - q[sl]).min())
    for q in fr[:ntry]:
        q0 = q14.copy(); q0[sl] = q[sl]
        jr = jac_follow(arm, [np.asarray(p) for p in poses[1:]], q0.tolist())
        if jr["ok"]:
            c = np.r_[q0[None], np.array(jr["path"])]
            if not clear or path_clear(*c.tolist())[0]: return c   # clear=True: also gate/OBST-check the chain
    return None

def qline(arm, qgoal, n=25, zmin=0.2, go=True, speed=0.04):
    """Straight joint-space move of one arm to qgoal (14-vector; only this arm's joints used), gate + OBST checked, with
    the fk TCP z along it ≥ zmin (big swings loop wide, keep them high). Returns dict(ok, why, zmin, path)."""
    q14 = np.array(f.state()["q14"], float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    g = q14.copy(); g[sl] = np.asarray(qgoal)[sl]
    path = np.array([q14 + (g - q14) * t for t in np.linspace(0, 1, n)])
    z = min(float(fk_local(arm, p[sl])[2, 3]) for p in path)
    ok, b = path_clear(*path.tolist())
    if not ok or z < zmin: return {"ok": False, "why": ("gate", b) if not ok else "low", "zmin": z}
    if not go: return {"ok": True, "zmin": z, "path": path}
    r = f.move(path=path.tolist(), speed=speed, stop_force=12)
    return {"ok": r["ok"], "zmin": z, "contact": r.get("contact")}


def post_flip(arm, P, face_deg, spot=None, z_grip=0.058, z_low=0.055, z_air=0.30, grip_n=40, log=print, dry=False):
    """Turn a STANDING table_post over (plate-down <-> tenon-down) — fast replacement for post_roll's planning.
    Horizontal hand descends VERTICALLY (fingers straddle the column) and pinches the COLUMN (tool z ⟂ a column
    face) at TCP z_grip, lifts to z_air, then a JOINT-space
    move (no Cartesian roll → no q5/q7 limit dead ends) to the 180°-rolled hand over `spot`, lowers slowly (stop 3) to
    z_low, opens, backs off along −tool z. Grasp/lift and set-down chains come from chain_to (max-margin IK + jac_follow);
    the air move is gate/OBST-checked with TCP z ≥ 0.2. Pop the post's own OBST box (obst_except) around the call."""
    P = np.asarray(P, float); spot = P if spot is None else np.asarray(spot, float)
    sl = slice(0, 7) if arm == 1 else slice(7, 14)
    def T(p, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
    plan = None
    for k in range(4):
        d = np.radians(face_deg + 90 * k); z = np.array([np.cos(d), np.sin(d), 0.0])
        for xs in (-1, 1):
            x = np.array([0, 0, xs * 1.0]); R0 = np.c_[x, np.cross(z, x), z]; R1 = _Rk(z, np.pi) @ R0
            A = chain_to(arm, [T(np.r_[P, h], R0) for h in np.linspace(z_grip, z_air, 7)])  # vertical: fingers straddle the column
            if A is None: log("flip", k, xs, "no grasp chain"); continue
            L = {"path": A.tolist()}
            C = chain_to(arm, [T(np.r_[spot, h], R1) for h in np.linspace(z_low, z_air, 7)])
            if C is None: log("flip", k, xs, "no set-down chain"); continue
            q0 = np.array(L["path"][-1]); g = q0.copy(); g[sl] = C[-1][sl]
            M = np.array([q0 + (g - q0) * t for t in np.linspace(0, 1, 25)])
            zm = min(float(fk_local(arm, p[sl])[2, 3]) for p in M)
            ok, b = path_clear(*M.tolist())
            if not ok or zm < 0.2: log("flip", k, xs, "air move", ok, str(b)[:150], round(zm, 3)); continue
            bad = _arm_clear(arm, A[0], 0.03, why=True) or _arm_clear(arm, C[0], 0.03, why=True)
            if bad: log("flip", k, xs, "arm_clear", bad); continue
            okA, _ = path_clear(*A.tolist()); okC, _ = path_clear(*C.tolist())
            if not (okA and okC): log("flip", k, xs, "path_clear", okA, okC); continue
            plan = (k, xs, A, L["path"], M, C); break
        if plan: break
    log("post_flip plan", None if plan is None else plan[:2])
    if plan is None or dry: return {"ok": False, "why": "no plan" if plan is None else "dry", "plan": plan}
    k, xs, A, Lp, M, C = plan
    grip(arm, 0.08)
    r = qline(arm, A[-1], zmin=0.1)
    if not r.get("ok"):
        TA = np.array(f.fk(q14=A[-1].tolist())["tips"][str(arm)])
        if not jump_to(arm, TA, near=A[-1]).get("ok"): return {"ok": False, "why": "reach approach", "r": r}
        A[-1] = np.array(f.state()["q14"])
    f.move(path=A[::-1][:4].tolist(), speed=0.03, stop_force=10)
    f.move(path=A[::-1][3:].tolist(), speed=0.01, stop_force=6)
    Ta = np.array(f.state()["tips"][str(arm)])[:3, 3]
    if np.linalg.norm(Ta[:2] - P) > 0.01: log("approach stopped at", Ta.round(3)); return {"ok": False, "why": "approach short"}
    grip(arm, 0.0, grip_n); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.025 < w < 0.034: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    for pth, sp, st in ((Lp, 0.02, 25), (M.tolist(), 0.03, 25)):
        r = f.move(path=pth, speed=sp, stop_force=st)
        if f.state().get("fault") or r.get("refused"): log("fault", str(f.state().get("fault"))[:120]); f.recover(); return {"ok": False, "why": "fault (holding)"}
    D = C[::-1]; zs = [float(fk_local(arm, q[sl])[2, 3]) for q in D]
    i = next(j for j, zz in enumerate(zs) if zz < 0.13)
    f.move(path=D[:i].tolist(), speed=0.03, stop_force=25)
    f.move(path=D[i - 1:].tolist(), speed=0.005, stop_force=3)
    Tq = np.array(f.state()["tips"][str(arm)]); log("contact tcp", Tq[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    E = Tq.copy(); E[:3, 3] -= 0.10 * Tq[:3, 2]; jline(arm, E, 5, 0.02)
    _lift(arm, 0.30)
    return {"ok": True, "tcp": Tq[:3, 3].round(4).tolist(), "k": k, "xs": xs}

def plate_side_drag(arm, top_c, n, perp, dxy, depth=0.02, lift=0.03, force=30, back=0.10, go=True, log=print):
    """Relocate a LYING table_post (plate on its edge) by pinching the plate's two side edges: closing axis (tool y) = perp (plate
    width direction, horizontal), tool z = −n (plate in-plane up; the hand follows the plate's lean), TCP depth below the
    top edge centre top_c. Lift `lift`, move by dxy, lower to contact (stop 4), open, back off. Use it to pull a lying post
    away from clutter (e.g. the stacker rings) before column_upright. Returns dict(ok, why, tcp)."""
    n = np.asarray(n, float); n /= np.linalg.norm(n); x = np.r_[np.asarray(perp, float)[:2], 0]; x -= n * (x @ n); x /= np.linalg.norm(x)
    z = -n; y = x; x = np.cross(y, z); G = np.asarray(top_c, float) - depth * n   # the fingers close along tool y
    def T_(p): T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = p; return T
    dz = np.r_[0, 0, 1.0]; d3 = np.r_[dxy, 0]
    for sgn in (1, -1):
        if sgn < 0: x, y = -x, -y
        app = [T_(G + dz * h) for h in np.linspace(0, 0.15, 6)]
        c = chain_to(arm, app)
        if c is None: continue
        car = [T_(G + dz * lift + d3 * t) for t in np.linspace(0, 1, 8)] + [T_(G + d3 + dz * h) for h in np.linspace(lift, -0.01, 5)]
        j = jac_follow(arm, [T_(G + dz * h) for h in np.linspace(0, lift, 3)][1:] + car, c[0].tolist())
        if j["ok"] and path_clear(*c.tolist())[0]: break
    else: return {"ok": False, "why": "no plan"}
    log("plate_side_drag plan sgn", sgn)
    if not go: return {"ok": False, "why": "dry"}
    grip(arm, 0.08)
    r = qline(arm, c[-1], zmin=0.15)
    if not r.get("ok"): r = jump_to(arm, app[-1], near=c[-1])
    if not r.get("ok"): return {"ok": False, "why": "approach"}
    q = np.array(f.state()["q14"]); dc = list(c[::-1])
    if np.abs(q[(arm - 1) * 7:arm * 7] - np.asarray(c[-1])[(arm - 1) * 7:arm * 7]).max() > 0.1:  # jump_to landed in another branch
        jd = jac_follow(arm, app[::-1][1:], q.tolist()); log("approach branch differs; jac descend", jd["ok"])
        if not jd["ok"]: return {"ok": False, "why": "descend plan (branch)"}
        dc = jd["path"]
    if not _run_q(dc, 0.03, 6): return {"ok": False, "why": "descend fault"}
    grip(arm, 0.0, force); time.sleep(0.6)
    w = f.state()["hands"][str(arm)]["width_m"]; log("w", round(w, 4))
    if not 0.06 < w < 0.075: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    if not _mv(arm, [T_(G + dz * h) for h in np.linspace(0, lift, 3)] + car[:8], 0.02, 25): return {"ok": False, "why": "carry fault (holding)"}
    if not _mv(arm, car[8:], 0.005, 4): return {"ok": False, "why": "lower fault (holding)"}
    T = np.array(f.state()["tips"][str(arm)]); log("contact", T[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.6)
    _mv(arm, [T_(T[:3, 3] - z * b) for b in np.linspace(0, back, 4)], 0.03)
    return {"ok": True, "tcp": T[:3, 3].round(4).tolist()}

def lying_fit(P, box, zc=(0.018, 0.045), zp=(0.055, 0.075)):
    """Fit a LYING table_post (plate on its edge, column sloping down to the tenon) in a wrist cloud P (N×3) inside
    box=(x0,x1,y0,y1): column = points in z band zc (PCA axis + z slope), plate = band zp. Returns column_upright's
    top_c (plate top-edge centre), n (plate in-plane up), a (column axis tenon→plate) and perp (plate width dir, for
    plate_side_drag). Keep other objects out of the box."""
    P = np.asarray(P); P = P[0] if P.ndim == 3 else P         # accept cloud()'s (points, colors) too
    P = P[np.isfinite(P).all(1)]
    m = (P[:, 0] > box[0]) & (P[:, 0] < box[1]) & (P[:, 1] > box[2]) & (P[:, 1] < box[3])
    C = P[m & (P[:, 2] > zc[0]) & (P[:, 2] < zc[1])]; L = P[m & (P[:, 2] > zp[0]) & (P[:, 2] < zp[1])]
    c0 = C[:, :2].mean(0); ax = np.linalg.svd(C[:, :2] - c0)[2][0]
    if np.dot(L[:, :2].mean(0) - c0, ax) < 0: ax = -ax
    pe = np.array([-ax[1], ax[0]]); s_ = (C[:, :2] - c0) @ ax
    b = np.linalg.lstsq(np.c_[s_, np.ones(len(s_))], C[:, 2], rcond=None)[0]; beta = np.arctan(b[0])
    top = np.r_[c0 + np.median((L[:, :2] - c0) @ ax) * ax + np.median((L[:, :2] - c0) @ pe) * pe, np.percentile(L[:, 2], 90)]
    return dict(top_c=top.round(4), n=np.r_[-np.sin(beta) * ax, np.cos(beta)].round(3), a=np.r_[np.cos(beta) * ax, np.sin(beta)].round(3),
                perp=pe.round(3), ncol=len(C), npl=len(L))

def peek(arm, xy, z=0.40, cam=True):
    """Fast top-down hover (TCP above xy at z): IK over hand yaws, straight joint move (qline, gated) to the best
    solution; falls back to hover() (slow transit planner). Returns the wrist cloud (N,3 finite) if cam else True/None."""
    for yaw in (np.pi, np.pi / 2, 0.0, -np.pi / 2):
        T = tilt_pose(xy[0], xy[1], z, yaw, 0.0)
        c = chain_to(arm, [T, tilt_pose(xy[0], xy[1], z + 0.01, yaw, 0.0)])
        if c is not None and qline(arm, c[0], zmin=0.12).get("ok"): break
    else:
        if hover(arm, xy, z) is None: return None
    if not cam: return True
    P = np.asarray(cloud(f"wrist{arm}")[0]); return P[np.isfinite(P).all(1)]

def _vsearch(arm, pose_th, center, z_lo, vs, seat_z=0.095, log=print, z_slow=None, speed=0.004):
    """Held-object socket search from the live pose (orientation from pose_th(p)): for each xy offset d in vs, move to
    center+d at z_slow (default z_lo+0.055) fast, lower slowly to z_lo with a 3 N stop; seated if the stop z < seat_z
    (then open and back off 0.08 along -tool z), else rise to z_slow and try the next offset. Returns dict(ok, tcp, d)."""
    z_slow = z_lo + 0.055 if z_slow is None else z_slow
    q0 = np.array(f.state()["q14"]); cur = np.array(f.state()["tips"][str(arm)])[:3, 3]
    for d in vs:
        top = np.r_[np.asarray(center) + np.asarray(d), z_slow]
        Ps = [pose_th(p) for p in np.linspace(cur, top, 5)[1:]] + [pose_th(np.r_[top[:2], z]) for z in np.linspace(z_slow, z_lo, 6)[1:]]
        jr = jac_follow(arm, Ps, q0.tolist())
        if not jr["ok"]: log("vs", d, "no path"); continue
        pth = [q0] + [np.array(p) for p in jr["path"]]
        if not _run_q(pth[:5], 0.02, 25): return {"ok": False, "why": "fault (holding)"}
        _run_q(pth[4:], speed, 3)
        T = np.array(f.state()["tips"][str(arm)]); log("vs", np.round(d, 4), "z", round(T[2, 3], 4), "fz", round(f.state()["wrench"][str(arm)][5], 2))
        if T[2, 3] < seat_z: break
        q0 = pth[4]; _run_q([np.array(f.state()["q14"]), q0], 0.02, 25); cur = top
    else: return {"ok": False, "why": "vsearch failed (holding)"}
    grip(arm, 0.08); time.sleep(0.8)
    back = T[:3, 3] - 0.08 * T[:3, 2]
    _mv(arm, [pose_th(p) for p in np.linspace(T[:3, 3], back, 4)], 0.02)
    return {"ok": True, "tcp": T[:3, 3].round(4).tolist(), "d": d}


def tilted_post_set(arm, c, n, e, dst, dst_deg=0.0, a_grip=0.081, z_low=0.07, z_air=0.20, grip_n=40, log=print, dry=False,
                    Rs=None, pull=0.0, wr=(0.024, 0.034), zm_min=0.2):
    """Stand a TILTED table_post upright at dst. Default (plate-down post resting tilted; c = plate top-face centre,
    n = unit post axis pointing plate→tenon, e = a plate edge): pinch the column with the hand aligned to the axis
    (tool z = −n, closing axis ∥ ±e or ±n×e, TCP c + a_grip·n). Custom grasp: Rs = list of 3×3 hand rotations, TCP
    = c + a_grip·n (e.g. a LEANING tenon-down post in a frame: c = plate top centre, n = its normal, a_grip=−0.010,
    Rs = plate-pinch hands pitched about the closing axis until reachable, pull=0.04 along n first, wr=(0.06,0.075),
    z_low 0.095). Then rise 4 cm, straighten (n → +z) while carrying at z_air over dst (closing axis tool y at dst_deg, full 360°),
    lower slowly (stop 3) to z_low, open, back up with line(). zm_min: lowest TCP of the joint-move fallback — the HELD post
    hangs z_grip below the TCP and is not collision-checked (keep its bottom above standing posts' tenons 0.116). Verified: tilted plate-down post → C4 (yaw 0.0, ±1 mm)."""
    c = np.asarray(c, float); n = np.asarray(n, float); n /= np.linalg.norm(n); e = np.asarray(e, float)
    e = e - (e @ n) * n; e /= np.linalg.norm(e); p = c + a_grip * n
    def T(R, q): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = q; return M
    if Rs is None: Rs = [np.c_[np.cross(y, -n), y, -n] for y in (e, -e, np.cross(n, e), -np.cross(n, e))]
    a = np.cross(n, [0, 0, 1.0]); s_ = np.linalg.norm(a)
    Rot = _Rk(a / s_, np.arcsin(min(1.0, s_))) if s_ > 1e-6 else np.eye(3)   # maps n → +z
    from scipy.spatial.transform import Rotation as Ro, Slerp
    plan = None
    for R0 in Rs:
        z = R0[:, 2]
        A = chain_to(arm, [T(R0, p - s * z) for s in np.linspace(0.0, 0.08, 5)], ntry=8, clear=True)  # approach along tool z
        if A is None: log("tps no grasp chain", R0[:, 1].round(2)); continue
        R1 = Rot @ R0; yd = np.arctan2(R1[1, 1], R1[0, 1]); dd = (np.radians(dst_deg) - yd + np.pi) % (2 * np.pi) - np.pi
        R1 = _Rk(np.array([0, 0, 1.0]), dd) @ R1; Rm = _Rk(np.array([0, 0, 1.0]), -dd) @ R1   # Rm: straightened, un-yawed
        pp = p + pull * n; up = pp + [0, 0, 0.04]
        seq = [T(R0, p + t * (pp - p)) for t in np.linspace(0.25, 1, 4)] if pull else []
        seq += [T(R0, pp + [0, 0, h]) for h in np.linspace(0.01, 0.04, 3)]
        sl_ = Slerp([0, 1], Ro.from_matrix([R0, Rm]))
        top = np.r_[up[:2], max(z_air, up[2])]
        seq += [T(sl_(t).as_matrix(), up + t * (top - up)) for t in np.linspace(0.1, 1, 10)]   # straighten in place
        j1 = jac_follow(arm, seq, A[0].tolist())
        if not j1["ok"]: log("tps no straighten chain", R0[:, 1].round(2)); continue
        car = [T(_Rk(np.array([0, 0, 1.0]), dd * k) @ Rm, np.r_[_polar(top[:2], np.asarray(dst, float), k, arm), top[2]])
               for k in np.linspace(0.05, 1, 20)]                                              # polar carry, yaw ramp
        low = [T(R1, np.r_[dst, h]) for h in np.linspace(top[2], z_low, 6)][1:]
        j2 = jac_follow(arm, car + low, j1["path"][-1])
        if j2["ok"] and path_clear(*np.array(j1["path"] + j2["path"]).tolist())[0]:
            plan = (A, seq, car, low, None); break
        C = chain_to(arm, low[::-1], ntry=8, clear=True)                                       # else: joint move at height
        if C is None: log("tps no set-down chain", R0[:, 1].round(2)); continue
        q0 = np.array(j1["path"][-1]); g = q0.copy(); sl = slice((arm - 1) * 7, arm * 7); g[sl] = C[-1][sl]
        M = np.array([q0 + (g - q0) * t for t in np.linspace(0, 1, 25)])
        zm = min(float(fk_local(arm, q[sl])[2, 3]) for q in M); ok, b = path_clear(*np.array(j1["path"] + M.tolist()).tolist())
        if not ok or zm < zm_min: log("tps joint move", ok, b, round(zm, 3)); continue
        plan = (A, seq, M, low, C); break
    log("tilted_post_set plan", plan is not None)
    if plan is None or dry: return {"ok": False, "why": "no plan" if plan is None else "dry"}
    A, seq, mid, low, C = plan
    grip(arm, 0.08); _lift(arm)
    W = np.array(f.state()["q14"], float); W[(arm - 1) * 7] = A[-1][(arm - 1) * 7]   # swing the base joint first
    qline(arm, W, zmin=0.1)
    if not qline(arm, A[-1], zmin=0.1).get("ok"):                         # exact grasp branch (jump_to may switch)
        Tapp = np.array(fk_local(arm, A[-1][(arm - 1) * 7:arm * 7]))
        if not jump_to(arm, Tapp, near=np.array(A[-1])).get("ok"): return {"ok": False, "why": "jump"}
    q = np.array(f.state()["q14"]); sl = slice((arm - 1) * 7, arm * 7)
    if np.abs(q[sl] - A[-1][sl]).max() > 0.1: log("tps: different branch after jump; abort"); return {"ok": False, "why": "branch"}
    if not _run_q([list(q) for q in A[::-1]], 0.02, 6): return {"ok": False, "why": "approach fault"}
    grip(arm, 0.0, grip_n); w = _grip_w(arm); log("w", round(w, 4))
    if not wr[0] < w < wr[1]: grip(arm, 0.08); return {"ok": False, "why": f"w {w:.3f}"}
    if not _mv(arm, seq, 0.015, 25): return {"ok": False, "why": "straighten fault (holding)"}
    if C is None:
        if not _mv(arm, mid, 0.03, 25): return {"ok": False, "why": "carry fault (holding)"}
    elif not _run_q([list(map(float, q)) for q in mid], 0.03, 25): return {"ok": False, "why": "joint move fault (holding)"}
    if not _mv(arm, low[:3], 0.03, 25): return {"ok": False, "why": "lower fault (holding)"}
    if not _mv(arm, low[3:], 0.005, 3): return {"ok": False, "why": "low fault (holding)"}
    Tq = np.array(f.fk(q14=f.state()["q14"])["tips"][str(arm)]); log("contact tcp", Tq[:3, 3].round(4))
    grip(arm, 0.08); time.sleep(0.8)
    for h in (0.05, 0.20): line(arm, T(Tq[:3, :3], Tq[:3, 3] + [0, 0, h]), speed=0.03)   # _mv found no chain here
    return {"ok": True, "tcp": Tq[:3, 3].round(4).tolist()}
