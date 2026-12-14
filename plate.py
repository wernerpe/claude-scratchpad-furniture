"""Helpers for the wooden plate stuck in the cardboard box (status and failed approaches: SEMANTIC 'BOX PUSHING /
PLATE REMOVAL'). Ry/pitched: tool poses tilted about world y (also used to rotate a grasp about a hinge or edge line:
M @ Ry(a) @ M^-1 @ T). edge/side_view: measure the plate's +x edge from an arm2 side view. pinch_pose/lock_seesaw/
retreat: arm2's diagonal pinch of the plate's +x top corner, arm1 holding the seesaw, and the way back out.
Every step is slow (guarded steps ~3.5 s): run them inside rs.bg and poll."""
import numpy as np
import rs


def Ry(a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4); R[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]; return R


def pitched(p, t=0.7, yaw=np.pi):
    """Tool pose at p: rs.down(yaw) tilted by t about world y, so tool z = (-sin t, 0, -cos t) (fingers reach toward
    -x and down). yaw pi keeps arm2 near q1 -1.5 with ~0.9 rad joint margins."""
    T = Ry(t) @ rs.down(0, 0, 0, yaw); T[:3, 3] = p; return T


def edge(P, y0=0.50, y1=0.58):
    """Plate edge from a side-view wrist cloud (e.g. arm2 at (0.64,0.54,0.20) looking at (0.40,0.54,0.05)):
    {'plate_x': end-face x, 'plate_top': top z at the edge, 'wall_x': front wall outer face x, 'wall_top': its top z}.
    BIASED: this oblique view reads x ~7 mm too far +x (contact probe: face 0.377 vs 0.384 here), and wall_top is capped
    by the 0.043 filter. Prefer an overhead view (camera >=0.3 m up) or a contact probe for anything that matters."""
    Q = P[(P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 0] > 0.30) & (P[:, 0] < 0.50)]
    up = Q[Q[:, 2] > 0.048]                                   # plate (above the wall top)
    plate_x = float(np.percentile(up[:, 0], 97)); plate_top = float(np.percentile(up[up[:, 0] > plate_x - 0.02, 2], 95))
    wall = Q[(Q[:, 2] > 0.0) & (Q[:, 2] < 0.043)]
    return {"plate_x": round(plate_x, 3), "plate_top": round(plate_top, 3),
            "wall_x": round(float(np.percentile(wall[:, 0], 90)), 3), "wall_top": round(float(np.percentile(wall[:, 2], 99)), 3)}


def pinch_pose(y=0.55, face_x=0.376, zc=0.054, t=0.3, top=0.061, slope=0.25, log=print):
    """Open arm2 and bring it, contact-free, to a diagonal pinch of the plate's +x TOP CORNER (closing axis
    c = (cos t, 0, -sin t)): on closing, the outer finger comes up and inward onto the exposed front face at height zc,
    and the inner finger lands on the top face ~1.3 cm in. TCP = midpoint of the two contacts, so both touch together.
    face_x comes from a CONTACT probe (camera estimates were up to 8 mm too far +x, so the fingers closed in front of
    the corner). Approach: goto 6 cm above, line to 2 cm above, guarded down the rest (a trip = unexpected contact ->
    raise). FAILED 3x: the grip closes to 0 because the inner finger slides along the top face and the corner squeezes
    out (see SEMANTIC). Kept for the geometry/approach code. The +x end seesaws down at ~0.1 N/mm, so lock it (press the -x end with arm1) before gripping.
    Returns the TCP position."""
    c = np.array([np.cos(t), 0, -np.sin(t)]); F = np.array([face_x, y, zc])
    s = (top - zc) / (np.sin(t) + slope * np.cos(t))            # distance along -c to the top face
    G = F - 0.5 * s * c; log("pinch TCP", np.round(G, 4), "contact span", round(s, 4))
    rs.f.grip({"2": {"width": 0.08, "force": 10}})
    for dz, how in ((0.06, "goto"), (0.02, "line")):
        T = pitched(G + [0, 0, dz], t)
        r = rs.goto(2, T, speed=0.06, max_joint=2.0, zmin=0.10) if how == "goto" else rs.line(2, T, n=4, speed=0.03)
        log(how, r.get("ok"), r.get("why", ""))
        if not rs._arrived(r): raise RuntimeError(f"pinch {how} failed")
    s_, pk, _ = rs.guarded(2, np.array([0, 0, -1.0]), 0.02, step=0.004, jump=1.5, thresh=3.0, log=log)
    if pk is not None: raise RuntimeError(f"unexpected contact after {s_:.4f} m (p {pk:.2f})")
    return G


def lock_seesaw(x=0.19, y=0.60, log=print):
    """arm1 (closed hand) presses the plate's low -x end (top ~0.022 at x 0.19) at ~5 N so the +x end cannot drop.
    Keep the press short (sustained presses coincided with driver deaths). Returns the contact z."""
    rs.f.grip({"1": {"width": 0.0, "force": 10}})
    r = rs.hover(1, x, y, 0.20, yaws=(np.pi / 2, np.pi), down_to=0.04, speed=0.06, max_joint=1.5, zmin=0.10)
    if not rs._arrived(r): raise RuntimeError(f"lock hover failed: {r.get('why')}")
    T = rs.state()["T"][1].copy(); T[2, 3] = 0.036
    if not rs._arrived(rs.line(1, T, n=4, speed=0.04)): raise RuntimeError("lock descent failed")
    z, p, _ = rs.guarded_down(1, 0.012, step=0.001, jump=2.0, thresh=4.0, log=log)
    if p is None: raise RuntimeError("lock: no plate found")
    return z


def retreat(log=print):
    """Leave the pitched pose: 10 cm back up the tool axis, then a joint-space hover (Cartesian lifts / rs.ready()
    straight from the pitched pose hit IK branch jumps), then READY."""
    T = rs.state()["T"][2].copy(); T[:3, 3] -= 0.10 * T[:3, 2]
    for tag, r in (("back", lambda: rs.line(2, T, n=6, speed=0.05)),
                   ("hover", lambda: rs.hover(2, 0.60, 0.45, 0.35, zmin=0.10, max_joint=2.0)), ("ready", lambda: rs.ready(2))):
        r = r(); log(tag, r.get("ok"), r.get("why", ""))
        if not rs._arrived(r): raise RuntimeError(f"retreat {tag} failed")


def side_view(tag="edge_px"):
    """arm2 wrist view of the plate's +x edge from (0.64,0.54,0.20) (staged via a hover); returns edge(P).
    Saves snaps/real/<tag>.png/.npz."""
    r = rs.hover(2, 0.60, 0.45, 0.35, zmin=0.10, max_joint=2.0)
    if not rs._arrived(r): raise RuntimeError("side_view hover failed")
    r = rs.peek(2, (0.64, 0.54, 0.20), (0.40, 0.54, 0.05), tag, flip=True, max_joint=1.8)
    if not rs._arrived(r): raise RuntimeError(f"side_view peek failed: {r.get('why')}")
    rs.grab("wrist2", f"{rs.SNAP}/{tag}.npz"); rgb, d, meta, T = rs.load_frame(f"{rs.SNAP}/{tag}.npz")
    return edge(rs.wrist_cloud("wrist2", rgb, d, meta)[0])
