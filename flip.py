"""Roll the upside-down stool onto its legs (two 90-deg tips about parallel axes, like rolling a box).
Stage 1 tips the board about its bottom edge E1 (beyond inserts i, j) until the two legs at E1 touch the table (side pose);
stage 2 continues about the line through those two feet until the far leg lands. One hand holds a far leg from the
side with its tool z PARALLEL to E1, so the whole roll is a planar TCP arc plus a roll about tool z.
Geometry only; motions go through rs (run inside rs.bg). Board 0.225 square, 2 cm thick, inserts on a 0.151 square."""
import time
import numpy as np
import rs

TABLE_Z = 0.011        # support surface = top of the friction MATS (arm2 wrist cloud 0.010-0.011; bare table was -0.008)
TOP_Z = 0.031          # upside-down board's exposed face on the mats (cloud 0.025-0.035) = leg foot plane
HALF_BOARD, HALF_INS = 0.1125, 0.0755
LEG_L, LEG_R = 0.22, 0.015


def rot(p, k, th):
    """4x4 rotation by th about the line through p with unit direction k."""
    k = np.asarray(k, float) / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(p, float) - R @ np.asarray(p, float); return M


def leg_axis(I, c, deg=13.0):
    """Unit axis (pointing away from the board) of a leg threaded at insert I, leaning `deg` radially outward."""
    d = np.asarray(I[:2], float) - c; d /= np.linalg.norm(d); t = np.radians(deg)
    return np.array([d[0] * np.sin(t), d[1] * np.sin(t), np.cos(t)])


def geometry(ins, i, j, deg=13.0, inset=0.005, lift=0.003):
    """Pivot data for rolling over the board edge beyond inserts i, j. Returns dict: c (board centre xy), n (outward
    horizontal normal of E1), k (E1 direction, signed so a +angle rotation about k lifts the far side toward n),
    p1 (point on E1 at table level), feet {i: point, j: point} (leg-end sphere centres; measured AXES if set).
    SAFETY BIAS: the model pivot sits `inset` inward and `lift` up from the true edge, so a pivot error makes the
    real edge LIFT off the table during the roll instead of being driven into it (stiff arm -> reflex)."""
    ins = np.asarray(ins, float)[:, :2]; c = ins.mean(0)
    m = (ins[i] + ins[j]) / 2; n = m - c; n /= np.linalg.norm(n)
    p1 = np.r_[c + n * (HALF_BOARD - inset), TABLE_Z + lift]
    k = np.r_[-n[1], n[0], 0.0]   # k = z x n: rotating +th about k carries +z toward +n
    g = dict(c=c, n=np.r_[n, 0.0], k=k, p1=p1)
    g["feet"] = {q: (lambda f, a: f + (LEG_L - LEG_R) * a)(*leg_line(ins, g, q, deg)) for q in (i, j)}
    return g


def load_model(path="snaps/real/stool_arm2.json", order=("D", "A", "E", "B"), shift=(0.0, 0.0), yaw_deg=0.0):
    """Insert array (4,3) in `order` (sockets without a leg: see LEGS) from a measured stool model, and set AXES.
    What-if planning: the stool is first turned yaw_deg about its board centre, then translated by shift = (dx, dy)."""
    import json
    M = json.load(open(path)); c = np.r_[np.asarray(M["board_centre"], float), 0.0]; R = Rz(np.radians(yaw_deg))
    pt = lambda p: R @ (np.asarray(p, float) - c) + c + np.r_[shift, 0.0]
    ins = np.array([pt(np.r_[M["inserts"][k], 0.005]) for k in order])
    AXES.clear()
    for q, k in enumerate(order):
        if k in M["axes"]: AXES[q] = (pt(np.r_[M["inserts"][k], TOP_Z]), R @ np.asarray(M["axes"][k], float))
    return ins


def stage1_angle(g):
    """Angle about E1 at which the E1-side leg ends touch the table."""
    for th in np.radians(np.arange(60, 120, 0.2)):
        M = rot(g["p1"], g["k"], th)
        if min((M @ np.r_[f, 1])[2] for f in g["feet"].values()) - LEG_R <= TABLE_Z: return th
    return None


def pose_at(g, G, th, th1):
    """Hand pose for total roll angle th (stage 1 up to th1 about E1, then about the feet line)."""
    if th <= th1: return rot(g["p1"], g["k"], th) @ G
    M1 = rot(g["p1"], g["k"], th1)
    f2 = np.mean([(M1 @ np.r_[f, 1])[:3] for f in g["feet"].values()], 0); f2[2] = TABLE_Z + LEG_R
    return rot(f2, g["k"], th - th1) @ M1 @ G


def side_grasp(point, u, back=0.02):
    """Horizontal side grasp of a near-vertical leg at `point`: tool z = u (horizontal), closing axis horizontal, tool
    x down; TCP `back` past the leg axis."""
    u = np.asarray(u, float); u = u / np.linalg.norm(u); y = np.array([-u[1], u[0], 0.0]); T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, u), y, u], 1); T[:3, 3] = np.asarray(point, float) + back * u; return T


def _tr(p):
    T = np.eye(4); T[:3, 3] = p; return T


def Rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def far_end_z(g, th, th1, foot):
    """z of the bottom of a far leg's end sphere (foot) at roll angle th: landing when it reaches TABLE_Z."""
    return pose_at(g, _tr(foot), th, th1)[2, 3] - LEG_R


LEGS = (0, 1, 3)   # model indices that carry a leg (default: idx2 = the empty socket); (0, 1, 2, 3) with all four
AXES = {}   # measured leg axes {idx: (foot point (3,), unit axis (3,))}; override the modelled radial lean


def leg_line(ins, g, idx, deg=13.0):
    """(foot point at the board face, unit axis) of the leg at insert idx: measured (AXES) or modelled."""
    if idx in AXES: return np.asarray(AXES[idx][0], float), np.asarray(AXES[idx][1], float)
    return np.r_[np.asarray(ins)[idx, :2], TOP_Z], leg_axis(np.asarray(ins)[idx], g["c"], deg)


def grasp(ins, g, idx, s, alpha_deg, hand_flip=False, back=0.02, deg=13.0):
    """Side grasp of the leg at insert idx, s m along its axis, horizontal tool z = Rz(alpha) @ k. hand_flip: the same
    physical grasp turned 180 deg about tool z (tool x UP): a different IK branch (the default one sent arm2 into an
    exotic branch whose entry tripped cartesian reflexes)."""
    A, ax = leg_line(ins, g, idx, deg)
    T = side_grasp(A + s * ax, Rz(np.radians(alpha_deg)) @ g["k"], back)
    if hand_flip: T[:3, :2] *= -1
    return T


def corner_grasp(ins, g, idx, depth=0.035, inset=0.015, z=0.0, alpha_deg=0.0):
    """Board-corner pinch for stage 2 (board vertical in the side pose): tool z = +-k along the far edge into the
    board from the corner beyond insert idx (the corner whose edge runs along k), closing axis = board normal, TCP
    `depth` along the approach (alpha rotates it within the board plane) and `inset` in from the far edge, at mid-thickness z (flat-board frame)."""
    ins = np.asarray(ins, float)[:, :2]; c = g["c"]; corner = c + (ins[idx] - c) * HALF_BOARD / HALF_INS
    u = g["k"] if (ins[idx] - c) @ g["k"][:2] < 0 else -g["k"]   # point from the corner into the edge
    u = Rz(np.radians(alpha_deg)) @ u                              # alpha: diagonal approach within the board plane
    y = np.array([0, 0, 1.0]); T = np.eye(4); T[:3, :3] = np.stack([np.cross(y, u), y, u], 1)
    T[:3, 3] = np.r_[corner, z] + depth * u + inset * g["n"]; return T


def plan(arm, g, G, ths_deg, th1, q0="any", max_step=0.3):
    """plan_poses chain for the hand through roll angles ths_deg (None if none)."""
    return rs.plan_poses(arm, [pose_at(g, G, np.radians(t), th1) for t in ths_deg], q0=q0, max_step=max_step)


def back_off(T, d=0.10):
    """Pose moved d m back along its own -tool z (pre-grasp / retreat of a side grasp)."""
    P = np.array(T, float).copy(); P[:3, 3] -= d * P[:3, 2]; return P


M_BOARD, M_LEG = 0.6, 0.1   # kg, estimated (not weighed)


def com(ins, g, legs=None, deg=13.0):
    """Stool centre of mass in the flat (upside-down) frame: board centre + leg midpoints."""
    legs = LEGS if legs is None else legs; pts = [(M_BOARD, np.r_[g["c"], TOP_Z - 0.01])]
    pts += [(M_LEG, np.r_[np.asarray(ins)[q, :2], TOP_Z] + 0.11 * leg_axis(np.asarray(ins)[q], g["c"], deg)) for q in legs]
    return sum(m * p for m, p in pts) / sum(m for m, _ in pts)


def balance_angles(ins, g, th1, legs=None):
    """(stage-1 angle where the COM passes over E1, stage-2 angle where it passes over the feet line)."""
    C = com(ins, g, legs); n = g["n"]; out = []
    M1 = rot(g["p1"], g["k"], th1)
    f2 = np.mean([(M1 @ np.r_[f, 1])[:3] for f in g["feet"].values()], 0)
    for piv, lo, hi in ((g["p1"], 0, th1), (f2, th1, np.pi)):
        for th in np.linspace(lo, hi, 400):
            if (pose_at(g, _tr(C), th, th1)[:3, 3] - piv) @ n > 0: out.append(np.degrees(th)); break
        else: out.append(None)
    return out


def _up(T, d):
    P = np.array(T, float).copy(); P[2, 3] += d; return P


def stage1_poses(ins, g, th1, cand, end=76, retreat=0.0):
    """Waypoints of a stage-1 grasp cand (idx, s, alpha): 3 top-down approach poses, pre-grasp, roll 0..end (4 deg steps),
    and an optional open-hand retreat."""
    G = grasp(ins, g, *cand); pre = back_off(G, 0.08)
    lst = [_up(pre, 0.10), _up(pre, 0.05), pre, back_off(G, 0.04)] + [pose_at(g, G, np.radians(t), th1) for t in range(0, end + 1, 4)]
    if retreat: E = pose_at(g, G, np.radians(end - end % 4), th1); lst += [back_off(E, retreat / 2), back_off(E, retreat)]
    return lst

def reach_report(arm, poses, n_theta=91):
    """Number of free in-limit IK samples per waypoint (0 = that pose is unreachable): tells WHY plan_poses found no chain
    (an unreachable layer vs. layers that exist but don't connect within max_step)."""
    q0 = rs.state()["q"]
    return [len(rs._ik_ok(arm, T, q0, n_theta)) for T in poses]

def entry_path(arm, T_target, n_rot=5, n_tr=5, q0=None):
    """Joint chain from the arm's live pose to T_target: first ROTATE IN PLACE (slerp, at the live position, which
    should be high above the stool) to T_target's orientation, then translate in a straight line. plan_poses changes
    IK branch in small steps; a direct goto to the stage-1 approach swept arm2 through arm1, and a joint slerp+lerp
    had unreachable middle layers. Returns the q14 path (starting with the live q) or None."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    st = rs.state(); T0 = st["T"][arm]; q0 = st["q"] if q0 is None else q0
    sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T_target[:3, :3]]))
    def mk(R, p): T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T
    poses = [mk(sl([s]).as_matrix()[0], T0[:3, 3]) for s in np.linspace(0, 1, n_rot + 1)[1:]]
    poses += [mk(T_target[:3, :3], (1 - s) * T0[:3, 3] + s * T_target[:3, 3]) for s in np.linspace(0, 1, n_tr + 1)[1:]]
    return rs.plan_poses(arm, poses, q0=q0, max_step=0.3)

def plan_stage1(ins, g, th1, arm=2, cands=((3, 0.08, 20), (3, 0.12, 20), (3, 0.08, 0), (3, 0.08, 40), (3, 0.12, -20)), end=76, retreat=0.0):
    """First grasp (idx, s, alpha) whose top-down approach (10 cm above the pre-grasp) + roll to `end` deg (+ an open-hand
    retreat of `retreat` m along -tool z there) chains. Returns (cand, path, poses) or Nones; reach path[0] with
    rs.goto(arm, poses[0], g=path[0]) (checked swing/zmin/gap), not a raw _move."""
    for cand in cands:
        lst = stage1_poses(ins, g, th1, cand, end, retreat)
        p = rs.plan_poses(arm, lst, q0="any", max_step=0.3)
        if p is not None: return tuple(cand), p, lst
    return None, None, None


def gap_ok(arm, path, min_gap=0.03, log=print):
    """Refuse a planned q14 path whose two-arm gap falls under min_gap (rs.path_report)."""
    r = rs.path_report(path, arm); log("report", r)
    if r["arm_arm"] < min_gap: raise SystemExit("arms too close")


def grasp_leg(arm, ins, g, th1, cand, end, entry_idx=1, push=0.015, min_gap=0.03, switch_up=0.28, switch_off=(0.0, 0.0), log=print):
    """Open, reach the stage1_poses entry waypoint `entry_idx` (rotate-in-place entry_path, else an IK-branch switch
    high up into the branch of a dry plan of the whole approach + roll to `end` deg), approach, guarded push along
    tool z (closes the gap the plan leaves; the stool slides at ~2.5-4 N), grip 20 N. Returns the ACTUAL grasp pose
    (roll from it: rigid in the stool frame). Raises SystemExit on any refusal / a missed leg."""
    poses = stage1_poses(ins, g, th1, cand, end); k = entry_idx
    rs.grip(arm, 0.08, force=10); time.sleep(1.5)
    if rs.state()["hands"][str(arm)]["width_m"] < 0.07: raise SystemExit("jaws not open")
    E = entry_path(arm, poses[k], n_rot=12, n_tr=6)
    if E is not None:
        gap_ok(arm, E, min_gap, log)
        if not rs._arrived(rs._move(E, speed=0.04)): raise SystemExit("entry")
    else:
        log("branch switch"); switch_to(arm, poses[k], poses[k + 1:], up=switch_up, off=switch_off)
    path = rs.plan_poses(arm, poses[k:5], q0=rs.state()["q"], max_step=0.3)   # [live, poses[k..4]]
    if path is None: raise SystemExit("no approach chain from the live entry pose")
    gap_ok(arm, path, min_gap, log)
    if not rs._arrived(rs._move(path[:-1], speed=0.02)): raise SystemExit("pre-grasp")
    if not rs._arrived(rs._move([rs.state()["q"], path[-1]], speed=0.01)): raise SystemExit("grasp pose")
    d = rs.state()["T"][arm][:3, 2].copy()
    if abs(d[2]) > 0.2: raise SystemExit("tool z not horizontal")
    if push: log("push", rs.guarded(arm, d, push, thresh=2.0, jump=1.0, log=log)[:2])
    rs.grip(arm, 0.0, force=20); time.sleep(2.0); w = rs.state()["hands"][str(arm)]["width_m"]; log("jaw", w)
    if w < 0.001: raise SystemExit("missed the leg")
    return rs.state()["T"][arm].copy()



def top_grasp(ins, g, idx, depth=0.04, spin_deg=0.0):
    """Deep TOP grasp of the leg at insert idx (stage 1 alternative to the side grasp): tool z down the leg axis, TCP
    `depth` below the leg top, closing axis = the roll direction n (projected normal to the leg) turned spin_deg about
    the leg. The stool pivots on E1, so the grasp POINT alone fixes the roll angle (no grasp torque needed); the load
    along the leg stays ~2-3 N. Natural top-down IK for both arms (the side grasps needed exotic arm2 branches)."""
    A, ax = leg_line(ins, g, idx); top = A + LEG_L * ax; z = -ax
    y = g["n"] - (g["n"] @ z) * z; y /= np.linalg.norm(y); y = Rz(0) @ y
    c, s_ = np.cos(np.radians(spin_deg)), np.sin(np.radians(spin_deg)); y = c * y + s_ * np.cross(z, y)
    T = np.eye(4); T[:3, :3] = np.stack([np.cross(y, z), y, z], 1); T[:3, 3] = top + depth * z; return T


def top_poses(ins, g, th1, idx, depth, spin_deg, end):
    """Stage-1 waypoints of a top grasp: 10 / 5 cm above along the leg axis, the grasp, roll 0..end (4 deg steps)."""
    G = top_grasp(ins, g, idx, depth, spin_deg); up = lambda d: (lambda T: (T.__setitem__((slice(0, 3), 3), T[:3, 3] - d * T[:3, 2]), T)[1])(G.copy())
    return [up(0.10), up(0.05), G] + [pose_at(g, G, np.radians(t), th1) for t in list(range(4, end, 4)) + [end]]


def edge_pinch(ins, g, depth=0.04, along=0.0, z=0.004):
    """Pinch of the board's FAR edge (opposite E1) for stage 2: in the flat frame tool z = +n (into the board from the
    far edge), closing axis = board normal; in the side pose this is a TOP-DOWN pinch of the board's upper edge.
    `along` shifts it along k (away from a far leg), `depth` = how far the fingers reach in past the edge."""
    c = np.r_[g["c"], z]; n = g["n"]; y = np.array([0, 0, 1.0]); T = np.eye(4)
    T[:3, :3] = np.stack([np.cross(y, n), y, n], 1); T[:3, 3] = c - (HALF_BOARD - depth) * n + along * g["k"]; return T


def stage2_grasp(ins, g, cand, min_clear=0.0):
    """Hand pose (flat-stool frame) of a stage-2 cand: ('P', depth, along) top-down edge pinch, ('A', s, alpha) side grasp
    of leg idx3, ('C', 0, alpha) board corner idx2. None if an 'A' grasp is closer than min_clear to the stool."""
    kind, s, al = cand
    G = {"A": lambda: grasp(ins, g, 3, s, al), "C": lambda: corner_grasp(ins, g, 2, alpha_deg=al),
         "P": lambda: edge_pinch(ins, g, s, al)}[kind]()
    return None if kind == "A" and hand_clear(G, ins, g, 3) < min_clear else G

def stage2_poses(ins, g, th1, G, end=183, retreat=0.0):
    """Stage-2 waypoints for grasp G: 2 approach poses, the side pose, roll angles to `end`, optional retreat."""
    T1 = np.degrees(th1); P = pose_at(g, G, th1, th1)
    lst = [back_off(P, 0.10), back_off(P, 0.05)] + [pose_at(g, G, np.radians(t), th1) for t in np.r_[T1, np.arange(88, end, 4), end]]
    if retreat: lst += [back_off(lst[-1], retreat / 2), back_off(lst[-1], retreat)]
    return lst

def plan_stage2(ins, g, th1, arm=2, cands=(("P", 0.04, 0.0), ("A", 0.06, -20), ("A", 0.10, 0), ("C", 0, -45)), end=183, min_clear=0.0,
                retreat=0.0):
    """First stage-2 grasp (see stage2_grasp) whose approach (back 10 cm) + roll from the side pose to `end` deg chains
    (end ~ balance + 8: past the balance angle gravity lands it; + an open-hand retreat of `retreat` m along -tool z there).
    Path: 2 approach poses, the side pose, the roll angles, then the 2 retreat poses. Returns (cand, path, poses) or Nones."""
    for cand in cands:
        G = stage2_grasp(ins, g, cand, min_clear)
        if G is None: continue
        lst = stage2_poses(ins, g, th1, G, end, retreat)
        p = rs.plan_poses(arm, lst, q0="any", max_step=0.3)
        if p is not None: return tuple(cand), p, lst
    return None, None, None

def _hand_boxes():
    """(hx, hy, z0, z1) tool-frame boxes of the measured OPEN fin-ray hand (fingers.profile, one per 1 cm height band)."""
    import fingers
    return [(max(abs(r[1]), abs(r[2])), max(abs(r[3]), abs(r[4])), -(r[0] + 0.01), -r[0]) for r in fingers.profile("open")]

HAND_BOXES = _hand_boxes()

def hand_clear(T, ins, g, held, deg=13.0, n=6):
    """Min distance (m) from the hand boxes at tool pose T (flat-stool frame) to the stool: legs other than `held`
    (cylinders r LEG_R) and the board slab. Negative = collision. The grasp is rigid, so this holds for the whole roll."""
    ins = np.asarray(ins, float); pts = []
    for hx, hy, z0, z1 in HAND_BOXES:
        for a in np.linspace(-hx, hx, n):
            for b in np.linspace(-hy, hy, n):
                for z in np.linspace(z0, z1, n): pts.append(T[:3, :3] @ np.r_[a, b, z] + T[:3, 3])
    P = np.array(pts); best = np.inf
    for q in range(len(ins)):
        if q == held or q not in LEGS: continue
        a0, ax = leg_line(ins, g, q, deg)
        t = np.clip((P - a0) @ ax, 0, LEG_L); d = np.linalg.norm(P - a0 - t[:, None] * ax, axis=1) - LEG_R
        best = min(best, d.min())
    loc = (P[:, :2] - g["c"]) @ np.array([[np.cos(np.radians(0)), 0], [0, 1]])   # board as a disc-ish square check below
    R = np.c_[g["n"][:2], g["k"][:2]]; uv = np.abs((P[:, :2] - g["c"]) @ R)
    inside = (uv.max(1) < HALF_BOARD)
    dz = np.where(inside, P[:, 2] - TOP_Z, np.inf)
    return float(min(best, dz.min()))


def measure(npz, out="snaps/real/stool_arm2.json", empty_hint=None, roi=None):
    """Fit the UPSIDE-DOWN stool in an overhead arm2 wrist frame (rs.grab npz): board square from wood-coloured points at
    board height (largest blob, min-area rectangle), inserts 0.0755 in from the centre along the board axes, leg tops
    (cap centroid near the top within 12 cm of each insert) -> axes. The insert with no leg is 'E'; 'D' is diagonal to
    it, and 'A' / 'B' are the other two, labelled so that A, D, B run counter-clockwise (+y side first). Writes `out`.
    roi=(x, y, r): only board points within r of (x, y) (the brown box lid also passes the wood filter)."""
    import json
    from scipy import ndimage
    rgb, d, meta, _ = rs.load_frame(npz); P, C = rs.wrist_cloud("wrist2", rgb, d, meta); C = C.astype(int)
    from matplotlib.colors import rgb_to_hsv
    S = rgb_to_hsv(np.clip(C, 0, 255) / 255.0)[:, 1] * 255   # pale wood S 70-145, brown cardboard 155-180 (leg.lying_rgb)
    m = (P[:, 2] > TABLE_Z + 0.008) & (P[:, 2] < TOP_Z + 0.012) & (C[:, 0] - C[:, 2] > 40) & (S < 150)
    if roi is not None: m &= np.linalg.norm(P[:, :2] - roi[:2], axis=1) < roi[2]   # (x, y, r): ignore the mailer box
    B = P[m]
    lo = B[:, :2].min(0); ij = np.floor((B[:, :2] - lo) / 0.004).astype(int)
    G = np.zeros(ij.max(0) + 1, bool); G[ij[:, 0], ij[:, 1]] = True; G = ndimage.binary_closing(G, iterations=2)
    G = ndimage.binary_opening(G, iterations=5)   # drop lying 3 cm dowels touching the board (2 cm erosion)
    lab, _ = ndimage.label(G); L = lab[ij[:, 0], ij[:, 1]]; k = np.bincount(L[L > 0]).argmax(); B = B[L == k]
    best = None
    for th in np.radians(np.arange(0, 90, 0.5)):
        u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
        a0, a1 = np.percentile(B[:, :2] @ u, [0.3, 99.7]); b0, b1 = np.percentile(B[:, :2] @ v, [0.3, 99.7])
        if best is None or (a1 - a0) * (b1 - b0) < best[0]: best = ((a1 - a0) * (b1 - b0), th, u, v, (a0 + a1) / 2, (b0 + b1) / 2, a1 - a0, b1 - b0)
    _, th, u, v, ca, cb, sa, sb = best; c = u * ca + v * cb
    ins = [c + HALF_INS * (su * u + sv * v) for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))]   # CCW
    tops = []
    for I in ins:
        q = P[(np.linalg.norm(P[:, :2] - I, axis=1) < 0.12) & (P[:, 2] > 0.05) & (P[:, 2] < 0.30)]
        if len(q) < 150: tops.append(None); continue
        zt = np.percentile(q[:, 2], 99.5); tops.append(q[q[:, 2] > zt - 0.012].mean(0))
    e = [i for i, t in enumerate(tops) if t is None]
    if len(e) == 1: e = e[0]; names = {e: "E", (e + 2) % 4: "D", (e + 1) % 4: "B", (e + 3) % 4: "A"}
    else: names = {i: f"I{i}" for i in range(4)}   # not a 3-leg stool: plain CCW labels, empties = no leg_tops entry
    M = {"frame": f"arm2 wrist camera ({npz})", "board_centre": c.round(4).tolist(), "board_yaw_deg": round(float(np.degrees(th)), 1),
         "board_sides": [round(float(sa), 4), round(float(sb), 4)], "board_top_z": round(float(np.median(B[:, 2])), 4), "empty": "E",
         "inserts": {names[i]: ins[i].round(4).tolist() for i in range(4)}, "leg_tops": {}, "axes": {}}
    for i, t in enumerate(tops):
        if t is None: continue
        a = np.r_[t[:2] - ins[i], t[2] - TOP_Z]; M["leg_tops"][names[i]] = t.round(4).tolist(); M["axes"][names[i]] = (a / np.linalg.norm(a)).round(4).tolist()
    json.dump(M, open(out, "w"), indent=1); return M


def remeasure(npz, ref, out):
    """measure() a new overhead frame of the upside-down stool, then carry the LABELS of a reference model json over
    (nearest insert after centring both square fits) and refit leg tops/axes from the cloud (each leg's top = 97th-pct
    points above z 0.15 within 12 cm of its insert): measure() alone labels arbitrarily when a leg top is missed."""
    import json
    M = measure(npz, out=out); M = json.load(open(out)); R = json.load(open(ref))
    cm, cr = np.mean(list(M["inserts"].values()), 0), np.mean(list(R["inserts"].values()), 0)
    lab = {k: min(R["inserts"], key=lambda j: np.linalg.norm(np.subtract(v, cm) - np.subtract(R["inserts"][j], cr)))
           for k, v in M["inserts"].items()}
    if len(set(lab.values())) != 4: raise RuntimeError(f"ambiguous relabel {lab}")
    rgb, d, meta, _ = rs.load_frame(npz); P, _ = rs.wrist_cloud("wrist2", rgb, d, meta)
    ins, tops, axes = {}, {}, {}
    for k, v in M["inserts"].items():
        Q = P[(np.linalg.norm(P[:, :2] - v, axis=1) < 0.12) & (P[:, 2] > 0.15) & (P[:, 2] < 0.26)]
        j = lab[k]; ins[j] = v
        if len(Q) < 20:   # top hidden (arm2's own fingers): keep the reference axis turned by the yaw change
            a = np.radians(M["board_yaw_deg"] - R["board_yaw_deg"]); a = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
            axes[j] = (Rz(a) @ np.asarray(R["axes"][j], float)).round(4).tolist(); tops[j] = None; continue
        top = np.r_[Q[Q[:, 2] > np.percentile(Q[:, 2], 97)][:, :2].mean(0), np.percentile(Q[:, 2], 99)]
        ax = top - np.r_[v, M["board_top_z"]]; tops[j], axes[j] = top.round(4).tolist(), (ax / np.linalg.norm(ax)).round(4).tolist()
    M.update(inserts=ins, leg_tops=tops, axes=axes, empty=None, note=f"labels carried over from {ref}")
    json.dump(M, open(out, "w"), indent=1); return M

def landing_centre(g, th1):
    """Board-centre xy after the full roll (stool standing)."""
    return pose_at(g, _tr(np.r_[g["c"], 0.004]), np.pi, th1)[:2, 3]


def search(cases, model="snaps/real/stool_now3.json", out="snaps/real/flip_search.json", log=print, margin=8):
    """What-if flip search. cases: (order, yaw_deg, dx, dy); the roll tips over the edge beyond order[0], order[1]
    (order[2] = empty socket, order[3] = the far leg). Stage 2 only has to reach the balance angle + `margin` deg.
    Writes rows {case, land, th1, bal, s1_<arm>, s2_<arm>} to `out` as it goes."""
    import json
    rows = []
    for order, yaw, dx, dy in cases:
        ins = load_model(model, order=order, shift=(dx, dy), yaw_deg=yaw); g = geometry(ins, 0, 1); th1 = stage1_angle(g)
        bal = balance_angles(ins, g, th1)
        r = dict(case=[order, yaw, dx, dy], land=landing_centre(g, th1).round(3).tolist(), th1=round(np.degrees(th1), 1),
                 bal=[round(b, 1) if b else None for b in bal])
        for arm in (1, 2):
            r[f"s1_{arm}"] = plan_stage1(ins, g, th1, arm=arm)[0]
            r[f"s2_{arm}"] = plan_stage2(ins, g, th1, arm=arm, end=int(bal[1] + margin))[0] if bal[1] else None
        rows.append(r); log(r); json.dump(rows, open(out, "w"), default=str)
    return rows

def run_roll(arm, path, idx, speed=0.015, f_max=25.0, chunk=3, rev_n=None, log=print):
    """Drive a held roll along planned q14 waypoints path[idx] in chunks, checking after each chunk that the move
    arrived, the wrench change stays < f_max N and the jaw did not change (> 4 mm = lost/re-homed). Raises
    SystemExit (still holding) on any violation. The stage-1 arm2 roll ran like this to 72 deg at 4-14 N.
    rev_n: BALANCE STOP. The force change projected on the hand's motion direction (measured at rest after each chunk)
    keeps the sign of the first chunk while the hand lifts the stool; once it has REVERSED by more than rev_n N the
    COM is past the pivot (the model's balance angles were ~6+ deg too early on the real stool) -> return early.
    Returns (last path index reached, past balance?)."""
    w = rs.state()["hands"][str(arm)]["width_m"]; W0, _ = rs.wrench(arm, 3); s0 = None
    for k in range(0, len(idx), chunk):
        ch = idx[k:k + chunk]; p0 = rs.state()["T"][arm][:3, 3]
        r = rs._move([rs.state()["q"]] + [path[i] for i in ch], speed=speed, stop_force=30.0)
        W, _ = rs.wrench(arm, 2); dF = W[3:] - W0[3:]; wj = rs.state()["hands"][str(arm)]["width_m"]
        t = rs.state()["T"][arm][:3, 3] - p0; proj = float(dF @ t / max(np.linalg.norm(t), 1e-6))
        s0 = s0 if s0 is not None else (np.sign(proj) or 1.0)
        log("to", ch[-1], rs._arrived(r), r.get("why") or "", "dF", np.round(dF, 1), "along %+.2f" % proj, "jaw %.4f" % wj)
        if not rs._arrived(r): raise SystemExit("roll move failed: holding")
        if np.linalg.norm(dF) > f_max: raise SystemExit(f"force {np.linalg.norm(dF):.1f} N: holding")
        if abs(wj - w) > 0.004: raise SystemExit("jaw changed: lost or re-homed")
        if rev_n is not None and k > 0 and s0 * proj < -rev_n: log("past balance at", ch[-1]); return ch[-1], True
    return idx[-1], False


def release_and_retreat(arm, d=0.02, rev_ok=True, log=print):
    """Open the hand at the current (past-balance) roll pose and back off d m along -tool z (straight line)."""
    if not rev_ok: raise SystemExit("no balance reversal at the planned end: HOLDING (roll back along the path or re-plan)")
    rs.grip(arm, 0.08, force=10); time.sleep(2.0)
    r = rs.line(arm, back_off(rs.state()["T"][arm], d), n=3, speed=0.02); log("retreat", rs._arrived(r), r.get("why") or "")

def side_edge(ins, g, th1):
    """Predicted top (far) board edge in the side pose: (mid point, unit direction k)."""
    m = np.r_[g["c"] - HALF_BOARD * g["n"][:2], 0.004]
    return pose_at(g, _tr(m), th1, th1)[:3, 3], g["k"]


def fit_side(npz, model, order, yaw=0.0, shift=(0.0, 0.0), half=0.06, slab=0.03, iters=3, log=print):
    """Re-locate the stool in the SIDE pose (after stage 1) from an overhead wrist2 frame: cloud points in a slab
    around the predicted top board edge (|along k| < half, i.e. between the far legs; |across| < slab; z within 4 cm
    below the edge) -> top-edge points (top 8 mm) -> line fit; the model's (yaw, shift) is corrected so its predicted
    edge matches. Returns (yaw_deg, (dx, dy), measured edge mid, measured edge z)."""
    P = rs.wrist_cloud("wrist2", *rs.load_frame(npz)[:3])[0]; shift = np.asarray(shift, float)
    for _ in range(iters):
        ins = load_model(model, order=order, shift=shift, yaw_deg=yaw); g = geometry(ins, 0, 1); th1 = stage1_angle(g)
        m, k = side_edge(ins, g, th1); nrm = np.r_[-k[1], k[0], 0.0]
        d = P - m; a, c = d @ k, d @ nrm
        q = P[(np.abs(a) < half) & (np.abs(c) < slab) & (d[:, 2] > -0.04) & (d[:, 2] < 0.04)]
        if len(q) < 50: raise RuntimeError(f"fit_side: only {len(q)} points near the predicted edge")
        top = q[q[:, 2] > np.percentile(q[:, 2], 98) - 0.008]
        c0 = top[:, :2].mean(0); U, S, Vt = np.linalg.svd(top[:, :2] - c0); kd = Vt[0] * np.sign(Vt[0] @ k[:2])
        dyaw = np.degrees(np.arctan2(kd[1], kd[0]) - np.arctan2(k[1], k[0]))
        if len(top) < 30 or S[0] < 3 * S[1]: dyaw = 0.0   # too few / not line-like: translation only
        off = (c0 - m[:2]) @ nrm[:2]   # move only ACROSS the edge (along it the mid point is not observed)
        yaw += dyaw; shift = shift + off * nrm[:2]
        log("fit_side n", len(top), "dyaw", round(dyaw, 1), "across mm", round(off * 1e3, 1), "edge z", round(float(np.median(top[:, 2])), 3))
    return yaw, tuple(np.round(shift, 4)), c0, float(np.median(top[:, 2]))


def pinch_pose(c, normal, edge_z, depth=0.04):
    """Top-down pinch of a VERTICAL board's top edge (stool on its side): TCP `depth` below the edge at c (xy),
    tool z down, closing axis (tool y) along the board normal (xy)."""
    y = np.r_[np.asarray(normal, float)[:2], 0.0]; y /= np.linalg.norm(y); z = np.array([0.0, 0.0, -1.0])
    T = np.eye(4); T[:3, :3] = np.stack([np.cross(y, z), y, z], 1); T[:3, 3] = np.r_[c[0], c[1], edge_z - depth]; return T

def pinch_turn(arm, c, normal, edge_z, deg, depth=0.04, step=10, f_max=20.0, log=print):
    """Turn a side-lying stool about the vertical through its top-edge centre c by `deg` (+ = CCW from above):
    pinch the edge (pinch_pose), rotate in `step`-deg chunks (plan_poses chain, force/jaw guarded like run_roll,
    raises SystemExit while still holding), then open and lift 10 cm. The board edge and lower feet slide on the table."""
    T0 = pinch_pose(c, normal, edge_z, depth); hov = T0.copy(); hov[2, 3] += 0.12
    rs.grip(arm, 0.08, force=10); time.sleep(1.5)
    if rs.state()["hands"][str(arm)]["width_m"] < 0.07: raise SystemExit("jaws not open")
    if not rs._arrived(rs.goto(arm, hov, max_joint=2.6, zmin=0.25, speed=0.05)): raise SystemExit("hover above the edge")
    if not rs._arrived(rs.line(arm, T0, n=6, speed=0.02)): raise SystemExit("descent onto the edge")
    # the fin-ray tips meet below a 2 cm board, so the jaw reads ~0 even when it is held: test by weight instead
    W0, _ = rs.wrench(arm, 3); rs.grip(arm, 0.0, force=20); time.sleep(2.0)
    up = rs.state()["T"][arm].copy(); up[2, 3] += 0.004
    if not rs._arrived(rs.line(arm, up, n=2, speed=0.01)): raise SystemExit("lift test move")
    W1, _ = rs.wrench(arm, 3); dfz = W1[5] - W0[5]; log("pinch jaw", round(rs.state()["hands"][str(arm)]["width_m"], 4), "lift dFz %+.1f" % dfz)
    if not rs._arrived(rs.line(arm, T0, n=2, speed=0.01)): raise SystemExit("set back down")
    if dfz < 1.5: raise SystemExit("board edge not held (no weight on a 4 mm lift)")
    p = np.r_[c[0], c[1], 0.0]; angs = list(np.arange(step, abs(deg), step)) + [abs(deg)]
    poses = [rot(p, np.array([0, 0, np.sign(deg)]), np.radians(a)) @ T0 for a in angs]
    path = rs.plan_poses(arm, poses, q0=rs.state()["q"], max_step=0.3)
    if path is None: raise SystemExit("no turn chain (still holding)")
    run_roll(arm, path, list(range(1, len(path))), chunk=1, f_max=f_max, log=log)
    rs.grip(arm, 0.08, force=10); time.sleep(2.0)
    T = rs.state()["T"][arm].copy(); T[2, 3] += 0.10; return rs.line(arm, T, n=3, speed=0.03)



def switch_to(arm, T, rest=(), up=0.32, zmin=0.2, off=(0.0, 0.0)):
    """Reach free-space pose T in the IK branch that chains on through `rest` (the later approach/roll poses) when no
    smooth path exists from the live branch: plan [switch pose `up` m above T (+ xy `off`), straight descent to T,
    *rest] with q0="any", joint-move to the plan's first config (directly, else via rs.via_path), then follow the
    planned descent to T. *verified* arm2 stool flip: up 0.32, off (0,0) (the direct joint move dipped to 0.10; via ok).
    Raises SystemExit on a refusal."""
    Th = T.copy(); Th[2, 3] += up; Th[:2, 3] += off
    desc = [T.copy() for _ in range(7)]
    for D, a in zip(desc, np.linspace(0, 1, 7)): D[:3, 3] = (1 - a) * Th[:3, 3] + a * T[:3, 3]
    P = rs.plan_poses(arm, desc + list(rest), q0="any", max_step=0.3)
    if P is None: raise SystemExit("no chain through the switch pose")
    q = rs.state()["q"]
    if rs.goto(arm, Th, g=P[0], max_joint=3.3, zmin=zmin, q0=q, dry=True).get("ok"):
        r = rs.goto(arm, Th, g=P[0], max_joint=3.3, zmin=zmin, speed=0.04)
    else:
        wp = rs.via_path(arm, P[0], zmin)
        if wp is None: raise SystemExit("no via path to the switch config")
        r = rs._move(wp, speed=0.04)
    if not rs._arrived(r): raise SystemExit("switch config")
    if not rs._arrived(rs._move([rs.state()["q"]] + list(P[1:len(desc)]), speed=0.03)): raise SystemExit("switch descent")

def grasp_roll(arm, G, pivot, axis, end, step=4, retreat=0.06, f_max=25.0, rev_n=1.0, min_jaw=0.001, q_hov=None, log=print):
    """Grasp a side-lying stool at pose G (a horizontal leg: TCP >=2.5 cm past its axis, the tips squeeze it out; or the
    board's vertical side edge, a plate pinch reads jaw ~0: min_jaw=-1) (tool z ALONG the roll axis, so the roll torque is about
    the approach axis, which the fin-ray pads resist; about the closing axis the leg pivots in the grasp and the stool
    lags the hand) and roll the stool about the line (pivot, axis) to `end` deg. Approach: 0.35 m above the 8 cm
    pre-grasp, down, then in along tool z. Opens only once the force along the motion has reversed (past balance),
    then backs off `retreat` along -tool z and lifts. Raises SystemExit (still holding) otherwise."""
    pre = back_off(G, 0.08); hov = pre.copy(); hov[2, 3] = max(0.35, pre[2, 3] + 0.1)
    rs.grip(arm, 0.08, force=10); time.sleep(1.5)
    if rs.state()["hands"][str(arm)]["width_m"] < 0.07: raise SystemExit("jaws not open")
    if q_hov is not None:   # enter the branch planned by stage2_plan
        if not rs._arrived(rs.goto(arm, hov, g=q_hov, max_joint=2.6, zmin=0.25, speed=0.05)): raise SystemExit("hover (planned branch)")
    elif not rs._arrived(rs.goto(arm, hov, max_joint=2.6, zmin=0.25, speed=0.05)):
        roll = [rot(pivot, axis, np.radians(a)) @ G for a in list(range(step, end, step)) + [end]]   # same branch as the roll
        switch_to(arm, hov, [pre, back_off(G, 0.04), G] + roll, up=0.15)
    Th, Gr = rs.state()["T"][arm], G @ np.diag([-1.0, -1.0, 1.0, 1.0])   # the pinch is symmetric: use the variant the
    if np.trace(Th[:3, :3].T @ Gr[:3, :3]) > np.trace(Th[:3, :3].T @ G[:3, :3]): G = Gr; pre = back_off(G, 0.08)   # hand is in
    for T, sp, tag in ((pre, 0.03, "down to pre-grasp"), (back_off(G, 0.04), 0.02, "in"), (G, 0.01, "grasp pose")):
        if not rs._arrived(rs.line(arm, T, n=4, speed=sp)): raise SystemExit(tag)
    rs.grip(arm, 0.0, force=20); time.sleep(2.0); w = rs.state()["hands"][str(arm)]["width_m"]; log("jaw", round(w, 4))
    if w < min_jaw: raise SystemExit("missed the leg")
    return roll_held(arm, pivot, axis, end, step=step, retreat=retreat, f_max=f_max, rev_n=rev_n, log=log)


def roll_held(arm, pivot, axis, end, step=4, retreat=0.06, f_max=25.0, rev_n=1.0, walk=4, log=print):
    """Second half of grasp_roll, from a HELD stool: roll about (pivot, axis) to `end` deg, open only past the balance
    reversal, back off `retreat` along -tool z, lift. The DP may first walk `walk` layers in the null space at the
    grasp pose (*verified* need: the approach lines left arm2 in a null-space config with no 0.3-rad roll chain
    although IK existed at every angle)."""
    Ga = rs.state()["T"][arm].copy(); angs = list(range(step, end, step)) + [end]
    P = rs.plan_poses(arm, [rot(pivot, axis, np.radians(a)) @ Ga for a in angs], max_step=0.3, walk=walk)
    if P is None: raise SystemExit("no roll chain from the actual grasp (still holding)")
    if walk and not rs._arrived(rs._move(P[:walk + 1], speed=0.02)): raise SystemExit("null-space walk failed (holding)")
    path = P[walk:]; idx = list(range(1, len(path)))   # path[0] = config at the grasp pose, then one per angle
    last, past = run_roll(arm, path, idx, chunk=2, f_max=f_max, rev_n=rev_n, log=log)
    log("balance reversal" if past else "NO reversal", "at", angs[last - 1], "deg")
    if last < idx[-1]: run_roll(arm, path, idx[idx.index(last) + 1:], chunk=2, f_max=f_max, log=log)
    if not past: raise SystemExit(f"reached {end} deg without passing balance: HOLDING")
    rs.grip(arm, 0.08, force=10); time.sleep(2.0)
    if not rs._arrived(rs.line(arm, back_off(rs.state()["T"][arm], retreat), n=3, speed=0.02)): raise SystemExit("back off")
    T = rs.state()["T"][arm].copy(); T[2, 3] += 0.10; return rs.goto(arm, T, max_joint=1.0, speed=0.04)

def side_from_overhead(npz, roi=(0.5, 1.0, 0.1, 0.75), leg_len=0.22):
    """*mistake 2026-10-06*: mistook an upper LEG for the board edge (both ~22 cm): prefer side_fit(npz, roi, n_guess).
    *verified 2026-10-04 (matched the hand fit to ~1 cm, edge yaw to ~7 deg)* Side-lying stool (board vertical, legs horizontal) from an overhead wrist2 frame (rs.grab npz).
    The longest straight feature in the z 0.12-0.30 slab is an upper LEG (not the board): its direction u; the board is
    the slab at the low-|u| end whose top is the highest (edge z ~0.23 vs leg tops ~0.20). Returns dict(centre (xy of the
    top-edge middle), k (edge dir), normal (board -> legs), edge_z, pivot (lower-feet line point, z 0.015))."""
    P = rs.wrist_cloud("wrist2", *rs.load_frame(npz)[:3])[0]; x0, x1, y0, y1 = roi
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > 0.12) & (P[:, 2] < 0.30)]
    rng, best = np.random.default_rng(0), None
    for _ in range(600):
        i = rng.choice(len(P), 2, replace=False); d = P[i[1], :2] - P[i[0], :2]
        if np.linalg.norm(d) < 0.03: continue
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d); c = np.abs((P[:, :2] - P[i[0], :2]) @ n) < 0.006
        if best is None or c.sum() > best[0]: best = (c.sum(), d / np.linalg.norm(d))
    u = best[1]; a = P[:, :2] @ u
    if np.median(P[a < np.percentile(a, 10), 2]) < np.median(P[a > np.percentile(a, 90), 2]): u, a = -u, -a   # board = high end
    lo = np.percentile(a, 0.5); S = P[(a > lo - 0.004) & (a < lo + 0.032) & (P[:, 2] > np.percentile(P[a < lo + 0.032, 2], 60))]
    c0 = S[:, :2].mean(0); k = np.linalg.svd(S[:, :2] - c0)[2][0]
    s = (S[:, :2] - c0) @ k; h, e = np.histogram(s, bins=np.arange(s.min(), s.max() + 0.01, 0.01))
    good = e[:-1][h > 0.3 * h.max()]; mid = (good.min() + good.max() + 0.01) / 2   # drop stray clusters
    cen = c0 + k * mid; nrm = np.array([k[1], -k[0]]) * np.sign(np.array([k[1], -k[0]]) @ u); k = np.array([-nrm[1], nrm[0]])   # k = z x n
    return dict(centre=cen.tolist(), k=k.tolist(), normal=nrm.tolist(), edge_z=float(np.percentile(S[:, 2], 90)),
                pivot=np.r_[cen + leg_len * nrm, 0.015].tolist())


def board_fit(npz, roi, cam="wrist2", z=(0.018, 0.040)):
    """Robust pose of the upside-down board in an overhead frame: wood-coloured points at board height within roi
    (x, y, r); minimum-area box of their 2-98% extents over yaw in [-45, 45). Returns (centre xy, yaw_deg, sides).
    (flip.measure's min-area rectangle once clipped the board to 0.226 x 0.174.)"""
    from matplotlib.colors import rgb_to_hsv
    rgb, d, meta, _ = rs.load_frame(npz); P, C = rs.wrist_cloud(cam, rgb, d, meta); C = C.astype(int)
    S = rgb_to_hsv(np.clip(C, 0, 255) / 255.0)[:, 1] * 255
    m = (C[:, 0] - C[:, 2] > 40) & (S < 150) & (P[:, 2] > z[0]) & (P[:, 2] < z[1]) & (np.linalg.norm(P[:, :2] - roi[:2], axis=1) < roi[2])
    B = P[m, :2]; best = None
    for th in np.radians(np.arange(-45, 45, 0.5)):
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]); q = B @ R.T
        lo, hi = np.percentile(q, 2, 0), np.percentile(q, 98, 0)
        if best is None or np.prod(hi - lo) < best[0]: best = (np.prod(hi - lo), th, lo, hi, R)
    _, th, lo, hi, R = best
    return R.T @ ((lo + hi) / 2), float(np.degrees(th)), hi - lo


def model_from(npz, roi, out):
    """Stool model json for planning: flip.measure (leg tops) + board_fit (centre / yaw) -> inserts I0..I3 at
    +-HALF_INS along the board axes, numbered CCW from the (+u,+v) corner; each leg's axis = the measured top nearest
    to its insert. Returns the dict (also written to `out`)."""
    import json
    M = measure(npz, out=out, roi=roi); M = json.load(open(out)); c, yaw, sides = board_fit(npz, roi)
    t = np.radians(yaw); u = np.array([np.cos(t), np.sin(t)]); v = np.array([-np.sin(t), np.cos(t)])
    ins = {f"I{k}": (c + a * HALF_INS * u + b * HALF_INS * v).round(4).tolist() for k, (a, b) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))}
    tops = [np.asarray(p, float) for p in M["leg_tops"].values() if p is not None]; axes, legtops = {}, {}
    for k, I in ins.items():
        top = min(tops, key=lambda p: np.linalg.norm(p[:2] - I)); a = top - np.r_[I, TOP_Z]
        axes[k] = (a / np.linalg.norm(a)).round(4).tolist(); legtops[k] = top.round(4).tolist()
    M.update(board_centre=c.round(4).tolist(), board_yaw_deg=round(yaw, 1), board_sides=sides.round(3).tolist(),
             inserts=ins, leg_tops=legtops, axes=axes, empty=None, note="flip.model_from: board_fit + measure tops")
    json.dump(M, open(out, "w"), indent=1); return M


def landing(model, order=("I0", "I1", "I2", "I3"), th_deg=180.0, shift=(0.0, 0.0), yaw_deg=0.0):
    """Feet positions after a full roll over each board edge: {(i, j): (n, (4,3) feet)} for the 4 edges
    (after a what-if shift / yaw of the upside-down stool, as in load_model)."""
    ins = load_model(model, order, shift=shift, yaw_deg=yaw_deg); out = {}
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        g = geometry(ins, i, j); th1 = stage1_angle(g); F = []
        for q in range(4):
            A, ax = leg_line(ins, g, q); F.append(pose_at(g, _tr(A + (LEG_L - LEG_R) * ax), np.radians(th_deg), th1)[:3, 3])
        out[(i, j)] = (g["n"][:2], np.array(F))
    return out


def stage2_dry(model, edge, arm, shift=(0.0, 0.0), yaw_deg=0.0, order=("I0", "I1", "I2", "I3"), end=86, depth=0.04, along=0.0):
    """Dry-plan the verified stage 2 (top-edge centre pinch, roll about the near feet line to `end`) for a roll over
    model edge (i, j) after a what-if shift/yaw of the upside-down stool. Returns (path or None, pinch pose G, pivot)."""
    ins = load_model(model, order, shift=shift, yaw_deg=yaw_deg); i, j = edge; g = geometry(ins, i, j); th1 = stage1_angle(g)
    M1 = rot(g["p1"], g["k"], th1); c = np.r_[g["c"] - g["n"][:2] * HALF_BOARD + along * g["k"][:2], TOP_Z - 0.01]   # far edge (centre + along k), mid board
    top = (M1 @ np.r_[c, 1])[:3]; nrm = -(M1[:3, :3] @ np.array([0, 0, 1.0]))[:2]   # board normal toward the legs
    f2 = np.mean([(M1 @ np.r_[f, 1])[:3] for f in g["feet"].values()], 0); f2[2] = TABLE_Z + LEG_R
    G = pinch_pose(top[:2], nrm, top[2] + 0.01, depth)
    R = np.diag([-1.0, -1.0, 1.0, 1.0])   # the pinch is symmetric under a 180 deg hand roll: offer both to the DP
    poses = [[rot(f2, g["k"], np.radians(a)) @ G, rot(f2, g["k"], np.radians(a)) @ G @ R] for a in range(0, end + 1, 4)]
    return rs.plan_poses(arm, poses, q0="any", max_step=0.3), G, f2


def push_poses(model, edge, leg, shift=(0.0, 0.0), yaw_deg=0.0, angs=range(0, 97, 4), below=0.03, tilt_deg=45.0,
               roll=np.pi, order=("I0", "I1", "I2", "I3"), grip=None):
    """Stage 1 by PUSHING (no grasp): closed-fingertip push pose (board.push_pose) on far leg `leg`, `below` m under
    its top end, pushing along the roll normal n, carried rigidly with the stool about the roll edge (pose_at) for
    each angle in angs (deg). grip (m) = GRASP instead: TCP on the leg axis + grip along tool z (fin-ray: >= 0.025),
    roll pi puts the closing axis along the roll axis k so the leg cannot slip sideways (the closed-fingertip push let
    the stool YAW about the chock and the leg roll off the fingertips, twice). Returns (poses, g, th1 deg)."""
    import board
    ins = load_model(model, order, shift=shift, yaw_deg=yaw_deg); g = geometry(ins, *edge); th1 = stage1_angle(g)
    A, ax = leg_line(ins, g, leg); P = A + (LEG_L - below) * ax
    if grip is None: P = P - LEG_R * g["n"]; G = board.push_pose(P[:2], P[2], g["n"][:2], tilt_deg, roll)
    else: G = board.push_pose(P[:2], P[2], g["n"][:2], tilt_deg, roll); G[:3, 3] += grip * G[:3, 2]   # TCP past the axis
    return [pose_at(g, G, np.radians(a), th1) for a in angs], g, np.degrees(th1)


def peek_fit(tag, c, eye=(0.55, 0.40, 0.62)):
    """Arm2 high peek at the upside-down stool near c (fingers flipped out of view), board_fit, and an overlay
    snaps/real/<tag>_fit.png for checking. Returns (centre, yaw_deg, sides). *verified* clean fit from this eye."""
    r = rs.peek(2, eye, (c[0], c[1], 0.0), tag, flip=True, max_joint=1.8, send=False)
    if not rs._arrived(r): raise RuntimeError(f"peek: {r.get('why')}")
    fn = f"snaps/real/{tag}.npz"; rs.grab("wrist2", fn); cc, yaw, s = board_fit(fn, (c[0], c[1], 0.2))
    t = np.radians(yaw); u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    sq = [np.r_[cc + (a * u + b * v) * HALF_BOARD, TOP_Z] for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
    rs.overlay(fn, [sq], f"snaps/real/{tag}_fit.png", cam="wrist2"); return cc, yaw, s


def push_roll(arm, g, angs_deg, f_max=15.0, f_off=0.6, min_deg=70, speed=0.012, chunk=2, log=print):
    """Stage 1 by pushing: from the CURRENT pose (fingertips just touching the far leg after a guarded approach),
    carry the hand rigidly about the roll edge (g = geometry, rotation about p1/k) through angs_deg. After each chunk:
    abort (stool stays propped on the hand) if the move fails or |dF| > f_max; once past min_deg, stop when the
    push force along the motion falls below f_off N (the stool went over balance and left the hand).
    Returns (last angle, went over?)."""
    T0 = rs.state()["T"][arm].copy(); W0, _ = rs.wrench(arm, 3)
    path = rs.plan_poses(arm, [rot(g["p1"], g["k"], np.radians(a)) @ T0 for a in angs_deg], q0=rs.state()["q"], max_step=0.3)
    if path is None: raise SystemExit("no push-roll chain from the contact pose")
    for k in range(1, len(path), chunk):
        ch = list(range(k, min(k + chunk, len(path)))); p0 = rs.state()["T"][arm][:3, 3]
        r = rs._move([rs.state()["q"]] + [path[i] for i in ch], speed=speed, stop_force=25.0)
        W, _ = rs.wrench(arm, 2); dF = W[3:] - W0[3:]; t = rs.state()["T"][arm][:3, 3] - p0
        push = float(dF @ t / max(np.linalg.norm(t), 1e-6)); a = angs_deg[ch[-1] - 1]   # wrench = force the hand applies; a = angs_deg[ch[-1] - 1]
        log("deg", a, rs._arrived(r), r.get("why") or "", "dF", np.round(dF, 1), "push %+.2f" % push)
        if not rs._arrived(r): raise SystemExit("push-roll move failed: stool propped on the hand")
        if np.linalg.norm(dF) > f_max: raise SystemExit(f"force {np.linalg.norm(dF):.1f} N: stopped, stool propped")
        if a >= min_deg and push < f_off: log("push force gone at", a, "deg: over balance"); return a, True
    return angs_deg[-1], False


def model_from_tops(tops, out, note="flip.model_from_tops"):
    """Stool model json from the 4 measured leg TOPS (leg.tops from close overhead hovers: ~1 cm vs kinematics).
    *verified* the arm2 high-peek board_fit was ~20 deg / ~6 cm off (it said yaw -11.5, tops say +8) and arm1 missed
    leg I2 by ~5 cm with it. Centre = mean of the tops (radial leans cancel), yaw = mean direction of the top square's
    edges; inserts at +-HALF_INS numbered CCW from (+u,+v) as in model_from; axes from inserts (TOP_Z) to the tops."""
    import json
    T = np.array([t[:3] for t in tops], float); c = T[:, :2].mean(0)
    ang = np.arctan2(T[:, 1] - c[1], T[:, 0] - c[0]); T = T[np.argsort(ang)]   # CCW order
    i0 = int(np.argmin([abs(np.angle(np.exp(1j * (a - np.pi / 4)))) for a in np.arctan2(T[:, 1] - c[1], T[:, 0] - c[0])]))
    T = np.roll(T, -i0, 0)   # T[0] = the (+u,+v) corner (direction ~45 deg)
    yaw = np.angle(np.mean([np.exp(1j * (np.arctan2(*(T[k, :2] - c)[::-1]) - np.pi / 4 - k * np.pi / 2)) for k in range(4)]))
    u, v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    ins = {f"I{k}": (c + a * HALF_INS * u + b * HALF_INS * v).round(4).tolist() for k, (a, b) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))}
    axes = {k: ((T[i] - np.r_[ins[k], TOP_Z]) / np.linalg.norm(T[i] - np.r_[ins[k], TOP_Z])).round(4).tolist() for i, k in enumerate(ins)}
    M = dict(board_centre=c.round(4).tolist(), board_yaw_deg=round(float(np.degrees(yaw)), 1), inserts=ins, axes=axes,
             leg_tops={k: T[i].round(4).tolist() for i, k in enumerate(ins)}, empty=None, note=note)
    json.dump(M, open(out, "w"), indent=1); return M

def measure_tops(tag, hovers=((0.24, 0.52), (0.13, 0.44)), zmin=0.22, log=print):
    """Stool model from leg tops: arm2 to the high peek (out of the way), arm1 close hovers (z 0.45) + leg.tops,
    merged within 4 cm, tops below zmin skipped (occluded); writes snaps/real/<tag>.json via model_from_tops.
    *verified* (rot jobs) ~1 cm vs kinematics; the arm2 high-peek board_fit was 20 deg off. Returns the model or None."""
    import leg
    if not rs._arrived(rs.peek(2, (0.55, 0.40, 0.62), (0.2, 0.49, 0.0), "tops_hi", max_joint=2.6, send=False)): return None
    t = []
    for xy in hovers:
        if not rs._arrived(rs.hover(1, xy[0], xy[1], 0.45, speed=0.05)): return None
        for p in leg.tops("wrist1"):
            if zmin <= p[2] <= 0.30 and all(np.hypot(q[0] - p[0], q[1] - p[1]) >= 0.04 for q in t): t.append(tuple(p))
    log(tag, "tops", [tuple(round(float(v), 3) for v in x) for x in t])
    return model_from_tops(t, f"snaps/real/{tag}.json") if len(t) == 4 else None

def comply_roll(arm, g, end_deg, step=2.0, K=3500.0, d_max=0.01, f_stop=6.0, after_deg=70.0, W0=None, dirs=None, f_hard=15.0, log=print):
    """Roll a GRASPED stool about the model edge (g p1/k) in `step`-deg increments from the CURRENT pose, and after
    each step translate the hand by -dF/K (dF = hand force vs the start, clamped to d_max) so it follows the stool's
    REAL motion instead of the model arc (grasped stool: ~2500 N/m, K 1000 overshot; *verified* the rigid arc built 8.5 N of push-down by 64 deg from a ~1.5 cm
    pivot error; 4 deg back read ~0 N). Past balance the stool's weight moves the hand: it lowers itself. Stops at
    end_deg, or (past after_deg) when |dF| stays > f_stop after a relief (feet on the mat). dirs: relieve only along these
    axes (stage 2 must keep its real ~15 N lift: relieve only the roll axis k). Returns the angle done."""
    W0 = rs.wrench(arm, 2)[0][3:] if W0 is None else np.asarray(W0, float); a = 0.0   # W0: a known ~unloaded reading
    while a < end_deg - 1e-6:
        T = rot(g["p1"], g["k"], np.radians(step)) @ rs.state()["T"][arm]
        if not rs._arrived(rs.line(arm, T, n=2, speed=0.01)): log("step refused at", a); return a
        a += step; dF = rs.wrench(arm, 2)[0][3:] - W0
        e = dF if dirs is None else sum((dF @ u) * np.asarray(u, float) for u in dirs)   # dirs: relieve only these (unit) axes
        d = -e / K; d *= min(1.0, d_max / max(np.linalg.norm(d), 1e-9))
        T = rs.state()["T"][arm].copy(); T[:3, 3] += d; rs.line(arm, T, n=2, speed=0.01)
        dF2 = rs.wrench(arm, 2)[0][3:] - W0
        log(f"deg +{a:.0f} dF {np.round(dF, 1)} relief {np.round(d * 1000, 1)} mm -> {np.round(dF2, 1)}")
        if a >= after_deg and np.linalg.norm(dF2) > f_stop: log("resting (force stays) at +", a); return a
        if np.linalg.norm(dF2) > f_hard: log(f"force stays > {f_hard} N: stopped holding at +", a); return a
    return a

def side_fit(npz, roi, n_guess, leg_len=0.22):
    """Side-lying stool from an overhead wrist2 frame, given the expected leg direction n_guess (xy, board -> legs,
    e.g. the stage-1 roll normal). Slab z 0.20-0.30 holds the vertical board's top edge (a thin ridge) and the two upper
    legs; board = points within 2.5 cm of the low end along n; k = their PCA line; centre along k = midpoint of the
    two upper-leg clusters (the board's own extent is often occluded). Same dict as side_from_overhead.
    *verified* (2026-10-06 overhead s1_after.npz: edge ridge z 0.248 at x 0.25, legs y 0.45/0.62, height-map checked)."""
    P = rs.wrist_cloud("wrist2", *rs.load_frame(npz)[:3])[0]; x0, x1, y0, y1 = roi
    Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > 0.20) & (P[:, 2] < 0.30)]
    n = np.asarray(n_guess, float)[:2] / np.linalg.norm(n_guess[:2]); a = Q[:, :2] @ n; a0 = np.percentile(a, 2)
    B, L = Q[a < a0 + 0.012], Q[(a > a0 + 0.04) & (a < a0 + 0.08)]   # wider board band tilts k ~12 deg; legs near their roots
    c0 = B[:, :2].mean(0); k = np.linalg.svd(B[:, :2] - c0)[2][0]
    s = (L[:, :2] - c0) @ k; m = np.percentile(s, [10, 90])   # two upper legs: 2-means along k, centre between them
    for _ in range(5): lab = np.abs(s - m[0]) > np.abs(s - m[1]); m = np.array([s[~lab].mean(), s[lab].mean()])
    cen = c0 + k * m.mean()
    nrm = np.array([k[1], -k[0]]) * np.sign(np.array([k[1], -k[0]]) @ n); k = np.array([-nrm[1], nrm[0]])   # k = z x n: +angle rolls toward the legs
    return dict(centre=cen.tolist(), k=k.tolist(), normal=nrm.tolist(), edge_z=float(np.percentile(B[:, 2], 90)),
                pivot=np.r_[cen + leg_len * nrm, 0.015].tolist())

def stage2_plan(S, arm=2, alongs=(0.0, 0.04, -0.04, 0.07, -0.07), depth=0.04, end=86, step=4, q_near=None, max_swing=2.4):
    """Plan the verified stage 2 (top-edge pinch roll of a side-lying stool S = side_fit dict) as ONE chain: hover
    0.35 -> pre-grasp (8 cm back) -> 4 cm back -> pinch G -> roll about (pivot, k) to `end`, offering the 180 deg
    hand roll of every pose. Tries the pinch centre + each `along` offset (m along k) in order.
    q_near: only hover configs within max_swing (rad, any joint) of q_near (the live q: a q_hov 3.8 rad away in
    joint 1 was refused). Returns (G, q_hov) for grasp_roll(arm, G, pivot, axis, end, q_hov=...), or (None, None)."""
    k = np.r_[S["k"][:2], 0.0]; R = np.diag([-1.0, -1.0, 1.0, 1.0])
    for al in alongs:
        G = pinch_pose(np.asarray(S["centre"]) + al * k[:2], S["normal"], S["edge_z"], depth)
        pre = back_off(G, 0.08); hov = pre.copy(); hov[2, 3] = max(0.35, pre[2, 3] + 0.1)
        poses = [hov, pre, back_off(G, 0.04), G] + [rot(S["pivot"], k, np.radians(a)) @ G for a in list(range(step, end, step)) + [end]]
        layers = [[T, T @ R] for T in poses]
        if q_near is None:
            path = rs.plan_poses(arm, layers, q0="any", max_step=0.3)
            if path is not None: return G, path[0]
            continue
        s = rs.SL[arm]; q_near = np.asarray(q_near, float)   # hover IKs reachable from q_near, closest first
        C = sorted((np.abs(g - q_near)[s].max(), i, g) for i, g in enumerate(gg for T in layers[0] for gg in rs._ik_ok(arm, T, q_near, 91)))
        for sw, _, g0 in C:
            if sw > max_swing: break
            if rs.plan_poses(arm, layers[1:], q0=g0, max_step=0.3) is not None: return G, g0
    return None, None
