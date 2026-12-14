"""Dump the cardboard box's contents (wooden plate + the piece under it) by tipping the box forward about its front
bottom edge. Geometry in world x-z (the box's hinge and front edge run along y). Poses rotate rigidly about a
horizontal y-axis line through (px, pz): positive angle lifts points that lie on the -x side (lid up / box back up)."""
import numpy as np
import rs

HINGE = (0.13, 0.05)     # back-wall top = lid hinge (x, z), from the top-view cloud
FRONT = (0.395, -0.01)      # front bottom edge of the box (tipping pivot)


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_about(T, a, pivot):
    """Pose T rotated by a (rad) about the y-parallel axis through pivot=(x, z)."""
    p = np.array([pivot[0], 0.0, pivot[1]]); R = Ry(a); T2 = np.array(T, float).copy()
    T2[:3, :3] = R @ T2[:3, :3]; T2[:3, 3] = p + R @ (T2[:3, 3] - p); T2[1, 3] = T[1, 3]
    return T2


def arc(T, a0, a1, pivot, step_m=0.015):
    """Poses from angle a0 to a1 about pivot, spaced <= step_m at T's radius (plan_poses needs ~<=2 cm steps)."""
    r = np.hypot(T[0, 3] - pivot[0], T[2, 3] - pivot[1]); n = max(2, int(np.ceil(abs(a1 - a0) * r / step_m)) + 1)
    return [rot_about(T, a, pivot) for a in np.linspace(a0, a1, n)]


def tip_pose(Tg, phi, hinge=HINGE, front=FRONT):
    """Grip pose while the box tips by phi about its front bottom edge, with the lid held at a FIXED world angle:
    the grip translates with the hinge (lid pulled along its length, in tension, instead of being bent)."""
    h0 = np.array([hinge[0], 0.0, hinge[1]]); p = np.array([front[0], 0.0, front[1]])
    T2 = np.array(Tg, float).copy(); T2[:3, 3] += (p + Ry(phi) @ (h0 - p)) - h0; return T2


def follow_arc(arm, T, a0, a1, pivot, speed=0.03):
    """DP-plan and execute the arc (rs.follow plan=True). Returns the move result."""
    return rs.follow(arm, arc(T, a0, a1, pivot)[1:], plan=True, speed=speed)


def run_plan(arm, P, chunk=4, speed=0.03, log=print):
    """Execute a joint plan (list of q14, e.g. from rs.plan_poses) a few waypoints per move, so a driver death mid-move
    resumes from the nearest plan index instead of re-running from the start. Returns the last move result."""
    P = np.asarray(P, float); s = rs.SL[arm]; i, r = 0, {"ok": True}
    while i < len(P) - 1:
        q = rs.state()["q"]
        i = max(i, int(np.argmin([np.abs(p[s] - q[s]).max() for p in P])))
        if i >= len(P) - 1: break
        j = min(i + chunk, len(P) - 1); r = rs._move([q] + list(P[i + 1:j + 1]), speed=speed)
        if not rs._arrived(r):
            rs.wait_ok(); q = rs.state()["q"]
            if np.abs(P[j][s] - q[s]).max() > 0.02: log("run_plan: stuck before", j, r.get("why", r.get("fault"))); return r
        i = j
    return r
