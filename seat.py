"""Seat a coaxially held leg's stud in a board insert by touch (arm-generic; axis file from leg.save_axis).
Board model: snaps/real/board_now.json (hex xy from hand-read overhead pixels, z_hex, centre). Bores tilt `deg`
outward along the board diagonal (legs splay). s = end-face position along the bore above the hex plane."""
import json
import numpy as np
import rs
import leg

BOARD = f"{rs.SNAP}/board_now.json"


def bore(i, deg=11.0, fn=BOARD):
    """(hex point xyz, unit bore axis b pointing up/outward) of insert i."""
    B = json.load(open(fn)); H = np.array(B["hex"][i]); o = H - np.array(B["centre"]); o /= np.linalg.norm(o)
    t = np.radians(deg); return np.array([*H, B["z_hex"]]), np.array([*(np.sin(t) * o), np.cos(t)])


def pose(arm, i, s, off=(0.0, 0.0), phi=0.0, deg=11.0, axis="leg_axis2.json"):
    """Tool pose putting the held leg's end face on insert i's bore line (shifted laterally by world off (m)) at s."""
    Hp, b = bore(i, deg); Hp = Hp + np.array([*off, 0.0])
    return leg.align_pose(b, Hp + s * b, phi, fn=axis, arm=arm)


def s_now(arm, i, deg=11.0, axis="leg_axis2.json"):
    """(s, lateral offset xyz) of the held end face relative to insert i's bore line, from the MEASURED pose."""
    Hp, b = bore(i, deg); _, e = leg.axis_line(arm, fn=axis); s = float((e - Hp) @ b); return s, (e - Hp) - s * b


def touch(arm, i, off=(0.0, 0.0), s0=0.022, s1=-0.004, deg=11.0, axis="leg_axis2.json", log=print):
    """Lift along the bore to s0 (if lower), move over hex+off, descend along the bore with the lateral loop closed
    (leg.bore_descend) until contact. Returns (s at stop, force jump or None, lateral offset mm)."""
    Hp, b = bore(i, deg)
    s, _ = s_now(arm, i, deg, axis)
    if s < s0:
        T = rs.state()["T"][arm].copy(); T[:3, 3] += (s0 - s) * b
        if not rs.line(arm, T, n=2, speed=0.02).get("ok"): raise RuntimeError("touch: lift refused")
    if not rs.line_arrive(arm, pose(arm, i, s0, off, 0.0, deg, axis), tries=3).get("ok"): raise RuntimeError("touch: over refused")
    sm, p, lat = leg.bore_descend(arm, b, Hp + np.array([*off, 0.0]), s0, s1, ph=0.0, fn=axis, log=log)
    s, lat = s_now(arm, i, deg, axis)
    log(f"touch off {np.round(np.array(off) * 1e3, 1)} mm -> s {s * 1e3:.1f} mm, lat {np.round(lat * 1e3, 1)} mm, p {p}")
    return s, p, lat


def hop(arm, i, off=(0.0, 0.0), s0=0.026, s1=0.006, deg=11.0, axis="leg_axis2.json", jump=1.5, thresh=4.0, log=print):
    """Fast probe: lift along the bore to s0 (if lower), line_arrive over hex+off at s0 (lateral loop closed once),
    then plain 1 mm guarded steps along -b down to s1 (~2 s/step; bore_descend's per-step loop took ~18 s/step).
    Returns (s at stop, p, lateral offset of the end face from the bore line, m)."""
    Hp, b = bore(i, deg)
    s, _ = s_now(arm, i, deg, axis)
    if s < s0:
        T = rs.state()["T"][arm].copy(); T[:3, 3] += (s0 - s + 0.001) * b
        if not rs.line(arm, T, n=1, speed=0.02).get("ok"): raise RuntimeError("hop: lift refused")
    if not rs.line_arrive(arm, pose(arm, i, s0, off, 0.0, deg, axis), tries=3).get("ok"): raise RuntimeError("hop: over refused")
    z, p, _ = rs.guarded(arm, -b, s0 - s1, step=0.001, jump=jump, thresh=thresh, log=lambda *a: None)
    s, lat = s_now(arm, i, deg, axis)
    log(f"hop off {np.round(np.array(off) * 1e3, 1)} mm -> s {s * 1e3:.1f} mm, lat {np.round(lat * 1e3, 1)} mm, p {p}")
    return s, p, lat


def low_hop(arm, i, off, lift=0.0025, depth=0.009, deg=11.0, axis="leg_axis2.json", jump=1.5, thresh=4.0, log=print):
    """Probe INSIDE the counterbore: from a stud-on-floor contact, rise `lift` along the bore, line_arrive to hex+off at
    that height (the stud tip stays below the board top, so no rim crossing), guarded 1 mm steps down up to `depth`
    (a hex hit drops ~6 mm deeper than the floor). ~15 s per probe. Returns (s, p, lateral offset m)."""
    Hp, b = bore(i, deg); s, _ = s_now(arm, i, deg, axis); s_up = s + lift
    if not rs.line_arrive(arm, pose(arm, i, s_up, off, 0.0, deg, axis), tries=3).get("ok"): raise RuntimeError("low_hop: move refused")
    z, p, _ = rs.guarded(arm, -b, depth, step=0.001, jump=jump, thresh=thresh, log=lambda *a: None)
    s, lat = s_now(arm, i, deg, axis)
    log(f"low_hop off {np.round(np.array(off) * 1e3, 1)} mm -> s {s * 1e3:.1f} mm, lat {np.round(lat * 1e3, 1)} mm, p {p}")
    return s, p, lat


def walls(arm, i, n_dir=6, rise=0.0015, reach=0.020, deg=11.0, axis="leg_axis2.json", jump=1.5, thresh=3.0, log=print):
    """Counterbore wall map from a stud-on-floor contact: per direction (n_dir, perpendicular to the bore) go back to
    the start, rise `rise` along b, then guarded 1 mm lateral steps up to `reach` until the stud hits the wall.
    Circle fit of the hit points (end-face lat, m) -> (centre lat xy (m), radius, hits). The hex sits at the centre."""
    from scipy.optimize import least_squares
    Hp, b = bore(i, deg); s0, lat0 = s_now(arm, i, deg, axis)
    e1 = np.cross(b, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(b, e1)
    T0 = rs.state()["T"][arm].copy(); T0[:3, 3] += rise * b; hits = []
    for k in range(n_dir):
        if not rs.line_arrive(arm, T0, tries=2).get("ok"): raise RuntimeError("walls: return refused")
        a = 2 * np.pi * k / n_dir; d = np.cos(a) * e1 + np.sin(a) * e2
        _, p, _ = rs.guarded(arm, d, reach, step=0.001, jump=jump, thresh=thresh, log=lambda *x: None)
        s, lat = s_now(arm, i, deg, axis); log(f"wall dir {np.degrees(a):.0f}: lat {np.round(lat * 1e3, 1)} mm p {p}")
        if p is not None: hits.append(lat[:2].copy())
    rs.line_arrive(arm, T0, tries=2)
    if len(hits) < 3: return None, None, hits
    H = np.array(hits); f = least_squares(lambda q: np.hypot(*(H - q[:2]).T) - q[2], [*H.mean(0), 0.012])
    log(f"walls centre lat {np.round(f.x[:2] * 1e3, 1)} mm radius {f.x[2] * 1e3:.1f} mm")
    return f.x[:2], f.x[2], hits


def find_hex(arm, i, off0=(0.0, 0.0), deg=12.0, axis="leg_axis_c.json", step=0.005, rings=((0.0025, 8), (0.005, 10), (0.0075, 14)),
             log=print):
    """Touch search for insert i's hex with a coaxially held leg, all depths RELATIVE (absolute s drifts +-2 mm):
    (1) hop at off0; if that is not clearly below the board top, spiral hops (`step` grid) until the stud drops >= 4 mm
    into the COUNTERBORE; (2) low_hop rings inside the counterbore until a further >= 5 mm drop = HEX (leg 2: 8.4 mm).
    Returns (found, off (m, world xy), s). *verified pattern* leg 2 at A: floor s 12, hex s 3.6, board top ~18 mm."""
    off0 = np.asarray(off0, float); s_top, _, _ = hop(arm, i, off0, deg=deg, axis=axis, log=log); s_floor, cb = s_top, off0
    if s_top > 0.015:   # probably the board top: look for the counterbore
        for k in range(1, 4):
            for a in np.linspace(0, 2 * np.pi, 6 * k, endpoint=False):
                off = off0 + k * step * np.array([np.cos(a), np.sin(a)]); s, _, _ = hop(arm, i, off, deg=deg, axis=axis, log=log)
                if s < s_top - 0.004: s_floor, cb = s, off; break
            else: continue
            break
        else: return False, off0, s_top
    for r, n in rings:
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            off = cb + r * np.array([np.cos(a), np.sin(a)]); s, _, _ = low_hop(arm, i, off, deg=deg, axis=axis, log=log)
            if s < s_floor - 0.005: log(f"HEX at off {np.round(off * 1e3, 1)} mm, s {s * 1e3:.1f} (floor {s_floor * 1e3:.1f})"); return True, off, s
    return False, cb, s_floor


def pull_test(arm, mm=3.0):
    """Catch test of a gripped leg: pull `mm` along the leg axis (-tool z), return the axial force change (N) and go
    back. Threaded: several N (legs read -6..-15); free/uncaught: ~-1.5."""
    T = rs.state()["T"][arm].copy(); b = -T[:3, 2]; W0, _ = rs.wrench(arm)
    T1 = T.copy(); T1[:3, 3] += mm * 1e-3 * b; rs.line_arrive(arm, T1, tries=2); W1, _ = rs.wrench(arm)
    rs.line(arm, T, n=1, speed=0.01); return float(np.dot(W1[3:] - W0[3:], -b))


def tighten(arm, i, rounds=3, top=None, length=0.21, deg=12.0, above=0.10, log=print):
    """Final-tightening check of a STANDING leg in insert i: deep coaxial top grasp along the model bore axis, spin
    `rounds` (round 0 turns q7 -2.3 -> 2.6 under the top_grasp grip; top = measured (x,y,z) of the leg top, else model),
    open, rise back to the SAME hover (top + above along the axis) and re-read the top from there (reads from other
    heights differ by mm). A seated leg just slips in the fin-ray (harmless); a loose one sinks ~1 mm/rev.
    Returns (top z before, after, rad)."""
    Hp, b = bore(i, deg); top = Hp + length * b if top is None else np.asarray(top, float)
    z_before = []
    w = leg.top_grasp(arm, top[:2], zlo=top[2] - 0.08, z0=top[2] + above, a=b, q7=-2.3, depth=0.08, above=above,
                      log=lambda *m: (z_before.append(m[0]), log(*m)))
    if w < 0.012: raise RuntimeError(f"tighten: grasp jaw {w}")
    zb = float(str(z_before[-2]).split()[-1].strip("[]")) if len(z_before) > 1 else float("nan")
    rad = leg.spin(arm, rounds, log=log)
    rs.grip(arm, 0.0, 20.0); pull = pull_test(arm); rs.jaws(arm, 0.07)
    T = rs.state()["T"][arm].copy(); a = -T[:3, 2]; T[:3, 3] += (0.08 + above) * a
    if not rs._arrived(rs.line(arm, T, n=6, speed=0.03)): raise RuntimeError("tighten: rise refused")
    leg.set_q7(arm, -2.3, speed=0.1); zt, xy = leg.top_read(arm, rs.state()["T"][arm][:2, 3], top[2] - 0.08)   # same q7 as top_grasp's read
    leg.set_q7(arm, 0.0, speed=0.1)
    log(f"TIGHTEN leg {i} arm {arm}: top {zb:.4f} -> {zt:.4f} (sink {1e3 * (zb - zt):.1f} mm) at {np.round(xy, 4)}, turned {rad:.1f} rad, PULL {pull:+.1f} N")
    return zb, zt, rad, pull
