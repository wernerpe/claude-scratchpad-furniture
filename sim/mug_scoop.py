"""mug_scoop.py - lay the mug on its side hanging from a top-down handle pinch (pitch about the closing axis),
so its mouth faces horizontally and can scoop the white bouncy ball off the table."""
import numpy as np, eko

R_OUT = 0.062          # handle grasp radius from the mug axis
def frame(c, h_ang, zg=0.03, flip=False):
    """Top-down handle grasp pose + the pitch sign that swings the mug body under the hand.
    Returns (x, y, zg, yaw, sgn): pose_ypr(x,y,z,yaw,tilt=sgn*b) pitches by b; at b=pi/2 the mug lies, mouth = -u."""
    u = np.array([np.cos(h_ang), np.sin(h_ang)]); t = np.array([-u[1], u[0]])
    yaw = np.arctan2(t[1], t[0]) + (np.pi if flip else 0.0)
    x, y = np.asarray(c) + R_OUT * u
    T0 = eko.pose_ypr(x, y, zg, yaw); U = np.r_[u, 0]
    for sgn in (1, -1):
        T1 = eko.pose_ypr(x, y, zg, yaw, tilt=sgn * np.pi / 2)
        if (T1[:3, :3] @ T0[:3, :3].T @ U)[2] > 0.9: return x, y, zg, yaw, sgn
    raise RuntimeError("no pitch sign")

def lay_poses(c, h_ang, zg=0.03, zlift=0.15, n=9, flip=False):
    x, y, zg, yaw, s = frame(c, h_ang, zg, flip)
    P = [eko.pose_ypr(x, y, 0.12, yaw), eko.pose_ypr(x, y, zg, yaw), eko.pose_ypr(x, y, zlift, yaw)]
    P += [eko.pose_ypr(x, y, zlift, yaw, tilt=s * b) for b in np.linspace(0, np.pi / 2, n)[1:]]
    return P

def turn_lay_poses(c, h_ang, dpsi, zg=0.03, zlift=0.15, flip=False, nyaw=7, npitch=9):
    """Grasp the handle top-down, lift, turn the mug about the handle by dpsi (vertical hand), then pitch it onto
    its side (mouth = -u_new). Returns (poses, info)."""
    x, y, zg, yaw, _ = frame(c, h_ang, zg, flip)
    P = [eko.pose_ypr(x, y, 0.12, yaw), eko.pose_ypr(x, y, zg, yaw)]
    P += [eko.pose_ypr(x, y, z, yaw) for z in np.linspace(zg, zlift, int(np.ceil((zlift - zg) / 0.03)) + 1)[1:]]  # jac_follow needs ≤3 cm steps
    if abs(dpsi) > 1e-6:  # a repeated pose makes jac_follow report 'no convergence'
        P += [eko.pose_ypr(x, y, zlift, yaw + d) for d in np.linspace(0, dpsi, nyaw)[1:]]
    a = h_ang + dpsi; u = np.array([np.cos(a), np.sin(a)])
    _, _, _, yaw2, s = frame(np.array([x, y]) - R_OUT * u, a, zg, False)
    if abs(((yaw2 - (yaw + dpsi)) + np.pi) % (2 * np.pi) - np.pi) > 0.1:   # the flipped frame: same hand, opposite sign
        s = -s
    P += [eko.pose_ypr(x, y, zlift, yaw + dpsi, tilt=s * b) for b in np.linspace(0, np.pi / 2, npitch)[1:]]
    return P, dict(u_ang=a, mouth=a + np.pi, s=s)

def scoop_plan(c, h_ang, u_new, pitch_xy, scoop_y, x0, x1, zg=0.03, zc=0.15, zs=0.105, flip=False, n_carry=10, n_pitch=9, zh=0.27, long_way=False, via=None):
    """Arm1 pose segments for the bouncy-ball scoop (mouth = -u_new, here +x for u_new = pi):
    grab   : pre-grasp, handle grasp (top-down),
    carry  : lift to zh (clears the bench), carry upright to pitch_xy, down to zc, while turning u from h_ang to u_new,
    lay    : pitch onto the side (green ball / contents fall out here),
    scoop  : carry lying to (x0, scoop_y, zc), down to zs, +x line to x1,
    right  : lift to zc, pitch back upright.  Returns dict of pose lists."""
    x, y, _, yaw, _ = frame(c, h_ang, zg, flip)
    d = (u_new - h_ang + np.pi) % (2 * np.pi) - np.pi
    yaw_new = yaw + d + (2 * np.pi * np.sign(-d) if long_way else 0.0)
    _, _, _, yaw2, s = frame(np.zeros(2), u_new, zg, False)
    if abs(((yaw2 - yaw_new) + np.pi) % (2 * np.pi) - np.pi) > 0.1: s = -s
    D = {"grab": [eko.pose_ypr(x, y, 0.12, yaw), eko.pose_ypr(x, y, zg, yaw)]}
    W = [np.array([x, y, zg]), np.array([x, y, 0.15])] + [np.asarray(v, float) for v in (via or [])]
    W += [np.array([pitch_xy[0], pitch_xy[1], zh]), np.array([pitch_xy[0], pitch_xy[1], zc])]
    seg = [np.linalg.norm(b - a) for a, b in zip(W, W[1:])]; L = np.cumsum([0] + seg)
    D["carry"] = []
    for sd in np.linspace(0, L[-1], max(n_carry, int(L[-1] / 0.02)))[1:]:
        k = min(np.searchsorted(L, sd) - 1, len(seg) - 1); k = max(k, 0); t = (sd - L[k]) / seg[k]
        pnt = W[k] + (W[k + 1] - W[k]) * t
        D["carry"].append(eko.pose_ypr(*pnt, yaw + (yaw_new - yaw) * min(1.0, sd / L[-2])))
    D["lay"] = [eko.pose_ypr(pitch_xy[0], pitch_xy[1], zc, yaw_new, tilt=s * b) for b in np.linspace(0, np.pi / 2, n_pitch)[1:]]
    L = lambda px, py, pz: eko.pose_ypr(px, py, pz, yaw_new, tilt=s * np.pi / 2)
    D["scoop"] = [L(pitch_xy[0] + (x0 - pitch_xy[0]) * t, pitch_xy[1] + (scoop_y - pitch_xy[1]) * t, zc) for t in np.linspace(0, 1, 6)[1:]]
    D["scoop"] += [L(x0, scoop_y, zs)] + [L(xx, scoop_y, zs) for xx in np.linspace(x0, x1, 8)[1:]]
    D["right"] = [L(x1, scoop_y, zc)] + [eko.pose_ypr(x1, scoop_y, zc, yaw_new, tilt=s * b) for b in np.linspace(np.pi / 2, 0, n_pitch)[1:]]
    return D


def carry_poses(c0, h0, c1, h1, zc=0.25, zg=0.03, flip=False, step=0.03, zpre=0.12, via=(), zl=None):
    """Upright mug carry by the top-down handle pinch. Handle TCP route: grasp -> lift to zl (default zc) ->
    via (x,y,z)... -> over the new handle spot at zc -> down to zg+0.01; the yaw turns with the handle angle,
    spread along the route after the lift. Returns (grab, move) pose lists."""
    x0, y0, _, yaw0, _ = frame(c0, h0, zg, flip)
    x1, y1 = np.asarray(c1) + R_OUT * np.array([np.cos(h1), np.sin(h1)])
    d = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
    zl = zc if zl is None else zl
    W = [np.array(p, float) for p in [(x0, y0, zg), (x0, y0, zl), *via, (x1, y1, zc), (x1, y1, zg + 0.01)]]
    pts = []
    for a, b in zip(W[:-1], W[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    L = np.r_[0, np.cumsum([np.linalg.norm(q - p) for p, q in zip(pts[:-1], pts[1:])])]
    i0 = int(np.argmin([np.linalg.norm(p - W[1]) for p in pts])); i1 = len(pts) - 1 - int(np.ceil(abs(zc - zg - 0.01) / step))
    fr = np.clip((L - L[i0]) / max(L[i1] - L[i0], 1e-9), 0, 1)
    grab = [eko.pose_ypr(x0, y0, zpre, yaw0), eko.pose_ypr(x0, y0, zg, yaw0)]
    return grab, [eko.pose_ypr(p[0], p[1], p[2], yaw0 + d * t) for p, t in zip(pts, fr)]


def held_offset(T_grasp, c, zc=0.04):
    """Mug centre in the tool frame for a grasp pose T_grasp on the mug standing at c (centre height zc)."""
    T = np.asarray(T_grasp); return T[:3, :3].T @ (np.r_[c, zc] - T[:3, 3])

def held_clear(arm, path, off, r=0.055, skip=("mug",), zmin=0.045, n=8, base_r=0.27):
    """Held mug (sphere r at tool-frame offset off) vs OBST boxes and the table along a joint path (straight segments,
    n samples each). Returns (ok, why)."""
    for a, b in zip(path[:-1], path[1:]):
        for s in np.linspace(0, 1, n):
            q = (1 - s) * np.asarray(a, float) + s * np.asarray(b, float)
            T = eko.fk_local(arm, q[7 * (arm - 1):7 * arm]); p = T[:3, 3] + T[:3, :3] @ off
            if p[2] < zmin: return False, f"table z {p[2]:.3f}"
            if np.hypot(*(p[:2] - np.asarray(eko.BASES[arm]))) < base_r: return False, f"own base/link2 r<{base_r} at {np.round(p, 3)}"
            for k, (c, R, h) in eko.OBST.items():
                if k in skip: continue
                d = np.maximum(np.abs((p - np.asarray(c)) @ np.asarray(R)) - np.asarray(h), 0)
                if np.linalg.norm(d) < r: return False, f"{k} at {np.round(p, 3)}"
    return True, None


def _dense(K, step=0.015):
    W = []
    for a, b in zip(K[:-1], K[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step))); W += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return W

def plan_carry(c0, h0, M, h1s, via=((0.33, 0.60, 0.20), (0.30, 0.56, 0.24), (0.27, 0.52, 0.27)), zl=0.16,
               zc=0.25, flips=(True, False), log=print, jz=0.22, via_end=(), zset=0.04):
    """Arm1 upright-mug carry plan: A = [grasp -> lift zl -> via] (jac_follow), J = gated joint line (TCP >= jz, held
    mug clear of OBST), D = [via_end (else hover zc over the new handle spot) -> down to zset] (jac_follow; D's yaw is
    the final one throughout). Straight up from a y≈0.65 handle has no IK above z 0.2: use via there (and via_end,
    reversed, when arriving there). Returns dict(A, D, h1, flip, off) or None. Pre-grasp: jac_follow up from A[0]."""
    q0 = np.array(eko.f.state()["q14"])
    for flip in flips:
        x0, y0, _, yaw0, _ = frame(c0, h0, 0.03, flip)
        Tg = eko.pose_ypr(x0, y0, 0.03, yaw0); off = held_offset(Tg, c0)
        W = _dense([np.array(p, float) for p in [(x0, y0, 0.03), (x0, y0, zl), *via]])
        A = []
        with eko.obst_except(c0, 0.05):
            for s in eko.f.ik({"1": Tg.tolist()}, q0.tolist(), 16).get("1", []):
                if not s.get("free"): continue
                r = eko.jac_follow(1, [eko.pose_ypr(*p, yaw0).tolist() for p in W], q14=s["q14"])
                if r["ok"] and eko.path_clear(*r["path"])[0] and held_clear(1, r["path"][3:], off)[0]:
                    A.append(np.array(r["path"]))
        log("flip", flip, "lift paths", len(A))
        if not A: continue
        A.sort(key=lambda P: abs(((P[0][0] - np.arctan2(y0, x0)) + np.pi) % (2 * np.pi) - np.pi))  # natural first
        for h1 in h1s:
            x1, y1 = np.asarray(M) + R_OUT * np.array([np.cos(h1), np.sin(h1)])
            d = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
            Wd = _dense([np.array(p, float) for p in [*(via_end or [(x1, y1, zc)]), (x1, y1, zc if not via_end else via_end[-1][2]), (x1, y1, zset)]], 0.02)
            for dd in (d, d - 2 * np.pi if d > 0 else d + 2 * np.pi):
                Tt = eko.pose_ypr(*Wd[0], yaw0 + dd)
                for s in eko.f.ik({"1": Tt.tolist()}, q0.tolist(), 10).get("1", []):
                    if not s.get("free"): continue
                    r = eko.jac_follow(1, [eko.pose_ypr(*p, yaw0 + dd).tolist() for p in Wd[1:]], q14=s["q14"])
                    if not (r["ok"] and eko.path_clear(*r["path"])[0]): continue
                    D = np.array(r["path"])
                    if via_end and not held_clear(1, D[:len(D) // 2], off)[0]: continue
                    for P in A:
                        J = [P[-1] + (D[0] - P[-1]) * t for t in np.linspace(0, 1, 15)]
                        if min(eko.fk_local(1, q[:7])[2, 3] for q in J) < jz: continue
                        if eko.path_clear(*J)[0] and held_clear(1, J, off)[0]:
                            return dict(A=P, D=D, h1=h1, flip=flip, off=off, c0=c0, h0=h0, M=np.asarray(M))
            log("h1", round(np.degrees(h1)), "none")
    return None



def _clear_near(c, path, r=0.07):
    with eko.obst_except(tuple(c), r): return eko.path_clear(*path)[0]


def _grab_paths(arm, G, up, q0, nseed=8):
    """q paths [seed, q(G0..G[-1]), up...] (G = approach poses ending at the grasp) for a top-down grab: forward jac_follow from free IK of G[0]; if none
    converge (arm2 near its base: 'no convergence at pose 2'), seed at G[1] and follow G[0] and the lift from there."""
    out = []
    for x in [x for x in eko.f.ik(targets={str(arm): G[0].tolist()}, q14=q0)[str(arm)] if x["free"]][:nseed]:
        j = eko.jac_follow(arm, G + up, list(x["q14"]), 0.5)
        if j["ok"]: out.append(j["path"])
    if out: return out
    for x in [x for x in eko.f.ik(targets={str(arm): G[-1].tolist()}, q14=q0)[str(arm)] if x["free"]][:nseed]:
        j0 = eko.jac_follow(arm, G[-2::-1], list(x["q14"]), 0.5); j1 = eko.jac_follow(arm, up, list(x["q14"]), 0.5)
        if j0["ok"] and j1["ok"]: out.append([j0["path"][-1]] + list(j0["path"][::-1]) + list(j1["path"][1:]))
    return out

def hold_lay_plan(c, h_ang, u_new, site, arm=1, zl=0.27, zdown=0.11, nseed=8, via=(), log=print, pitch=True):
    """Plan a handle-pinch lay that KEEPS HOLDING: grab (top-down handle) -> straight lift to zl -> gated joint line
    (held mug checked with held_clear, incl. ≥0.27 m from its own base: a line via (-0.05,0.15) swung the hanging mug into link2 → joint-6 reflex) -> upright hover at site z 0.15 -> pitch 90 deg -> lower to TCP zdown.
    pitch=False: HOLD-CARRY UPRIGHT (no pitch; lower at site to TCP zdown, e.g. 0.035, handle at u_new) — the hinge pinch keeps it hanging upright.
    Returns dict(grab=q path, line=(q_a, q_b), lay=q path, flip, off) or None."""
    q0 = eko.f.state()["q14"]
    for flip in (False, True):
        D = scoop_plan(c, h_ang, u_new, site, 0, 0, 0.1, flip=flip)
        G = D["grab"]; G = [G[0]] + list(eko.interp_poses(G[0], G[1], 4))[1:]; Tg = G[-1]; off = held_offset(Tg, c)
        up = [Tg.copy() for _ in range(6)]
        for i, T in enumerate(up): T[2, 3] = Tg[2, 3] + (zl - Tg[2, 3]) * (i + 1) / 6
        if not pitch: D["lay"] = []
        L0 = (D["lay"] or D["carry"])[-1]; down = [L0.copy() for _ in range(4)]
        for i, T in enumerate(down): T[2, 3] = L0[2, 3] + (zdown - L0[2, 3]) * (i + 1) / 4
        PL = [D["carry"][-1]] + D["lay"] + down
        A = [p for p in _grab_paths(arm, G, up, q0, nseed) if _clear_near(c, p)]
        ia = slice(7 * (arm - 1), 7 * arm); near = [p for p in A if np.abs(np.asarray(p[1])[ia] - np.asarray(q0)[ia]).max() < 1.2]
        A = near or A          # prefer grab branches reachable from the current q by a short joint move
        B = []
        for x in [x for x in eko.f.ik(targets={str(arm): PL[0].tolist()}, q14=q0)[str(arm)] if x["free"]][:nseed]:
            j = eko.jac_follow(arm, PL, list(x["q14"]), 0.5)
            if not j["ok"]: continue
            with eko.obst_except(tuple(c), 0.07): pc = eko.path_clear(*j["path"])
            if pc[0] and held_clear(arm, j["path"][:len(D["lay"])], off, zmin=0.03)[0]: B.append(j["path"])
        log("flip", flip, "grab", len(A), "lay", len(B))
        best = None
        for a in A:
            for b in B:
                qa, qb = np.asarray(a[-1], float), np.asarray(b[0], float)
                d = np.abs(qa - qb).max()
                if best is not None and d >= best[0]: continue
                seg = _via_line(arm, qa, qb, via)
                if seg is None: continue
                with eko.obst_except(tuple(c), 0.07): pc = eko.path_clear(*seg)
                hc = held_clear(arm, seg, off, zmin=0.06)
                if pc[0] and hc[0]: best = (d, a, b, seg)
                else: log("line", pc[1], hc[1])
        if best: return dict(grab=best[1], line=best[3], lay=best[2], flip=flip, off=off, n_grab=len(G))
    return None

def _via_line(arm, qa, qb, via=(), n=10):
    """Joint polyline qa -> IK(via poses, nearest to the straight blend) -> qb, n samples per segment; None if no IK."""
    Q = [np.asarray(qa, float)]
    for k, T in enumerate(via):
        ref = qa + (qb - qa) * (k + 1) / (len(via) + 1)
        fr = [np.asarray(x["q14"], float) for x in eko.f.ik(targets={str(arm): np.asarray(T).tolist()}, q14=list(ref)).get(str(arm), []) if x["free"]]
        if not fr: return None
        Q.append(min(fr, key=lambda q: np.abs(q - ref).max()))
    Q.append(np.asarray(qb, float)); seg = []
    for a, b in zip(Q[:-1], Q[1:]): seg += [a + (b - a) * s for s in np.linspace(0, 1, n)][(1 if seg else 0):]
    o = 0 if arm == 1 else 7; A = np.array(seg)[1:, o:o + 7]   # the via IK can sit past the FR3 limits (q5 2.877 -> tracking_latch)
    if (A < eko.LIM_LO + 0.02).any() or (A > eko.LIM_HI - 0.02).any(): return None
    return seg


def _pitched(xy, d, z, s=1):
    """Pitched-hand pose (tool x up, tool z horizontal along d) at (xy, z); s=-1 rolls it 180 deg about tool z."""
    e = np.r_[np.cos(d), np.sin(d), 0]; T = np.eye(4); T[:3, :3] = np.c_[[0, 0, 1], np.cross(e, [0, 0, 1]), e]
    T[:3, :2] *= s; T[:3, 3] = [xy[0], xy[1], z]; return T

def carry_lying_plan(tcp_now, tcp_new_xy, d_new, arm=1, z_grasp=0.094, zl=0.25, vias=((),), nseed=8, log=print):
    """Re-grasp a LYING mug by its handle with the pitched hand (fingers along d = into the mug, as hold_lay left it)
    at tcp_now=(x,y,d), lift it lying to zl, joint polyline (held_clear with the lying offset; tries each via list) to
    above tcp_new_xy with the axis along d_new, lower to z_grasp+0.01. Returns dict(grab, n_app, line, lower, off) or None."""
    q0 = eko.f.state()["q14"]; A, B = [], []
    for s in (1, -1):
        Tg = _pitched(tcp_now[:2], tcp_now[2], z_grasp, s)
        off = Tg[:3, :3].T @ np.r_[-0.007 * Tg[:3, 2][:2], -0.055]
        pre = Tg.copy(); pre[:3, 3] -= 0.07 * Tg[:3, 2]; pre2 = pre.copy(); pre2[2, 3] += 0.10
        G = [pre2, pre] + list(eko.interp_poses(pre, Tg, 4))[1:]
        up = [Tg.copy() for _ in range(6)]
        for i, T in enumerate(up): T[2, 3] = z_grasp + (zl - z_grasp) * (i + 1) / 6
        for x in [x for x in eko.f.ik(targets={str(arm): G[0].tolist()}, q14=q0)[str(arm)] if x["free"]][:nseed]:
            j = eko.jac_follow(arm, G + up, list(x["q14"]), 0.5)
            if not j["ok"]: continue
            with eko.obst_except(tuple(tcp_now[:2]), 0.08): pc = eko.path_clear(*j["path"])
            if pc[0]: A.append((j["path"], len(G), off))
        Tn = _pitched(tcp_new_xy, d_new, zl, s)
        dn = [Tn.copy() for _ in range(6)]
        for i, T in enumerate(dn): T[2, 3] = zl + (z_grasp + 0.01 - zl) * (i + 1) / 6
        for y in [y for y in eko.f.ik(targets={str(arm): Tn.tolist()}, q14=q0)[str(arm)] if y["free"]][:nseed]:
            jd = eko.jac_follow(arm, dn, list(y["q14"]), 0.5)
            if not jd["ok"]: continue
            with eko.obst_except(tuple(tcp_new_xy), 0.12): pc = eko.path_clear(*jd["path"])
            if pc[0]: B.append(jd["path"])
    log("grab branches", len(A), "lower branches", len(B))
    for via in vias:
        pairs = sorted(((np.abs(np.asarray(a[0][-1]) - np.asarray(b[0])).max(), ia, ib) for ia, a in enumerate(A) for ib, b in enumerate(B)))
        for _, ia, ib in pairs[:12]:
            a, n_app, off = A[ia]; b = B[ib]
            seg = _via_line(arm, np.asarray(a[-1], float), np.asarray(b[0], float), via)
            if seg is None: continue
            pc = eko.path_clear(*seg); hc = held_clear(arm, seg, off, zmin=0.06)
            if pc[0] and hc[0]: return dict(grab=a, n_app=n_app, line=seg, lower=b, off=off)
            log("line", len(via), pc[1], hc[1])
    return None
