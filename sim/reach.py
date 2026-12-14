"""reach.py - fast IK chains (ik_near walk from the hardest pose; ~0.3 s per pose per candidate, vs minutes for plan_chain)."""
import numpy as np
import eko
from eko import f, ik_near, tilt_pose

def chain(arm, S, hard=-1, ncand=6, maxstep=0.5):
    """Joint chain through pose list S (list of 4x4). Seeds with the ncand IK solutions of S[hard] with the best joint margin,
    walks ik_near outward both ways, keeps the chain with max min-margin whose largest joint step < maxstep. Returns (chain, margin) or (None, why)."""
    sl = slice(0, 7) if arm == 1 else slice(7, 14); n = len(S); hard %= n
    q = np.array(f.state()["q14"])
    r = f.ik({str(arm): np.asarray(S[hard])}, q.tolist(), n_theta=121)
    sols = sorted([np.array(s["q14"]) for s in r.get(str(arm), []) if s.get("free")], key=lambda v: -eko._margin(v[sl]))[:ncand]
    if not sols: return None, "no free IK at the hard pose"
    best = None
    for qe in sols:
        ch = {hard: qe}; ok = True
        for rng in (range(hard - 1, -1, -1), range(hard + 1, n)):
            prev = qe
            for i in rng:
                qi = ik_near(arm, S[i], prev)
                if qi is None: ok = False; break
                ch[i] = prev = qi
            if not ok: break
        if not ok: continue
        L = [ch[i] for i in range(n)]
        step = max((np.abs(a - b).max() for a, b in zip(L, L[1:])), default=0)
        marg = min(eko._margin(c[sl]) for c in L)
        if step < maxstep and (best is None or marg > best[1]): best = (L, marg)
    return best if best else (None, "all seeds dead or jumpy")

def axis_poses(T, backs=(0.12, 0.09, 0.06, 0.04, 0.02, 0.0)):
    """Poses backing off along -tool z from grasp pose T (approach along the tool axis), far -> near."""
    out = []
    for b in backs:
        T2 = np.array(T, float).copy(); T2[:3, 3] -= b * T2[:3, 2]; out.append(T2)
    return out

def goto_chain(arm, ch, log=print):
    """Bring `arm` to the start of joint chain ch: qline to ch[0]; else jump_to its pose (nearest to ch[0]), then, if that
    landed on another IK branch, re-walk the whole chain's poses with ik_near from there. Returns the chain to run (or None)."""
    sl = slice(0, 7) if arm == 1 else slice(7, 14)
    r = eko.qline(arm, ch[0])
    if r.get("ok"): return list(ch)
    log("qline", r.get("why"))
    Ts = [np.array(T) for T in f.fk(q14s=[np.asarray(c).tolist() for c in ch])["tips"][str(arm)]]
    r = eko.jump_to(arm, Ts[0], near=ch[0]); log("jump", r.get("ok"), r.get("why"))
    if not r.get("ok"): return None
    q = np.array(f.state()["q14"])
    if np.abs(q[sl] - np.asarray(ch[0])[sl]).max() < 0.3: return [q] + list(ch[1:])
    L = [q]
    for T in Ts[1:]:
        qi = eko.ik_near(arm, T, L[-1])
        if qi is None: log("rechain failed"); return None
        L.append(qi)
    return L

def shift(arm, L, d):
    """Re-target joint chain L by a world offset d (xyz) with an ik_near walk from L's own joints (fast, ~0.3 s/pose). None on failure."""
    Ts = [np.array(T) for T in f.fk(q14s=[np.asarray(c).tolist() for c in L])["tips"][str(arm)]]
    out = []
    for T, q in zip(Ts, L):
        T = T.copy(); T[:3, 3] += np.asarray(d, float)
        qi = eko.ik_near(arm, T, out[-1] if out else q)
        if qi is None: return None
        out.append(qi)
    return out


def ik_go(arm, T, zmin=0.12, n=25, speed=0.04, go=True, n_theta=31, natural=True):
    """Joint-line jump to pose T (planner-free; use when grasp_at/park_safe hang): free f.ik solutions sorted by joint
    distance from the live q (natural=True puts q1 ≈ target azimuth first), the first whose straight joint line passes eko.qline's gate+OBST+tip-z check is run; else the first that staged_q can reach.
    Returns qline's dict (+ 'q' goal) or {ok False, why}."""
    q14 = np.array(f.state()["q14"], float); sl = slice(0, 7) if arm == 1 else slice(7, 14)
    sols = [s for s in f.ik({str(arm): np.asarray(T).tolist()}, q14.tolist(), n_theta).get(str(arm), []) if s.get("free")]
    base = (0.0, 0.0) if arm == 1 else (0.72, 0.0)     # natural branch: q1 ~ target azimuth (flipped q1 branches trip reflexes low down)
    az = np.arctan2(T[1][3] - base[1], T[0][3] - base[0])
    wrap = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)
    sols.sort(key=lambda s: (natural and wrap(np.array(s["q14"])[sl][0] - az) > 0.8, np.abs(np.array(s["q14"])[sl] - q14[sl]).max()))
    last = "no free ik"
    for s in sols[:12]:                               # per candidate: straight joint line, else joint-group staging
        r = eko.qline(arm, s["q14"], n=n, zmin=zmin, go=False)
        if r["ok"]:
            r = eko.qline(arm, s["q14"], n=n, zmin=zmin, go=go, speed=speed); r["q"] = s["q14"]; return r
        last = r["why"]
        r = staged_q(arm, s["q14"], zmin=zmin, go=False)
        if r["ok"]:
            r = staged_q(arm, s["q14"], zmin=zmin, go=go, speed=speed); r["q"] = s["q14"]; return r
    return {"ok": False, "why": last, "nsol": len(sols)}


def staged_q(arm, qgoal, zmin=0.12, speed=0.05, go=True, n=12, q0=None):
    """Joint move of one arm to qgoal (7- or 14-vector) as a sequence of single-group straight joint lines
    (groups q1,q2,q3,q4,wrist in the first order whose every segment passes path_clear + tip z). Fixes
    straight-line arm_arm hits (e.g. flipped arm1 branch -> HOME). Returns {ok, order} (why on failure)."""
    import itertools
    q = np.array(f.state()["q14"] if q0 is None else q0, float); o = 0 if arm == 1 else 7; g = np.asarray(qgoal, float)
    g = g[o:o + 7] if g.size == 14 else g
    G = [[0], [1], [2], [3], [4, 5, 6]]
    for perm in itertools.permutations(range(5)):
        cur = q.copy(); segs = []
        for k in perm:
            nxt = cur.copy(); nxt[[o + j for j in G[k]]] = g[G[k]]
            if np.allclose(nxt, cur): continue
            path = [cur + (nxt - cur) * t for t in np.linspace(0, 1, n)]
            ok, _ = eko.path_clear(*[p.tolist() for p in path])
            if not ok or min(eko.fk_local(arm, p[o:o + 7])[2, 3] for p in path) < zmin: break
            segs.append(path); cur = nxt
        else:
            if go:
                for s in segs:  # one move per segment: a single long multi-segment f.move stopped short twice
                    r = f.move(path=[p.tolist() for p in s], speed=speed, stop_force=12)
                    if not r["ok"]: return {"ok": False, "order": perm, "why": "move stopped", "r": {k: r.get(k) for k in ("refused", "contact", "warning")}}
                return {"ok": True, "order": perm}
            return {"ok": True, "order": perm}
    return {"ok": False, "why": "no staging order clear"}
