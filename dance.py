"""Free-arm celebration: joint-space choreography around READY ending in a dab (both arms point up and out toward
+x/+y: arm2 straight, arm1 bent at the elbow). build() -> list of (name, [q14 waypoints]); check() validates with the
server collision model, fold bar, joint margins, tip height and the stool keep-out box."""
import numpy as np
import rs

R1 = np.array([np.pi / 2, -0.785, 0, -2.356, 0, 1.571, 0.785])
R2 = np.array([-np.pi / 2, -0.785, 0, -2.356, 0, 1.571, 0.785])
DAB1 = np.array([-1.9, -1.5, 0, -1.0, 0, 3.4, 0.78])        # bent arm: upper arm leans toward +y, forearm up-out
DAB2 = np.array([-1.9, 0.45, 0, -0.7, 0, 3.2, 0.78])        # straight arm, hand ~(0.95,0.72,1.04): over the open table


def q14(d1=0, d2=0, base1=R1, base2=R2):
    return np.r_[base1 + d1, base2 + d2]


def J(**kw):
    """7-vector with named joint offsets, e.g. J(q1=0.3, q4=-0.2)."""
    v = np.zeros(7)
    for k, x in kw.items(): v[int(k[1:]) - 1] = x
    return v


SPEED = {"groove": 0.08, "pumps": 0.08, "spin": 0.1, "bang": 0.1, "dab": 0.05}


def build():
    seq = [("groove", [q14(J(q1=s * 0.3, q4=b * 0.25), J(q1=s * 0.3, q4=-b * 0.25))
                       for s, b in ((1, 1), (-1, -1), (1, 1), (-1, -1))] + [q14()]),
           ("pumps", [q14(J(q2=-0.35, q4=0.6, q6=-0.3)), q14(d2=J(q2=-0.35, q4=0.6, q6=-0.3))] * 2 + [q14()]),
           ("spin", [q14(J(q7=1.1), J(q7=1.1)), q14(J(q7=-0.4), J(q7=-0.4)), q14(J(q7=1.1), J(q7=1.1)), q14()]),  # model self-gap >= 2.6 cm
           ("bang", [q14(J(q6=s * 0.35), J(q6=s * 0.35)) for s in (1, -1, 1, -1)] + [q14()]),
           ("dab", [np.r_[DAB1, DAB2]])]
    return seq


def check(q_start, seq, n=12, stool=None):
    """Worst metrics along joint-linear interpolation of the whole sequence from q_start."""
    import stoolfun as S
    qs, q = [], np.asarray(q_start, float)
    for _, wps in seq:
        for w in wps: qs += [((1 - t) * q + t * w).tolist() for t in np.linspace(0, 1, n)[1:]]; q = np.asarray(w)
    res = rs.f.check(q14s=qs)["results"]; tips = rs.f.fk(q14s=qs)["tips"]
    out = {"free": all(r["free"] for r in res), "world": min(r["min_m"]["world"] for r in res),
           "arm_arm": min(r["min_m"]["arm_arm"] for r in res), "self": min(r["min_m"]["self"] for r in res),
           "fold_ok": all(r["fold_ok"] for r in res), "margin": min(rs.margin(x) for x in qs),
           "zmin": min(float(np.array(tips[a])[:, 2, 3].min()) for a in ("1", "2"))}
    if stool is not None:
        out["stool"] = min(S.box_clear(a, qs, *stool) for a in (1, 2))
    return out
