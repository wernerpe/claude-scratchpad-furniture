"""Offline reach map (IK only, no motion): for each arm, grid points x, y, z and yaws of straight-down tool poses,
count collision-free IK solutions inside the FR3 joint limits (rs.in_limits) (other arm at its current q). Run build() in rs.bg (~1 s per IK call)."""
import os
import numpy as np
import rs

PATH = os.path.join(rs.SNAP, "reach.npz")
X = {1: np.arange(-0.6, 0.81, 0.1), 2: np.arange(0.3, 1.41, 0.1)}
Y = np.arange(-0.2, 0.91, 0.1)
Z = np.array([0.06, 0.20, 0.35])
YAWS = np.array([0.0, np.pi / 2])


def build(log=print):
    q = rs.state()["q"].tolist(); out = {}
    for arm in (1, 2):
        N = np.zeros((len(X[arm]), len(Y), len(Z), len(YAWS)), int)
        for idx in np.ndindex(N.shape):
            i, j, k, m = idx
            T = rs._shift(rs.down(X[arm][i], Y[j], Z[k], YAWS[m]), -rs.ARM_OFFSET[arm])
            sols = rs.f.ik({str(arm): T.tolist()}, q).get(str(arm), [])
            N[idx] = sum(bool(s.get("free")) and rs.in_limits(s["q14"], arm) for s in sols)
        out[f"N{arm}"] = N; log("arm", arm, "reachable fraction", round(float((N.max(-1) > 0).mean()), 2))
        np.savez(PATH, X1=X[1], X2=X[2], Y=Y, Z=Z, YAWS=YAWS, **out)


def reachable(arm, x, y, z):
    """Nearest-grid lookup: (free-solution count per yaw) or None outside the grid."""
    r = np.load(PATH); Xa = r[f"X{arm}"]
    i, j, k = (np.abs(Xa - x).argmin(), np.abs(r["Y"] - y).argmin(), np.abs(r["Z"] - z).argmin())
    if abs(Xa[i] - x) > 0.05 or abs(r["Y"][j] - y) > 0.05: return None
    return r[f"N{arm}"][i, j, k]
