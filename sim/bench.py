"""Bench assembly helpers (bench_end walls + bench_plank) from the ext cloud."""
import numpy as np, eko


def wall_fit(xy, r=0.08, P=None):
    """bench_end wall near xy: the 0.125-0.135 band gives the long axis (deg, mod 180); the centre is the midpoint of the
    two pegs (top 0.140, ~0.07 apart), which is more reliable than the band centre. Returns (c, axis_deg, top, peg_gap)."""
    if P is None: P = eko.ext_cloud()[0]
    d = np.linalg.norm(P[:, :2] - np.asarray(xy), axis=1) < r
    Q = P[d & (P[:, 2] > 0.125) & (P[:, 2] < 0.135)][:, :2]
    c = Q.mean(0); a = np.linalg.svd(Q - c)[2][0]; a = a if a[0] >= 0 else -a
    top = float(np.median(P[d & (P[:, 2] > 0.125) & (P[:, 2] < 0.135), 2]))
    Pk = P[d & (P[:, 2] > 0.1375) & (P[:, 2] < 0.145)]
    s = (Pk[:, :2] - c) @ a; t = (Pk[:, :2] - c) @ np.array([-a[1], a[0]])
    k = np.abs(t) < 0.02; s = s[k]
    lo, hi = s[s < 0], s[s > 0]
    if len(lo) > 3 and len(hi) > 3:
        m = (np.median(lo) + np.median(hi)) / 2; gap = np.median(hi) - np.median(lo)
    else: m, gap = 0.0, None
    tt = (Q - c) @ np.array([-a[1], a[0]]); c = c + m * a + np.median(tt) * np.array([-a[1], a[0]])
    return np.round(c, 4), round(float(np.degrees(np.arctan2(a[1], a[0])) % 180), 1), round(top, 4), gap and round(float(gap), 3)


def plank_fit(lo=(-0.5, 0.0), hi=(1.0, 1.0), z=(0.0145, 0.0195), P=None, rgb=None):
    """Flat bench_plank (0.317x0.059x0.024, top 0.017): brown points in the z band, trimmed PCA.
    Returns (centre from the two ends, axis unit (a_y>0), length seen, width seen)."""
    if P is None: P, rgb = eko.ext_cloud()
    m = (P[:, 2] > z[0]) & (P[:, 2] < z[1]) & (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]) & (rgb[:, 0] > rgb[:, 2] + 50)
    Q = P[m][:, :2]; c = np.median(Q, 0); k = np.ones(len(Q), bool)
    for _ in range(3):
        a = np.linalg.svd(Q[k] - c)[2][0]; a = a if a[1] > 0 else -a
        s = (Q - c) @ a; t = (Q - c) @ np.array([-a[1], a[0]]); k = (np.abs(t) < 0.04) & (np.abs(s) < 0.2); c = Q[k].mean(0)
    s = (Q[k] - c) @ a; t = (Q[k] - c) @ np.array([-a[1], a[0]])
    s0, s1 = np.percentile(s, [0.5, 99.5]); t0, t1 = np.percentile(t, [0.5, 99.5])
    c = c + a * (s0 + s1) / 2 + np.array([-a[1], a[0]]) * (t0 + t1) / 2
    return np.round(c, 4), np.round(a, 4), round(s1 - s0, 3), round(t1 - t0, 3)
