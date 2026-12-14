"""Wrist-camera calibration checks: a physically known block (arm2 gripped it centred at y 0.4518; top z 0.083) and
the four screw holes of the top wooden board in the cardboard box (fixed features seen by both wrist cams)."""
import glob, cv2, numpy as np, rs

D = "/workspace/snaps/real/wcal"


def blobs(P, C, x0=0.12, y0=0.36, res=0.002, n=160):
    """(area, x, y) of dark compact blobs (screw-hole candidates) in an orthographic grey image of points 0..9 cm high
    over [x0, x0+n*res) × [y0, y0+n*res). A blob is darker than its 4 cm neighbourhood by >25."""
    a = ((P[:, 0] - x0) / res).astype(int); b = ((P[:, 1] - y0) / res).astype(int)
    m = (a >= 0) & (a < n) & (b >= 0) & (b < n) & (P[:, 2] > 0.0) & (P[:, 2] < 0.09)
    g = np.zeros((n, n), np.float32); v = np.zeros((n, n), np.float32); g[a[m], b[m]] = C[m].mean(1); v[a[m], b[m]] = 1
    local = cv2.blur(g, (21, 21)) / np.maximum(cv2.blur(v, (21, 21)), 1e-3)
    dark = cv2.morphologyEx(((v > 0) & (g < local - 25)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    nl, _, st, cen = cv2.connectedComponentsWithStats(dark)
    return np.array([(st[i, 4], x0 + (cen[i, 1] + 0.5) * res, y0 + (cen[i, 0] + 0.5) * res) for i in range(1, nl)
                     if 4 <= st[i, 4] <= 60 and max(st[i, 2], st[i, 3]) <= 10 and st[i, 4] > 0.4 * st[i, 2] * st[i, 3]])


def holes(P, C, k=4):
    """The k largest hole blobs, sorted (x, y). Good enough for a calibrated view; use pattern_shift otherwise."""
    B = blobs(P, C); return np.array(sorted(map(tuple, B[np.argsort(B[:, 0])][-k:, 1:]))) if len(B) else np.zeros((0, 2))


def pattern_shift(B, ref, tol=0.008, tmax=0.06):
    """Translation t (x, y) mapping the reference hole pattern onto blobs B (area, x, y): vote over all blob-hole pairs,
    keep the shift (|t| < tmax, the pattern repeats at ~12 cm) matching the most holes within tol (ties: larger matched
    area), refine by the matched mean.
    Returns (t, number matched)."""
    best = (0, 0, None)
    for bx, by in B[:, 1:]:
        for rx, ry in ref:
            t = np.array([bx - rx, by - ry])
            if np.linalg.norm(t) > tmax: continue
            d = np.linalg.norm(B[None, :, 1:] - (ref + t)[:, None], axis=2)
            ok = d.min(1) < tol; area = B[d.argmin(1)[ok], 0].sum()
            if (ok.sum(), area) > best[:2]: best = (ok.sum(), area, (t, d.argmin(1), ok))
    if best[2] is None: return None, 0
    t, idx, ok = best[2]; return (B[idx[ok], 1:] - ref[ok]).mean(0), int(ok.sum())


def fit_offset(cam, files, ref, min_match=2):
    """Fit the WRIST_FIX model for `cam` from saved views of the board screw holes vs reference hole centres `ref` (4,2):
    uncorrected error e = a*P_x + b*P_y + c (xy). Returns (a, b, (cx, cy, 0)) and per-view residuals (mm)."""
    fix = rs.WRIST_FIX.pop(cam, None); A, E, names = [], [], []
    try:
        for fn in files:
            rgb, d, meta, _ = rs.load_frame(fn); P, C = rs.wrist_cloud(cam, rgb, d, meta); t, nm = pattern_shift(blobs(P, C), ref)
            if nm < min_match: continue
            Px, Py = np.array(meta["pose"])[:2, 0], np.array(meta["pose"])[:2, 1]
            A += [[Px[0], Py[0], 1, 0], [Px[1], Py[1], 0, 1]]; E += list(t); names.append(fn.split("/")[-1])
    finally:
        if fix is not None: rs.WRIST_FIX[cam] = fix
    A, E = np.array(A), np.array(E); sol = np.linalg.lstsq(A, E, rcond=None)[0]
    res = (E - A @ sol).reshape(-1, 2) * 1000
    return (sol[0], sol[1], (sol[2], sol[3], 0.0)), dict(zip(names, np.round(res, 1).tolist())), np.round(E.reshape(-1, 2) * 1000, 1)


def block_stats(P, x0=1.225, x1=1.265, yc=0.452):
    """y-centre/width of the block top over x0..x1, its +x end, and top z."""
    top = (P[:, 2] > 0.06) & (P[:, 2] < 0.10) & (np.abs(P[:, 1] - yc) < 0.06)
    s = top & (P[:, 0] > x0) & (P[:, 0] < x1)
    if s.sum() < 50: return None
    ylo, yhi = np.percentile(P[s, 1], [2, 98])
    e = top & (np.abs(P[:, 1] - yc) < 0.015)
    return dict(yc=(ylo + yhi) / 2, w=yhi - ylo, xend=np.percentile(P[e, 0], 99), ztop=np.median(P[s, 2]), n=int(s.sum()))


if __name__ == "__main__":
    for fn in sorted(glob.glob(D + "/v_*.npz")):
        rgb, d, meta, T = rs.load_frame(fn); P, C = rs.wrist_cloud("wrist2", rgb, d, meta); b = block_stats(P)
        print(fn.split("/")[-1], None if b is None else " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in b.items()))
