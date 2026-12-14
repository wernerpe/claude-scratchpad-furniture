"""External-camera calibration from the blue fin-ray fingers at known TCP poses (captures in snaps/real/calib/*.npz,
made with hands open 0.08, tool down, yaw pi/2). ext_side depth is RGB-aligned -> 3D Kabsch; see fit_side()."""
import glob
import numpy as np, cv2

D = "/workspace/snaps/real/calib"
K_EXT = {"fx": 386.1416931152344, "fy": 386.1416931152344, "cx": 320.0, "cy": 240.0}  # replaced by look() meta
Z_TABLE = -0.010   # table plane z in world (wrist clouds)


def frames(pattern="*.npz"):
    return sorted(glob.glob(f"{D}/{pattern}"))


def bluemask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int)
    return (np.abs(hsv[..., 0] - 98) <= 8) & (hsv[..., 1] > 120) & (hsv[..., 2] > 30)   # shaded fingers: V 40-90


def finger_masks(cam, files):
    """Per-frame blue masks with pixels blue in >40% of frames (tape, parked hand) removed, opened 3x3."""
    M = np.array([bluemask(np.load(f)[cam + "_rgb"]) for f in files]); static = M.mean(0) > 0.4
    k = np.ones((3, 3), np.uint8)
    return [cv2.morphologyEx((m & ~static).astype(np.uint8), cv2.MORPH_OPEN, k) > 0 for m in M]


def backproject(K, u, v, z):
    return np.stack([(u - K["cx"]) / K["fx"] * z, (v - K["cy"]) / K["fy"] * z, z], -1)


def side_points(K, files):
    """(C cam-frame finger centroids, P TCP positions, names) for frames with >=40 finger pixels with depth."""
    C, P, N = [], [], []
    for fn, m in zip(files, finger_masks("ext_side", files)):
        d = np.load(fn); dep = d["ext_side_d"]; v, u = np.nonzero(m & (dep > 0)); z = dep[v, u]
        if len(z) < 40: continue
        k = np.abs(z - np.percentile(z, 20)) < 0.03   # fingers are the nearest surface; thin-edge depth bleeds to background
        C.append(backproject(K, u[k], v[k], z[k]).mean(0)); P.append(d["T"][:3, 3]); N.append(fn.split("/")[-1])
    return np.array(C), np.array(P), N


def kabsch(A, B):
    """R, t minimising |R A_i + t - B_i|."""
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.eye(3); S[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def fit_side(C, P, plane, tol=0.02, it=300, seed=0):
    """Camera->world (R, t), finger-centroid height h above the TCP, residuals, inlier mask.
    R, t: Kabsch on the largest consistent subset (4-frame RANSAC, residual < tol). The fit maps finger centroids onto
    TCPs, so t is off by h along z; the table plane (n, d in the camera frame) fixes it: table -> Z_TABLE."""
    rng = np.random.default_rng(seed); best = None
    for _ in range(it):
        s = rng.choice(len(C), 4, replace=False); R, t = kabsch(C[s], P[s])
        k = np.linalg.norm(C @ R.T + t - P, axis=1) < tol
        if best is None or k.sum() > best.sum(): best = k
    R, t = kabsch(C[best], P[best]); res = np.linalg.norm(C @ R.T + t - P, axis=1)
    n, d = plane[:3], plane[3]; h = Z_TABLE - (R @ (-d * n) + t)[2]
    return R, t + [0, 0, h], h, res, best
