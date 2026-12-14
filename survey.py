"""Wrist-camera table survey: saved frames (snaps/real/survey/w<arm>_<i>.npz) -> merged world cloud -> top-down
colour image + height map. capture() takes the frames, merged() fuses them, ortho() rasterises, save_views() writes a PNG,
objects() lists raised blobs."""
import glob, os
import numpy as np, cv2
import rs

D = os.path.join(rs.WS, "snaps", "real", "survey")
BOX = (-0.65, 1.35, -0.2, 0.95)   # x0, x1, y0, y1 of the table region mapped
RES = 0.005


def merged(files=None, zmax=0.35):
    """World points, colours from all survey frames (pixels within 60 px of the image border dropped)."""
    P, C = [], []
    for fn in files or sorted(glob.glob(f"{D}/w*.npz")):
        rgb, d, meta, _ = rs.load_frame(fn); d = d.copy(); d[:, :60] = 0; d[:, -40:] = 0; d[:30] = 0; d[-40:] = 0
        cam = "wrist" + os.path.basename(fn)[1]   # w<arm>_<i>.npz -> WRIST_FIX applies
        p, c = rs.wrist_cloud(cam, rgb, d, meta); k = p[:, 2] < zmax; P.append(p[k]); C.append(c[k])
    return np.concatenate(P), np.concatenate(C)


# TCP hover spots (camera ~17 cm higher) covering the table; the idle arm parks out of the way.
SPOTS = {1: [(0.0, 0.34), (-0.3, 0.39), (-0.3, 0.60), (0.2, 0.60), (0.3, 0.49)],   # y > 0.60: no IK at z 0.40
         2: [(0.5, 0.39), (0.55, 0.60), (0.75, 0.59), (0.95, 0.64), (1.0, 0.39)]}
PARK = {1: (-0.3, 0.39), 2: (1.0, 0.39)}


def capture(z=0.40, log=print):
    """Re-take all survey frames (~3 min: run with rs.bg). Old w*.npz are removed first."""
    for fn in glob.glob(f"{D}/w*.npz"): os.remove(fn)
    for arm in (1, 2):
        log("park", 3 - arm, rs.hover(3 - arm, *PARK[3 - arm], z).get("ok"))
        for i, (x, y) in enumerate(SPOTS[arm]):
            r = rs.hover(arm, x, y, z); log(arm, i, r.get("ok"), r.get("why"))
            if r.get("ok"): rs.grab(f"wrist{arm}", f"{D}/w{arm}_{i}.npz")


def ortho(P, C, box=BOX, res=RES):
    """(rgb image, height map) rows = x from box x0 (down), cols = y from y0 (right); highest point wins; NaN = unseen."""
    x0, x1, y0, y1 = box; nx, ny = int((x1 - x0) / res), int((y1 - y0) / res)
    i = ((P[:, 0] - x0) / res).astype(int); j = ((P[:, 1] - y0) / res).astype(int)
    k = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); i, j, z, c = i[k], j[k], P[k, 2], C[k]
    o = np.argsort(z); i, j, z, c = i[o], j[o], z[o], c[o]          # later (higher) writes win
    H = np.full((nx, ny), np.nan, np.float32); H[i, j] = z
    img = np.zeros((nx, ny, 3), np.uint8); img[i, j] = c
    return img, H


def save_views(img, H, path=None, zmax=0.25):
    """Side-by-side colour ortho and height (jet, 0..zmax) PNG with a 10 cm grid; returns the path."""
    path = path or os.path.join(rs.SNAP, "survey.png")
    h = np.nan_to_num(np.clip(H / zmax, 0, 1)); hm = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm[np.isnan(H)] = 0; out = np.hstack([img[:, :, ::-1], hm])
    x0, _, y0, _ = BOX; step = int(0.1 / RES)
    for r in range(0, out.shape[0], step): out[r, :] = (80, 80, 80)
    for c in range(0, img.shape[1], step): out[:, c] = (80, 80, 80); out[:, c + img.shape[1]] = (80, 80, 80)
    cv2.imwrite(path, out); return path


def objects(H, zlo=0.015, zhi=0.30, min_area=0.002, box=BOX, res=RES):
    """Connected cells of the height map with zlo < z < zhi: list of dict(x=(x0, x1), y=(y0, y1), area m², zmax, zmed).
    Includes the arm base plates and cables: (0, 0.02) and (0.7, 0) are the arm bases."""
    from scipy import ndimage
    Hz = np.nan_to_num(H, nan=0.0); lab, _ = ndimage.label((Hz > zlo) & (Hz < zhi)); x0, _, y0, _ = box; out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        k = lab[sl] == i; a = k.sum() * res * res
        if a >= min_area:
            out.append(dict(x=(x0 + sl[0].start * res, x0 + sl[0].stop * res), y=(y0 + sl[1].start * res, y0 + sl[1].stop * res),
                            area=a, zmax=float(Hz[sl][k].max()), zmed=float(np.median(Hz[sl][k]))))
    return out
