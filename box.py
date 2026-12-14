"""Cardboard-box investigation helpers (box ~x -0.12..0.42, y 0.36..0.66; wooden plate with 4 countersunk holes in
its tray). Measure the box walls and the plate holes in WORLD coordinates from any wrist cloud, so a fixed observer
arm can tell whether a push moved the plate relative to the box or dragged the whole box."""
import numpy as np, rs, wcal


def edges(P, zlo=0.015):
    """Box outline from raised points: front (max x) in the y band 0.42..0.60, and the -y / +y side walls (min / max y)
    in the x band 0.20..0.36 (95th/5th percentiles of points above zlo, so stray points don't count)."""
    up = P[P[:, 2] > zlo]
    a = up[(up[:, 1] > 0.42) & (up[:, 1] < 0.60) & (up[:, 0] > 0.2) & (up[:, 0] < 0.6)]
    b = up[(up[:, 0] > 0.20) & (up[:, 0] < 0.36) & (up[:, 1] > 0.25) & (up[:, 1] < 0.8)]
    pc = lambda v, q: round(float(np.percentile(v, q)), 3) if len(v) > 20 else None
    return {"front_x": pc(a[:, 0], 99.5), "y_lo": pc(b[:, 1], 0.5), "y_hi": pc(b[:, 1], 99.5)}


def holes(P, C, k=4):
    """The k largest dark blobs on the plate area (x 0.15..0.47, y 0.38..0.70) as [(x, y)], largest first."""
    B = wcal.blobs(P, C, x0=0.15, y0=0.38, n=160)
    return [(round(float(x), 3), round(float(y), 3)) for a, x, y in sorted(B, key=lambda b: -b[0])[:k]]


def observe(cam, tag=None):
    """One fresh wrist frame -> {'edges', 'holes'}; with tag also saves snaps/real/box_<tag>.png and .npz."""
    rgb, d, meta = rs.look(cam)[:3]; P, C = rs.wrist_cloud(cam, rgb, d, meta)
    if tag:
        from PIL import Image
        Image.fromarray(rgb).save(f"{rs.SNAP}/box_{tag}.png"); np.savez(f"{rs.SNAP}/box_{tag}.npz", P=P, C=C)
    return {"edges": edges(P), "holes": holes(P, C)}
