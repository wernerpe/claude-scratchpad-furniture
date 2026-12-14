"""Measured fin-ray finger geometry in the TOOL frame (tool z points from the hand to the fingertips; TCP = fingertip
level, z 0; tool y = closing axis). Built from arm2 wrist-cloud views of arm1's hand at 4 yaws (snaps/real/fingers/
{closed,open}_d*.npz, blue points; arm2's own fingers excluded), so it is a real measurement, not the sim hand model."""
import glob, json, os
import numpy as np

D = "/workspace/snaps/real/fingers"
EYE2 = np.array([0.52, 0.30, 0.33])   # arm2 TCP during the captures: its own blue fingers are excluded around it


def build(kind, dz=0.01):
    """Per 1 cm height band above the tip: 1st/99th-percentile tool-x and tool-y extents. Saved to profile_<kind>.json."""
    Q = []
    for f in sorted(glob.glob(f"{D}/{kind}_d*.npz")):
        d = np.load(f); Q.append(d["Pt"][np.linalg.norm(d["P"] - EYE2, axis=1) > 0.14])
    Q = np.vstack(Q); Q = Q[(np.abs(Q[:, 0]) < 0.12) & (np.abs(Q[:, 1]) < 0.12)]
    rows = []
    for h in np.arange(0.0, 0.12, dz):   # h = height above the fingertip = -tool z
        m = (-Q[:, 2] >= h) & (-Q[:, 2] < h + dz)
        if m.sum() < 100: continue
        lo, hi = np.percentile(Q[m, :2], 1, 0), np.percentile(Q[m, :2], 99, 0)
        rows.append([round(h, 3), *np.round([lo[0], hi[0], lo[1], hi[1]], 4).tolist()])
    json.dump(rows, open(f"{D}/profile_{kind}.json", "w")); return rows


def profile(kind="closed"):
    """Rows [h, x_lo, x_hi, y_lo, y_hi] (m); builds them on first use."""
    p = f"{D}/profile_{kind}.json"
    return json.load(open(p)) if os.path.exists(p) else build(kind)


def reach(h, kind="closed", axis="y"):
    """How far the fingers extend from the TCP axis at height h above the tip: max |extent| along tool y (closing
    axis) or tool x (across the fingers). Use it for clearances beside objects of height h (e.g. a 9 cm brick face:
    reach(0.09 - tcp_z_above_table))."""
    rows = np.array(profile(kind)); k = 3 if axis == "y" else 1
    ext = np.abs(rows[:, k:k + 2]).max(1)
    return float(np.interp(h, rows[:, 0] + 0.005, ext))
