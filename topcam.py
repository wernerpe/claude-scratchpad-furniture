"""ext_top camera in world coordinates (motion-free overview).
T (camera->world) seeded from the cardboard box footprint on the RANSAC table plane;
checked by projecting both live TCPs: ~15 px / 2-3 cm error. Good for coarse finding only."""
import numpy as np
import rs

T = np.load("snaps/real/calib/top_T.npy")
K = dict(fx=387.63677978515625, fy=387.1571350097656, cx=316.46502685546875, cy=245.28733825683594)


def cloud(d=None):
    """World xyz (N,3) of every valid ext_top depth pixel, plus their (v,u) pixel indices."""
    if d is None: d = rs.look("ext_top")[1]
    v, u = np.nonzero(d > 0); z = d[v, u]
    P = np.stack([(u - K["cx"]) / K["fx"] * z, (v - K["cy"]) / K["fy"] * z, z], 1)
    return P @ T[:3, :3].T + T[:3, 3], (v, u)


def project(w):
    """World point -> (u, v) ext_top pixel."""
    p = np.linalg.solve(T, np.r_[w, 1])[:3]
    return K["fx"] * p[0] / p[2] + K["cx"], K["fy"] * p[1] / p[2] + K["cy"]


def height_map(res=0.01, box=(-0.7, 1.4, -0.5, 0.9), d=None):
    """Max world z per (x,y) cell, NaN where unseen. Rows = x, cols = y."""
    return rs.height_map(cloud(d)[0], *box, res=res)
