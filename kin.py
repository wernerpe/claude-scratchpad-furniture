"""Pure-python FR3 kinematics for silhouettes (choreography): link origins in WORLD for either arm.
Verified against the server's tips to 0.3 mm (arm1 base (0,0,0) yaw 0, arm2 base (0.7,0,0) yaw 180, TCP 0.206 past
the flange)."""
import numpy as np

DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2), (-0.0825, 0.384, -np.pi / 2),
      (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]
BASE = {1: (np.zeros(3), 0.0), 2: (np.array([0.7, 0, 0]), np.pi)}
TCP = 0.206


def _mdh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def points(arm, q7):
    """dict shoulder/elbow/wrist/flange/tcp (world xyz) and tool z for one arm's 7 joints."""
    b, yaw = BASE[arm]; c, s = np.cos(yaw), np.sin(yaw); B = np.eye(4); B[:2, :2] = [[c, -s], [s, c]]; B[:3, 3] = b
    T, P = B, []
    for (a, d, al), th in zip(DH, q7): T = T @ _mdh(a, d, al, th); P.append(T[:3, 3].copy())
    F = T @ _mdh(0, 0.107, 0, 0)
    return {"shoulder": P[1], "elbow": P[3], "wrist": P[4], "flange": F[:3, 3], "tcp": F[:3, 3] + TCP * F[:3, 2],
            "tool_z": F[:3, 2]}
