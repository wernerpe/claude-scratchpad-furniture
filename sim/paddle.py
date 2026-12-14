"""paddle.py - MIXED-set paddles (square 8 mm blade ~0.158 + wooden handle Ø0.019 ~0.12): blade locate, handle fit,\ntray grip (lift level by the handle), roll/dump, press-drag, natural-branch hover."""
import numpy as np
from eko import *

def locate(box=(-0.6,1.0,-0.6,0.95),zr=(-0.006,0.006),arms_ok=True):
    """ext_scene blue points at plate height -> min-area rectangle. Returns dict(c=xy, yaw=rad(0..pi/2), dims, n)."""
    import matplotlib.colors as mc
    P,C=ext_scene(); C=np.asarray(C,float); C=C/255 if C.max()>1 else C
    h=mc.rgb_to_hsv(C)
    m=(P[:,0]>box[0])&(P[:,0]<box[1])&(P[:,1]>box[2])&(P[:,1]<box[3])&(P[:,2]>zr[0])&(P[:,2]<zr[1])
    m&=(h[:,0]*360>190)&(h[:,0]*360<260)&(h[:,1]>0.35)&(P[:,0]>-0.64)&(P[:,1]<0.94)
    xy=P[m,:2]
    if len(xy)<50: return None
    c=np.median(xy,0); xy=xy[np.linalg.norm(xy-c,axis=1)<0.14]
    best=None
    for a in np.radians(np.arange(0,90,0.5)):
        R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); u=(xy-xy.mean(0))@R
        lo,hi=np.percentile(u,1,0),np.percentile(u,99,0); ar=np.prod(hi-lo)
        if best is None or ar<best[0]: best=(ar,a,hi-lo,xy.mean(0)+R@((hi+lo)/2))
    return dict(c=best[3],yaw=best[1],dims=best[2],n=len(xy))

def pdrag(arm,p,d,yaw,press=0.003,stop=18,hz=0.15,speed=0.02,n=12):
    """press-drag: goto hover over p, land (stop 3) at the top, drag by d pressed `press` below the landing z, lift.
    Returns dict(ok, land, why)."""
    g=jac_to(arm,down(p[0],p[1],hz,yaw),n=8,speed=0.05,null=1.0)
    if not g.get("ok"): g=hover_to(arm,p[0],p[1],yaw,hz)
    if not g.get("ok"): return dict(ok=False,why="hover "+str(g.get("why")))
    r=jac_to(arm,down(p[0],p[1],-0.006,yaw),n=6,speed=0.03,stop=3)
    if f.state()["fault"]: f.recover()
    zl=float(np.array(f.state()["tips"][str(arm)])[2,3])
    if zl<-0.004: 
        T=np.array(f.state()["tips"][str(arm)]); T[2,3]=hz; jac_to(arm,T,n=5,speed=0.05)
        return dict(ok=False,why="no landing",land=zl)
    z=zl-press
    r=jac_to(arm,down(p[0]+d[0],p[1]+d[1],z,yaw),n=n,speed=speed,stop=stop,null=1.0)
    if f.state()["fault"]: f.recover()
    T=np.array(f.state()["tips"][str(arm)]); T[2,3]=hz; jac_to(arm,T,n=5,speed=0.05)
    return dict(ok=bool(r.get("ok")),why=r.get("why"),land=zl,end=np.round(T[:2,3],3))

QLO=np.array([-2.9,-1.76,-2.9,-3.07,-2.9,-0.02,-2.9]); QHI=-QLO; QHI[3]=-0.07; QHI[5]=3.75
def hover_to(arm,x,y,yaw,hz=0.15):
    """Reach hover down(x,y,hz,yaw) in the NATURAL branch (q1 within 0.35 of the target azimuth, best q4 margin)
    via reach_config (parks first if the direct route fails). The flipped q1≈±2.5 branches jump_to picks from HOME
    trip joint-4/6 reflexes on low pushes/drags near arm1's base."""
    T=down(x,y,hz,yaw); q=list(map(float,f.state()["q14"])); a=int(arm)-1
    az=np.arctan2(y,x) if int(arm)==1 else np.arctan2(-y,-(x-0.70))
    L=[s for s in f.ik({str(arm):T.tolist()},q)[str(arm)] if s["free"]]
    L=[s for s in L if abs(np.angle(np.exp(1j*(s["q14"][7*a]-az))))<0.35]
    if not L: return dict(ok=False,why="no natural-branch ik")
    def marg(s):
        qq=np.array(s["q14"][7*a:7*a+7]); return np.min(np.minimum(qq-QLO,QHI-qq))
    L.sort(key=lambda s:-marg(s))
    for s in L[:3]:
        r=reach_config(arm,s["q14"],zmin=0.1)
        if not r.get("ok"):
            park(arm); r=reach_config(arm,s["q14"],zmin=0.1)
        if r.get("ok"): return r
    return r


def handle(hint, blade_c=None):
    """Paddle handle from the ext cloud (arms parked): lying_cyl near hint -> dict(c, ang, ends, blade_end, free_end).
    blade_end = the end nearer blade_c (default: the blade from locate())."""
    P = np.asarray(ext_scene()[0]); h = lying_cyl(P, hint)
    if blade_c is None: b = locate(); blade_c = b['c'] if b else hint
    e = sorted(h['ends'], key=lambda e: np.hypot(e[0]-blade_c[0], e[1]-blade_c[1]))
    h['blade_end'], h['free_end'] = np.array(e[0]), np.array(e[1]); return h

def tray_grip(arm, h, d=0.03, force=70, lift=0.12):
    """Grasp the handle d from the blade end at `force` (70 N keeps the blade level, ~18 deg roll) and lift to TCP `lift`.
    Returns dict(ok, p, yaw, axis) - axis = unit handle direction (blade->free) for roll_about()."""
    u = h['free_end'] - h['blade_end']; u /= np.linalg.norm(u); p = h['blade_end'] + d*u
    yaw = float((np.arctan2(u[1], u[0]) + np.pi/2 + np.pi) % (2*np.pi) - np.pi)
    grip(arm, 0.045)
    r = jump_to(arm, down(p[0], p[1], 0.15, yaw))
    if not (r or {}).get('ok'): return dict(ok=False, why='hover', p=p, yaw=yaw)
    r = line(arm, down(p[0], p[1], 0.004, yaw), n=8, speed=0.02, stop_force=4)
    if not r.get('ok') or f.state()['tips'][str(arm)][2][3] > 0.008: return dict(ok=False, why='landing', p=p, yaw=yaw)
    grip(arm, 0.0, force); time.sleep(1.5)
    for z in np.arange(0.02, lift+0.001, 0.03):
        if not line(arm, down(p[0], p[1], float(z), yaw), n=4, speed=0.01).get('ok'): return dict(ok=False, why=f'lift {z:.2f}', p=p, yaw=yaw)
    return dict(ok=True, p=p, yaw=yaw, axis=np.r_[u, 0.0])

def roll_about(arm, axis, deg, step=3):
    """Rotate the held tool about a world axis through the TCP by `deg` (sign = direction) with jac_follow.
    ±24 deg converges from a tray grip; ~45 deg did not."""
    from scipy.spatial.transform import Rotation as Rot
    T0 = np.array(f.state()['tips'][str(arm)]); a = np.asarray(axis, float); a /= np.linalg.norm(a)
    poses = []
    for th in np.radians(np.arange(step, abs(deg)+0.01, step)):
        T = T0.copy(); T[:3, :3] = Rot.from_rotvec(np.sign(deg)*a*th).as_matrix() @ T0[:3, :3]; poses.append(T)
    jf = jac_follow(arm, poses, null=0.2)
    if not jf.get('ok'): return jf
    return f.move(path=[f.state()['q14']] + jf['path'][1:], speed=0.04)


def blade_plane(c, r=0.2, hue=(95, 125), exclude=None, zmin=0.03):
    """RANSAC plane of a LIFTED blade in the ext cloud (bright points of `hue` within r of c, z>zmin, skipping points
    within 5 cm (xy) of `exclude`, e.g. the TCP). Returns (n_up unit normal, tilt deg, n points, inliers)."""
    import cv2
    P, C = ext_scene(); P = np.asarray(P); C = np.asarray(C)
    hsv = cv2.cvtColor(C.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    m = (hsv[:, 0] > hue[0]) & (hsv[:, 0] < hue[1]) & (hsv[:, 1] > 100) & (hsv[:, 2] > 150) & (np.hypot(P[:, 0]-c[0], P[:, 1]-c[1]) < r) & (P[:, 2] > zmin)
    if exclude is not None: m &= np.hypot(P[:, 0]-exclude[0], P[:, 1]-exclude[1]) > 0.05
    Q = P[m]
    if len(Q) < 50: return None, None, len(Q), 0
    rng = np.random.default_rng(0); best = (0, None)
    for _ in range(300):
        S = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(S[1]-S[0], S[2]-S[0]); L = np.linalg.norm(n)
        if L < 1e-9: continue
        n /= L; k = int((np.abs((Q-S[0]) @ n) < 0.003).sum())
        if k > best[0]: best = (k, n)
    n = best[1] * np.sign(best[1][2]); return n, float(np.degrees(np.arccos(n[2]))), len(Q), best[0]
