"""Board flip toolkit (MIXED table_top board: 0.183 u x 0.243 v x 0.012, frames on +n at (+-0.0545,+-0.084), 0.025 tall).
Board frame B = [u v n | centre] (mid-plane centre). See SEMANTIC_MEMORY 'BOARD FLIP RECIPE'.
  top_grip_T(C,n,v,dv,tl,s)  TCP pose pinching the TOP edge of a board standing on an edge (C=board centre, top edge at C+0.0765z)
  grip_chain(arm,G,A)        OBST-clear approach path A->G (q14 list) over all free IK branches at G
  reach_diag(arm,poses,q)    per-layer (n free IK, n forward-reachable within maxjump): finds where a plan_graph chain breaks
  stand_B(C,v) / flat_B(c)   standing (u=-z) and frames-down (u=-x, v=+y, n=-z) board poses
  carry_poses(Hi,Bst,Bf,mid,air,nrot)  lift 0.20 -> upright translate to mid -> roll to air -> Bf+0.10 -> +0.03 -> +0.004 (TCP = B@Hi)
"""
import numpy as np, eko
def hand(p,z,y):
    z=np.asarray(z,float); z=z/np.linalg.norm(z); y=np.asarray(y,float); y=y-(y@z)*z; y/=np.linalg.norm(y)
    M=np.eye(4); M[:3,:3]=np.c_[np.cross(y,z),y,z]; M[:3,3]=p; return M
def tr(B,d): M=np.array(B,float).copy(); M[:3,3]+=np.asarray(d,float); return M
def stand_B(C,v):
    u=np.array([0,0,-1.]); v=np.asarray(v,float); B=np.eye(4); B[:3,:3]=np.c_[u,v,np.cross(u,v)]; B[:3,3]=C; return B
def flat_B(c):
    B=np.eye(4); B[:3,:3]=np.c_[[-1.,0,0],[0,1.,0],[0,0,-1.]]; B[:3,3]=c; return B
def top_grip_T(C,n_,v_,dv,tl_deg,s):
    """tilt tl_deg in the board plane: positive = wrist toward +v. Returns (T, approach z)."""
    a=np.radians(tl_deg); z_=np.cos(a)*np.array([0,0,-1.])-np.sin(a)*np.asarray(v_,float)
    return hand(np.asarray(C,float)+dv*np.asarray(v_,float)+[0,0,0.0765],z_,s*np.asarray(n_,float)), z_
def grip_chain(arm,G,A,k=6,q14=None,maxn=40):
    q14=q14 or eko.f.state()['q14']
    sols=[x for x in eko.f.ik({str(arm):np.asarray(G).tolist()},q14).get(str(arm),[]) if x.get('free')]
    sols.sort(key=lambda x:-min(x['min_m'].values()))
    back=eko.interp_poses(np.asarray(G),np.asarray(A),k)
    for x in sols[:maxn]:
        r=eko.jac_follow(arm,back[1:],q14=x['q14'],null=0.5)
        if not r['ok']: continue
        P=([x['q14']]+r['path'][1:] if len(r['path'])==len(back) else [x['q14']]+r['path'])[::-1]
        if all(eko.path_clear(P[i],P[i+1])[0] for i in range(len(P)-1)): return P
    return None
def reach_diag(arm,poses,q,maxjump=0.4):
    sl=slice((arm-1)*7,arm*7); prev=None; out=[]
    for T in poses:
        S=np.array([x['q14'][sl] for x in eko.f.ik({str(arm):np.asarray(T).tolist()},q)[str(arm)] if x['free']]).reshape(-1,7)
        R=S if prev is None else np.array([s for s in S if len(prev) and np.min(np.max(np.abs(prev-s),axis=1))<maxjump]).reshape(-1,7)
        out.append((len(S),len(R))); prev=R
    return out
def carry_poses(Hi,Bst,Bf,mid=(0.25,0.15,0.30),air=(0.2,0.2,0.26),nrot=32):
    seg=lambda a,b,n:[P@Hi for P in eko.interp_poses(a,b,n)]
    B1=tr(Bst,[0,0,0.20]); Bm=Bst.copy(); Bm[:3,3]=mid; Ba=Bf.copy(); Ba[:3,3]=air
    B3=tr(Bf,[0,0,0.10]); B4=tr(Bf,[0,0,0.03]); B0=tr(Bf,[0,0,0.004])
    return seg(Bst,B1,8)+seg(B1,Bm,10)[1:]+seg(Bm,Ba,nrot)[1:]+seg(Ba,B3,8)[1:]+seg(B3,B4,8)[1:]+seg(B4,B0,4)[1:]
