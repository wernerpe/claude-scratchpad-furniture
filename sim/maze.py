"""Wire-maze toolkit (MIXED set: `wire_maze` free body + `shuttle` ring). See SEMANTIC_MEMORY 'Wire maze'.
MAP = maze pose (post-A xy at the bend, leg-1 heading deg); refresh with remap() after anything touches the maze.
wire_path(c0) -> dense centreline from the ring centre c0 up post A, bend 1, leg 1, U, leg 2, bend 3, free end.
ring_frames + hand(...) -> TCP poses for a handle pinch; reach_profile() -> how far arm IK/jac_follow can track it.
follow(arm, poses, speed, stop) = jac_follow + gate + move (the gate/IK do NOT see the maze: always pass stop).
red_pts/circ_fit locate the ring from a wrist view straight above."""
import re
import numpy as np, os, json, eko
def frame(p,zax,yax):
    z=np.array(zax,float);z/=np.linalg.norm(z);y=np.array(yax,float);y-=z*(y@z);y/=np.linalg.norm(y);x=np.cross(y,z)
    T=np.eye(4);T[:3,0]=x;T[:3,1]=y;T[:3,2]=z;T[:3,3]=p;return T
def hd(d): d=np.radians(d); return np.array([np.cos(d),np.sin(d),0.])
Z=np.array([0,0,1.])
def hand(c,t,e1,rad=0.038,psi=45,sgn=1,dz=0.0):
    t=np.asarray(t,float);e1=np.asarray(e1,float);ps=np.radians(psi)
    zt=-(np.cos(ps)*t+np.sin(ps)*e1); y=sgn*np.cross(t,e1)
    return frame(np.asarray(c,float)+rad*e1+dz*t,zt,y)
def tip(arm=2): return np.array(eko.f.state()['tips'][str(arm)])

def follow(arm, poses, speed=0.01, stop=None, go=True, null=0.3):
    q=np.array(eko.f.state()['q14'])
    r=eko.jac_follow(arm,[np.asarray(P) for P in poses],q.tolist(),null=null)
    if not r['ok']: return {'ok':False,'why':r['why']}
    Q=np.array(r['path']); res=eko.f.check(q14s=Q.tolist())['results']
    bad=[x['binding'] for x in res if not x['free']]
    if bad: return {'ok':False,'why':'gate','binding':bad[0]}
    if not go: return {'ok':True,'path':Q}
    return eko.f.move(path=Q.tolist(),speed=speed,stop_force=stop) or {'ok':True}
def st(arm=2):
    s=eko.f.state(); return dict(tip=np.array(s['tips'][str(arm)])[:3,3].round(4), w=round(s['hands'][str(arm)]['width_m'],4), wr=np.round(s['wrench'][str(arm)],1), fault=s['fault'])

WIRE=None
def wire_hits(T0,T1=None,n=8,w=0.03):
    """hand/body cloud hits vs WIRE (set maze.WIRE = grey wire points first, e.g. from remap's cloud)"""
    assert WIRE is not None, 'set maze.WIRE'
    Ts=[T0] if T1 is None else [interp(T0,T1,k/n) for k in range(n+1)]
    out=[]
    for T in Ts:
        fh,bh=eko.hand_pts_hits(T,WIRE,w=w); out.append((int(np.size(fh)) if np.ndim(fh) else int(fh),int(np.size(bh)) if np.ndim(bh) else int(bh)))
    return out
def interp(T0,T1,a):
    from scipy.spatial.transform import Rotation as R, Slerp
    s=Slerp([0,1],R.from_matrix([T0[:3,:3],T1[:3,:3]])); M=np.eye(4); M[:3,:3]=s(a).as_matrix(); M[:3,3]=T0[:3,3]*(1-a)+T1[:3,3]*a; return M

def rodrigues(v,k,th):
    k=k/np.linalg.norm(k); return v*np.cos(th)+np.cross(k,v)*np.sin(th)+k*(k@v)*(1-np.cos(th))
MAP=dict(A=(0.5427, 0.3343),h1=154.22)
def centreline(P,C,A,rad=0.11):
    """ordered 2D centreline of the horizontal wire (grey pts z .085-.106) by geodesic binning (3 mm), from the post-A end"""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    g=C/(C.max() if C.max()>1 else 1)
    grey=(np.abs(g[:,0]-g[:,1])<0.06)&(np.abs(g[:,1]-g[:,2])<0.06)&(g.mean(1)>0.35)
    X=P[grey&(np.hypot(P[:,0]-A[0],P[:,1]-A[1])<rad)&(P[:,2]>0.085)&(P[:,2]<0.106)][::2,:2]
    pr=cKDTree(X).query_pairs(0.003,output_type='ndarray'); d=np.linalg.norm(X[pr[:,0]]-X[pr[:,1]],axis=1)
    G=coo_matrix((np.r_[d,d],(np.r_[pr[:,0],pr[:,1]],np.r_[pr[:,1],pr[:,0]])),shape=(len(X),len(X))).tocsr()
    far=lambda D: int(np.argmax(np.where(np.isfinite(D),D,-1)))
    i=far(dijkstra(G,indices=int(np.argmin(np.linalg.norm(X-A,axis=1))))); i=far(dijkstra(G,indices=i)); D=dijkstra(G,indices=i)
    ok=np.isfinite(D); L=[X[ok&(D>=b)&(D<b+0.003)].mean(0) for b in np.arange(0,D[ok].max()+0.003,0.003) if (ok&(D>=b)&(D<b+0.003)).sum()>3]
    L=np.array(L)
    if np.linalg.norm(L[-1]-A)<np.linalg.norm(L[0]-A): L=L[::-1]
    return L

SHAPE_FILE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'maze_shape.json')
def save_shape(L,E,A=None,h1=None):
    """store centreline + free-end xy in the maze frame (origin A, rotated by -h1)"""
    A=np.array(MAP['A'] if A is None else A); h=MAP['h1'] if h1 is None else h1; a=np.radians(-h)
    R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    json.dump(dict(L=((np.asarray(L)-A)@R.T).round(5).tolist(),E=(R@(np.asarray(E)-A)).round(5).tolist()),open(SHAPE_FILE,'w'))

def shape_world():
    S=json.load(open(SHAPE_FILE)); A=np.array(MAP['A']); a=np.radians(MAP['h1'])
    R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return A+np.array(S['L'])@R.T, A+R@np.array(S['E'])

def wire_path(c0,ds=0.004,rb=0.009,zc=0.0936,ztop=0.20,nb=24):
    """dense 3D centreline (points, unit tangents) from ring centre c0 up post A, bend 1, the MEASURED horizontal
    centreline (maze_shape.json), bend 3 and up the free end (tip z≈0.166) to ztop"""
    from scipy.interpolate import splprep,splev
    L,E=shape_world(); A=np.array(MAP['A'])
    u0=L[min(3,len(L)-1)]-L[0]; u0/=np.linalg.norm(u0); u2=L[-1]-L[-4]; u2/=np.linalg.norm(u2)
    L=L[((L-A)@u0>rb)&((L-E)@u2<-rb)]
    S0=A+rb*u0; S1=E-rb*u2
    tck,_=splprep(np.r_[[S0],L,[S1]].T,s=len(L)*0.0006**2); uu=np.linspace(0,1,400); Hx=np.array(splev(uu,tck)).T
    seg=np.linalg.norm(np.diff(Hx,axis=0),axis=1); cs=np.r_[0,np.cumsum(seg)]; m=max(2,int(cs[-1]/ds))
    Hx=np.array([np.interp(np.linspace(0,cs[-1],m+1),cs,Hx[:,k]) for k in range(2)]).T
    P=[]; z1=zc-rb; m=int((z1-c0[2])/ds)+1
    for k in range(m+1):
        a=k/m; P.append([*(np.asarray(c0[:2])*(1-a)+A*a),c0[2]+(z1-c0[2])*a])
    C1=np.r_[A+rb*u0,z1]
    for th in np.linspace(0,np.pi/2,nb)[1:-1]: P.append(C1+np.r_[-rb*np.cos(th)*u0,rb*np.sin(th)])
    for h in Hx: P.append(np.r_[h,zc])
    C3=np.r_[S1,zc+rb]
    for th in np.linspace(0,np.pi/2,nb)[1:]: P.append(C3+np.r_[rb*np.sin(th)*u2,-rb*np.cos(th)])
    m=int((ztop-zc-rb)/ds)
    for k in range(1,m+1): P.append(np.r_[E,zc+rb+(ztop-zc-rb)*k/m])
    P=np.array(P); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
    T[0]=[0,0,1]; return P,T

def ring_frames(P,Tn,e1):
    F=[];e=np.asarray(e1,float)
    for i in range(len(P)):
        t=Tn[i]
        if i>0:
            tp=Tn[i-1];k=np.cross(tp,t);s=np.linalg.norm(k)
            if s>1e-9: e=rodrigues(e,k,np.arctan2(s,tp@t))
        e=e-t*(e@t);e/=np.linalg.norm(e)
        M=np.eye(4);M[:3,0]=e;M[:3,1]=np.cross(t,e);M[:3,2]=t;M[:3,3]=P[i];F.append(M)
    return F

def red_pts(arm=2, c=(0.5885,0.5009), r=0.06, zmax=0.035):
    import eko, numpy as np
    P,C=eko.cloud(f"wrist{arm}"); m=eko.COLMASK['red'](C/(C.max() if C.max()>1 else 1))
    Q=P[m]; return Q[(np.hypot(Q[:,0]-c[0],Q[:,1]-c[1])<r)&(Q[:,2]<zmax)]
def circ_fit(pts, c, it=3):
    import numpy as np
    cx,cy=c
    for _ in range(it):
        d=pts[:,:2]-[cx,cy]; r_=np.hypot(*d.T); a_=np.arctan2(d[:,1],d[:,0]); o=[]
        for b in np.linspace(-np.pi,np.pi,37)[:-1]:
            s=(a_>=b)&(a_<b+np.pi/18)
            if s.sum(): o.append(pts[s][np.argmax(r_[s]),:2])
        o=np.array(o); A=np.c_[2*o,np.ones(len(o))]; sol=np.linalg.lstsq(A,(o**2).sum(1),rcond=None)[0]
        cx,cy=sol[:2]; R=float(np.sqrt(sol[2]+cx**2+cy**2))
    return np.array([cx,cy]),R

def reach_profile(c0,e1,psi=45,sgn=1,rad=0.038,dz=0.003,i0=None,maxsol=12,arm=2):
    """for each free IK sol at leg-1 pose i0: backward-ok and how far forward jac_follow gets (index)"""
    R0=np.eye(4);R0[:3,0]=e1;R0[:3,1]=np.cross(Z,e1);R0[:3,2]=Z;R0[:3,3]=c0
    Trel=np.linalg.inv(R0)@(frame(np.asarray(c0,float)+rad*np.asarray(e1,float)+dz*Z,-np.asarray(e1,float),sgn*Z) if rim else hand(c0,Z,e1,rad=rad,psi=psi,sgn=sgn,dz=dz))
    P,Tn=wire_path(c0,ds=0.003);F=ring_frames(P,Tn,e1);H=[Fi@Trel for Fi in F]
    if i0 is None: i0=[i for i in range(len(P)) if P[i][2]>0.0935 and Tn[i][2]<0.01][2]
    q=list(map(float,eko.f.state()['q14'])); out=[]
    for s in [x for x in eko.f.ik({str(arm):H[i0]},q)[str(arm)] if x['free']][:maxsol]:
        b=eko.jac_follow(arm,H[:i0][::-1],s['q14'],null=0.3)
        fw=eko.jac_follow(arm,H[i0+1:],s['q14'],null=0.3)
        n=len(fw.get('path',[])) if fw['ok'] else int(re.search(r'pose (\d+)',fw.get('why','pose 0')).group(1))-1
        out.append((b['ok'],i0+1+n))
    return out,len(P)

def remap(view=(0.575,0.49,0.26), update=True, ext=False):
    """grey wire cloud from a down view (arm2; or ext_scene if ext=True, no motion) -> 2D ICP of the model
    centreline (horizontal part) -> new MAP A,h1"""
    from scipy.spatial import cKDTree
    if ext: P,C=eko.ext_scene()
    else:
        eko.goto(2,eko.down(view[0],view[1],view[2],-np.pi/2)); P,C=eko.cloud('wrist2')
    g=C/(C.max() if C.max()>1 else 1)
    grey=(np.abs(g[:,0]-g[:,1])<0.06)&(np.abs(g[:,1]-g[:,2])<0.06)&(g.mean(1)>0.35)
    A0=np.array(MAP['A'])
    B=P[grey&(P[:,2]>0.085)&(P[:,2]<0.105)&(np.hypot(P[:,0]-A0[0],P[:,1]-A0[1])<0.12)][:,:2]
    M=shape_world()[0]
    tree=cKDTree(B); R=np.eye(2); t=np.zeros(2)
    for it in range(40):
        X=M@R.T+t; d,i=tree.query(X); k=d<max(0.003,np.percentile(d,85))
        a=M[k]; b=B[i[k]]; ma,mb=a.mean(0),b.mean(0); U,S,Vt=np.linalg.svd((a-ma).T@(b-mb)); R=Vt.T@U.T
        if np.linalg.det(R)<0: Vt[1]*=-1; R=Vt.T@U.T
        t=mb-ma@R.T
    err=float(np.median(cKDTree(B).query(M@R.T+t)[0])); dth=np.degrees(np.arctan2(R[1,0],R[0,0]))
    newA=R@A0+t; out=dict(A=tuple(np.round(newA,4)),h1=round(MAP['h1']+dth,2),err=err,n=len(B))
    if update and err<0.002: MAP['A']=out['A']; MAP['h1']=out['h1']
    return out


def roll_frames(F,phis):
    """rotate each ring frame about its own tangent (z) by phi[i] (deg): the ring may spin freely on the wire"""
    out=[]
    for M,ph in zip(F,phis):
        a=np.radians(ph); Rz=np.eye(4); Rz[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]; out.append(M@Rz)
    return out

def hand_clear(H,P,i,w=0.009,rmin=0.02):
    """min distance of finger-box points (pose H) to the wire centreline, ignoring wire within rmin of station i; and min z"""
    from scipy.spatial import cKDTree
    fp=np.asarray(eko.finger_pts(H,w)); far=np.linalg.norm(P-P[i],axis=1)>rmin
    d=cKDTree(P[far]).query(fp)[0].min() if far.any() else 1.0
    return float(d), float(fp[:,2].min())

def plan_roll(c0,e1,psi=60,sgn=1,rad=0.038,dz=0.003,chunk=10,rolls=(0,20,-20,40,-40),q0=None,arm=2,ds=0.003,tlim=240,clr=0.008,phi0=0.0,lim=(-120,120),check=True,rim=False):
    """greedy DFS over a per-chunk roll schedule so one handle grasp can track the whole wire.
    rim=True: RIM pinch instead of the tab: TCP at c0+rad*e1 (+dz along the axis), tool z=-e1 (radially in), closing axis = ring axis.
    Returns dict(ok, Q (q14 path), H (poses), phi (deg per station), i (stations reached))"""
    import time
    R0=np.eye(4);R0[:3,0]=e1;R0[:3,1]=np.cross(Z,e1);R0[:3,2]=Z;R0[:3,3]=c0
    Trel=np.linalg.inv(R0)@(frame(np.asarray(c0,float)+rad*np.asarray(e1,float)+dz*Z,-np.asarray(e1,float),sgn*Z) if rim else hand(c0,Z,e1,rad=rad,psi=psi,sgn=sgn,dz=dz))
    P,Tn=wire_path(c0,ds=ds);F=ring_frames(P,Tn,e1);N=len(P)
    if q0 is None:
        q=list(map(float,eko.f.state()['q14']))
        sols=[x['q14'] for x in eko.f.ik({str(arm):roll_frames(F[:1],[phi0])[0]@Trel},q)[str(arm)] if x['free']]
    else: sols=[q0]
    t0=time.time(); best={'i':0}; seen=set(); why=[]
    def rec(i,ph,q,Qs,Hs,phs):
        if i>=N-1: return dict(ok=True,Q=Qs,H=Hs,phi=phs,i=i)
        if time.time()-t0>tlim: return None
        for dph in rolls:
            ph1=float(np.clip(ph+dph,*lim)); j=min(N-1,i+chunk)
            if (i,ph1) in seen: continue
            seen.add((i,ph1))
            ps=[ph+(ph1-ph)*(k-i)/(j-i) for k in range(i+1,j+1)]
            Hk=[M@Trel for M in roll_frames(F[i+1:j+1],ps)]
            if min(hand_clear(H,P,i+1+k)[0] for k,H in enumerate(Hk))<clr: why.append((i,ph1,'wire')); continue
            r=eko.jac_follow(arm,Hk,q,null=0.3)
            if not r['ok']: why.append((i,ph1,r.get('why','')[:30])); continue
            if check:
                oc=obst_clear(r['path'][1::2]+[r['path'][-1]],arm=arm)
                if not oc[0]: why.append((i,ph1,oc[2])); continue
            if j>best['i']: best.update(i=j,phi=phs+ps,Q=Qs+r['path'][1:],H=Hs+Hk)
            out=rec(j,ph1,r['path'][-1],Qs+r['path'][1:],Hs+Hk,phs+ps)
            if out: return out
        return None
    if check: sols=[q for q in sols if obst_clear([q],arm=arm)[0]]
    for q in sols[:6]:
        H0=roll_frames(F[:1],[phi0])[0]@Trel; out=rec(0,float(phi0),q,[q],[H0],[float(phi0)])
        if out: return out
    return dict(ok=False,best=best,N=N,nsol=len(sols),why=[w for w in why if w[0]>=best['i']-10][:12])


def remap2(P=None,C=None,guess=None,update=True,view=None):
    """feature fit: post A = grey points z 0.03-0.075, free end E = grey points z>0.125 (xy centroids).
    ICP on the legs slides along them (it once put A 2 cm off) -> prefer this. Heading from E-A vs the model."""
    if P is None:
        if view is not None: eko.goto(2,eko.down(view[0],view[1],view[2],-np.pi/2)); P,C=eko.cloud('wrist2')
        else: P,C=eko.ext_scene()
    g=C/(C.max() if C.max()>1 else 1)
    grey=(np.abs(g[:,0]-g[:,1])<0.06)&(np.abs(g[:,1]-g[:,2])<0.06)&(g.mean(1)>0.35)
    G=np.array(MAP['A'] if guess is None else guess)
    S=P[grey&(np.hypot(P[:,0]-G[0],P[:,1]-G[1])<0.11)]
    pa=S[(S[:,2]>0.03)&(S[:,2]<0.075)]; pe=S[S[:,2]>0.125]
    if len(pa)<3 or len(pe)<3: return dict(ok=False,na=len(pa),ne=len(pe))
    A=np.median(pa[:,:2],0); E=np.median(pe[:,:2],0)
    El=json.load(open(SHAPE_FILE))['E']; v=E-A
    h1=np.degrees(np.arctan2(v[1],v[0])-np.arctan2(El[1],El[0])); h1=(h1+180)%360-180
    out=dict(ok=True,A=tuple(np.round(A,4)),h1=round(float(h1),2),AE=round(float(np.linalg.norm(v)),4),na=len(pa),ne=len(pe))
    if update: MAP['A']=out['A']; MAP['h1']=out['h1']
    return out


def approach_path(H0,q_at=None,back=0.06,up=0.08,arm=2,check=True):
    """joint path (pre-up -> pre -> grasp pose H0) by tracking back-off poses from an IK/plan config q_at at H0.
    Tries back-off (back,up), (back/2,up), (0,up+0.02 = straight down); with check, the path must pass obst_clear
    (an unchecked psi75 back-off along the handle drove link6 into the chest lid)."""
    H0=np.asarray(H0)
    if q_at is None:
        q=list(map(float,eko.f.state()['q14'])); sols=[x['q14'] for x in eko.f.ik({str(arm):H0},q)[str(arm)] if x['free']]
    else: sols=[q_at]
    for b,u in ((back,up),(back/2,up),(0.0,up+0.02)):
        bk=[]
        for k in range(1,7): T=H0.copy(); T[:3,3]-=b*k/6*H0[:3,2]; bk.append(T)
        for k in range(1,5): T=bk[-1].copy(); T[2,3]+=u/4; bk.append(T)
        for s in sols[:8]:
            for n in (4,3,2,1):
                r=eko.jac_follow(arm,bk[:6+n],list(s),null=0.0 if q_at is not None else 0.3)
                if r['ok']:
                    B=np.array(r['path'])[::-1]
                    if check and not obst_clear(B,arm=arm)[0]: break
                    return B
    return None

def grasp_handle(H0,q_at=None,open_w=0.02,stop=10,arm=2):
    """open, joint-jump to the pre-up config, descend the approach path, final 4 poses with stop force, close"""
    B=approach_path(H0,q_at,arm=arm)
    if B is None: return dict(ok=False,why='no approach')
    eko.grip(arm,open_w)
    q=np.array(eko.f.state()['q14']); q1=q.copy(); sl=slice(7,14) if arm==2 else slice(0,7); q1[sl]=B[0][sl]
    J=np.array([q+(q1-q)*a for a in np.linspace(0,1,30)])
    if not all(x['free'] for x in eko.f.check(q14s=J.tolist())['results']): return dict(ok=False,why='jump gate')
    eko.f.move(path=J.tolist(),speed=0.1)
    if eko.f.state()['fault']: return dict(ok=False,why='fault on jump')
    r=eko.f.move(path=B[:-4].tolist(),speed=0.03)
    r=eko.f.move(path=B[-5:].tolist(),speed=0.01,stop_force=stop)
    s=st(arm)
    if s['fault']: return dict(ok=False,why='fault',st=s)
    eko.grip(arm,0.0,20); return dict(ok=True,st=st(arm))

def release_handle(arm=2,back=0.05,open_w=0.02):
    eko.grip(arm,open_w); T=np.array(eko.f.state()['tips'][str(arm)]); P=T.copy(); P[:3,3]-=back*T[:3,2]; P2=P.copy(); P2[2,3]+=0.05
    return follow(arm,[interp(T,P,k/8) for k in range(1,9)]+[interp(P,P2,k/5) for k in range(1,6)],speed=0.03)

def rotate_ring(piv,deg,step=1.0,chunk=3,stop=15,arm=2,wmin=0.005):
    """rotate the held handle about a vertical axis through piv in chunks; stops on force/slip. returns degrees done"""
    done=0.0; n=int(abs(deg)/step+0.5); sg=np.sign(deg)
    while abs(done)<abs(deg)-1e-6:
        T=np.array(eko.f.state()['tips'][str(arm)]); k=min(chunk,int(round((abs(deg)-abs(done))/step)))
        poses=[eko.rot_about(T,np.asarray(piv),[0,0,1],np.radians(sg*step*(j+1))) for j in range(k)]
        r=follow(arm,poses,speed=0.008,stop=stop); s=st(arm)
        if not r.get('ok',True) or (r.get('contact') or {}).get('stopped') or s['fault'] or s['w']<wmin:
            return dict(ok=False,done=done,r={k_:v for k_,v in r.items() if k_ in('ok','why','contact')},st=s)
        done+=sg*step*k
    return dict(ok=True,done=done,st=st(arm))


def run_plan(Q,seg=10,speed=0.006,stop=15,arm=2,wmin=0.005,start=0,log=print):
    """execute a planned q14 path in segments with a force stop; abort on stop/fault/slip. returns last index done"""
    Q=np.asarray(Q); i=start
    while i<len(Q)-1:
        j=min(len(Q)-1,i+seg); r=eko.f.move(path=Q[i:j+1].tolist(),speed=speed,stop_force=stop) or {}
        s=st(arm); c=r.get('contact') or {}
        log(i,j,s['tip'],s['w'],s['wr'][3:],c.get('stopped'))
        if c.get('stopped') or s['fault'] or s['w']<wmin or not r.get('ok',True): return dict(ok=False,i=i,j=j,st=s,r={k:r.get(k) for k in ('ok','why','contact')})
        i=j
    return dict(ok=True,i=i)


def obst_clear(qs,r=0.045,rh=0.02,arm=2,skip=(),hand=True):
    """tighter OBST check than eko.path_clear (its 7 cm capsules reject configs that are physically fine):
    min clearance of arm link points (radius r; rh for the last 4 = fingers) to OBST boxes over configs qs -> (ok, dist, name).
    hand=True adds the HAND BODY (about 0.2 m wide along tool y, 6.5-11 cm behind the TCP; link_pts miss it, and its
    edge hit a bench_end wall that the centreline model cleared by 9 cm) as r 0.03 points."""
    qs=[np.asarray(q) for q in qs]; best=(np.inf,None)
    Ts=np.asarray(eko.f.fk(q14s=[q.tolist() for q in qs])['tips'][str(arm)]) if hand else None
    for n,q in enumerate(qs):
        P=np.asarray(eko.link_pts(arm,q[(arm-1)*7:arm*7]))[3:]; rr=np.full(len(P),r); rr[-4:]=rh
        if hand:
            T=Ts[n]; hp=[T[:3,3]-a*T[:3,2]+b*T[:3,1] for a in (0.065,0.095) for b in (-0.085,-0.042,0.0,0.042,0.085)]
            P=np.vstack([P,hp]); rr=np.r_[rr,np.full(len(hp),0.03)]
        for nm,(c,R,h) in eko.OBST.items():
            if nm in skip: continue
            L=(P-c)@R; dd=(np.linalg.norm(np.maximum(np.abs(L)-h,0),axis=1)-rr).min()
            if dd<best[0]: best=(float(dd),nm)
    return best[0]>0,best[0],best[1]

# ---- handoff (arm2 base-post grip -> arm1 edge pinch) helpers ----
def arm2_post(A2, az, tl, ys, zt=0.377):
    t=np.radians(tl); z=np.cos(t)*hd(az)+np.array([0,0,-np.sin(t)])
    return frame(np.r_[A2,zt],z,ys*hd(az+90))
def arm1_edge(A2, h1, nd, zz=0.33, ys=1, sh=-0.015):
    nn=hd(h1+90); tv=hd(h1); n=hd(nd)
    return frame(np.r_[A2,zz]+0.049*nn+sh*tv,-n,[0,0,ys])

def measure_plate(c=(0.55,0.31), h_prev=None, zlo=0.25, zhi=0.42):
    """ext_scene brown points of the held plate -> (centre xy, h1 mod 90 nearest h_prev, top z)"""
    P,C=eko.ext_scene(); C=np.asarray(C); C=(C*255 if C.max()<=1 else C).astype(int)
    br=(C[:,0]>C[:,2]+30)&(C[:,0]-C[:,1]>15)&(C[:,0]<220)&~((C[:,0]>120)&(C[:,1]<70)&(C[:,2]<70))
    B=P[br&(np.hypot(P[:,0]-c[0],P[:,1]-c[1])<0.13)&(P[:,2]>zlo)&(P[:,2]<zhi)]; best=None
    for a in np.arange(0,90,1.0):
        u=np.array([np.cos(np.radians(a)),np.sin(np.radians(a))]); v=np.array([-u[1],u[0]])
        pu=B[:,:2]@u; pv=B[:,:2]@v; pu0,pu1=np.percentile(pu,[1,99]); pv0,pv1=np.percentile(pv,[1,99])
        ar=(pu1-pu0)*(pv1-pv0)
        if best is None or ar<best[0]: best=(ar,a,(pu0+pu1)/2*u+(pv0+pv1)/2*v)
    a=best[1]
    if h_prev is not None: a=a+90*np.round((h_prev-a)/90)
    return best[2], float(a), float(np.percentile(B[:,2],95))
