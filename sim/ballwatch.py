"""bg notifier (needs balltrack.py running): python ballwatch.py rest  -> 'ball at rest' when it moves <1 cm in 60-90 s;
python ballwatch.py box x0 x1 y0 y1 -> when the ball enters the box. Sends one line to EKO_SESSION; gives up after 1 h."""
import sys,time,json,socket,os
import numpy as np
def rows():
    R=[]
    for l in open('/tmp/balltrack.txt').read().split('\n'):
        p=l.split()
        if len(p)==3:
            try: R.append([float(x) for x in p])
            except ValueError: pass
    return np.array(R)
mode=sys.argv[1] if len(sys.argv)>1 else 'rest'; B=[float(x) for x in sys.argv[2:6]]
t0=time.time(); msg='ballwatch %s: nothing after 1h'%mode
while time.time()-t0<3600:
    time.sleep(5); R=rows(); R=R[R[:,0]>time.time()-90]
    if len(R)<3: continue
    x,y=R[-1,1:]
    if mode=='box' and B[0]<=x<=B[1] and B[2]<=y<=B[3]: msg='ball entered box at (%.3f,%.3f)'%(x,y); break
    if mode=='rest' and np.ptp(R[:,0])>60 and np.linalg.norm(R[-1,1:]-R[0,1:])<0.01: msg='ball at rest at (%.3f,%.3f)'%(x,y); break
s=socket.socket(socket.AF_UNIX); s.connect(os.environ['EKO_SESSION'])
s.sendall((json.dumps({"type":"input","content":[{"type":"text","text":msg}]})+"\n").encode())
