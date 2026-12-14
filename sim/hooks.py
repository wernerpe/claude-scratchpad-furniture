"""Hook-pair helpers: wrist2 snapshot + wire height map."""
import numpy as np, cv2, json, socket, os, eko

def snap(arm=2, crop=None, scale=2, note="", openw=0.08):
    """Open hand (fingers out of view), grab wrist cloud, save /tmp/w{arm}P/C.npy, send (cropped) image to session."""
    if openw is not None: eko.grip(arm, openw)
    P, C = ocloud(arm)
    np.save(f"/tmp/w{arm}P.npy", P); np.save(f"/tmp/w{arm}C.npy", C)
    img = C.astype(np.uint8)
    if crop: r0, r1, c0, c1 = crop; img = img[r0:r1, c0:c1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite("/workspace/snaps/w.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    s = socket.socket(socket.AF_UNIX); s.connect(os.environ["EKO_SESSION"])
    s.sendall((json.dumps({"type": "input", "content": [{"type": "text", "text": f"wrist{arm} {note} crop={crop}"},
              {"type": "image", "path": "snaps/w.png"}]}) + "\n").encode()); s.close()
    return P, C

def ocloud(arm=2):
    """ORGANISED wrist cloud (480,640,3) (NaN where no depth) + rgb; eko.cloud drops d==0 pixels."""
    rgb, d, m = eko.look(f"wrist{arm}")
    Pm = np.array(m["pose"]); K = m["intrinsics"]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]; z = np.where(d > 0, d, np.nan)
    x = (u - K["cx"]) / K["fx"] * z; y = (v - K["cy"]) / K["fy"] * z
    R = np.stack([Pm[:3, 1], -Pm[:3, 0], Pm[:3, 2]], 1)
    pts = np.einsum("ij,jhw->hwi", R, np.stack([x, y, z + eko.OPT_DZ])) + Pm[:3, 3] + eko.OPT_DY * Pm[:3, 1]
    return pts, rgb

def masks(C):
    C = C.astype(int); r, g, b = C[..., 0], C[..., 1], C[..., 2]
    gold = (r - b > 80) & (r > 120)
    grey = (abs(r - b) < 25) & (r > 110) & (abs(r - g) < 20)
    return gold, grey

def zmap(P, C, rows, cols, step=4):
    """Text map: G/s = gold/grey pixel + height digit ((z+0.008)*500, 9 = >=1 cm above table)."""
    gold, grey = masks(C)
    for rr in range(rows[0], rows[1], step):
        row = ""
        for cc in range(cols[0], cols[1], step):
            ch = "G" if gold[rr, cc] else ("s" if grey[rr, cc] else ".")
            row += ch + " " if ch == "." else ch + str(int(np.clip((P[rr, cc, 2] + 0.008) * 500, 0, 9)))
        print(rr, row)

VIEW_Q2 = [1.11, -0.98, -2.24, -0.75, -0.71, 1.51, -0.69]  # arm2 wrist at (0.776,0.759,0.238), down yaw -pi/2

def view():
    """qline arm2 to the hook-viewing hover (lift to 0.12 first if low)."""
    q = np.array(eko.f.state()["q14"]); qg = q.copy(); qg[7:] = VIEW_Q2
    return eko.qline(2, qg, zmin=0.10, speed=0.04)

def pinch_path(x, y, yaw, tilts=(0.0, -0.3, 0.3), hz=0.12, z=0.0):
    # z 0.004 left the tilted pads above a 7 mm wire (closed on nothing); TCP ~0 grips it
    """vertical_path for a far wire pinch; tries yaw and yaw+pi with tilts. Returns (chain, yaw, tilt) or None."""
    for yw in (yaw, yaw + np.pi if yaw < 0 else yaw - np.pi):
        for t in tilts:
            ch = eko.vertical_path(2, x, y, z, hz, yw, tilt=t)
            if ch is not None: return ch, yw, t
    return None

def pinch(ch, force=60, open_w=0.02):
    """qline to chain top, descend, grip. Returns width (≈0.007 = wire held)."""
    eko.grip(2, open_w)
    q = np.array(eko.f.state()["q14"]); qg = q.copy(); qg[7:] = np.array(ch[0])[7:]
    r = eko.qline(2, qg, zmin=0.10, speed=0.04)
    if not r.get("ok"): return None
    r = eko.f.move(path=eko._splice(2, [list(c) for c in ch]), speed=0.02)
    if not r.get("ok"): return None
    eko.grip(2, 0.0, force); return eko.f.state()["hands"]["2"]["width_m"]
