"""Notify my session when the TABLE SCENE changes (someone adds/moves a part, the stool moves): read-only, camera-only.
ext_top grey frames every PERIOD s; table-region pixels differing > THR from the reference; a change that persists and
then SETTLES (two similar frames) is reported with a snapshot (snaps/real/scenewatch_last.png), then becomes the new
reference. While any of my rs.bg jobs runs or an arm is busy the reference is just refreshed (my own motions).
Run: nohup .venv/bin/python -u scenewatch.py >> snaps/real/scenewatch.out 2>&1 &"""
import sys, time
sys.path.insert(0, "/workspace")
import cv2, numpy as np
import rs

PERIOD, THR, FRAC = 15, 30, 0.0015          # grey-level threshold, changed-pixel fraction of the ROI
ROI = (slice(150, 480), slice(0, 520))     # table area in the ext_top image (arms' bases mostly outside)


def grab():
    rgb = rs.look("ext_top")[0]
    return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 9), 0)[ROI].astype(int), rgb


def frac(a, b):
    return float((np.abs(a - b) > THR).mean())


def mine_moving():
    try:
        return bool(rs._job_pids(None)) or bool(rs.f.state().get("busy"))
    except Exception:
        return True


ref, _ = grab(); prev = ref; was_mine = False
while True:
    time.sleep(PERIOD)
    try:
        cur, rgb = grab()
    except Exception:
        continue
    if mine_moving() or was_mine:          # also re-baseline on the first idle frame (the last ref was mid-motion)
        was_mine = mine_moving(); ref = prev = cur; continue
    if frac(cur, ref) > FRAC and frac(cur, prev) < FRAC:      # changed vs reference and settled
        cv2.imwrite(f"{rs.SNAP}/scenewatch_last.png", rgb[..., ::-1])
        rs.notify(f"scenewatch: table scene changed ({frac(cur, ref):.3f} of the table region), see "
                  "snaps/real/scenewatch_last.png; look before moving.")
        ref = cur
    prev = cur
