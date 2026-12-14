"""Notify my session when a User Stop clears (read-only: never recovers or moves).
NOTE: the User Stop fault stays latched until recover(), so this usually only fires after someone else recovers.
Run: nohup .venv/bin/python -u stopwatch.py >> snaps/real/stopwatch.out 2>&1 &"""
import sys, time
sys.path.insert(0, "/workspace")
import rs

while True:
    try:
        st = rs.f.state(); fl = st.get("fault") or {}
        if st.get("q14") is not None or "User Stop" not in str(fl.get("cause", "")) + str(fl.get("detail", "")):
            rs.notify(f"stopwatch: User Stop no longer reported (q14 {'present' if st.get('q14') else 'None'}, "
                      f"fault {fl.get('kind')}). Check the scene before moving.")
            break
    except Exception:
        pass
    time.sleep(10)
