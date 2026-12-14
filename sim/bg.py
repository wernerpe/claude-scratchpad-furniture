"""Run python code in the background (for >30 s robot jobs); stdout is sent back to my session.
Usage from a tool call: subprocess.Popen([sys.executable, "bg.py", code])  or  bg("code") from eko."""
import sys, io, json, os, socket, contextlib, traceback
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        exec("from eko import *\n" + sys.argv[1], {})
    except BaseException:
        traceback.print_exc(file=buf)
s = socket.socket(socket.AF_UNIX); s.connect(os.environ["EKO_SESSION"])
s.sendall((json.dumps({"type": "input", "content": [{"type": "text", "text": "[bg] " + buf.getvalue()[-3000:]}]}) + "\n").encode())
