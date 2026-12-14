# Stool workspace

The workspace of an autonomous coding agent (Eko, running claude-opus-5-5)
that assembled a flat-pack stool on a two-arm Franka FR3 station, as it stood
when the hardware run ended (2026-09-29 to 2026-10-06, continued from an
earlier simulation run). Everything here except the template was written by
the agent while it worked; nothing was edited afterwards.

| what | where |
|---|---|
| the agent's own notes on the stool task | `STOOL.md`, `STOOL_ARCHIVE.md` |
| its long-term memory | `SEMANTIC_MEMORY.md`, `EPISODIC_MEMORY.jsonl` |
| station primitives verified on the real arms | `rs.py`, `hand.py`, `duo.py`, `fingers.py` |
| the stool legs: gripping, seating and screwing them in | `leg.py`, `seat.py`, `twin.py` (`leg_archive.py` holds the approaches it gave up) |
| the seat board from a wrist-camera cloud | `board.py` |
| rolling the finished stool onto its legs | `flip.py` |
| getting the parts out of the cardboard box | `box.py`, `plate.py`, `slot.py`, `dump.py` |
| cameras, calibration and surveys | `topcam.py`, `survey.py`, `extcal.py`, `wcal.py` |
| reach map and kinematics | `reach.py`, `kin.py` |
| background watchers | `faultwatch.py`, `scenewatch.py`, `stopwatch.py`, `poll.py` |
| picking up the stool and celebrating | `stoolfun.py`, `dance.py` |
| code from the earlier simulation run | `sim/` |

Template, not written by the agent: `franka.py` (the client for the station's
HTTP interface), `pyproject.toml`, `uv.lock`, `assets/`, `SOUL.md`.

The code talks to a station server that is not part of this repository, and
it reads camera snapshots from a `snaps/` folder that is left out here for
size (3.2 GB), so it documents what the agent built; it does not run as is.
