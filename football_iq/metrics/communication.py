"""Communication: when the situation demands teammates adjust (motion, shift,
check), does he signal, and is his area free of busts?

Tracking cannot hear a call. This metric fuses (a) tagged communication events
(film-room tags or a pose model) with (b) a tracking proxy: an unaccounted-for
opponent in the area he is accountable for. Without tags, confidence is low.
"""
from __future__ import annotations

import numpy as np

from ..models import AssignmentKind, Event, Observation, Play
from ._util import frame, nearest

NAME = "communication"


def evaluate(play: Play, pid: str) -> list[Observation]:
    a = play.assignments.get(pid)
    snap = play.ev(Event.SNAP)
    if a is None or snap is None or a.kind in (AssignmentKind.RUSH, AssignmentKind.UNKNOWN,
                                               AssignmentKind.PASSER, AssignmentKind.ROUTE):
        return []
    ms = play.ev(Event.MOTION_START)
    trigger = ms if ms is not None else play.meta.get("shift_frame")
    if trigger is None and not play.meta.get("check_called"):
        return []  # nothing on this play demanded a communicated adjustment
    trigger = trigger if trigger is not None else snap - int(play.fps)

    parts, notes = [], []
    tagged = bool(play.comms) or play.meta.get("comms_tagged", False)
    if tagged:
        signalled = any(c.player_id == pid and trigger - 5 <= c.frame <= snap for c in play.comms)
        parts.append(1.0 if signalled else 0.0)
        notes.append("signalled" if signalled else "no signal tagged")

    bust = _bust_in_area(play, pid, a)
    if bust is not None:
        parts.append(0.0 if bust else 1.0)
        notes.append(f"bust in his area ({play.name(bust)} uncovered)" if bust else "area clean")

    if not parts:
        return []
    conf = 1.0 if tagged else 0.4
    return [Observation(NAME, play.play_id, float(np.mean(parts)), weight=conf,
                        confidence=conf, detail="; ".join(notes))]


def _bust_in_area(play: Play, pid: str, a):
    """Return the id of an unaccounted opponent in his area, '' if clean, None if N/A."""
    if play.side(pid) == "defense":
        f = play.ev(Event.PASS_FORWARD) or frame(play, play.ev(Event.SNAP) + int(2.5 * play.fps))
        pool = play.eligibles()
        guards = [p for p in play.tracks if play.side(p) == "defense"]
        free_at = 4.0
    elif a.kind == AssignmentKind.BLOCK:
        f = frame(play, play.ev(Event.SNAP) + int(1.5 * play.fps))
        pool = [p for p in play.tracks if play.side(p) == "defense"]
        guards = [p for p in play.tracks if play.side(p) == "offense"]
        free_at = 1.5
    else:
        return None
    f = frame(play, f)
    # Only attribute a bust to communication if *he* was doing his own job;
    # otherwise the leak is an assignment-discipline problem, graded there.
    ref = None
    if a.target_id in play.tracks:
        ref = play.tracks[a.target_id][f]
    elif a.landmark is not None:
        ref = np.asarray(a.landmark)
    if ref is not None and np.linalg.norm(play.tracks[pid][f] - ref) > a.radius * 2:
        return None
    center = np.asarray(a.landmark if a.landmark is not None else play.tracks[pid][f])
    for opp in pool:
        if opp == a.target_id:
            continue  # beating his own man is discipline, not communication
        p = play.tracks[opp][f]
        if np.linalg.norm(p - center) > a.area_radius:
            continue
        who, d = nearest(play, f, p, guards)
        if who == pid:
            continue  # he's the closest man to it: his coverage, not a missed call
        if d > free_at:
            return opp
    return ""
